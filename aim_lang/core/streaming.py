"""Stateful execution of AIM programs with an explicit end-of-input signal."""
import hashlib
from pathlib import Path
import tempfile
from contextlib import contextmanager, nullcontext

import numpy as np

from .runtime import prepare_cell, run_chunk, steps_per_token, _check_status


STATE_FORMAT = "1"
STATE_METADATA_KEYS = frozenset(
    {"aim.state", "aim.program_sha256", "aim.program_format", "aim.width"}
)
STATE_TENSOR_KEYS = frozenset({"state", "halted"})


def _validate_hash(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError("Skrót SHA-256 programu musi mieć postać 64 małych znaków szesnastkowych.")
    return value


def _validate_state_vector(state, width):
    if state.shape != (width,) or state.dtype != np.float32 or not np.isfinite(state).all():
        raise ValueError("Nieprawidłowy wektor stanu strumienia.")


def _check_save_target(target, source_path):
    if target.exists() and target.is_dir():
        raise ValueError(f"Ścieżka stanu {target} prowadzi do katalogu.")
    if target.suffix.lower() == ".onnx":
        raise ValueError("Ścieżka stanu nie może wskazywać ani nadpisywać pliku ONNX.")
    if source_path is not None and (
        target.resolve() == source_path
        or (target.exists() and source_path.exists() and target.samefile(source_path))
    ):
        raise ValueError("Ścieżka stanu nie może nadpisywać pliku programu.")
    if target.is_file():
        from safetensors import SafetensorError, safe_open

        try:
            with safe_open(str(target), framework="numpy") as reader:
                metadata = reader.metadata() or {}
                is_state = (metadata.keys() == STATE_METADATA_KEYS
                            and metadata["aim.state"] == STATE_FORMAT
                            and set(reader.keys()) == STATE_TENSOR_KEYS)
        except SafetensorError:
            is_state = False
        if not is_state:
            raise ValueError("Nie można nadpisywać pliku, który nie jest zapisem stanu AIM.")


def check_writable(path):
    """Wykryj ścieżkę, na której zapis się nie uda, zanim program odda jakikolwiek wynik."""
    if path.exists() and path.is_dir():
        raise ValueError(f"Ścieżka stanu {path} prowadzi do katalogu.")
    if not path.parent.is_dir():
        raise ValueError(f"Katalog docelowy stanu {path.parent} nie istnieje.")
    if path.exists():
        with path.open("r+b"):
            pass
        # W Windows podmiana wymaga prawa usunięcia, którego nie ma, gdy plik czyta inny proces.
        path.replace(path)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".aim-state-") as directory:
        if not path.exists():
            # Niedozwoloną lub zbyt długą nazwę wykrywa dopiero zmiana nazwy pliku. Próba odbywa się
            # w katalogu tymczasowym, więc przerwanie nie zostawi pustego pliku pod nazwą stanu.
            trial = Path(directory) / "trial"
            trial.touch()
            trial.replace(Path(directory) / path.name)


def write_all(output, data):
    """Oddaj wszystkie bajty. Pojedynczy zapis może przyjąć tylko ich część, na przykład przy python -u."""
    data = memoryview(data).cast("B")
    while data:
        count = output.write(data)
        if not count:
            raise OSError("Odbiorca nie przyjął całego wyniku.")
        data = data[count:]


def copy_all(source, output):
    while data := source.read(65536):
        write_all(output, data)


@contextmanager
def staged_state(path, data):
    """Zapisz cały stan obok celu i podmień go dopiero po udanym zakończeniu bloku.

    W bloku oddaj i opróżnij wynik. Brak miejsca na stan przerywa pracę przed wynikiem.
    Gdy odbiorca nie przyjmie wyniku, poprzedni stan pozostaje bez zmian.
    """
    check_writable(path)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".aim-state-") as directory:
        staged = Path(directory) / "state.safetensors"
        staged.write_bytes(data)
        yield
        staged.replace(path)


def _write_atomic(path, data):
    with staged_state(path, data):
        pass


class Stream:
    """One logical stream, backed by tensors or an ONNX Runtime session."""

    def __init__(self, model, *, program_hash=None, program_format=None, source_path=None):
        inferred_format = "safetensors" if isinstance(model, dict) else "onnx"
        if program_format is not None and program_format != inferred_format:
            raise ValueError(
                f"Niezgodny format programu: oczekiwano {inferred_format!r}, podano {program_format!r}."
            )
        if program_hash is not None:
            _validate_hash(program_hash)
        if isinstance(model, dict):
            self.session = None
            self.cell = prepare_cell(model)
            self.initial = self.cell[0]
            self.budget = steps_per_token(model)
            self.checked = "steps_per_token" in model
            self.width = self.initial.size
        else:
            self.session = model
            ports = {entry.name for entry in model.get_inputs()}
            outputs = {entry.name: entry for entry in model.get_outputs()}
            if (ports != {"input", "state", "final"} or
                    outputs.keys() != {"output", "status", "state_out", "halted"}):
                raise ValueError("ONNX wymaga kompilacji z opcją --stream.")
            self.initial = np.empty(0, dtype=np.float32)
            self.width, = outputs["state_out"].shape
        self.program_hash = program_hash
        self.program_format = inferred_format
        self._source_path = Path(source_path).resolve() if source_path is not None else None
        self.reset()

    @classmethod
    def open(cls, path):
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix not in (".onnx", ".safetensors"):
            raise ValueError("Oczekiwano pliku .onnx lub .safetensors.")
        if not path.is_file():
            raise ValueError(f"Nie znaleziono pliku programu {str(path)!r}.")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if suffix == ".onnx":
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            try:
                from .device import session as make_session
                session = make_session(ort, raw, opts)
            except Exception as error:
                raise ValueError(f"Błąd ładowania strumieniowego ONNX: {error}") from error
            return cls(session, program_hash=digest, program_format="onnx", source_path=path)
        from .contracts import load_tensors
        from safetensors import SafetensorError
        try:
            tensors = load_tensors(raw)
        except SafetensorError as error:
            raise ValueError(f"Błędne wagi: {error}") from error
        return cls(tensors, program_hash=digest, program_format="safetensors", source_path=path)

    def reset(self):
        self._state = self.initial.copy()
        self.halted = False
        self.failed = False

    def fork(self):
        """Utwórz niezależny strumień współdzielący wczytany model i metadane pochodzenia."""
        other = Stream.__new__(Stream)
        other.session = self.session
        if self.session is None:
            other.cell = self.cell
            other.budget = self.budget
            other.checked = self.checked
        other.initial = self.initial
        other.width = self.width
        other.program_hash = self.program_hash
        other.program_format = self.program_format
        other._source_path = self._source_path
        other.reset()
        return other

    def _snapshot_state(self):
        if self.failed:
            raise ValueError("Nie można zapisać stanu po błędzie strumienia.")
        if self.program_hash is None:
            raise ValueError("Zapis i odczyt stanu wymaga otwarcia pliku programu przez Stream.open().")
        if type(self.halted) is not bool:
            raise ValueError("Nieprawidłowa flaga halted strumienia.")
        if self.session is not None and self._state.size == 0:
            feeds = {
                "input": np.empty(0, np.uint8),
                "state": self._state,
                "final": np.array(False, np.bool_),
            }
            try:
                _, status, state, stop = self.session.run(
                    ["output", "status", "state_out", "halted"], feeds
                )
            except Exception as error:
                raise ValueError(f"Błąd odczytu stanu początkowego ONNX: {error}") from error
            _check_status(status.item())
            if bool(stop.item()):
                raise ValueError("Model zakończył działanie przy inicjalizacji stanu początkowego.")
        else:
            state = self._state
        _validate_state_vector(state, self.width)
        return np.ascontiguousarray(state, dtype=np.float32)

    def check_save_target(self, path):
        """Sprawdź ścieżkę bez zapisywania."""
        target = Path(path)
        _check_save_target(target, self._source_path)
        check_writable(target)
        return target

    def state_bytes(self):
        """Bieżący stan jako bajty SafeTensors przypięte do SHA-256 programu."""
        from .contracts import save_tensors

        state = self._snapshot_state()
        return save_tensors(
            {"state": state, "halted": np.array(self.halted, dtype=np.bool_)},
            {
                "aim.state": STATE_FORMAT,
                "aim.program_sha256": self.program_hash,
                "aim.program_format": self.program_format,
                "aim.width": str(self.width),
            },
        )

    def save_state(self, path):
        """Zapisz bieżący stan strumienia jako plik SafeTensors przypięty do SHA-256 programu."""
        _write_atomic(self.check_save_target(path), self.state_bytes())

    def load_state(self, path):
        """Wczytaj i zweryfikuj stan strumienia przed podmianą stanu w pamięci."""
        from safetensors import SafetensorError, safe_open

        if self.program_hash is None:
            raise ValueError("Zapis i odczyt stanu wymaga otwarcia pliku programu przez Stream.open().")
        target = Path(path)
        if not target.is_file():
            raise ValueError(f"Nie znaleziono pliku stanu {str(target)!r}.")
        max_bytes = max(1024 * 1024, self.width * 16 + 65536)
        if target.stat().st_size > max_bytes:
            raise ValueError("Plik stanu przekracza dozwolony rozmiar.")
        try:
            with safe_open(str(target), framework="numpy") as file:
                metadata = file.metadata()
                keys = set(file.keys())
                if not isinstance(metadata, dict) or set(metadata) != STATE_METADATA_KEYS:
                    raise ValueError("Nieprawidłowe metadane pliku stanu AIM.")
                if metadata["aim.state"] != STATE_FORMAT:
                    raise ValueError(
                        f"Nieobsługiwana wersja formatu stanu AIM: {metadata['aim.state']!r}."
                    )
                if metadata["aim.program_format"] != self.program_format:
                    raise ValueError(
                        f"Niezgodny format programu w stanie: oczekiwano {self.program_format!r}, "
                        f"znaleziono {metadata['aim.program_format']!r}."
                    )
                if metadata["aim.program_sha256"] != self.program_hash:
                    raise ValueError("Stan pochodzi z innego pliku programu (niezgodny skrót SHA-256).")
                if metadata["aim.width"] != str(self.width):
                    raise ValueError(
                        f"Niezgodna szerokość stanu: oczekiwano {self.width}, "
                        f"znaleziono {metadata['aim.width']!r}."
                    )
                if keys != STATE_TENSOR_KEYS:
                    raise ValueError("Plik stanu musi zawierać dokładnie tensory state i halted.")
                state = file.get_tensor("state")
                halted = file.get_tensor("halted")
        except ValueError:
            raise
        except (SafetensorError, OSError, TypeError, KeyError) as error:
            raise ValueError("Nie można odczytać pliku stanu SafeTensors.") from error
        _validate_state_vector(state, self.width)
        if halted.shape != () or halted.dtype != np.bool_:
            raise ValueError("Tensor halted musi być skalarem typu bool.")
        self._state = np.array(state, dtype=np.float32, copy=True)
        self.halted = bool(halted.item())
        self.failed = False

    def feed(self, data=b"", *, final=False):
        if self.failed:
            raise ValueError("Strumień po błędzie wymaga reset().")
        if self.halted:
            return b""
        if not isinstance(data, bytes) or type(final) is not bool:
            raise ValueError("Podaj bajty i znacznik final typu bool.")
        try:
            if self.session is None:
                result, state, done = run_chunk(self.cell, self._state, data, final,
                                                self.budget, self.checked)
            else:
                feeds = {"input": np.frombuffer(data, np.uint8), "state": self._state,
                         "final": np.array(final, np.bool_)}
                try:
                    output, status, state, stop = self.session.run(
                        ["output", "status", "state_out", "halted"], feeds)
                except Exception as error:
                    raise ValueError(f"Błąd wykonania ONNX: {error}") from error
                _check_status(status.item())
                result, done = output.tobytes(), bool(stop.item())
            if (state.shape != (self.width,) or state.dtype != np.float32
                    or not np.isfinite(state).all()):
                raise ValueError("Model zwrócił uszkodzony stan.")
            if final and not done:
                raise ValueError("Koniec danych bez sygnału STOP.")
        except (ValueError, IndexError, OverflowError):
            self.failed = True
            raise
        self._state = state
        self.halted = done
        return result


def run_stream(path, source, output, size=64, *, live=False, resume=None, save_state=None):
    """Atomic by default. Bound memory by writing uncommitted output to disk."""
    if not 1 <= size <= 1048576:
        raise ValueError("Rozmiar porcji musi należeć do zakresu 1…1048576.")
    stream = Stream.open(path)
    if resume is not None:
        stream.load_state(resume)
        if stream.halted:
            raise ValueError("Zapisany strumień jest zakończony. Zacznij bez --resume.")
    if save_state is not None:
        target = Path(save_state)
        if target.resolve() == Path(path).resolve() or (target.exists() and target.samefile(path)):
            raise ValueError("Nie można zastąpić programu plikiem stanu.")
        if target.exists() and (resume is None or not target.samefile(resume)):
            raise ValueError("Plik stanu już istnieje. Wybierz nową nazwę lub wznów ten stan.")
        stream.check_save_target(target)

    def transfer(sink):
        read = getattr(source, "read1", source.read)
        while not stream.halted:
            chunk = read(size)
            if not chunk and save_state is not None:
                break
            result = stream.feed(chunk, final=not chunk)
            if result:
                write_all(sink, result)
                if live:
                    sink.flush()

    def commit():
        if save_state is None:
            return nullcontext()
        return staged_state(stream.check_save_target(save_state), stream.state_bytes())

    # Zapisz stan obok celu, oddaj i opróżnij wynik, na końcu tylko podmień plik.
    if live:
        transfer(output)
        with commit():
            output.flush()
    else:
        with tempfile.SpooledTemporaryFile(max_size=1024 * 1024) as buffer:
            transfer(buffer)
            buffer.seek(0)
            with commit():
                copy_all(buffer, output)
                output.flush()
