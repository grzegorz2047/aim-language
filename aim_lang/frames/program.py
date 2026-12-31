"""Independent fixed-width rows, file detection and resumable partial records."""

import hashlib
import json
from math import prod
from pathlib import Path
import tempfile

import numpy as np


def metadata(raw, suffix):
    if suffix == ".onnx":
        import onnx
        try:
            entries = onnx.load_model_from_string(raw).metadata_props
        except Exception as exc:
            raise ValueError("Nie można odczytać metadanych ONNX.") from exc
        meta = {item.key: item.value for item in entries}
        if len(meta) != len(entries):
            raise ValueError("Powtórzone pole metadanych ONNX.")
    elif suffix == ".safetensors":
        size = int.from_bytes(raw[:8], "little")
        if not 0 < size <= min(len(raw) - 8, 100_000_000):
            raise ValueError("Błędny nagłówek SafeTensors.")
        try:
            header = json.loads(raw[8:8+size])
        except RecursionError as exc:
            raise ValueError("Zbyt głęboko zagnieżdżony nagłówek SafeTensors.") from exc
        meta = header.get("__metadata__", {}) if isinstance(header, dict) else None
    else:
        raise ValueError("Podaj .onnx albo .safetensors.")
    if not isinstance(meta, dict) or not all(isinstance(v, str) for v in meta.values()):
        raise ValueError("Niepoprawne metadane.")
    return meta


def kind(path):
    if path.suffix.lower() not in (".onnx", ".safetensors") or not path.is_file():
        return None
    raw = path.read_bytes()
    if b"aim.kind" not in raw:
        return None
    return metadata(raw, path.suffix.lower()).get("aim.kind")


def ort_session(raw):
    import onnxruntime as ort
    from aim_lang.core.replacement import _require_inline_tensors
    import onnx
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    try:
        _require_inline_tensors(onnx.load_model_from_string(raw))
        # Ta optymalizacja psuje dzielenie całkowite: 1 / 2 * 6 daje 3. Dotyczy też plików
        # zbudowanych przed wersją 7.0.1, zobacz onnx_safety.
        from aim_lang.core.device import session
        return session(ort, raw, opts, disabled_optimizers=["DivMulFusion"])
    except Exception as exc:
        raise ValueError(f"Błąd ładowania ONNX: {exc}") from exc


def frame_spec(meta):
    if meta.get("aim.kind") == "record" and meta.get("aim.format") not in ("6", "15", "18"):
        raise ValueError(f"Nieobsługiwany format rekordu AIM {meta.get('aim.format')!r}. "
                         "Sprawdź wersję czytnika i zaktualizuj AIM.")
    record = meta.get("aim.kind") == "record" and meta.get("aim.format") in ("6", "15", "18")
    if "aim.teacher" in meta and (not record or meta["aim.format"] == "15"
                                  or meta["aim.teacher"] != "qwen/qwen3.5-2b"):
        raise ValueError("Nieobsługiwany nauczyciel lub nieprawidłowy typ modelu.")
    measured = record and meta.get("aim.format") == "18"
    if measured != ("aim.measures" in meta):
        raise ValueError("Format 18 wymaga opisu aim.measures.")
    if measured:
        from aim_lang.records.values import record_layout
        record_layout(meta)
    action = record and meta.get("aim.format") == "15"
    if action != ("aim.action" in meta):
        raise ValueError("Deklaracja action wymaga formatu rekordu 15.")
    if action:
        desc = json.loads(meta["aim.action"])
        layout = json.loads(meta["aim.layout"])
        if (not isinstance(desc, dict) or set(desc) not in ({"name", "params"}, {"name", "params", "effect"})
                or desc.get("effect", "reads") != "reads"
                or not isinstance(desc["name"], str) or not desc["name"].isidentifier()
                or not isinstance(desc["params"], dict) or not 1 <= len(desc["params"]) <= 32
                or not isinstance(layout, dict)):
            raise ValueError("Nieprawidłowa deklaracja action.")
        for field, interval in desc["params"].items():
            spec = layout.get(field)
            if (not isinstance(spec, dict) or spec.get("shape") != [] or type(spec.get("size")) is not int
                    or spec["size"] not in (1, 2, 3)
                    or not isinstance(interval, list) or len(interval) != 2 or not all(type(v) is int for v in interval)
                    or not 0 <= interval[0] <= interval[1] < 256**spec["size"]):
                raise ValueError("Nieprawidłowy parametr action.")
    if not record and (meta.get("aim.kind"), meta.get("aim.format")) != ("frames", "4"):
        raise ValueError("Oczekiwano programu ramkowego AIM 4.")
    try:
        spec = json.loads(meta.get("aim.frames", "null"))
    except RecursionError as exc:
        raise ValueError("Zbyt głęboko zagnieżdżony opis ramek.") from exc
    if not isinstance(spec, dict):
        raise ValueError("Brak opisu ramek.")
    if action and spec.get("output") != 1:
        raise ValueError("Program action zwraca jeden kod.")
    for name, limit in (("width", 4096 if record else 256), ("output", 256), ("max_batch", 65536)):
        if type(spec.get(name)) is not int or not 1 <= spec[name] <= limit:
            raise ValueError(f"Błędny wymiar programu ramkowego {name}.")
    return spec


class FrameProgram:
    """The same loaded model may serve multiple independent FrameStream objects."""

    def __init__(self, raw, suffix):
        self.digest = hashlib.sha256(raw).hexdigest()
        meta = metadata(raw, suffix)
        self.spec = frame_spec(meta)
        self.width = self.spec["width"]
        self.limit = self.spec["max_batch"]
        self.session = None
        if suffix == ".onnx":
            self.session = ort_session(raw)
        else:
            from aim_lang.core.contracts import load_tensors
            from safetensors import SafetensorError
            from .ir import decode_plan
            try:
                self.tensors = load_tensors(raw)
                self.plan, self.networks, decoded = decode_plan(self.tensors)
                if (self.plan.version == 3) != ("aim.measures" in meta):
                    raise ValueError("Wersja planu nie zgadza się z formatem rekordu.")
                if self.plan.version == 3:
                    layout = json.loads(meta["aim.layout"])
                    measures = json.loads(meta["aim.measures"])
                    names = sorted(measures, key=lambda name: layout[name]["offset"])
                    declared = [(measures[n]["low"], measures[n]["high"]) for n in names
                                for _ in range(prod(layout[n]["shape"]))]
                    actual = [(row[2], row[3]) for row in self.plan.ops if row[0] == "bound"]
                    if not declared or declared != actual:
                        raise ValueError("Zakresy w opisie nie zgadzają się z wagami.")
                if json.loads(json.dumps(decoded)) != self.spec:
                    raise ValueError("Opis ramek nie zgadza się z wagami.")
            except SafetensorError as exc:
                raise ValueError("Błędne tensory programu ramkowego.") from exc

    @classmethod
    def open(cls, path):
        path = Path(path)
        return cls(path.read_bytes(), path.suffix.lower())

    def run(self, batch):
        if (not isinstance(batch, np.ndarray) or batch.dtype != np.uint8
                or batch.ndim != 2 or batch.shape[1] != self.width or len(batch) > self.limit):
            raise ValueError(f"Podaj uint8[B,{self.width}], B do {self.limit}.")
        if self.session is None:
            from .ir import execute
            output, length, status = execute(self.plan, self.networks, batch)
        else:
            try:
                output, length, status = self.session.run(
                    ["output", "length", "status"], {"input": batch})
            except Exception as exc:
                raise ValueError(f"Błąd wykonania ramek ONNX: {exc}") from exc
        n = len(batch)
        if (output.dtype != np.uint8 or output.shape != (n, self.spec["output"])
                or length.dtype != np.int64 or length.shape != (n,)
                or status.dtype != np.int64 or status.shape != (n,)
                or np.any(length < 0) or np.any(length > output.shape[1])
                or np.any((status != 0) & (length != 0))):
            raise ValueError("Nieprawidłowy wynik ramek.")
        return output, length, status


class FrameStream:
    """Only the trailing bytes and the next row number survive a call."""

    def __init__(self, program):
        self.program = program
        self.tail = b""
        self.rows = 0
        self.halted = False

    @classmethod
    def open(cls, path):
        return cls(FrameProgram.open(path))

    def fork(self):
        return FrameStream(self.program)

    def feed(self, data=b"", *, final=False):
        if self.halted or type(final) is not bool or not isinstance(data, bytes):
            raise ValueError("Zakończony strumień lub błędne argumenty feed.")
        raw = self.tail + data
        width = self.program.width
        full = len(raw) // width * width
        if final and full != len(raw):
            raise ValueError(f"Niepełna ramka {self.rows + full // width}, oczekiwano {width} bajtów.")
        records = np.frombuffer(raw, np.uint8, count=full).reshape(-1, width)
        results = []
        for start in range(0, len(records), self.program.limit):
            outputs, lengths, statuses = self.program.run(records[start:start+self.program.limit])
            results.extend((row[:n].tobytes(), int(status)) for row, n, status in
                           zip(outputs, lengths, statuses, strict=True))
        self.tail = raw[full:]
        self.rows += len(results)
        self.halted = final
        return results

    def check_save_target(self, path):
        """Sprawdź ścieżkę bez zapisywania."""
        from aim_lang.core.streaming import check_writable

        target = Path(path)
        if self.halted:
            raise ValueError("Nie można zapisać zakończonego strumienia ramek.")
        if target.suffix.lower() == ".onnx":
            raise ValueError("Zapis ramek nie może zastępować programu ONNX.")
        if target.exists():
            self.fork().load_state(target)
        check_writable(target)
        return target

    def state_bytes(self):
        from aim_lang.core.contracts import save_tensors

        if self.halted:
            raise ValueError("Nie można zapisać zakończonego strumienia ramek.")
        return save_tensors({"tail": np.frombuffer(self.tail, np.uint8),
                             "rows": np.array(self.rows, np.int64)},
                            {"aim.frame_state": "1", "aim.program_sha256": self.program.digest})

    def save_state(self, path):
        from aim_lang.core.streaming import _write_atomic
        _write_atomic(self.check_save_target(path), self.state_bytes())

    def load_state(self, path):
        from aim_lang.core.contracts import load_tensors
        from safetensors import SafetensorError

        path = Path(path)
        if not path.is_file() or path.stat().st_size > 65536:
            raise ValueError("Nie znaleziono zapisu ramek lub jest za duży.")
        raw = path.read_bytes()
        if metadata(raw, ".safetensors") != {
                "aim.frame_state": "1", "aim.program_sha256": self.program.digest}:
            raise ValueError("Zapis ramek z innego programu lub wersji wag (SHA-256).")
        try:
            t = load_tensors(raw)
        except SafetensorError as exc:
            raise ValueError("Uszkodzony zapis ramek.") from exc
        if (set(t) != {"tail", "rows"} or t["tail"].dtype != np.uint8
                or t["tail"].ndim != 1 or t["tail"].size >= self.program.width
                or t["rows"].dtype != np.int64 or t["rows"].shape != ()
                or not 0 <= t["rows"].item() <= 2**62):
            raise ValueError("Nieprawidłowe dane zapisu ramek.")
        self.rows, self.tail, self.halted = t["rows"].item(), t["tail"].tobytes(), False


def frame_bytes(program, data):
    return FrameStream(program).feed(data, final=True)


def render(rows, sink, as_json, start=0, *, csv_input=False):
    from aim_lang.core.streaming import write_all
    failed = False
    for i, (output, status) in enumerate(rows, start):
        if as_json:
            item = {"row": i, "status": status, "bytes": list(output)}
            if csv_input:
                item["line"] = i + 1
            write_all(sink, (json.dumps(item) + "\n").encode())
            failed |= status != 0
        elif status:
            raise ValueError(f"Błąd ramki {i}, status {status}.")
        else:
            write_all(sink, output)
    return failed


def execute(args, source, output):
    from contextlib import nullcontext
    from aim_lang.core.streaming import copy_all, staged_state
    if args.trace:
        raise ValueError("Ramki nie mają śladu kroków maszyny sekwencyjnej.")
    size = 65536 if args.chunk_size is None else args.chunk_size
    if not 1 <= size <= 1048576:
        raise ValueError("Rozmiar porcji musi należeć do zakresu 1…1048576.")
    stream = FrameStream.open(args.model)
    if args.resume is not None:
        stream.load_state(args.resume)
    dest = args.save_state
    if dest is not None and dest.exists() and (args.resume is None or not dest.samefile(args.resume)):
        raise ValueError("Użyj nowej nazwy lub wznów zapis ze wskazanego pliku.")
    if dest is not None:
        stream.check_save_target(dest)
    failed = False
    with tempfile.SpooledTemporaryFile(max_size=1048576) as buffer:
        sink = output if args.live else buffer
        read = getattr(source, "read1", source.read)
        while True:
            data = read(size)
            start = stream.rows
            if not data and dest is None and stream.tail and args.rows_json and not args.live:
                # A truncated tail is a transport error. Preserve completed JSON records.
                buffer.seek(0)
                copy_all(buffer, output)
            rows = stream.feed(data, final=not data and dest is None)
            failed |= render(rows, sink, args.rows_json, start)
            if args.live:
                sink.flush()
            if not data:
                break
        # W --rows-json status wiersza jest wynikiem. Zapisz pozycję także po nim,
        # inaczej odbiorca przetworzy te same rekordy ponownie. Tryb tekstowy
        # przerywa wcześniej wyjątkiem. Pozycja przesuwa się dopiero po oddaniu wyniku.
        with (nullcontext() if dest is None else
              staged_state(stream.check_save_target(dest), stream.state_bytes())):
            if not args.live:
                buffer.seek(0)
                copy_all(buffer, output)
            output.flush()
    return not failed


def csv_batches(path, width, *, batch_size=1024):
    """Czytaj ścisły CSV z bajtami ramek, domyślnie po 1024 rekordy."""
    import csv

    batch = bytearray()
    with path.open(encoding="utf-8-sig", newline="") as source:
        for line, raw in enumerate(source, 1):
            try:
                row = next(csv.reader([raw], strict=True))
            except csv.Error as exc:
                raise ValueError(f"Wiersz {line}: niepoprawny zapis CSV.") from exc
            if len(row) != width:
                raise ValueError(f"Wiersz {line}: potrzeba {width} bajtów, podano {len(row)}.")
            for col, value in enumerate(row, 1):
                v = value.strip()
                if not (v.isascii() and v.isdecimal() and len(v) <= 3 and int(v) <= 255):
                    raise ValueError(f"Wiersz {line}, kolumna {col}: oczekiwano bajtu z zakresu 0…255.")
                batch.append(int(v))
            if len(batch) >= batch_size * width:
                yield bytes(batch)
                batch.clear()
    yield bytes(batch)


def _checked_rows(program, data, compare=None):
    rows = frame_bytes(program, data)
    if compare is not None and rows != frame_bytes(compare, data):
        raise ValueError("Niezgodne wyniki lub statusy ramek SafeTensors i ONNX.")
    return rows


def _render_csv(path, output, program, compare=None):
    """Sprawdź każdą partię, ale opublikuj odpowiedzi dopiero po całym pliku."""
    import sys
    from aim_lang.core.streaming import copy_all

    # Przy weryfikacji klasyfikatorów zachowaj dotychczasowe porcje mnożeń
    # macierzowych. Ich rozmiar może wpływać na zaokrąglenia w ONNX.
    size = program.limit if compare is not None and program.spec["models"] else 1024
    count = 0
    failed = False
    with tempfile.SpooledTemporaryFile(max_size=1048576) as buffer:
        for batch in csv_batches(path, program.width, batch_size=size):
            rows = _checked_rows(program, batch, compare)
            failed |= render(rows, buffer, True, count, csv_input=True)
            count += len(rows)
        if compare is not None:
            print(f"OK: SafeTensors i ONNX, zgodne ramki: {count}.", file=sys.stderr)
        buffer.seek(0)
        copy_all(buffer, output)
    return not failed


def execute_csv(args, output):
    if args.live or args.resume or args.save_state or args.chunk_size is not None or args.trace:
        raise ValueError("--rows wymaga kompletnych wierszy bez opcji strumieniowych.")
    return _render_csv(args.rows, output, FrameProgram.open(args.model))


def plan_source(path):
    from aim_lang.core.syntax import TOKEN
    tokens = (m.group() for m in TOKEN.finditer(path.read_text(encoding="utf-8-sig"))
              if not m.group().isspace() and not m.group().startswith("#"))
    return (next(tokens, "") == "plan" and next(tokens, "").isidentifier()
            and next(tokens, "") == "{")


def frame_source(path):
    from aim_lang.core.syntax import TOKEN
    tokens = [m.group() for m in TOKEN.finditer(path.read_text(encoding="utf-8-sig"))
              if not m.group().isspace() and not m.group().startswith("#")]
    return any(t == "frame" and tokens[i+1].isidentifier() and tokens[i+2] == ":"
               for i, t in enumerate(tokens[:-2]))


def require_sequential(path, action):
    """Pomiar i dobór dotyczą programów sekwencyjnych. Nazwij rodzaj zamiast błędu składni."""
    if path.suffix.lower() != ".aim":
        return
    from aim_lang.records.extensions import source_kind
    language = source_kind(path.read_text(encoding="utf-8-sig"))
    if language:
        raise ValueError(f"Polecenie {action} nie obsługuje programu {language}. {path} pomiń "
                         "albo użyj programu sekwencyjnego.")
    for found, label in ((plan_source, "planu"), (frame_source, "programu ramkowego")):
        if found(path):
            raise ValueError(f"Polecenie {action} nie obsługuje {label}. {path} pomiń "
                             "albo użyj programu sekwencyjnego.")


def command(args, data, write):
    import sys
    from .compiler import check_frames, compile_frames, frame_dependencies

    path = args.source
    source = path.read_text("utf-8-sig")
    precision = getattr(args, "precision", None) or "f64"
    warnings, results = [], {}

    def emit():
        for message in warnings:
            print(message, file=sys.stderr)

    def report():
        from aim_lang.core.training import summary
        emit()
        for name, result in results.items():
            for line in summary(name, result):
                print(line)

    if args.command == "check":
        spec = check_frames(source, path.parent, precision=precision, warnings=warnings)
        emit()
        print(f"OK: {path} (ramka {spec['width']} B, odpowiedź do {spec['output']} B)")
        return
    if getattr(args, "layout", None) or getattr(args, "optimize", False) or getattr(args, "stream", False):
        raise ValueError("Ramki mają własny układ. Pomiń --layout, -O i --stream.")
    targets = [path.with_suffix(ext) for ext in (".safetensors", ".onnx")]
    if args.command == "train":
        from .compiler import _prepare, export_batch
        from aim_lang.core.models import export_classifier
        _prepare(source, path.parent, precision, False, trained=results, warnings=warnings)
        if not results:
            raise ValueError("Polecenie train wymaga bloku train.")
        tag = "" if args.batch is None else f".batch{args.batch}"
        targets = [path.with_suffix(f".{name}{tag}{ext}") for name in results
                   for ext in (".safetensors", ".onnx")]
    if args.command in ("build", "train"):
        for dep in frame_dependencies(source, path.parent):
            if any(t.resolve() == dep.resolve() or
                   (t.exists() and dep.exists() and t.samefile(dep)) for t in targets):
                raise ValueError("Kolizja z plikiem wejściowym. Zmień nazwę źródła.")
    if args.command == "train":
        blobs = []
        for result in results.values():
            if args.batch is None:
                blobs.extend(export_classifier(result.layers, result.contract))
            else:
                blobs.extend(export_batch(result.layers, result.contract, args.batch))
        report()
        return write(targets, blobs)
    blobs = compile_frames(source, path.parent, precision=precision, trained=results, warnings=warnings)
    if args.command == "build":
        report()
        write(targets, blobs)
        return
    emit()
    first, second = [FrameProgram(raw, target.suffix)
                     for target, raw in zip(targets, blobs, strict=True)]
    if args.rows is not None:
        if not _render_csv(args.rows, sys.stdout.buffer, first, second):
            raise SystemExit(1)
        return
    tail = len(data) % first.width if args.rows_json else 0
    if tail:
        data = data[:-tail]
    a = _checked_rows(first, data, second)
    print(f"OK: SafeTensors i ONNX, zgodne ramki: {len(a)}.", file=sys.stderr)
    if not args.rows_json and any(code for _, code in a):
        i = next(i for i, (_, code) in enumerate(a) if code)
        raise ValueError(f"Błąd ramki {i}, status {a[i][1]}.")
    failed = render(a, sys.stdout.buffer, args.rows_json)
    if tail:
        raise ValueError(f"Niepełna ramka {len(a)}, pozostałe bajty: {tail}.")
    if failed:
        raise SystemExit(1)
