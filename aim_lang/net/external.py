"""Zakresy external_data ONNX. Analiza metadanych nie otwiera plików wag."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path, PureWindowsPath
import re
import stat
from typing import Iterator

from onnx import TensorProto


MAX_RANGE_BYTES = 1 << 40
MAX_CHUNK_BYTES = 16 << 20
_MAX_END = (1 << 63) - 1
# Numery TensorProto.DataType są stałe. Starsze ONNX nie definiują nazw FP6 i INT2.
_BITS = {
    1: 32, 2: 8, 3: 8, 4: 16, 5: 16, 6: 32, 7: 64, 9: 8, 10: 16, 11: 64,
    12: 32, 13: 64, 14: 64, 15: 128, 16: 16, 17: 8, 18: 8, 19: 8, 20: 8,
    21: 4, 22: 4, 23: 4, 24: 8, 25: 2, 26: 2, 27: 6, 28: 6,
}
_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|CLOCK\$|(?:COM|LPT)[0-9¹²³])")


class MissingExternal(ValueError):
    """Plik zewnętrznych wag nie jest dostępny obok modelu."""


def _location(name):
    if (type(name) is not str or not name or len(name) > 4096
            or re.search(r'[\\:<>"|?*\x00-\x1f]', name)):
        raise ValueError("Nieprawidłowa ścieżka zewnętrznych wag ONNX.")
    for part in name.split("/"):
        if (not part or len(part) > 255 or part.endswith((" ", "."))
                or _DEVICE.fullmatch(part.split(".", 1)[0].rstrip(" ").upper())):
            raise ValueError("Nieprawidłowy składnik ścieżki zewnętrznych wag ONNX.")


def _collision(model_path, location):
    if PureWindowsPath(model_path).name.casefold() == location.casefold():
        raise ValueError("Ścieżka wag koliduje z nazwą modelu ONNX.")


@dataclass(frozen=True)
class ExternalRange:
    location: str
    offset: int
    length: int
    to_eof: bool = False

    def __post_init__(self):
        _location(self.location)
        if (type(self.offset) is not int or type(self.length) is not int
                or type(self.to_eof) is not bool or not 0 < self.length <= MAX_RANGE_BYTES
                or not 0 <= self.offset <= _MAX_END - self.length):
            raise ValueError("Nieprawidłowy lub zbyt duży zakres zewnętrznych wag ONNX.")


def _decimal(value):
    if not re.fullmatch("[0-9]{1,19}", value):
        raise ValueError("Zakres ONNX wymaga nieujemnej liczby całkowitej.")
    return int(value)


def external_range(tensor: TensorProto, *, model_path=None) -> ExternalRange:
    """Wyznacz dokładny rozmiar gęstych danych raw także przy pominiętym length."""
    if (tensor.data_location != TensorProto.EXTERNAL or tensor.HasField("raw_data")
            or tensor.HasField("segment") or len(tensor.external_data) > 4
            or any(getattr(tensor, k) for k in ("int32_data", "int64_data", "uint64_data",
                                                "string_data", "float_data", "double_data"))):
        raise ValueError("Oczekiwano jednoznacznego zewnętrznego tensora ONNX.")
    fields = {kv.key: kv.value for kv in tensor.external_data}
    if (len(fields) != len(tensor.external_data)
            or fields.keys() - {"location", "offset", "length", "checksum"}):
        raise ValueError("Powtórzone lub nieznane pole external_data ONNX.")
    # checksum dotyczy całego pliku, a digest_external wyłącznie zakresu tensora.
    if "checksum" in fields and not re.fullmatch("[0-9a-fA-F]{40}", fields["checksum"]):
        raise ValueError("Niepoprawne pole checksum ONNX.")
    bits = _BITS.get(tensor.data_type)
    if bits is None or len(tensor.dims) > 32:
        raise ValueError("Nieobsługiwany typ lub zbyt wiele wymiarów tensora ONNX.")
    for dim in tensor.dims:
        if dim <= 0 or bits > 8 * MAX_RANGE_BYTES // dim:
            raise ValueError("Pusty, niepoprawny lub zbyt duży tensor zewnętrzny ONNX.")
        bits *= dim
    expected = (bits + 7) // 8
    if "length" in fields and _decimal(fields["length"]) != expected:
        raise ValueError(f"Rozmiar danych tensora ONNX nie zgadza się z typem i wymiarami, oczekiwano {expected} B.")
    part = ExternalRange(fields.get("location", ""), _decimal(fields.get("offset", "0")),
                         expected, "length" not in fields)
    if model_path is not None:
        _collision(model_path, part.location)
    return part


def _plain(path, *, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if (not kind(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Niedozwolony typ pliku lub dowiązanie w ścieżce ONNX {path.name!r}.")
    return info


def _windows_path(fd):
    """Sprawdź rzeczywisty cel otwartego uchwytu, także po podmianie katalogu."""
    import ctypes as c
    import msvcrt

    final = c.WinDLL("kernel32", use_last_error=True).GetFinalPathNameByHandleW
    final.argtypes = [c.c_void_p, c.c_wchar_p, c.c_uint32, c.c_uint32]
    final.restype = c.c_uint32
    buf = c.create_unicode_buffer(32768)
    n = final(msvcrt.get_osfhandle(fd), buf, len(buf), 0)
    if not 0 < n < len(buf):
        raise OSError("Nie można ustalić położenia pliku zewnętrznych wag.")
    value = buf.value
    if value.startswith("\\\\?\\UNC\\"):
        return Path("\\\\" + value[8:])
    return Path(value.removeprefix("\\\\?\\"))


def _open_at(root, parts, target):
    if os.name == "nt":
        return os.open(target, os.O_RDONLY | os.O_BINARY)
    # Na POSIX wiąż każdy składnik z otwartym katalogiem bez podążania za linkami.
    flags = os.O_RDONLY | os.O_NOFOLLOW
    directory = os.open(root, flags | os.O_DIRECTORY)
    try:
        for name in parts[:-1]:
            child = os.open(name, flags | os.O_DIRECTORY, dir_fd=directory)
            os.close(directory)
            directory = child
        return os.open(parts[-1], flags | os.O_NONBLOCK, dir_fd=directory)
    finally:
        os.close(directory)


@contextmanager
def _opened(model_path, part, max_bytes):
    if (not isinstance(part, ExternalRange) or type(max_bytes) is not int
            or not 0 < part.length <= max_bytes):
        raise ValueError("Nieprawidłowy lub przekroczony limit odczytu wag ONNX.")
    model = Path(model_path)
    _collision(model, part.location)
    try:
        root = model.parent.resolve(strict=True)
        model_info = _plain(root / model.name)
    except OSError as exc:
        raise ValueError("Nie można ustalić pliku modelu ONNX.") from exc
    parts = part.location.split("/")
    try:
        path = root
        for name in parts[:-1]:
            path /= name
            _plain(path, directory=True)
        path /= parts[-1]
        before = _plain(path)
        if os.path.samestat(model_info, before) or before.st_nlink != 1:
            raise ValueError("Niedozwolone dowiązanie twarde lub kolizja z modelem ONNX.")
        with os.fdopen(_open_at(root, parts, path), "rb", buffering=0) as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or not os.path.samestat(before, info)
                    or (os.name == "nt" and _windows_path(stream.fileno()) != path)):
                raise ValueError("Plik zewnętrznych wag zmienił się podczas otwierania.")
            end = part.offset + part.length
            if end > info.st_size or (part.to_eof and end != info.st_size):
                raise ValueError(f"Zakres tensora nie odpowiada rozmiarowi pliku {part.location!r}.")
            yield stream
    except FileNotFoundError as exc:
        raise MissingExternal(f"Brak pliku wag {part.location!r} obok modelu ONNX.") from exc
    except OSError as exc:
        raise ValueError(f"Nie można odczytać zewnętrznych wag {part.location!r}.") from exc


def check_external(model_path, part: ExternalRange, *, max_bytes=MAX_RANGE_BYTES) -> None:
    """Sprawdź ścieżkę i granice zakresu bez czytania bajtów wag."""
    with _opened(model_path, part, max_bytes):
        pass


def iter_external(model_path, part: ExternalRange, *, chunk_size=1 << 20,
                  max_bytes=MAX_RANGE_BYTES) -> Iterator[bytes]:
    """Zwróć dokładnie wskazany zakres, w porcjach ograniczonej wielkości."""
    if type(chunk_size) is not int or not 0 < chunk_size <= MAX_CHUNK_BYTES:
        raise ValueError("Nieprawidłowy rozmiar porcji danych ONNX.")
    with _opened(model_path, part, max_bytes) as stream:
        stream.seek(part.offset)
        left = part.length
        while left:
            data = stream.read(min(left, chunk_size))
            if not data:
                raise ValueError(f"Niepełne dane wag {part.location!r}.")
            left -= len(data)
            yield data


def digest_external(model_path, part: ExternalRange, *, chunk_size=1 << 20,
                    max_bytes=MAX_RANGE_BYTES) -> str:
    """SHA-256 tylko dla bajtów należących do tensora."""
    digest = sha256()
    for chunk in iter_external(model_path, part, chunk_size=chunk_size, max_bytes=max_bytes):
        digest.update(chunk)
    return digest.hexdigest()
