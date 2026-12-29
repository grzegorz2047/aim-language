"""AIMGG24. Strumieniowy zapis jednego GGUF bez nazw ścieżek i zewnętrznych wag."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from io import BufferedReader, RawIOBase
import os
from pathlib import Path
import stat
import struct
import tempfile

try:
    from compression import zstd
except ImportError:  # Python 3.10–3.13
    from backports import zstd

from aim_gguf24 import read_index
from aim_rules24 import encode_f32, decode_f32
import aim_quant24


MAGIC = b"AIMGG24\n"
HEADER = struct.Struct("<8sQ")
ITEM = struct.Struct("<BIII")
RAW, ZSTD, RULE, HALVES = 0, 1, 2, 3
WIDTH = {12: 144, 13: 176, 14: 210}
QUANT = {12: "q4_k", 13: "q5_k", 14: "q6_k"}
F32_LIMIT = 256 << 10
CHUNK = 8 << 20
DEFAULT_LIMIT = 32 << 30
MAX_ITEMS = 1_000_000


def _check(condition, reason="Nieprawidłowy fragment archiwum AIMGG24."):
    if not condition:
        raise ValueError(reason)


def _read(f, n):
    raw = f.read(n)
    _check(len(raw) == n, "Nieoczekiwany koniec pliku.")
    return raw


def _snapshot(f):
    stat_ = os.fstat(f.fileno())
    _check(stat.S_ISREG(stat_.st_mode), "Podaj zwykły plik.")
    return stat_.st_size, stat_.st_mtime_ns


def _check_windows_output(path):
    name = path.name
    reserved = os.path.isreserved(name) if hasattr(os.path, "isreserved") else path.is_reserved()
    _check(name and not reserved and not name.endswith((" ", "."))
           and not any(c < " " or c in '<>:"|?*' for c in name)
           and len(name.encode("utf-16-le", "surrogatepass")) <= 255 * 2,
           "Niedozwolona nazwa pliku wyjściowego w Windows.")
    # Samo utworzenie pliku nie dowodzi, że wolno zmienić jego nazwę.
    # Windows usuwa próbkę przy zamknięciu uchwytu także po odmowie rename.
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".aim-gguf-") as probe:
            os.rename(probe.name, probe.name + ".tmp")
    except OSError as exc:
        raise ValueError("Nie można przygotować pliku. Sprawdź uprawnienia do tworzenia "
                         "plików i zmiany ich nazw w katalogu docelowym.") from exc


def _stage_windows(path, staged):
    # Pusty plik dziedziczy ACL folderu docelowego. Dane zapisujemy w prywatnym katalogu.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".aim-gguf-", delete=False) as empty:
        original = os.fstat(empty.fileno())
    try:
        os.rename(empty.name, staged)
    except OSError as exc:
        try:
            if os.path.samestat(original, os.lstat(empty.name)):
                os.unlink(empty.name)
        except FileNotFoundError:
            pass
        except OSError:
            raise ValueError(f"Nie można zmienić nazwy ani usunąć pliku roboczego „{empty.name}”.") from exc
        raise ValueError("Nie można przygotować pliku. Sprawdź nazwę i uprawnienia katalogu.") from exc
    _check(os.path.samestat(original, staged.lstat()), "Podmieniono plik tymczasowy.")


def _stage_posix(staged):
    # rename na POSIX zastępuje istniejący cel. Sprawdź dowiązania przed pakowaniem.
    staged.touch(exist_ok=False)
    probe = staged.with_name("test2" if staged.name.casefold() == "test" else "test")
    try:
        os.link(staged, probe)
    except OSError as exc:
        raise ValueError("Nie można utworzyć dowiązania twardego w katalogu docelowym.") from exc
    probe.unlink()


@contextmanager
def output_file(path):
    """Udostępnij tylko gotowy wynik, bez zastępowania plików innych procesów."""
    path = Path(path)
    _check(path.parent.is_dir(), "Katalog wyjściowy nie istnieje.")
    # lexists ukrywa też błędy ścieżki, np. przekroczenie limitu Windows.
    # lstat widzi również dowiązanie do brakującego celu.
    try:
        path.lstat()
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise ValueError("Nie można sprawdzić ścieżki wyjściowej. Sprawdź nazwę, długość i uprawnienia.") from exc
    else:
        raise ValueError("Plik wyjściowy już istnieje. Podaj inną nazwę.")
    if os.name == "nt":
        _check_windows_output(path)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".aim-gguf-",
                                     ignore_cleanup_errors=True) as directory:
        if os.name == "nt":
            # Nie powtarzaj długiej nazwy celu pod dodatkowym składnikiem ścieżki.
            staged = Path(directory) / "dane"
            _stage_windows(path, staged)
        else:
            staged = Path(directory) / path.name
            _stage_posix(staged)
        with staged.open("r+b") as output:
            yield output
        if os.name == "nt":
            os.rename(staged, path)  # W Windows odmawia, gdy cel już istnieje.
        else:
            os.link(staged, path)


def compress(raw):
    return zstd.compress(raw, level=5)


def decompress(frame, limit):
    # Pojedyncza ramka. Nie przydzielamy bufora wg rozmiaru z jej nagłówka.
    try:
        reader = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 23})
        raw = reader.decompress(frame, limit + 1)
    except (zstd.ZstdError, EOFError) as exc:
        raise ValueError("Uszkodzona ramka Zstandard.") from exc
    _check(reader.eof and len(raw) <= limit and not reader.unused_data,
           "Nieprawidłowa długość lub nadmiarowe dane Zstandard.")
    return raw


def chunks(tensors, size):
    cursor = 0
    for tensor in tensors:
        if tensor.offset > cursor:
            yield None, tensor.offset - cursor, CHUNK
        limit = F32_LIMIT if tensor.typ == 0 else WIDTH.get(tensor.typ, 256) * 32768
        yield tensor, tensor.size, limit
        cursor = tensor.offset + tensor.size
    if cursor < size:
        yield None, size - cursor, CHUNK


def _encode(raw, typ, *, header=False):
    packed = compress(raw)
    if header and len(raw) >= 65536:
        packed = min(packed, zstd.compress(raw, level=19), key=len)
    best = (ZSTD, packed, b"") if len(packed) < len(raw) else (RAW, raw, b"")
    if typ in (1, 30):
        data = compress(raw[0::2] + raw[1::2])
        if len(data) < len(best[1]):
            return HALVES, data, b"", "f16_shuffle" if typ == 1 else "bf16_shuffle"
    if typ == 0:
        data, info = encode_f32(raw, compress)
        if len(data) < len(best[1]):
            return RULE, data, b"", info["rule"]
    if typ in WIDTH:
        meta, body = aim_quant24.encode(raw, typ)
        data = compress(meta)
        if len(data) + len(body) < len(best[1]):
            return typ, data, body, QUANT[typ]
    return (*best, "raw" if best[0] == RAW else "zstd")


def _decode(tag, n, a, b):
    if tag in WIDTH:
        blocks, remainder = divmod(n, WIDTH[tag])
        _check(not remainder and 0 < blocks <= 32768 and b)
        meta = decompress(a, blocks * (18 if tag == 14 else 16))
        return aim_quant24.decode(meta, b, tag, n)
    _check(not b)
    if tag == RAW:
        return a
    if tag == ZSTD:
        return decompress(a, n)
    if tag == HALVES:
        _check(n % 2 == 0)
        data = decompress(a, n)
        _check(len(data) == n)
        raw = bytearray(n)
        raw[0::2], raw[1::2] = data[:n // 2], data[n // 2:]
        return bytes(raw)
    _check(tag == RULE and n <= F32_LIMIT and not n % 4)
    return decode_f32(a, n, decompress)


class _IndexStream(RawIOBase):
    """Udostępnia parserowi indeksu co najwyżej jeden odtworzony fragment naraz."""

    def __init__(self, next_chunk):
        self.next_chunk = next_chunk
        self.pending = memoryview(b"")

    def readable(self):
        return True

    def readinto(self, buf):
        if not self.pending:
            self.pending = memoryview(self.next_chunk())
        n = min(len(buf), len(self.pending))
        buf[:n] = self.pending[:n]
        self.pending = self.pending[n:]
        return n


def _restore(f, *, reference=None, dest=None, limit=DEFAULT_LIMIT):
    size, stamp = _snapshot(f)
    f.seek(0)
    header = _read(f, HEADER.size)
    magic, total = HEADER.unpack(header)
    _check(magic == MAGIC, "Oczekiwano archiwum AIMGG24.")
    _check(24 <= total <= limit, "Rozmiar po odtworzeniu poza zakresem. Sprawdź --max-mib.")
    source = sha256()
    archive = sha256(header)
    if reference is not None:
        ref_stamp = _snapshot(reference)
        reference.seek(0)
    mismatch = None
    pos = count = 0

    def next_chunk():
        nonlocal pos, count, mismatch
        if pos == total:
            return b""
        count += 1
        head = _read(f, ITEM.size)
        tag, n, la, lb = ITEM.unpack(head)
        _check(count <= MAX_ITEMS and 0 < n <= min(CHUNK, total - pos) and 0 < la <= la + lb <= n)
        a, b = _read(f, la), _read(f, lb)
        archive.update(head)
        archive.update(a)
        archive.update(b)
        raw = _decode(tag, n, a, b)
        _check(len(raw) == n)
        if reference is not None and mismatch is None:
            expected = reference.read(n)
            if raw != expected:
                mismatch = pos + next((i for i, (x, y) in enumerate(zip(raw, expected)) if x != y),
                                      len(expected))
        if dest is not None:
            dest.write(raw)
        source.update(raw)
        pos += n
        return raw

    # Parser czyta indeks tylko raz. Cały ostatni pobrany fragment, łącznie
    # z danymi po indeksie, został już zapisany i uwzględniony w SHA-256.
    with BufferedReader(_IndexStream(next_chunk), buffer_size=65536) as stream:
        _check(read_index(stream, file_size=total), "Model GGUF nie zawiera tensorów.")
    while pos < total:
        next_chunk()

    digest = _read(f, 32)
    archive.update(digest)
    trailer = _read(f, 32)
    _check(source.digest() == digest and archive.digest() == trailer and not f.read(1),
           "Niezgodny skrót SHA-256 lub nadmiarowe dane archiwum.")
    archive.update(trailer)
    _check(_snapshot(f) == (size, stamp), "Archiwum zmieniło się podczas odczytu.")
    if reference is not None:
        if mismatch is None and reference.read(1):
            mismatch = total
        _check(_snapshot(reference) == ref_stamp, "Wzorzec zmienił się podczas odczytu.")
    return {"format": "AIMGG24", "original_bytes": total, "archive_bytes": size,
            "saved_bytes": total - size, "chunks": count, "sha256": source.hexdigest(),
            "archive_sha256": archive.hexdigest(), "integrity": True,
            "identical": None if reference is None else mismatch is None,
            "first_mismatch_byte": mismatch}


def pack(source, output, *, limit=DEFAULT_LIMIT):
    """Weryfikacja przebiega po zapisie na tym samym deskryptorze źródła."""
    with Path(source).open("rb") as f, output_file(output) as out:
        size, stamp = _snapshot(f)
        _check(size <= limit, "Model przekracza limit --max-mib.")
        tensors = read_index(f)
        _check(tensors, "Model GGUF nie zawiera tensorów.")
        header = HEADER.pack(MAGIC, size)
        out.write(header)
        original = sha256()
        archive = sha256(header)
        methods = Counter()
        for tensor, remaining, block in chunks(tensors, size):
            while remaining:
                raw = _read(f, min(remaining, block))
                remaining -= len(raw)
                original.update(raw)
                tag, a, b, name = _encode(raw, tensor.typ if tensor else None,
                                          header=f.tell() <= tensors[0].offset)
                methods[name] += 1
                _check(sum(methods.values()) <= MAX_ITEMS, "Za dużo fragmentów archiwum.")
                for part in (ITEM.pack(tag, len(raw), len(a), len(b)), a, b):
                    out.write(part)
                    archive.update(part)
        _check(f.tell() == size and _snapshot(f) == (size, stamp), "Model zmienił się podczas pakowania.")
        out.write(original.digest())
        archive.update(original.digest())
        out.write(archive.digest())
        out.flush()
        result = _restore(out, reference=f, limit=limit)
        _check(result["identical"], "Odtworzone dane różnią się od źródła. Anulowano zapis.")
        return dict(result, tensors=len(tensors), methods=dict(methods))


def verify(archive, reference=None, *, limit=DEFAULT_LIMIT):
    context = Path(reference).open("rb") if reference is not None else nullcontext()
    with context as ref, Path(archive).open("rb") as f:
        return _restore(f, reference=ref, limit=limit)


def unpack(archive, output, *, reference=None, limit=DEFAULT_LIMIT):
    context = Path(reference).open("rb") if reference is not None else nullcontext()
    with context as ref, Path(archive).open("rb") as f, output_file(output) as out:
        result = _restore(f, reference=ref, dest=out, limit=limit)
        _check(result["identical"] is not False, "Wynik różny od wzorca. Anulowano zapis.")
        return result
