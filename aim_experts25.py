"""Plikowa pamięć podręczna pojedynczej projekcji eksperta GGUF (4096 bloków)."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat
import struct
from threading import BoundedSemaphore, Lock

import aim_archive24 as archive


_MAGIC = b"AIMEXP25"
_HEADER = struct.Struct("<8sBBII")  # format, typ GGUF, metoda AIM 24, rozmiary strumieni
_DIGEST = 32
_BLOCKS = 4096
_LOCKS = tuple(Lock() for _ in range(256))
# Każdy przebieg rANS tworzy m.in. tablice kontekstów NumPy. Nie tworzymy
# kilkudziesięciu takich zestawów, gdy wiele wątków czyta różne projekcje.
_RANS = BoundedSemaphore(2)


@dataclass(frozen=True)
class Entry:
    path: Path
    typ: int
    sha256: str
    raw_bytes: int
    stored_bytes: int
    encoding: str
    hit: bool

    def read(self) -> bytes:
        return read_expert(self.path, self.typ, self.sha256)


def _size(typ):
    if type(typ) is not int or typ not in archive.WIDTH:
        raise ValueError("Wymagany typ GGUF Q4_K, Q5_K lub Q6_K.")
    return _BLOCKS * archive.WIDTH[typ]


def _check_digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Wymagany SHA-256 projekcji zapisany małymi cyframi szesnastkowymi.")


def expert_path(cache_dir, typ: int, sha256: str, *, mode="aim24") -> Path:
    """Wyznacz położenie bez otwierania pliku. Skrót pochodzi z oryginalnej projekcji."""
    _size(typ)
    _check_digest(sha256)
    if mode not in ("aim24", "zstd", "raw"):
        raise ValueError("Tryb zapisu eksperta to aim24, zstd lub raw.")
    return Path(cache_dir) / f"{archive.QUANT[typ]}-{sha256}.{mode}.aime"


def _encode(raw, typ, mode):
    if mode == "raw":
        return raw
    if mode == "zstd":
        tag, a, b = archive.ZSTD, archive.zstd.compress(raw, level=1), b""
    else:
        with _RANS:
            tag, a, b, _ = archive._encode(raw, typ)
    if _HEADER.size + len(a) + len(b) + _DIGEST >= len(raw):
        return raw
    header = _HEADER.pack(_MAGIC, typ, tag, len(a), len(b))
    payload = b"".join((header, a, b))
    return payload + hashlib.sha256(payload).digest()


def _decode(data, typ, digest):
    size = _size(typ)
    if len(data) == size:
        raw, method = data, "raw"
    else:
        if not _HEADER.size + _DIGEST < len(data) < size:
            raise ValueError("Niepoprawny rozmiar pliku projekcji.")
        magic, kind, tag, la, lb = _HEADER.unpack_from(data)
        if (magic != _MAGIC or kind != typ or tag not in (typ, archive.ZSTD)
                or not la or (tag == archive.ZSTD) != (lb == 0)
                or _HEADER.size + la + lb + _DIGEST != len(data)):
            raise ValueError("Niepoprawny nagłówek projekcji.")
        if hashlib.sha256(memoryview(data)[:-_DIGEST]).digest() != data[-_DIGEST:]:
            raise ValueError("Niepoprawny skrót pliku projekcji.")
        end = _HEADER.size + la
        if tag == archive.ZSTD:
            raw = archive._decode(tag, size, data[_HEADER.size:end], b"")
            method = "zstd"
        else:
            with _RANS:
                raw = archive._decode(tag, size, data[_HEADER.size:end], data[end:-_DIGEST])
            method = archive.QUANT[tag]
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Niepoprawny skrót odtworzonych wag eksperta.")
    return raw, method


def _load(path, typ, digest):
    size = _size(typ)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= size:
        raise ValueError("Oczekiwano zwykłego pliku projekcji bez dowiązań symbolicznych.")
    with path.open("rb") as f:
        if not os.path.samestat(info, os.fstat(f.fileno())):
            raise ValueError("Plik projekcji zmienił się przy otwieraniu.")
        data = f.read(info.st_size + 1)
    if len(data) != info.st_size:
        raise ValueError("Zmieniono rozmiar pliku projekcji.")
    raw, method = _decode(data, typ, digest)
    return raw, method, len(data)


def read_expert(path, typ: int, sha256: str) -> bytes:
    """Odtwórz jedną projekcję i sprawdź jej skrót z niezależnego wykazu wag."""
    _check_digest(sha256)
    return _load(Path(path), typ, sha256)[0]


def cache_expert(cache_dir, raw: bytes, typ: int, *, mode="aim24") -> Entry:
    """Zapisz lub zweryfikuj projekcję. Tryb zstd wybiera poziom 1.

    Surowe bajty są zapisem awaryjnym, gdy kompresja razem z nagłówkiem
    nie oszczędza miejsca. Istniejącego uszkodzonego pliku nie nadpisujemy.
    """
    if not isinstance(raw, bytes) or len(raw) != _size(typ):
        raise ValueError("Projekcja wymaga 4096 pełnych bloków kwantyzacji w formacie bytes.")
    digest = hashlib.sha256(raw).hexdigest()
    path = expert_path(cache_dir, typ, digest, mode=mode)

    def checked():
        restored, method, stored = _load(path, typ, digest)
        if restored != raw:
            raise ValueError("Wpis różni się od oryginalnych bajtów projekcji.")
        return Entry(path, typ, digest, len(raw), stored, method, True)

    with _LOCKS[int(digest[:2], 16)]:
        try:
            return checked()
        except FileNotFoundError:
            pass
        path.parent.mkdir(parents=True, exist_ok=True)
        data = _encode(raw, typ, mode)
        try:
            with archive.output_file(path) as output:
                output.write(data)
                output.seek(0)
                restored, method = _decode(output.read(len(raw) + 1), typ, digest)
                if restored != raw:
                    raise ValueError("Niezgodność bajtów po kompresji eksperta.")
        except (FileExistsError, ValueError):
            # Równoległy proces mógł opublikować własny wynik między odczytem i zapisem.
            if path.exists():
                return checked()
            raise
        return Entry(path, typ, digest, len(raw), len(data), method, False)
