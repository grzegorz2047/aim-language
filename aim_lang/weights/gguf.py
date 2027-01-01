"""Indeks GGUF v3 LE do kompresji. Bez ładowania wag ani tablic tokenizera."""

from dataclasses import dataclass
from math import prod
import os
from pathlib import Path
import re
import struct
from typing import BinaryIO


_MAX_INDEX = 256 << 20
_MAX_RECORDS = 100_000
_MAX_KEYS_BYTES = 4 << 20
_MAX_ITEMS = 4_000_000
_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_BLOCK = {0: (1, 4), 1: (1, 2), 30: (1, 2),
          12: (256, 144), 13: (256, 176), 14: (256, 210)}


@dataclass(frozen=True)
class Tensor:
    """Offset od początku pliku. Dla nieznanego typu size obejmuje też wyrównanie."""

    name: str
    typ: int
    shape: tuple[int, ...]
    offset: int
    size: int


class _Index:
    def __init__(self, stream, file_size):
        self.stream = stream
        self.end = stream.seek(0, 2) if file_size is None else file_size
        self.seekable = stream.seekable()
        if self.seekable:
            stream.seek(0)
        self.pos = 0
        self.remaining_items = _MAX_ITEMS

    def advance(self, n):
        if n > _MAX_INDEX - self.pos:
            raise ValueError("Indeks GGUF przekracza 256 MiB.")
        if n > self.end - self.pos:
            raise ValueError("Urwany indeks GGUF.")
        self.pos += n

    def read(self, n):
        self.advance(n)
        raw = self.stream.read(n)
        if len(raw) != n:
            raise ValueError("Urwany indeks GGUF.")
        return raw

    def number(self, n):
        return int.from_bytes(self.read(n), "little")

    def name(self, limit, encoding):
        length = self.number(8)
        if not 1 <= length <= limit:
            raise ValueError("Nieprawidłowa długość nazwy w indeksie GGUF.")
        try:
            name = self.read(length).decode(encoding)
        except UnicodeDecodeError as exc:
            raise ValueError("Niepoprawne kodowanie nazwy w indeksie GGUF.") from exc
        if not name.isprintable():
            raise ValueError("Niedozwolony znak w nazwie w indeksie GGUF.")
        return name

    def skip(self, n):
        # Krótkie napisy w słowniku najtaniej pominąć w buforze strumienia.
        self.advance(n)
        if n > 4096 and self.seekable:
            self.stream.seek(self.pos)
            return
        # W archiwum pomijamy duży napis małymi porcjami, po kontroli całej długości.
        while n:
            step = min(n, 65536)
            if len(self.stream.read(step)) != step:
                raise ValueError("Urwany indeks GGUF.")
            n -= step

    def metadata(self, typ, count=1, depth=0):
        if typ in _WIDTH:
            self.skip(count * _WIDTH[typ])
        elif typ == 8:
            for _ in range(count):
                self.skip(self.number(8))
        elif typ == 9:
            if depth >= 8:
                raise ValueError("Zbyt głębokie zagnieżdżenie tablic GGUF.")
            for _ in range(count):
                element, size = struct.unpack("<IQ", self.read(12))
                if size > self.remaining_items:
                    raise ValueError("Za dużo elementów tablic w metadanych GGUF.")
                self.remaining_items -= size
                self.metadata(element, size, depth + 1)
        else:
            raise ValueError(f"Nieznany typ metadanych GGUF ({typ}).")

    def alignment(self, count):
        alignment = 32
        seen = set()
        budget = _MAX_KEYS_BYTES
        for _ in range(count):
            key = self.name(min(65535, budget), "ascii")
            budget -= len(key)
            if key in seen:
                raise ValueError("Powtórzony klucz metadanych GGUF.")
            seen.add(key)
            typ = self.number(4)
            if key == "general.alignment":
                if typ != 4:
                    raise ValueError("Wyrównanie GGUF musi mieć typ uint32.")
                alignment = self.number(4)
                if not 8 <= alignment <= 1 << 20 or alignment & (alignment - 1):
                    raise ValueError("Wyrównanie GGUF musi być potęgą dwóch od 8 B do 1 MiB.")
            else:
                self.metadata(typ)
        return alignment


def read_index(f: BinaryIO, *, file_size=None) -> list[Tensor]:
    """Podaj file_size dla strumienia bez przewijania, ustawionego na początku GGUF."""
    reader = _Index(f, file_size)
    magic, version, count, keys = struct.unpack("<4sIQQ", reader.read(24))
    if magic != b"GGUF" or version != 3:
        raise ValueError("Oczekiwano GGUF w wersji 3, z kolejnością bajtów little-endian.")
    if count > _MAX_RECORDS or keys > _MAX_RECORDS:
        raise ValueError("Za dużo tensorów lub kluczy w indeksie GGUF.")
    alignment = reader.alignment(keys)
    names = set()
    entries = []
    for _ in range(count):
        name = reader.name(64, "utf-8")
        if name in names:
            raise ValueError("Powtórzona nazwa tensora GGUF.")
        names.add(name)
        rank = reader.number(4)
        if not 1 <= rank <= 4:
            raise ValueError("Tensor GGUF musi mieć od 1 do 4 wymiarów.")
        shape = tuple(reader.number(8) for _ in range(rank))
        if not 0 < prod(shape) < 1 << 63:
            raise ValueError("Nieprawidłowy kształt tensora GGUF.")
        typ, relative = struct.unpack("<IQ", reader.read(12))
        if relative % alignment:
            raise ValueError("Niewyrównany początek tensora GGUF.")
        entries.append((relative, name, typ, shape))

    start = reader.pos + (-reader.pos % alignment)
    entries.sort()
    tensors = []
    for i, (relative, name, typ, shape) in enumerate(entries):
        offset = start + relative
        end = start + entries[i + 1][0] if i + 1 < count else reader.end
        if not offset < end <= reader.end:
            raise ValueError("Tensor GGUF wykracza poza plik lub dzieli początek z innym tensorem.")
        size = end - offset
        if typ in _BLOCK:
            elements, width = _BLOCK[typ]
            if shape[0] % elements:
                raise ValueError("Niepełny blok 256 wag w wierszu GGUF.")
            size = prod(shape) // elements * width
            if size > end - offset:
                raise ValueError("Ucięte lub nakładające się tensory GGUF.")
        tensors.append(Tensor(name, typ, shape, offset, size))
    if reader.seekable:
        f.seek(0)
    return tensors


def _onnx_imports_domain(path: Path, target_domain: bytes = b"aim.gguf") -> bool:
    """Check ModelProto.opset_import (protobuf field 8) without scanning doc_string or loading graph tensors."""
    try:
        with path.open("rb") as f:
            size = os.fstat(f.fileno()).st_size
            if size < 8:
                return False

            def read_varint() -> int | None:
                val = 0
                shift = 0
                while shift < 64:
                    b = f.read(1)
                    if not b:
                        return None
                    byte = b[0]
                    val |= (byte & 0x7F) << shift
                    if not (byte & 0x80):
                        return val
                    shift += 7
                return None

            while f.tell() < size:
                tag = read_varint()
                if tag is None or tag == 0:
                    return False
                field_num = tag >> 3
                wire_type = tag & 7
                if wire_type == 0:
                    if read_varint() is None:
                        return False
                elif wire_type == 1:
                    if f.tell() + 8 > size:
                        return False
                    f.seek(8, os.SEEK_CUR)
                elif wire_type == 5:
                    if f.tell() + 4 > size:
                        return False
                    f.seek(4, os.SEEK_CUR)
                elif wire_type == 2:
                    length = read_varint()
                    if length is None or length < 0 or f.tell() + length > size:
                        return False
                    if field_num == 8:
                        sub = f.read(length)
                        i = 0
                        n = len(sub)
                        while i < n:
                            stag = 0
                            sshift = 0
                            while i < n and sshift < 64:
                                sb = sub[i]
                                i += 1
                                stag |= (sb & 0x7F) << sshift
                                if not (sb & 0x80):
                                    break
                                sshift += 7
                            sfield = stag >> 3
                            swire = stag & 7
                            if swire == 2:
                                slen = 0
                                sshift = 0
                                while i < n and sshift < 64:
                                    sb = sub[i]
                                    i += 1
                                    slen |= (sb & 0x7F) << sshift
                                    if not (sb & 0x80):
                                        break
                                    sshift += 7
                                if i + slen > n:
                                    break
                                if sfield == 1 and sub[i : i + slen] == target_domain:
                                    return True
                                i += slen
                            elif swire == 0:
                                while i < n and (sub[i] & 0x80):
                                    i += 1
                                i += 1
                            elif swire == 1:
                                i += 8
                            elif swire == 5:
                                i += 4
                            else:
                                break
                    else:
                        f.seek(length, os.SEEK_CUR)
                else:
                    return False
    except OSError:
        return False
    return False


def is_gguf_program_file(path: Path) -> bool:
    """Return True iff path is an AIM multi source or ONNX model importing domain 'aim.gguf'."""
    if not path.is_file():
        return False
    ext = path.suffix.lower()
    if ext == ".aim":
        try:
            with path.open(encoding="utf-8-sig") as src:
                seen_opset = False
                for _ in range(64):
                    line = src.readline()
                    if not line:
                        break
                    clean = re.sub(r"(?:#|//).*", "", line).strip()
                    if not clean:
                        continue
                    if not seen_opset:
                        parts = clean.split()
                        if len(parts) < 2 or parts[0] != "opset" or not parts[1].isdigit():
                            return False
                        seen_opset = True
                        continue
                    if re.fullmatch(r'domain\s+"aim\.gguf"(?:\s+\d+)?', clean):
                        return True
                    if clean.startswith(("net ", "fn ", "record ", "frame ")):
                        return False
        except (OSError, UnicodeDecodeError):
            return False
        return False
    if ext == ".onnx":
        return _onnx_imports_domain(path, b"aim.gguf")
    return False

