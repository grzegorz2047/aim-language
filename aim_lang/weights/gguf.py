"""Indeks GGUF v3 LE do kompresji. Bez ładowania wag ani tablic tokenizera."""

from dataclasses import dataclass
from math import prod
import struct
from typing import BinaryIO


_MAX_INDEX = 256 << 20
_MAX_RECORDS = 100_000
_MAX_KEYS_BYTES = 4 << 20
_MAX_ITEMS = 4_000_000
_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_BLOCK = {0: (1, 4), 1: (1, 2), 30: (1, 2),
          10: (256, 84), 12: (256, 144), 13: (256, 176), 14: (256, 210),
          16: (256, 66), 29: (256, 56)}  # Q2_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ1_M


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
