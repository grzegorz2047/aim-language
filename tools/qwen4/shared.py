"""Odwracalny zapis grupy równych macierzy na oryginalnych bajtach GGUF.

Nagłówek zawiera wersję, tryb, liczbę i długość macierzy, SHA-256 oryginału,
rozmiary części oraz SHA-256 nagłówka i ładunku z pominięciem pola tego skrótu.
Skróty wykrywają uszkodzenia. Nie uwierzytelniają źródła danych.
"""

from hashlib import sha256
from io import BytesIO
import re
import struct
from typing import BinaryIO

import numpy as np

from aim_lang.weights.archive import decompress, zstd


MODES = ("raw", "zstd", "xor", "group", "shuffle", "split", "columns")
MAX_ROWS = 256
MAX_ROW_BYTES = 8 << 20
MAX_RAW_BYTES = 64 << 20
_MAGIC = b"AIMSH25\x01"
_HEADER = struct.Struct("<8sBHI32s")
_SIZE = struct.Struct("<I")
_DIGEST = 32
# Tylko projekcje eksperta z 4096 bloków GGUF Q4_K, Q5_K lub Q6_K.
# Dla innych długości nie zgadujemy układu na podstawie samej podzielności.
_BLOCKS = 4096
_BLOCK_BYTES = {_BLOCKS * size: size for size in (144, 176, 210)}
_SPLIT_MODES = ("split", "columns")
_BLOCK_MODES = ("shuffle", *_SPLIT_MODES)


def _check(test, reason="Nieprawidłowy zapis grupy AIMSH25."):
    if not test:
        raise ValueError(reason)


def _limits(n, width):
    _check(1 <= n <= MAX_ROWS and 1 <= width <= MAX_ROW_BYTES and n * width <= MAX_RAW_BYTES,
           "Liczba macierzy lub rozmiar grupy poza limitem.")


def _sha(chunks):
    h = sha256()
    for data in chunks:
        h.update(data)
    return h.digest()


def _xor(row, base):
    return (np.frombuffer(row, dtype=np.uint8) ^ np.frombuffer(base, dtype=np.uint8)).tobytes()


def _transpose(row, cols):
    return np.frombuffer(row, dtype=np.uint8).reshape(-1, cols).T.tobytes()


def _lanes(blocks, mode):
    # Q6_K kończy się scales i d. W Q4_K i Q5_K d, dmin i scales stoją na początku.
    if blocks.shape[1] == 210:
        meta, codes = blocks[:, -18:], blocks[:, :-18]
    else:
        meta, codes = blocks[:, :16], blocks[:, 16:]
    return (meta.T if mode == "columns" else meta), codes


def _lengths(mode, n, width):
    if mode in ("raw", "group"):
        return [n * width]
    if mode in _SPLIT_MODES:
        meta = _BLOCKS * (18 if _BLOCK_BYTES[width] == 210 else 16)
        return [meta] * n + [width - meta] * n
    return [width] * n


def _parts(rows, mode, width):
    if mode == "raw":
        return rows
    if mode == "group":
        return [zstd.compress(b"".join(rows), level=1)]
    if mode in _SPLIT_MODES:
        meta, codes = [], []
        for row in rows:
            a, b = _lanes(np.frombuffer(row, dtype=np.uint8).reshape(_BLOCKS, -1), mode)
            meta.append(zstd.compress(np.ascontiguousarray(a), level=1))
            codes.append(zstd.compress(np.ascontiguousarray(b), level=1))
        return meta + codes
    parts = []
    for i, row in enumerate(rows):
        if mode == "xor" and i:
            row = _xor(row, rows[0])
        elif mode == "shuffle":
            row = _transpose(row, _BLOCK_BYTES[width])
        parts.append(zstd.compress(row, level=1))
    return parts


def encode_group(rows: list[bytes], *, mode="auto") -> bytes:
    """Wybierz najkrótszy pełny zapis. Remisy rozstrzyga kolejność MODES.

    W trybie xor pierwsza ramka zawiera bazę, pozostałe poprawki względem niej.
    W split najpierw zapisujemy po jednej ramce metadanych każdej macierzy,
    następnie w tej samej kolejności po jednej ramce pozostałych bajtów.
    W columns dodatkowo układamy metadane według pozycji bajtu w bloku.
    W trybie group cała grupa tworzy jedną ramkę. Zstandard używa poziomu 1.
    """
    _check(isinstance(rows, (list, tuple)) and 1 <= len(rows) <= MAX_ROWS
           and all(isinstance(row, bytes) for row in rows), "Oczekiwano listy macierzy bytes.")
    n, width = len(rows), len(rows[0])
    _limits(n, width)
    _check(all(len(row) == width for row in rows), "Macierze mają różne długości.")
    _check(mode == "auto" or mode in MODES, "Nieznany tryb zapisu grupy.")
    _check(mode not in _BLOCK_MODES or width in _BLOCK_BYTES, "Nieobsługiwany rozmiar macierzy GGUF.")
    best = None
    for candidate in MODES if mode == "auto" else (mode,):
        if candidate in _BLOCK_MODES and width not in _BLOCK_BYTES:
            continue
        parts = _parts(rows, candidate, width)
        sizes = [n * width] if candidate == "raw" else list(map(len, parts))
        total = _HEADER.size + _SIZE.size * len(sizes) + _DIGEST + sum(sizes)
        if best is None or total < best[0]:
            best = total, candidate, sizes, parts
        del parts
    _, selected, sizes, parts = best
    head = _HEADER.pack(_MAGIC, MODES.index(selected), n, width, _sha(rows))
    head += b"".join(_SIZE.pack(size) for size in sizes)
    return b"".join((head, _sha((head, *parts)), *parts))


def _read(f, size):
    data = f.read(size)
    _check(isinstance(data, bytes) and len(data) == size, "Niepełny odczyt grupy.")
    return data


def _header(f, total):
    _check(total >= _HEADER.size)
    head = _read(f, _HEADER.size)
    magic, tag, n, width, original = _HEADER.unpack(head)
    _check(magic == _MAGIC and tag < len(MODES))
    _limits(n, width)
    mode = MODES[tag]
    _check(mode not in _BLOCK_MODES or width in _BLOCK_BYTES)
    expected = _lengths(mode, n, width)
    end = _HEADER.size + len(expected) * _SIZE.size
    start = end + _DIGEST
    _check(total > start)
    head += _read(f, start - _HEADER.size)
    sizes = [size for size, in _SIZE.iter_unpack(head[_HEADER.size:end])]
    # Zapas obejmuje narzut ZSTD_compressBound także dla krótkich ramek.
    _check(all(0 < size <= limit + (limit >> 8) + 128
               for size, limit in zip(sizes, expected, strict=True)))
    _check(sum(sizes) == total - start and (mode != "raw" or sizes == [n * width]))
    info = dict(mode=mode, rows=n, row_bytes=width, raw_bytes=n * width, raw_sha256=original.hex(),
                block_bytes=_BLOCK_BYTES[width] if mode in _BLOCK_MODES else 0,
                header_bytes=start, payload_bytes=total - start, total_bytes=total,
                part_bytes=sizes)
    return info, head


def _verify(head, payload):
    _check(_sha((head[:-_DIGEST], payload)) == head[-_DIGEST:], "Uszkodzony zapis grupy.")


def _parse(blob):
    _check(isinstance(blob, bytes))
    info, head = _header(BytesIO(blob), len(blob))
    _verify(head, memoryview(blob)[len(head):])
    return info


def inspect_group(blob: bytes) -> dict:
    """Zweryfikuj kontener i zwróć rozmiary bez dekompresji i sprawdzania SHA oryginału."""
    return _parse(blob)


def _frame(data, size):
    # AIM 24 ogranicza wyjście, okno do 8 MiB i wymaga dokładnie jednej ramki.
    raw = decompress(data, size)
    _check(len(raw) == size, "Błędna długość odtworzonej ramki.")
    return raw


def _join_split(blocks, meta, codes, mode):
    a, b = _lanes(blocks, mode)
    a[:] = np.frombuffer(_frame(meta, a.nbytes), dtype=np.uint8).reshape(a.shape)
    b[:] = np.frombuffer(_frame(codes, b.nbytes), dtype=np.uint8).reshape(b.shape)
    return blocks.tobytes()


def _verify_original(info, rows):
    _check(_sha(rows).hex() == info["raw_sha256"], "Niepoprawny skrót odtworzonych macierzy.")


def decode_group(blob: bytes) -> list[bytes]:
    """Odtwórz macierze we właściwej kolejności i sprawdź SHA-256 oryginału."""
    info = _parse(blob)
    mode, width = info["mode"], info["row_bytes"]
    start = info["header_bytes"]
    if mode in ("raw", "group"):
        data = memoryview(blob)[start:]
        if mode == "group":
            data = _frame(data, info["raw_bytes"])
        rows = [bytes(data[i:i + width]) for i in range(0, len(data), width)]
    elif mode in _SPLIT_MODES:
        rows = []
        n, sizes = info["rows"], info["part_bytes"]
        second = start + sum(sizes[:n])
        data = memoryview(blob)
        blocks = np.empty((_BLOCKS, info["block_bytes"]), dtype=np.uint8)
        for ma, mb in zip(sizes[:n], sizes[n:], strict=True):
            rows.append(_join_split(blocks, data[start:start + ma], data[second:second + mb], mode))
            start += ma
            second += mb
    else:
        rows = []
        data = memoryview(blob)
        for size in info["part_bytes"]:
            row = _frame(data[start:start + size], width)
            if mode == "xor" and rows:
                row = _xor(row, rows[0])
            elif mode == "shuffle":
                row = _transpose(row, _BLOCKS)
            rows.append(row)
            start += size
    _verify_original(info, rows)
    return rows


def read_row(f: BinaryIO, index: int, expected_sha256: str) -> bytes:
    """Odczytaj macierz o indeksie od zera z pliku zawierającego jedną grupę.

    Wymagany SHA-256 macierzy musi pochodzić z niezależnego źródła. Przy odczycie
    częściowym nie sprawdzamy pozostałych macierzy ani obu skrótów całej grupy.
    Jedynie tryb group wymaga odczytu i weryfikacji całej ramki.
    """
    _check(type(index) is int and 0 <= index < MAX_ROWS, "Nieprawidłowy indeks macierzy.")
    _check(isinstance(expected_sha256, str) and re.fullmatch("[0-9a-fA-F]{64}", expected_sha256),
           "Wymagany niezależny SHA-256 oryginalnej macierzy.")
    total = f.seek(0, 2)
    f.seek(0)
    info, head = _header(f, total)
    mode, n, width = info["mode"], info["rows"], info["row_bytes"]
    _check(index < n, "Indeks macierzy poza grupą.")
    sizes = info["part_bytes"]

    def part(i):
        f.seek(len(head) + sum(sizes[:i]))
        return _read(f, sizes[i])

    if mode == "raw":
        f.seek(len(head) + index * width)
        row = _read(f, width)
    elif mode == "group":
        payload = _read(f, info["payload_bytes"])
        _verify(head, payload)
        raw = _frame(payload, info["raw_bytes"])
        _verify_original(info, (raw,))
        row = raw[index * width:(index + 1) * width]
    elif mode in _SPLIT_MODES:
        blocks = np.empty((_BLOCKS, info["block_bytes"]), dtype=np.uint8)
        row = _join_split(blocks, part(index), part(n + index), mode)
    else:
        row = _frame(part(index), width)
        if mode == "xor" and index:
            row = _xor(row, _frame(part(0), width))
        elif mode == "shuffle":
            row = _transpose(row, _BLOCKS)
    _check(len(row) == width and sha256(row).hexdigest() == expected_sha256.lower(),
           "Niepoprawny SHA-256 odtworzonej macierzy.")
    return row
