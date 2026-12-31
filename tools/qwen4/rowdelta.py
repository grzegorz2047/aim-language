"""Dokładna poprawka bajtów macierzy względem permutacji znanej bazy.

Zapis zawiera nagłówek ze skrótami bazy, celu i kontenera, mapę wierszy,
opcjonalną maskę oraz jedną ramkę Zstandard poziomu 1 dla poprawek XOR.
Baza jest osobnym kosztem. Skróty wykrywają uszkodzenia, nie uwierzytelniają źródła.
"""

from hashlib import sha256
import struct

import numpy as np

from aim_lang.weights.archive import decompress, zstd


MODES = ("xor", "sparse")
MAX_ROWS = 65536
MAX_ROW_BYTES = 8 << 20
MAX_RAW_BYTES = 64 << 20
_MAGIC = b"AIMRD25\x01"
_HEADER = struct.Struct("<8sBIIII32s32s")  # tryb, wiersze, długość, zmienione, ramka, baza, cel
_FIXED = _HEADER.size + 32


def _check(test, reason="Nieprawidłowy zapis poprawki AIMRD25."):
    if not test:
        raise ValueError(reason)


def _limits(n, width):
    _check(1 <= n <= MAX_ROWS and 1 <= width <= MAX_ROW_BYTES and n * width <= MAX_RAW_BYTES,
           "Liczba wierszy lub rozmiar macierzy poza limitem.")


def _dtype(n):
    return np.dtype("u1" if n <= 256 else "<u2")


def _bijection(order, n):
    _check(order.ndim == 1 and order.dtype.kind in "iu" and np.array_equal(np.sort(order), np.arange(n)),
           "Mapa wierszy musi być bijekcją indeksów od zera.")


def _mapping(perm, size):
    _check(isinstance(perm, (list, tuple, range)) or isinstance(perm, np.ndarray) and perm.ndim == 1,
           "Oczekiwano jednowymiarowej mapy wierszy.")
    try:
        n = len(perm)
    except OverflowError as exc:
        raise ValueError("Za długa mapa wierszy.") from exc
    _check(1 <= n <= MAX_ROWS and size % n == 0, "Niepoprawny podział macierzy na wiersze.")
    _limits(n, size // n)
    if not isinstance(perm, np.ndarray):
        _check(all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) for i in perm),
               "Indeksy wierszy muszą być liczbami całkowitymi.")
    order = np.asarray(perm)
    _bijection(order, n)
    return order.astype(_dtype(n), copy=False)


def _digest(*parts):
    h = sha256()
    for data in parts:
        h.update(data)
    return h.digest()


def _residual(delta, changed, count, mode):
    # Mapa i stały nagłówek kosztują tyle samo w obu trybach. Remisy wygrywa xor.
    if mode != "sparse":
        full = zstd.compress(delta, level=1)
        if mode == "xor" or count == len(delta):
            return "xor", b"", full
    mask = np.packbits(changed, bitorder="little").tobytes()
    if count:
        values = delta if count == len(delta) else delta[changed]
        sparse = zstd.compress(values, level=1)
    else:
        sparse = b""
    if mode == "auto" and len(full) <= len(mask) + len(sparse):
        return "xor", b"", full
    return "sparse", mask, sparse


def encode_delta(base: bytes, target: bytes, perm, *, mode="auto") -> bytes:
    """perm[i] wskazuje wiersz bazy dla i-tego wiersza celu. Auto porównuje xor i sparse."""
    _check(isinstance(base, bytes) and isinstance(target, bytes) and len(base) == len(target),
           "Oczekiwano dwóch macierzy bytes jednakowej długości.")
    _check(mode == "auto" or mode in MODES, "Nieznany tryb poprawki.")
    order = _mapping(perm, len(base))
    n = len(order)
    width = len(base) // n
    delta = np.frombuffer(base, dtype=np.uint8).reshape(n, width)[order]
    delta ^= np.frombuffer(target, dtype=np.uint8).reshape(n, width)
    changed = delta.any(axis=1)
    count = int(np.count_nonzero(changed))
    selected, mask, frame = _residual(delta, changed, count, mode)
    del delta
    mapping = order.tobytes()
    header = _HEADER.pack(_MAGIC, MODES.index(selected), n, width, count, len(frame),
                          sha256(base).digest(), sha256(target).digest())
    return b"".join((header, _digest(header, mapping, mask, frame), mapping, mask, frame))


def _parse(blob):
    _check(isinstance(blob, bytes) and len(blob) >= _FIXED)
    magic, tag, n, width, count, size, base, target = _HEADER.unpack_from(blob)
    _check(magic == _MAGIC and tag < len(MODES) and count <= n)
    _limits(n, width)
    mode = MODES[tag]
    map_bytes = n * _dtype(n).itemsize
    mask_bytes = (n + 7) // 8 if mode == "sparse" else 0
    expected = width * (count if mode == "sparse" else n)
    start = _FIXED + map_bytes + mask_bytes
    _check(start + size == len(blob) and (size == 0) == (expected == 0))
    _check(size <= expected + (expected >> 8) + 128)
    data = memoryview(blob)
    _check(_digest(data[:_HEADER.size], data[_FIXED:]) == data[_HEADER.size:_FIXED],
           "Uszkodzony zapis poprawki.")
    order = np.frombuffer(data, dtype=_dtype(n), count=n, offset=_FIXED)
    _bijection(order, n)
    changed = None
    if mode == "sparse":
        bits = np.unpackbits(np.frombuffer(data[_FIXED + map_bytes:start], dtype=np.uint8), bitorder="little")
        _check(not bits[n:].any() and np.count_nonzero(bits) == count, "Niepoprawna maska wierszy.")
        changed = bits[:n].astype(bool)
    info = dict(mode=mode, rows=n, row_bytes=width, changed_rows=count, raw_bytes=n * width,
                base_bytes=n * width, base_sha256=base.hex(), target_sha256=target.hex(),
                header_bytes=_FIXED, map_bytes=map_bytes, mask_bytes=mask_bytes, payload_bytes=size,
                total_bytes=len(blob), residual_bytes=expected)
    return info, order, changed, data[start:]


def inspect_delta(blob: bytes) -> dict:
    """Sprawdź kontener i bijekcję bez dekompresji. total_bytes nie obejmuje bazy."""
    return _parse(blob)[0]


def decode_delta(base: bytes, blob: bytes) -> bytes:
    """Zweryfikuj bazę, odtwórz bajty w kolejności celu i sprawdź ich SHA-256."""
    info, order, changed, frame = _parse(blob)
    _check(isinstance(base, bytes) and len(base) == info["base_bytes"]
           and sha256(base).hexdigest() == info["base_sha256"], "Nieprawidłowa baza poprawki.")
    width = info["row_bytes"]
    expected = info["residual_bytes"]
    # AIM 24 ogranicza okno do 8 MiB, długość wyniku i liczbę ramek do jednej.
    raw = decompress(frame, expected) if expected else b""
    _check(len(raw) == expected, "Nieprawidłowa długość poprawki.")
    delta = np.frombuffer(raw, dtype=np.uint8).reshape(-1, width)
    _check(np.count_nonzero(delta.any(axis=1)) == info["changed_rows"], "Niezgodna liczba zmian.")
    rows = np.frombuffer(base, dtype=np.uint8).reshape(len(order), width)[order]
    if changed is None or len(delta) == len(order):
        rows ^= delta
    elif len(delta):
        rows[changed] ^= delta
    del delta, raw
    _check(sha256(rows).hexdigest() == info["target_sha256"], "Nieprawidłowy SHA-256 macierzy celu.")
    return rows.tobytes()
