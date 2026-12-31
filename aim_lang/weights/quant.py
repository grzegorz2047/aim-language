"""Odwracalny zapis bloków Q4_K, Q5_K i Q6_K bez dekwantyzacji.

Zwracamy oddzielnie kolumny metadanych i strumień rANS. Każdy blok
zawiera 256 kodów. Kody na tej samej pozycji w wielu blokach można
przetwarzać równolegle. Kolejność słów strumienia jest little endian.
"""

from zlib import crc32

import numpy as np


_WIDTH = {12: 144, 13: 176, 14: 210}
_BITS = 12
_TOTAL = 1 << _BITS
_LOW = 1 << 16
_CONTEXTS = {12: 32, 13: 64, 14: 8}


def _check(condition):
    if not condition:
        raise ValueError("Niepoprawny strumień bloków kwantyzacji GGUF.")


def _layout(typ, size):
    _check(type(typ) is int and typ in _WIDTH and type(size) is int)
    blocks, remainder = divmod(size, _WIDTH[typ])
    _check(not remainder and 1 <= blocks <= 32768)
    # Każdy tor ma jeden 32-bitowy stan. Na większych porcjach rozkładamy
    # grupę bloków na jeden tor, aby ograniczyć narzut zapisu stanów.
    lanes = blocks
    while lanes >= 4096 and lanes % 2 == 0:
        lanes //= 2
    return blocks, lanes, 1 << (typ - 8), _CONTEXTS[typ] if blocks >= 4096 else 8


def _magnitude(lo, hi):
    """Moduł skali FP16 w jednostkach 2**-24. Wszystkie operacje są całkowite.

    Dla wykładnika 31 umownie wydłużamy skalę o jeden wykładnik.
    Oryginalne bity, w tym NaN i nieskończoność, pozostają w metadanych.
    """
    bits = lo.astype(np.uint64) | ((hi.astype(np.uint64) & 127) << 8)
    exponent = bits >> 10
    return np.where(exponent == 0, bits, ((bits & 1023) + 1024) << (exponent.clip(1) - 1))


def _predict(meta, alphabet, contexts):
    """Kontekst i przesunięcie kodów, wyłącznie na podstawie zapisanych skal."""
    if alphabet == 64:
        size = np.abs(meta[:16].view(np.int8).astype(np.int16))
        return ((size.clip(1) - 1) >> 4).astype(np.uint8), 0, None
    scale = _magnitude(meta[0], meta[1])
    minimum = _magnitude(meta[2], meta[3])
    a, b, c = meta[4:8], meta[8:12], meta[12:16]
    sc = np.vstack([a & 63, (c & 15) | ((a >> 6) << 4)])
    mn = np.vstack([b & 63, (c >> 4) | ((b >> 6) << 4)])
    denom = scale * sc
    # Najbliższy kod odpowiadający zeru, z zaokrągleniem połówek w górę.
    offset = (minimum * mn + denom // 2) // denom.clip(1)
    offset[denom == 0] = 0
    z = offset.clip(max=alphabet - 1).astype(np.uint8)
    if contexts == 8:
        return sc >> 3, z[:, None, :], None
    # Przedziały blisko krańców mają nieco inny rozkład prawdopodobieństwa.
    # Odbijamy lustrzane przypadki i kodujemy je we wspólnym kontekście.
    flip = z >= alphabet // 2
    distance = np.minimum(z, alphabet - 1 - z)
    if alphabet == 16:
        ctx = (sc >> 3) * 4 + (distance.clip(4) - 4)
    else:
        ctx = (sc >> 4) * 16 + distance
    return ctx, z[:, None, :], flip[:, None, :]


def _split(raw, typ, blocks):
    columns = np.frombuffer(raw, np.uint8).reshape(blocks, -1).T.copy()
    if typ == 14:
        lo = columns[:128].reshape(2, 2, 32, blocks)
        hi = columns[128:192].reshape(2, 32, blocks)
        values = np.empty((2, 4, 32, blocks), np.uint8)
        values[:, :2] = lo & 15
        values[:, 2:] = lo >> 4
        for i in range(4):
            values[:, i] |= ((hi >> (i * 2)) & 3) << 4
        return columns[192:], values.reshape(16, 16, blocks)
    lo = columns[-128:].reshape(4, 32, blocks)
    values = np.empty((8, 32, blocks), np.uint8)
    values[0::2] = lo & 15
    values[1::2] = lo >> 4
    if typ == 13:
        for i in range(8):
            values[i] |= ((columns[16:48] >> i) & 1) << 4
    return columns[:16], values


def _join(meta, values, typ):
    blocks = meta.shape[1]
    columns = np.empty((_WIDTH[typ], blocks), np.uint8)
    if typ == 14:
        q = values.reshape(2, 4, 32, blocks)
        columns[:128] = ((q[:, :2] & 15) | (q[:, 2:] << 4)).reshape(128, blocks)
        hi = columns[128:192].reshape(2, 32, blocks)
        hi[:] = q[:, 0] >> 4
        for i in range(1, 4):
            hi |= (q[:, i] >> 4) << (2 * i)
        columns[192:] = meta
    else:
        columns[:16] = meta
        if typ == 13:
            columns[16:48] = values[0] >> 4
            for i in range(1, 8):
                columns[16:48] |= (values[i] >> 4) << i
        columns[-128:] = ((values[0::2] & 15) | (values[1::2] << 4)).reshape(128, blocks)
    return columns.T.tobytes()


def _frequencies(symbols, alphabet, contexts):
    # Symbol zawiera numer kontekstu w starszych bitach. Każdy kod
    # dostaje co najmniej jeden przedział, również w pustym kontekście.
    counts = np.zeros(contexts * alphabet, np.int64)
    for chunk in np.array_split(symbols.ravel(), 8):
        counts += np.bincount(chunk, minlength=counts.size)
    counts = counts.reshape(contexts, alphabet)
    counts[counts.sum(axis=1) == 0] = 1
    cumulative = counts.cumsum(axis=1)
    scaled = cumulative * (_TOTAL - alphabet) // cumulative[:, -1:]
    return (np.diff(scaled, axis=1, prepend=0) + 1).astype(np.uint32)


def encode(raw: bytes, typ: int) -> tuple[bytes, bytes]:
    """Zwróć surowe metadane do kompresji osobno i gotowy strumień kodów."""
    blocks, lanes, alphabet, contexts = _layout(typ, len(raw))
    meta, values = _split(raw, typ, blocks)
    ctx, shift, flip = _predict(meta, alphabet, contexts)
    values -= shift
    if flip is not None:
        np.negative(values, out=values, where=flip)
    values &= alphabet - 1
    symbols = (values + ctx[:, None, :].astype(np.uint16) * alphabet).reshape(-1, lanes)
    freq = _frequencies(symbols, alphabet, contexts)
    base = (freq.cumsum(axis=1, dtype=np.uint32) - freq).ravel()
    freq = freq.ravel()
    state = np.full(lanes, _LOW, dtype=np.uint32)
    stack = []
    for codes in symbols[::-1]:
        f = freq[codes]
        # Jedno słowo wystarczy, bo precyzja tablicy jest mniejsza niż 16 bitów.
        emit = np.flatnonzero(state >= (f << (32 - _BITS)))
        stack.append(state[emit].astype("<u2").tobytes())
        state[emit] >>= 16
        q = state // f
        state = (q << _BITS) + (state - q * f) + base[codes]
    stack.extend((state.astype("<u4").tobytes(), freq.astype("<u2").tobytes()))
    metadata = meta.tobytes()
    body = b"".join(reversed(stack))
    return metadata, body + crc32(body, crc32(metadata)).to_bytes(4, "little")


def decode(meta: bytes, body: bytes, typ: int, raw_size: int) -> bytes:
    """Sprawdź zakresy i odtwórz dokładne bajty GGML z dwóch strumieni."""
    blocks, lanes, alphabet, contexts = _layout(typ, raw_size)
    _check(len(meta) == blocks * (18 if typ == 14 else 16))
    count = contexts * alphabet
    header = 2 * count + 4 * lanes
    size = len(body) - header - 4
    _check(0 <= size <= 512 * blocks and size % 2 == 0)
    _check(crc32(memoryview(body)[:-4], crc32(meta)) == int.from_bytes(body[-4:], "little"))
    freq = np.frombuffer(body, "<u2", count=count).reshape(contexts, alphabet)
    _check(freq.all() and (freq.sum(axis=1) == _TOTAL).all())
    state = np.frombuffer(body, "<u4", count=lanes, offset=count * 2).astype(np.uint32)
    _check((state >= _LOW).all())
    words = np.frombuffer(body, "<u2", count=size // 2, offset=header)
    metadata = np.frombuffer(meta, np.uint8).reshape(-1, blocks)
    ctx, shift, flip = _predict(metadata, alphabet, contexts)

    # Każdy wpis mieści rozmiar (12 bitów), przesunięcie w przedziale
    # (12 bitów) i lokalny symbol (8 bitów). Jeden odczyt na symbol.
    base = freq.cumsum(axis=1, dtype=np.uint32) - freq
    packed = (freq.astype(np.uint32) << 20) | np.arange(alphabet, dtype=np.uint32)
    slots = np.arange(_TOTAL, dtype=np.uint32)
    table = np.repeat(packed, freq.ravel()) + ((np.tile(slots, contexts) - np.repeat(base, freq.ravel())) << 8)
    values = np.empty((ctx.shape[0], 256 // ctx.shape[0], blocks), dtype=np.uint8)
    pos = 0
    for group, context in zip(values, ctx.astype(np.uint32) << _BITS):
        lane_contexts = context.reshape(-1, lanes)
        for i, codes in enumerate(group.reshape(-1, lanes)):
            entry = table[lane_contexts[i % len(lane_contexts)] + (state & (_TOTAL - 1))]
            codes[:] = entry
            state = (entry >> 20) * (state >> _BITS) + ((entry >> 8) & (_TOTAL - 1))
            take = np.flatnonzero(state < _LOW)
            end = pos + take.size
            _check(end <= words.size)
            state[take] = (state[take] << 16) | words[pos:end]
            pos = end
    _check(pos == words.size and (state == _LOW).all())
    if flip is not None:
        np.negative(values, out=values, where=flip)
    values += shift
    values &= alphabet - 1
    return _join(metadata, values, typ)
