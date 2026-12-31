"""Experimental, independent rANS blocks for FP32 LE with zero low words.

The high byte is coded first, then the next byte conditioned on the high
byte. Like aim_lang.weights.quant, interleave uint32 states with a stack of LE uint16
words. Each payload includes its own frequencies, states and checksum.
There is no floating-point conversion and no change to the AIMON format.
"""

import struct
import zlib

import numpy as np


_HEADER = struct.Struct("<II")  # original byte count, compressed frequency bytes
_BITS = 12
_TOTAL = 1 << _BITS
_LOW = 1 << 16
_TABLE_LIMIT = 257 * 256 * 2  # one marginal and up to 256 conditional rows


def _layout(size):
    if type(size) is not int or not 0 < size <= 4 << 20 or size % 4:
        raise ValueError("Invalid FP32 block size")
    count = size // 4
    return count, min(1024, (count + 63) // 64)


def _frequencies(words):
    joint = np.bincount(words, minlength=65536).reshape(256, 256)
    high = joint.sum(axis=1)
    counts = np.vstack((high, joint[high > 0])).astype(np.int64)
    # Reserve one slot per observed symbol. Distribute the remainder by
    # rounding cumulative quotas, discounting the slots already reserved.
    present = counts > 0
    remaining = _TOTAL - present.sum(axis=1, keepdims=True)
    excess = (counts * _TOTAL - counts.sum(axis=1, keepdims=True)).clip(0)
    cumulative = excess.cumsum(axis=1)
    total = cumulative[:, -1:]
    scaled = (cumulative * remaining + total // 2) // total
    return (np.diff(scaled, axis=1, prepend=0) + present).astype(np.uint32)


def encode(raw: bytes) -> bytes:
    """Return one self-contained payload. Never discard nonzero low bits."""
    count, lanes = _layout(len(raw))
    halves = np.frombuffer(raw, "<u2")
    if halves[::2].any():
        raise ValueError("Nonzero low 16 bits in FP32 block")
    freq = _frequencies(halves[1::2])
    model = zlib.compress(freq.astype("<u2").tobytes(), level=1)
    context = np.cumsum(freq[0] > 0, dtype=np.uint32) << 8
    base = (freq.cumsum(axis=1, dtype=np.uint32) - freq).ravel()
    freq = freq.ravel()
    state = np.full(lanes, _LOW, dtype=np.uint32)
    stack = []
    values = np.frombuffer(raw, "u1").reshape(-1, 4)
    for start in reversed(range(0, count, lanes)):
        group = values[start:start + lanes]
        x = state[:len(group)]
        high = group[:, 3]
        for codes in (context[high] + group[:, 2], high):
            f = freq[codes]
            # Compare by shifting x, so f == 4096 never overflows to zero.
            emit = np.flatnonzero((x >> (32 - _BITS)) >= f)
            stack.append(x[emit].astype("<u2").tobytes())
            x[emit] >>= 16
            q = x // f
            x[:] = (q << _BITS) + (x - q * f) + base[codes]
    body = b"".join((_HEADER.pack(len(raw), len(model)), model,
                     state.astype("<u4").tobytes(), *reversed(stack)))
    return body + zlib.crc32(body).to_bytes(4, "little")


def _read_model(data):
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(data, _TABLE_LIMIT + 1)
    except zlib.error as exc:
        raise ValueError("Invalid compressed rANS model") from exc
    if (not decoder.eof or decoder.unused_data or not 1024 <= len(raw) <= _TABLE_LIMIT
            or len(raw) % 512):
        raise ValueError("Invalid rANS model size")
    freq = np.frombuffer(raw, "<u2").reshape(-1, 256).astype(np.uint32)
    if len(freq) != 1 + np.count_nonzero(freq[0]) or not (freq.sum(axis=1) == _TOTAL).all():
        raise ValueError("Invalid rANS frequencies")
    return freq


def _decode_table(freq):
    # Each entry packs frequency minus one (12 bits), offset in the
    # symbol interval (12 bits) and symbol (8 bits). Zero counts are skipped.
    base = freq.cumsum(axis=1, dtype=np.uint32) - freq
    packed = ((freq - 1) << 20) | np.arange(256, dtype=np.uint32)
    slots = np.arange(_TOTAL, dtype=np.uint32)
    offsets = np.tile(slots, len(freq)) - np.repeat(base, freq.ravel())
    return np.repeat(packed, freq.ravel()) | (offsets << 8)


def decode(payload: bytes, size: int) -> bytes:
    """Restore exactly size bytes, checking all stream and allocation bounds."""
    count, lanes = _layout(size)
    if len(payload) < _HEADER.size + 4:
        raise ValueError("Truncated rANS header")
    stored, model_size = _HEADER.unpack_from(payload)
    states_at = _HEADER.size + model_size
    words_at = states_at + 4 * lanes
    word_bytes = len(payload) - 4 - words_at
    if (stored != size or not 0 < model_size <= _TABLE_LIMIT + 1024
            or not 0 <= word_bytes <= size or word_bytes % 2):
        raise ValueError("Invalid rANS block lengths")
    body = memoryview(payload)[:-4]
    if zlib.crc32(body) != int.from_bytes(payload[-4:], "little"):
        raise ValueError("Invalid rANS checksum")
    freq = _read_model(body[_HEADER.size:states_at])
    state = np.frombuffer(body, "<u4", lanes, states_at).astype(np.uint32)
    if (state < _LOW).any():
        raise ValueError("Invalid initial rANS state")
    words = np.frombuffer(body, "<u2", offset=words_at)
    context = np.cumsum(freq[0] > 0, dtype=np.uint32) << _BITS
    table = _decode_table(freq)
    values = np.zeros((count, 4), dtype=np.uint8)
    pos = 0
    for start in range(0, count, lanes):
        group = values[start:start + lanes]
        x = state[:len(group)]
        row = 0
        for column in (3, 2):
            entry = table[row + (x & (_TOTAL - 1))]
            group[:, column] = entry & 255
            x[:] = ((entry >> 20) + 1) * (x >> _BITS) + ((entry >> 8) & (_TOTAL - 1))
            take = np.flatnonzero(x < _LOW)
            end = pos + take.size
            if end > words.size:
                raise ValueError("Truncated rANS words")
            x[take] = (x[take] << 16) | words[pos:end]
            pos = end
            if column == 3:
                row = context[group[:, 3]]
    if pos != words.size or not (state == _LOW).all():
        raise ValueError("Unused rANS words or wrong terminal state")
    return values.tobytes()
