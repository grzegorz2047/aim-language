"""Odwracalny zapis fragmentu FP32 z GGUF, zawsze w kolejności little-endian.

Pierwszy bajt wybiera układ, pozostałe bajty kompresuje archiwizator.
Tag 2 rozdziela cztery bajty FP32 na cztery kolumny. Tagi 16–28 zapisują
dwie kolumny kodów BF16 oraz posortowane pary (indeks u32, oryginalne bity
u32). Reguła wylicza wynik przed naniesieniem tych poprawek.
"""

from collections.abc import Callable
from decimal import Context, Decimal, ROUND_HALF_EVEN
from functools import lru_cache
import struct

import numpy as np


_LIMIT = 256 * 1024
_SHUFFLE = 2
_FIRST = 16
_OFFSETS = (0, 1, -1, 0.5, -0.5, 2, -2, 0.25, -0.25, 4, -4)
RULES = tuple(f"{b}+v" if b else "v" for b in _OFFSETS) + ("-exp(v)", "exp(v)")


def _check_size(size):
    if not isinstance(size, int) or not 0 < size <= _LIMIT or size % 4:
        raise ValueError("Nieprawidłowy rozmiar fragmentu FP32.")


def _planes(data, width):
    return np.frombuffer(data, dtype="u1").reshape(-1, width).T.tobytes()


def _join(data, width):
    return np.frombuffer(data, dtype="u1").reshape(width, -1).T.tobytes()


def _nearest_bf16(x):
    # Zaokrąglenie do najbliższego BF16, przy remisie do parzystego.
    bits = x.view("<u4")
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def _widen(codes):
    return (codes.astype("<u4") << 16).astype("<u4", copy=False).view("<f4")


@lru_cache(maxsize=16384)
def _exp32(value):
    # Te kody BF16 są reprezentowane dokładnie w binary64. Używamy tej samej
    # precyzji i zaokrąglenia niezależnie od biblioteki exp na danym urządzeniu.
    ctx = Context(prec=70, rounding=ROUND_HALF_EVEN)
    val = float(ctx.exp(Decimal.from_float(value)))
    return struct.unpack("<f", struct.pack("<f", val))[0]


def _predict(op, codes):
    v = _widen(codes)
    if not np.isfinite(v).all():
        raise ValueError("Nieprawidłowa wartość kodu BF16.")
    if op == 0:
        return v
    if op < len(_OFFSETS):
        return (v + np.float32(_OFFSETS[op])).astype("<f4", copy=False)
    if (v < -104).any() or (v > 88.5).any():
        raise ValueError("Kod BF16 poza zakresem reguły wykładniczej.")
    unique, inverse = np.unique(v, return_inverse=True)
    table = np.array([_exp32(float(x)) for x in unique], dtype="<f4")
    if RULES[op] == "-exp(v)":
        table *= -1
    return table[inverse.reshape(-1)]


def predict_f32(rule: str, codes: bytes) -> bytes:
    """Wylicz wzór dla ciągłych dwubajtowych kodów BF16 przed poprawkami."""
    if rule not in RULES:
        raise ValueError("Nieznana reguła FP32.")
    _check_size(2 * len(codes))
    return _predict(RULES.index(rule), np.frombuffer(codes, dtype="<u2")).tobytes()


def _infer(op, values):
    if op == 0:
        return _nearest_bf16(values)
    if op < len(_OFFSETS):
        return _nearest_bf16((values - np.float32(_OFFSETS[op])).astype("<f4", copy=False))
    positive = -values if RULES[op] == "-exp(v)" else values
    # Zera i liczby o przeciwnym znaku zapisujemy wśród wyjątków.
    inverse = np.log(np.where(positive > 0, positive, 1).astype("<f8"))
    codes = _nearest_bf16(inverse.astype("<f4"))
    rounded = _widen(codes)
    codes[(rounded < -104) | (rounded > 88.5)] = 0
    return codes


def encode_f32(raw: bytes, compress: Callable[[bytes], bytes]) -> tuple[bytes, dict]:
    """Wybierz najmniejszy zapis, a osobno odnotuj najwierniejsze dopasowanie."""
    _check_size(len(raw))
    bits = np.frombuffer(raw, dtype="<u4")
    values = bits.view("<f4").copy()
    # Nie wykonujemy arytmetyki na sygnalizujących NaN. Wszystkie specjalne
    # wzorce bitów wracają dosłownie w poprawkach lub w czterech kolumnach.
    values[~np.isfinite(values)] = 0
    winner = bytes([_SHUFFLE]) + compress(_planes(raw, 4))
    chosen = "byte_shuffle"
    exceptions = 0
    shuffle_bytes = len(winner)
    best = None
    for op, rule in enumerate(RULES):
        codes = _infer(op, values)
        # Zaokrąglenie dużej liczby z FP32 do BF16 może dać nieskończoność.
        codes[(codes & 0x7F80) == 0x7F80] = 0
        missed = _predict(op, codes).view("<u4") != bits
        indices = np.flatnonzero(missed)
        # Jedna kanoniczna wartość zastępcza ogranicza koszt zapisu wyjątków.
        codes[indices] = 0
        patches = np.empty((len(indices), 2), dtype="<u4")
        patches[:, 0] = indices
        patches[:, 1] = bits[indices]
        body = _planes(codes.tobytes(), 2) + patches.tobytes()
        payload = bytes([_FIRST + op]) + compress(body)
        fit = (len(indices), len(payload), op)
        if best is None or fit < best:
            best = fit
        if (len(payload), len(indices)) < (len(winner), exceptions):
            winner, chosen, exceptions = payload, rule, len(indices)
    return winner, {
        "rule": chosen, "exceptions": exceptions, "values": len(bits),
        "bytes": len(winner), "shuffle_bytes": shuffle_bytes,
        "best_rule": RULES[best[2]], "best_exceptions": best[0], "best_rule_bytes": best[1],
    }


def decode_f32(payload: bytes, raw_size: int, decompress: Callable[[bytes, int], bytes]) -> bytes:
    """Odtwórz fragment. Limit uwzględnia do jednej poprawki na każdą liczbę."""
    _check_size(raw_size)
    if len(payload) < 2:
        raise ValueError("Ucięty fragment FP32.")
    tag = payload[0]
    if tag == _SHUFFLE:
        raw = decompress(payload[1:], raw_size)
        if len(raw) != raw_size:
            raise ValueError("Nieprawidłowa długość kolumn FP32.")
        return _join(raw, 4)
    if not _FIRST <= tag < _FIRST + len(RULES):
        raise ValueError("Nieznany znacznik reguły FP32.")
    count = raw_size // 4
    split = 2 * count
    data = decompress(payload[1:], split + count * 8)
    if not split <= len(data) <= split + count * 8 or (len(data) - split) % 8:
        raise ValueError("Nieprawidłowa długość kodów lub poprawek FP32.")
    patches = np.frombuffer(data, dtype="<u4", offset=split).reshape(-1, 2)
    positions = patches[:, 0]
    if (positions >= count).any() or (positions[1:] <= positions[:-1]).any():
        raise ValueError("Nieprawidłowa kolejność lub indeks poprawek FP32.")
    codes = np.frombuffer(_join(data[:split], 2), dtype="<u2")
    if codes[positions].any():
        raise ValueError("Niezerowy kod zastępczy w poprawce FP32.")
    restored = _predict(tag - _FIRST, codes).view("<u4")
    restored[positions] = patches[:, 1]
    return restored.tobytes()
