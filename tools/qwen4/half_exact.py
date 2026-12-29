"""Reversible FP32 matrix storage using FP16 and a power-of-two multiplier."""

import numpy as np


def _chunks(matrix):
    rows = max(1, (1 << 19) // matrix.shape[1])
    for start in range(0, len(matrix), rows):
        yield slice(start, start + rows)


def _bounds(matrix):
    """Bounds on the shift that puts all nonzero entries of a row in normal FP16."""
    low = np.empty((len(matrix), 1), dtype=np.int32)
    high = np.empty_like(low)
    for part in _chunks(matrix):
        magnitude = np.abs(matrix[part])
        largest = magnitude.max(axis=1, keepdims=True)
        if not np.isfinite(largest).all():
            return None
        magnitude[magnitude == 0] = np.inf
        smallest = magnitude.min(axis=1, keepdims=True)
        # frexp(x)[1] is floor(log2(abs(x))) + 1. Normal FP16 exponents
        # span -14..15, and the inverse scale must fit in FP32 (>= 2^-149).
        low[part] = np.where(largest == 0, -149, -13 - np.frexp(smallest)[1])
        high[part] = np.where(largest == 0, 149, np.minimum(149, 16 - np.frexp(largest)[1]))
    return low, high


def _shifts(matrix):
    rows = _bounds(matrix)
    if rows is None:
        return
    bounds = [(rows[0].max(), rows[1].min())]
    if bounds[0][0] > bounds[0][1]:
        cols = _bounds(matrix.T)
        bounds.extend([(cols[0].T, cols[1].T), rows])
        # Prefer normal halves. Break ties in scalar, column, row order.
        bounds.sort(key=lambda pair: bool(np.any(pair[0] > pair[1])))
    for low, high in bounds:
        # Use the shift closest to zero if possible. For a wider range
        # maximize the shift to preserve as many subnormal bits as possible.
        yield np.asarray(np.minimum(np.maximum(0, low), high), dtype=np.int32)


def encode(weights):
    """Return (half, inverse) or None if no exact supported encoding exists.

    The nonempty input must be a finite 2D FP32 ndarray. Decode with
    half.astype(np.float32) * inverse. The FP32 multiplier has shape (),
    (1, columns) or (rows, 1). Verification covers every bit including -0.
    """
    if (not isinstance(weights, np.ndarray) or weights.dtype != np.float32
            or weights.ndim != 2 or not weights.size or np.ma.isMaskedArray(weights)):
        return None
    matrix = np.asarray(weights)
    half = np.empty(matrix.shape, dtype=np.float16)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for shift in _shifts(matrix):
            inverse = np.asarray(np.ldexp(np.float32(1), -shift), dtype=np.float32)
            for part in _chunks(matrix):
                index = part if shift.ndim and len(shift) > 1 else Ellipsis
                block = matrix[part]
                half[part] = np.ldexp(block, shift[index])
                restored = half[part].astype(np.float32)
                restored *= inverse[index]
                if not np.array_equal(restored.view("u4"), block.view("u4")):
                    break
            else:
                return half, inverse
    return None
