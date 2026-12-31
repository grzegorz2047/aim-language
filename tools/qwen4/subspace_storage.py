"""Storage control on decoded FP32 weights, including the complete predictor and XOR."""

import math
import struct

import numpy as np

from aim_lang.weights.archive import compress, decompress


_METHODS = ("raw", "zstd5", "bytelanes_zstd5")
_DTYPES = tuple(map(np.dtype, ("<f4", "<i2", "<u4")))
_HEADER = struct.Struct("<BHHI")  # type and method, rows, columns, payload bytes
_EXPONENT = struct.Struct("<h")  # only int16 matrices carry a power of two
_MAX_ELEMENTS = 1 << 21


def _shape(rows, width):
    if not (0 < rows <= 65535 and 0 < width <= 65535 and rows * width <= _MAX_ELEMENTS):
        raise ValueError("Invalid or oversized matrix.")


def _pack(a, exponent=0):
    _shape(*a.shape)
    a = np.ascontiguousarray(a)
    kind = _DTYPES.index(a.dtype)
    lanes = a.view(np.uint8).reshape(-1, a.itemsize).T.copy()
    options = (a.tobytes(), compress(a), compress(lanes))
    method = min(range(len(options)), key=lambda i: len(options[i]))
    payload = options[method]
    head = _HEADER.pack(kind * len(_METHODS) + method, *a.shape, len(payload))
    if a.dtype == np.int16:
        head += _EXPONENT.pack(exponent)
    return head + payload


def _unpack(blob):
    if len(blob) < _HEADER.size:
        raise ValueError("Truncated matrix header.")
    tag, rows, width, size = _HEADER.unpack_from(blob)
    _shape(rows, width)
    kind, method = divmod(tag, len(_METHODS))
    if kind >= len(_DTYPES):
        raise ValueError("Unknown matrix type.")
    dtype = _DTYPES[kind]
    expected = rows * width * dtype.itemsize
    start = _HEADER.size + (_EXPONENT.size if dtype == np.int16 else 0)
    if not (0 < size <= expected and len(blob) == start + size):
        raise ValueError("Invalid matrix payload size.")
    exponent = _EXPONENT.unpack_from(blob, _HEADER.size)[0] if dtype == np.int16 else 0
    data = memoryview(blob)[start:]
    if method:
        data = decompress(data, expected)
    if len(data) != expected:
        raise ValueError("Unexpected decoded matrix length.")
    if method == 2:
        data = np.frombuffer(data, dtype=np.uint8).reshape(dtype.itemsize, -1).T.copy()
    return np.frombuffer(data, dtype=dtype).reshape(rows, width), exponent


def _quantize(a):
    peak = max(abs(float(a.min())), abs(float(a.max())))
    exponent = math.frexp(peak)[1] - 15 if peak else 0
    q = np.rint(np.ldexp(a, -exponent)).clip(-32767, 32767)
    return q.astype("<i2"), exponent


def _dimensions(rows, width, rank):
    _shape(rows, width)
    _shape(rank, width)
    _shape(rows, rank)
    if rank > width or rows * rank * width > 1 << 26:
        raise ValueError("Invalid or oversized projection.")


def _predict(basis, coefficients):
    b, eb = basis
    c, ec = coefficients
    if b.dtype != np.int16 or c.dtype != np.int16 or c.shape[1] != b.shape[0]:
        raise ValueError("Invalid integer projection.")
    _dimensions(c.shape[0], b.shape[1], b.shape[0])
    # Even 65535 products of signed 16-bit integers fit in int64.
    result = (c.astype(np.int64) @ b.astype(np.int64)).astype("<f4")
    with np.errstate(over="ignore", under="ignore"):
        np.ldexp(result, eb + ec, out=result)
    if not np.isfinite(result).all():
        raise ValueError("Prediction outside finite FP32.")
    return result


def _restore(basis_blob, coefficient_blob, correction_blob):
    prediction = _predict(_unpack(basis_blob), _unpack(coefficient_blob))
    xor, _ = _unpack(correction_blob)
    if xor.shape != prediction.shape or xor.dtype != np.uint32:
        raise ValueError("Invalid XOR correction.")
    return (prediction.view("<u4") ^ xor).view("<f4")


def storage(test, basis):
    """Compare full records. The decoder uses only stored integers, exponents and XOR."""
    for a in (test, basis):
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype != np.float32:
            raise ValueError("Expected FP32 matrices.")
    if test.shape[1] != basis.shape[1]:
        raise ValueError("Mismatched projection width.")
    _dimensions(*test.shape, basis.shape[0])
    if not np.isfinite(test).all() or not np.isfinite(basis).all():
        raise ValueError("Non-finite FP32 matrix.")
    test, basis = map(np.ascontiguousarray, (test, basis))
    # test @ basis.T with a float64 accumulator, without a vendor BLAS reduction.
    coeff = np.einsum("nw,kw->nk", test, basis, dtype=np.float64, optimize=False)
    b, c = _quantize(basis), _quantize(coeff)
    correction = test.view("<u4") ^ _predict(b, c).view("<u4")
    reference = _pack(test)
    records = (_pack(*b), _pack(*c), _pack(correction))
    restored = _restore(*records)
    original, _ = _unpack(reference)
    exact = all(np.array_equal(a.view("<u4"), test.view("<u4")) for a in (original, restored))
    report = dict(candidate_bytes=sum(map(len, records)), raw_bytes=test.nbytes, exact=exact,
                  corrected_values=int(np.count_nonzero(correction)), optimization_accepted=False)
    for name, blob in zip(("reference", "basis", "coefficient", "correction"), (reference, *records), strict=True):
        report[name + "_bytes"] = len(blob)
        report[name + "_mode"] = _METHODS[blob[0] % len(_METHODS)]
    return report
