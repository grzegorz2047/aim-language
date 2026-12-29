"""Checked D3D11 boundary for the isolated first SmolLM2 transformer layer."""

import ctypes as c
from math import prod
import weakref

import numpy as np

from tools.qwen4.smol_d3d11 import load_pinned_dll, _error


WIDTH = 576
DIAGNOSTIC = 14016
SHAPES = ((576, 576), (576, 192), (576, 192), (576, 576),
          (576, 1536), (576, 1536), (1536, 576),
          (WIDTH,), (WIDTH,), (WIDTH,), (8192, 32), (8192, 32))


def _bind(path, digest):
    dll = load_pinned_dll(path, digest)
    ptr, i = c.c_void_p, c.c_int
    for name, result, params in (("aim_modes", i, [ptr, i, i, i, i, i]),
                                 ("aim_run", i, [ptr, ptr, i, ptr, i]),
                                 ("aim_reset", i, [ptr, ptr, ptr, i]),
                                 ("aim_create", ptr, [c.POINTER(ptr), i]),
                                 ("aim_adapter", c.c_char_p, [ptr]),
                                 ("aim_error", c.c_char_p, []),
                                 ("aim_destroy", None, [ptr])):
        fn = getattr(dll, name)
        fn.argtypes, fn.restype = params, result
    return dll


def _check(array, shape, dtype=np.float32):
    if (not isinstance(array, np.ndarray) or array.dtype != dtype or array.shape != shape
            or not array.flags.c_contiguous or not array.flags.aligned):
        raise ValueError(f"Expected contiguous {dtype} {shape}")


class Layer:
    """One private handle. The last KV position may be recomputed in place."""

    def __init__(self, path, digest, weights, capacity):
        if type(capacity) is not int or not 1 <= capacity <= 8192 or len(weights) != len(SHAPES):
            raise ValueError("Invalid weight count or KV capacity")
        for i, (w, shape) in enumerate(zip(weights, SHAPES)):
            _check(w, shape, np.uint16 if i < 7 else np.float32)
            invalid = np.any((w & 0x7f80) == 0x7f80) if i < 7 else not np.isfinite(w).all()
            if invalid:
                raise ValueError("Nonfinite layer weight")
        self.capacity = capacity
        self.kv_shape = (3, capacity, 64)
        self.position = None
        self.dll = _bind(path, digest)
        addresses = (c.c_void_p * len(weights))(*(w.ctypes.data for w in weights))
        self.handle = self.dll.aim_create(addresses, capacity)
        if not self.handle:
            raise _error(self.dll)
        self.close = weakref.finalize(self, self.dll.aim_destroy, self.handle)
        self.device = self.dll.aim_adapter(self.handle).decode("utf8")

    def _invoke(self, fn, *args):
        if not self.close.alive:
            raise RuntimeError("Released layer")
        if fn(self.handle, *args):
            raise _error(self.dll)

    def modes(self, values):
        bounds = (1023, 1023, 1023, 2, 255)
        if len(values) != 5 or any(type(v) is not int or not 0 <= v <= hi for v, hi in zip(values, bounds)):
            raise ValueError("Expected five integer shader modes")
        self._invoke(self.dll.aim_modes, *values)

    def reset(self, key, value, position):
        self.position = None
        if type(position) is not int or not 0 <= position < self.capacity:
            raise ValueError("Invalid position")
        for buf in (key, value):
            _check(buf, self.kv_shape)
            if not np.isfinite(buf).all():
                raise ValueError("Nonfinite KV")
        self._invoke(self.dll.aim_reset, key.ctypes.data, value.ctypes.data, position)
        self.position = position

    def run(self, x, *, diagnostic=False):
        if self.position is None or type(diagnostic) is not bool:
            raise ValueError("Reset the KV state before execution")
        _check(x, (WIDTH,))
        n = prod(self.kv_shape)
        result = np.empty(DIAGNOSTIC + 2*n if diagnostic else WIDTH, "f4")
        self._invoke(self.dll.aim_run, x.ctypes.data, self.position, result.ctypes.data, int(diagnostic))
        if not diagnostic:
            return result
        return (result[:DIAGNOSTIC], result[DIAGNOSTIC:DIAGNOSTIC+n].reshape(self.kv_shape),
                result[DIAGNOSTIC+n:].reshape(self.kv_shape))
