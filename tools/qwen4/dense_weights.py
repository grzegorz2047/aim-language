"""Layer-at-a-time dense GGUF SwiGLU reader for the offline alignment probes."""

import ctypes
import os
from pathlib import Path
import re
import stat

import numpy as np

from aim_lang.weights.gguf import read_index
from tools.qwen4 import build_engine


_NAME = re.compile(r"blk\.(0|[1-9][0-9]*)\.ffn_(gate|up|down)\.weight")
_ROLES = ("gate", "up", "down")
_TYPES = {
    2: (32, 18, "dequantize_row_q4_0"),
    12: (256, 144, "dequantize_row_q4_K"),
    13: (256, 176, "dequantize_row_q5_K"),
    14: (256, 210, "dequantize_row_q6_K"),
}
_MAX_ELEMENTS = 1 << 25  # At most 128 MiB of FP32 per matrix.


def _snapshot(f):
    s = os.fstat(f.fileno())
    if not stat.S_ISREG(s.st_mode):
        raise ValueError("A regular GGUF file is required.")
    return s.st_dev, s.st_ino, s.st_mtime_ns, s.st_size


def _layout(t, file_size):
    if t.typ not in _TYPES or len(t.shape) != 2:
        raise ValueError(f"Unsupported dense projection {t.name}, GGUF type {t.typ}, shape {t.shape}.")
    block, size, symbol = _TYPES[t.typ]
    cols, rows = t.shape  # GGUF ne[0] is the fastest axis.
    if min(rows, cols) <= 0 or cols % block or rows * cols > _MAX_ELEMENTS:
        raise ValueError(f"Invalid or oversized matrix {t.name}.")
    needed = rows * (cols // block) * size
    # read_index reports the whole span (possibly including padding) for Q4_0.
    if (t.offset < 0 or t.offset + t.size > file_size or needed > t.size
            or (t.typ != 2 and needed != t.size)):
        raise ValueError(f"Invalid byte range for {t.name}.")
    return needed, symbol


def _library():
    directory = build_engine.library_dir()
    build_engine.verify_runtime(directory)
    return ctypes.CDLL(str(directory / "ggml-base.dll"))


class DenseGGUF:
    """Index complete, dense FFNs. Only read() loads matrix data and the pinned GGML DLL."""

    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        self._lib = None
        self._groups = {}
        with self.path.open("rb") as f:
            self._source = _snapshot(f)
            for t in read_index(f):
                match = _NAME.fullmatch(t.name)
                if match:
                    _layout(t, self._source[-1])
                    self._groups.setdefault(int(match[1]), {})[match[2]] = t
            self._unchanged(f)
        for layer, tensors in self._groups.items():
            if set(tensors) != set(_ROLES):
                raise ValueError(f"Incomplete dense FFN at layer {layer}.")
            shape = tensors["gate"].shape
            if tensors["up"].shape != shape or tensors["down"].shape != shape[::-1]:
                raise ValueError(f"Inconsistent FFN dimensions at layer {layer}.")
        self.layers = sorted(self._groups)

    def _unchanged(self, f):
        if _snapshot(f) != self._source:
            raise ValueError("GGUF changed after indexing.")

    def _matrix(self, f, tensor):
        size, symbol = _layout(tensor, self._source[-1])
        f.seek(tensor.offset)
        raw = f.read(size)
        if len(raw) != size:
            raise ValueError(f"Truncated {tensor.name}.")
        self._unchanged(f)
        if self._lib is None:
            self._lib = _library()
        decoder = getattr(self._lib, symbol)
        decoder.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int64]
        decoder.restype = None
        out = np.empty(tensor.shape[::-1], dtype=np.float32)
        decoder(raw, out.ctypes.data, out.size)
        if not np.isfinite(out.min()) or not np.isfinite(out.max()):
            raise ValueError(f"Non-finite weights from {tensor.name}.")
        return out

    def read(self, layer: int) -> dict[str, np.ndarray]:
        """Return gate/up [hidden, width] and down [width, hidden] in native FP32."""
        if type(layer) is not int or layer not in self._groups:
            raise ValueError(f"Missing dense FFN layer {layer!r}.")
        with self.path.open("rb") as f:
            self._unchanged(f)
            result = {role: self._matrix(f, self._groups[layer][role]) for role in _ROLES}
            self._unchanged(f)
        return result
