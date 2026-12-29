"""Read the FFN matrices of SmolLM2 ONNX or Pythia SafeTensors one layer at a time.

The caller pins the model digest. No inference, external tensors or model code.
Pythia's biases and GELU are outside this weight-only comparison.
"""

import os
from pathlib import Path
import re
import stat

import numpy as np
from onnx import NodeProto, TensorProto as T
from safetensors import safe_open


_SMOL = re.compile(r"model\.layers\.(0|[1-9]\d*)\.mlp\.(gate|up|down)_proj\.MatMul\.weight")
_PYTHIA = re.compile(r"gpt_neox\.layers\.(0|[1-9]\d*)\.mlp\.(dense_h_to_4h|dense_4h_to_h)\.weight")
_DTYPES = {T.FLOAT: np.dtype("<f4"), T.FLOAT16: np.dtype("<f2")}
_MAX_ELEMENTS = 1 << 25


def _snapshot(s):
    if not stat.S_ISREG(s.st_mode):
        raise ValueError("A regular model file is required")
    return s.st_dev, s.st_ino, s.st_mtime_ns, s.st_size


class _Dense:
    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        self._source = _snapshot(self.path.stat())
        self._groups = {}
        self._index()
        self._check()
        if not self._groups:
            raise ValueError("No matching FFN matrices")
        for layer, group in self._groups.items():
            if group.keys() != self._roles:
                raise ValueError(f"Incomplete dense FFN at layer {layer}")
            shape = group["up"][0]
            if group["down"][0] != shape[::-1] or ("gate" in group and group["gate"][0] != shape):
                raise ValueError(f"Inconsistent FFN dimensions at layer {layer}")
        self.layers = sorted(self._groups)

    def _check(self, f=None):
        if _snapshot(self.path.stat() if f is None else os.fstat(f.fileno())) != self._source:
            raise ValueError("Model changed after indexing")

    def _add(self, layer, role, shape, locator):
        group = self._groups.setdefault(layer, {})
        if (role in group or len(shape) != 2 or min(shape) <= 0
                or shape[0] * shape[1] > _MAX_ELEMENTS):
            raise ValueError(f"Duplicated, invalid or oversized {role} at layer {layer}")
        group[role] = tuple(shape), locator

    def read(self, layer: int) -> dict[str, np.ndarray]:
        """Return up and optional gate [neurons, width], down [width, neurons]."""
        if type(layer) is not int or layer not in self._groups:
            raise ValueError(f"Missing dense FFN layer {layer!r}")
        self._check()
        group = self._groups[layer]
        matrices = self._read(group)
        self._check()
        for role, a in matrices.items():
            if a.shape != group[role][0] or not np.isfinite(a).all():
                raise ValueError(f"Invalid {role} matrix at layer {layer}")
        return matrices


class PythiaSafe(_Dense):
    _roles = {"up", "down"}

    def _index(self):
        with safe_open(str(self.path), framework="numpy") as f:
            for name in f.keys():
                match = _PYTHIA.fullmatch(name)
                if match:
                    tensor = f.get_slice(name)
                    if tensor.get_dtype() not in ("F16", "F32"):
                        raise ValueError(f"Unsupported Pythia weight type for {name}")
                    role = "up" if match[2] == "dense_h_to_4h" else "down"
                    self._add(int(match[1]), role, tensor.get_shape(), name)

    def _read(self, group):
        with safe_open(str(self.path), framework="numpy") as f:
            return {role: np.array(f.get_tensor(name), dtype=np.float32, order="C", copy=True)
                    for role, (_, name) in group.items()}


# Only walk protobuf field boundaries. Parsing ModelProto eagerly would copy
# the whole 540 MB file. Let ONNX decode node and tensor metadata itself.
def _varint(f, end):
    value = 0
    for shift in range(0, 64, 7):
        byte = f.read(1) if f.tell() < end else b""
        if not byte or (shift == 63 and byte[0] > 1):
            raise ValueError("Truncated or oversized ONNX varint")
        value |= (byte[0] & 127) << shift
        if byte[0] < 128:
            return value


def _fields(f, start, end):
    cursor = start
    for _ in range(65536):
        if cursor == end:
            return
        f.seek(cursor)
        field, wire = divmod(_varint(f, end), 8)
        if not 0 < field < 1 << 29 or wire not in (0, 1, 2, 5):
            raise ValueError("Invalid ONNX field")
        if wire == 0:
            _varint(f, end)
            size = 0
        else:
            size = _varint(f, end) if wire == 2 else (8 if wire == 1 else 4)
        payload = f.tell()
        stop = payload + size
        if stop > end:
            raise ValueError("Truncated ONNX field")
        yield field, wire, cursor, payload, stop
        cursor = stop
    raise ValueError("Too many ONNX fields")


def _metadata(f, start, end):
    if start == end:
        return b""
    if end - start > 1 << 20:
        raise ValueError("Oversized ONNX metadata")
    f.seek(start)
    data = f.read(end - start)
    if len(data) != end - start:
        raise ValueError("Truncated ONNX metadata")
    return data


def _initializer(f, start, end):
    raw = None
    for field, wire, tag, payload, stop in _fields(f, start, end):
        if field == T.RAW_DATA_FIELD_NUMBER:
            if wire != 2 or raw is not None:
                raise ValueError("Invalid or repeated raw_data")
            raw = tag, payload, stop
    if raw is None:
        return T.FromString(_metadata(f, start, end)), None
    tag, payload, stop = raw
    meta = T.FromString(_metadata(f, start, tag) + _metadata(f, stop, end))
    return meta, (payload, stop - payload)


class SmolONNX(_Dense):
    _roles = {"gate", "up", "down"}

    def _index(self):
        used, names = set(), set()
        with self.path.open("rb") as f:
            self._check(f)
            graphs = [(start, stop) for n, wire, _, start, stop in _fields(f, 0, self._source[-1])
                      if n == 7 and wire == 2]  # ModelProto.graph
            if len(graphs) != 1:
                raise ValueError("Expected one ONNX graph")
            for n, wire, _, start, stop in _fields(f, *graphs[0]):
                if n == 1 and wire == 2:  # GraphProto.node
                    node = NodeProto.FromString(_metadata(f, start, stop))
                    for pos, name in enumerate(node.input):
                        if _SMOL.fullmatch(name):
                            if (node.domain not in ("", "ai.onnx") or node.op_type != "MatMul"
                                    or len(node.input) != 2 or pos != 1):
                                raise ValueError(f"Expected a right-hand MatMul weight: {name}")
                            used.add(name)
                if n != 5 or wire != 2:  # GraphProto.initializer
                    continue
                t, raw = _initializer(f, start, stop)
                match = _SMOL.fullmatch(t.name)
                if not match:
                    continue
                dtype = _DTYPES.get(t.data_type)
                if (dtype is None or raw is None or t.external_data or t.data_location != T.DEFAULT
                        or t.HasField("segment") or t.float_data or t.int32_data or t.int64_data
                        or t.uint64_data or t.double_data or t.string_data):
                    raise ValueError(f"Expected an inline FP32 or FP16 initializer: {t.name}")
                self._add(int(match[1]), match[2], t.dims[::-1], (*raw, dtype))
                if raw[1] != t.dims[0] * t.dims[1] * dtype.itemsize:
                    raise ValueError(f"Wrong ONNX byte count for {t.name}")
                names.add(t.name)
            self._check(f)
        if used != names:
            raise ValueError("Missing or unused SmolLM2 projection")

    def _read(self, group):
        result = {}
        with self.path.open("rb") as f:
            self._check(f)
            for role, (shape, (offset, size, dtype)) in group.items():
                f.seek(offset)
                raw = f.read(size)
                if len(raw) != size:
                    raise ValueError(f"Truncated {role} projection")
                matrix = np.frombuffer(raw, dtype).reshape(shape[::-1]).T
                result[role] = matrix.astype(np.float32, order="C", copy=True)
                del raw, matrix
            self._check(f)
        return result
