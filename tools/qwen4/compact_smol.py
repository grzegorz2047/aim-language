"""Strip inline FP32 projection tables from SmolLM2 without parsing their payloads.

The caller pins the raw ONNX file. The returned graph still refers to each
removed initializer by name, so it must be completed before execution.
"""

from bisect import bisect_right
from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import onnx

from tools.qwen4 import inline_pack
from tools.qwen4.dense_hf import _fields, _initializer, _snapshot


_MAX_MODEL = 1 << 30
_MAX_GRAPH = 16 << 20
_MAX_MATRIX = 128 << 20


def _append(out, f, start, stop):
    n = stop - start
    if n < 0 or len(out) + n > _MAX_GRAPH:
        raise ValueError("Oversized compact ONNX metadata")
    f.seek(start)
    data = f.read(n)
    if len(data) != n:
        raise ValueError("Truncated ONNX metadata")
    out.extend(data)


def _split(f, size):
    if not 0 < size <= _MAX_MODEL:
        raise ValueError("Invalid SmolLM2 file size")
    model_bytes, graph_bytes = bytearray(), bytearray()
    graph = None
    for field, wire, start, payload, stop in _fields(f, 0, size):
        if field == onnx.ModelProto.GRAPH_FIELD_NUMBER:
            if wire != 2 or graph is not None:
                raise ValueError("Expected one ONNX graph")
            graph = payload, stop
        else:
            _append(model_bytes, f, start, stop)
    if graph is None:
        raise ValueError("Missing ONNX graph")

    spans, names = {}, set()
    for field, wire, start, payload, stop in _fields(f, *graph):
        if field == onnx.GraphProto.INITIALIZER_FIELD_NUMBER:
            if wire != 2:
                raise ValueError("Invalid ONNX initializer")
            tensor, raw = _initializer(f, payload, stop)
            name = tensor.name
            if (not name or name in names or tensor.external_data
                    or tensor.data_location != onnx.TensorProto.DEFAULT):
                raise ValueError("Expected unique named inline initializers")
            names.add(name)
            if name == "model.embed_tokens.weight" or name.endswith(".MatMul.weight"):
                shape = tuple(tensor.dims)
                if (tensor.data_type != onnx.TensorProto.FLOAT or len(shape) != 2 or min(shape) <= 0
                        or raw is None or raw[1] > _MAX_MATRIX or raw[1] != 4 * shape[0] * shape[1]
                        or tensor.HasField("segment") or tensor.float_data or tensor.int32_data
                        or tensor.int64_data or tensor.uint64_data or tensor.double_data or tensor.string_data):
                    raise ValueError(f"Expected a dense raw FP32 matrix: {name}")
                spans[name] = (shape, *raw)
                continue
        _append(graph_bytes, f, start, stop)
    if not spans:
        raise ValueError("No matching SmolLM2 matrices")
    model = onnx.ModelProto.FromString(bytes(model_bytes))
    model.graph.CopyFrom(onnx.GraphProto.FromString(bytes(graph_bytes)))
    return model, spans


def split_model(path):
    """Return ModelProto minus tables and name -> (ONNX shape, byte offset, byte count)."""
    path = Path(path)
    with path.open("rb") as f:
        source = _snapshot(os.fstat(f.fileno()))
        result = _split(f, source[-1])
        if _snapshot(os.fstat(f.fileno())) != source or _snapshot(path.stat()) != source:
            raise ValueError("ONNX file changed during indexing")
        return result


class _IndexedArchive:
    """Keep offsets and digests for verified records. Cache one decoded block."""

    def __init__(self, stream):
        self.stream = stream
        self.starts, self.records = [], []
        self.length = self.position = 0
        self.next_record = inline_pack._PREFIX.size
        self.cached, self.data = None, None

    def write(self, data):
        # restore calls the sink once per complete record, before reading ahead.
        end = self.stream.tell()
        if end <= self.next_record or len(self.records) >= 65536:
            raise ValueError("Invalid or oversized AIMON index")
        self.starts.append(self.length)
        self.records.append((self.next_record, end - self.next_record, len(data), sha256(data).digest()))
        self.length += len(data)
        self.next_record = end
        return len(data)

    def _block(self, i):
        if i != self.cached:
            pos, stored, count, checksum = self.records[i]
            self.stream.seek(pos)
            data = inline_pack._decode(self.stream.read(stored))
            if len(data) != count or sha256(data).digest() != checksum:
                raise ValueError("AIMON record changed after verification")
            self.cached, self.data = i, data
        return self.data

    def tell(self):
        return self.position

    def seek(self, offset):
        if not 0 <= offset <= self.length:
            raise ValueError("Invalid AIMON seek")
        self.position = offset

    def readinto(self, dest):
        target = memoryview(dest).cast("B")
        if len(target) > self.length - self.position:
            raise ValueError("Read outside the verified ONNX")
        written = 0
        while written < len(target):
            i = bisect_right(self.starts, self.position) - 1
            data = self._block(i)
            start = self.position - self.starts[i]
            n = min(len(data) - start, len(target) - written)
            target[written:written+n] = memoryview(data)[start:start+n]
            self.position += n
            written += n

    def read(self, n):
        if not 0 <= n <= _MAX_GRAPH:
            raise ValueError("Metadata read exceeds the compact ONNX limit")
        data = bytearray(n)
        self.readinto(data)
        return bytes(data)


def split_archive(archive_path, expected_sha256, sink):
    """Verify all bytes before emitting a single matrix to sink(name, fp32_array).

    The second pass reads only indexed blocks. Matrices arrive in initializer
    order and ONNX orientation. Discard partial results if the sink fails.
    """
    if not callable(sink):
        raise TypeError("Expected sink(name, matrix)")
    path = Path(archive_path)
    with path.open("rb") as stream:
        source = _snapshot(os.fstat(stream.fileno()))
        index = _IndexedArchive(stream)
        proof = inline_pack.restore(stream, index, expected_sha256=expected_sha256, max_bytes=_MAX_MODEL)
        if (proof["packed_bytes"] != source[-1] or proof["raw_bytes"] != index.length
                or proof["blocks"] != len(index.records) or not proof["exact"]):
            raise ValueError("Incomplete AIMON index")
        model, spans = _split(index, index.length)
        for name, (shape, offset, _) in spans.items():
            matrix = np.empty(shape, dtype="<f4")
            index.seek(offset)
            index.readinto(matrix)
            sink(name, matrix.astype(np.float32, copy=False))
            del matrix
        if _snapshot(os.fstat(stream.fileno())) != source or _snapshot(path.stat()) != source:
            raise ValueError("AIMON file changed during extraction")
    proof.update(matrices=len(spans), matrix_bytes=sum(s[2] for s in spans.values()),
                 max_matrix_bytes=max(s[2] for s in spans.values()), model_bytes=model.ByteSize())
    return model, proof
