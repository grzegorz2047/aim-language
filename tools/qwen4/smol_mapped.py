"""Build an immutable, externally pinned session image of the SmolLM2 body.

AIMMAP v1 stores canonical layout JSON and the small ONNX body, followed by
page-aligned little-endian FP32 projections in external-initializer order and
the transposed high words of the tied table. Offsets are implicit. Keep the
file immutable while in use. The returned CPU OrtValues must only be read.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
import sys
import weakref

from google.protobuf.message import DecodeError
import numpy as np
import onnx
from onnx import TensorProto as T
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.bench_onnx_gpu25 import _require_inline
from tools.qwen4 import smol_body as body
from tools.qwen4.atomic import write_report
from tools.qwen4.dense_hf import _snapshot
from tools.qwen4.pack_smol_shared import _new, _output_file


_MAGIC = b"AIMMAP1\n"
_HEADER = struct.Struct("<8sII")
_ALIGN = 4096
_MAX_META = 64 << 10
_MAX_GRAPH = 16 << 20


def _json(obj):
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    except RecursionError as exc:
        raise ValueError("Mapped metadata nested too deeply") from exc


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def _shapes(blob):
    """Treat only the body's own projection placeholders as external tensors."""
    try:
        model = onnx.ModelProto.FromString(blob)
    except DecodeError as exc:
        raise ValueError("Invalid mapped ONNX graph") from exc
    g = model.graph
    shapes = {}
    seen = set()
    for t in g.initializer:
        # Some protobuf backends return bytes for malformed proto2 strings.
        if not isinstance(t.name, str):
            raise ValueError("Invalid UTF-8 in mapped initializer name")
        if not t.name or t.name in seen:
            raise ValueError("Missing or repeated initializer name")
        seen.add(t.name)
        if t.data_location != T.EXTERNAL:
            continue
        shape = tuple(t.dims)
        if not t.name.endswith(".MatMul.weight") or len(shape) != 2 or min(shape) <= 0:
            raise ValueError("Invalid projection name or shape")
        expected = T(name=t.name, data_type=T.FLOAT, dims=shape, data_location=T.EXTERNAL)
        expected.external_data.add(key="location", value="aim-body.bin")
        expected.external_data.add(key="length", value=str(4 * shape[0] * shape[1]))
        if t != expected:
            raise ValueError("Invalid projection type or external data")
        shapes[t.name] = shape
        t.ClearField("data_location")
        t.ClearField("external_data")
    _require_inline(model)  # No other external data, even inside attributes.
    used = set()
    for node in g.node:
        for i, name in enumerate(node.input):
            if name in shapes:
                if node.op_type != "MatMul" or node.domain not in ("", "ai.onnx") or i != 1:
                    raise ValueError("Unexpected projection consumer")
                used.add(name)
    total = sum(4 * r * c for r, c in shapes.values()) + 4 * body._WIDTH * body._VOCAB
    if len(shapes) != body._PROJECTIONS or total != body._TOTAL or used != shapes.keys():
        raise ValueError("Invalid projection coverage")
    for ports, name in ((g.input, "inputs_embeds"), (g.output, "hidden")):
        types = [p.type.tensor_type for p in ports if p.name == name]
        if (len(types) != 1 or types[0].elem_type != T.FLOAT or len(types[0].shape.dim) != 3
                or types[0].shape.dim[-1].dim_value != body._WIDTH):
            raise ValueError(f"Unexpected body port {name}")
    return shapes


def _layout(meta, blob, table, shapes):
    try:
        layout = json.loads(meta)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid mapped metadata") from exc
    source = layout.get("source") if isinstance(layout, dict) else None
    if not isinstance(source, dict) or source.get("sha256") != body.MODEL:
        raise ValueError("Unexpected original model SHA-256")
    if len(source) != 1:
        counts = {"raw_bytes", "packed_bytes", "blocks", "matrices", "matrix_bytes",
                  "max_matrix_bytes", "model_bytes"}
        keys = counts | {"sha256", "archive_sha256", "restored_sha256", "exact"}
        if (set(source) != keys or source["exact"] is not True or not _digest(source["archive_sha256"])
                or source["restored_sha256"] != body.MODEL
                or any(type(source[k]) is not int or source[k] <= 0 for k in counts)
                or source["matrix_bytes"] != body._TOTAL or source["matrices"] != len(shapes) + 1
                or source["raw_bytes"] < body._TOTAL or source["blocks"] > 65536
                or source["max_matrix_bytes"] != max(2 * table.nbytes, *(4*r*c for r, c in shapes.values()))):
            raise ValueError("Invalid AIMON source proof")
    external = body._TOTAL - 2 * table.nbytes
    expected = dict(matrix_count=len(shapes) + 1, fp32_matrix_bytes=body._TOTAL, external_count=len(shapes),
                    external_bytes=external, table_bytes=table.nbytes, table_fp32_bytes=2 * table.nbytes,
                    table_shape=list(table.shape), table_sha256=sha256(table).hexdigest(),
                    resident_bytes=external + table.nbytes, scale_bytes=0, compact_count=1,
                    graph_bytes=len(blob), graph_sha256=sha256(blob).hexdigest(), source=source)
    if _json(expected) != meta:
        raise ValueError("Inconsistent mapped metadata, table or graph")
    return expected


def _ranges(shapes, cursor):
    for name, shape in (*shapes.items(), (body.TABLE, (body._WIDTH, body._VOCAB))):
        dtype = np.dtype("<u2" if name == body.TABLE else "<f4")
        start = (cursor + _ALIGN - 1) & -_ALIGN
        end = start + shape[0] * shape[1] * dtype.itemsize
        yield name, shape, dtype, start, end
        cursor = end


def _report(layout, digest, size, prefix):
    payload = layout["resident_bytes"]
    layout["mapped"] = dict(sha256=digest, bytes=size, alignment=_ALIGN,
                            payload_bytes=payload, padding_bytes=size-prefix-payload)
    return layout


def pack(path, output, *, archive=None):
    """Build once from the pinned original or its verified AIMON archive."""
    output = Path(output)
    _new(output)
    blob, matrices, table, layout = body.build(path, archive=archive)
    meta = _json(layout)
    if not 0 < len(meta) <= _MAX_META or not 0 < len(blob) <= _MAX_GRAPH:
        raise ValueError("Oversized metadata or graph")
    shapes = _shapes(blob)
    if shapes.keys() != matrices.keys():
        raise ValueError("Projection names differ from the graph")
    layout = _layout(meta, blob, table, shapes)
    digest = sha256()
    with _output_file(output) as out:
        def emit(data):
            view = memoryview(data).cast("B")
            if out.write(view) != len(view):
                raise OSError("Incomplete mapped model write")
            digest.update(view)

        emit(_HEADER.pack(_MAGIC, len(meta), len(blob)))
        emit(meta)
        emit(blob)
        prefix = out.tell()
        for name, shape, dtype, start, _ in _ranges(shapes, prefix):
            a = table if name == body.TABLE else matrices[name].numpy()
            if a.shape != shape or a.dtype != dtype or not a.flags.c_contiguous:
                raise ValueError("Unexpected array layout")
            emit(bytes(start - out.tell()))
            emit(a)
        size = out.tell()
        out.flush()
        os.fsync(out.fileno())
        out.seek(0)
        check = sha256()
        for chunk in iter(lambda: out.read(1 << 20), b""):
            check.update(chunk)
        if out.tell() != size or check.digest() != digest.digest():
            raise ValueError("Mapped model readback mismatch")
    return _report(layout, digest.hexdigest(), size, prefix)


class _Projection(ort.OrtValue):
    """Keep the original map alive even for a standalone .numpy() view.

    ORT's ordinary numpy() returns an apparently writable array backed by a
    C++ capsule, which does not retain the Python owner of mapped memory.
    """

    def __init__(self, view):
        value = ort.OrtValue.ortvalue_from_numpy(view)
        if value.data_ptr() != view.ctypes.data:
            raise RuntimeError("ORT did not retain the mapped projection")
        super().__init__(value._get_c_value(), view)
        self._view = view

    def numpy(self):
        return self._view.view()

    def update_inplace(self, data):
        raise ValueError("Mapped projections are read-only")

    def __dlpack__(self, *args, **kwargs):
        raise BufferError("Cannot export a mutable alias of a mapped projection")


def _read_only_handle(path, flags):
    """Windows open() callback. Deny concurrent writers and deletion by handle."""
    import ctypes as c
    from ctypes import wintypes as w
    import msvcrt

    kernel = c.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, c.c_void_p, w.DWORD, w.DWORD, w.HANDLE]
    create.restype = w.HANDLE
    # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL.
    handle = create(path, 0x80000000, 1, None, 3, 0x80, None)
    if handle == c.c_void_p(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        kernel.CloseHandle(w.HANDLE(handle))
        raise


def load(path, expected_sha256):
    """Return body.build's tuple. Each OrtValue keeps its own read-only view alive."""
    if not _digest(expected_sha256):
        raise ValueError("Expected an independent lowercase SHA-256")
    path = Path(path)
    f = open(path, "rb", opener=_read_only_handle if os.name == "nt" else None)
    try:
        snapshot = _snapshot(os.fstat(f.fileno()))
        size = snapshot[-1]
        payload = body._TOTAL - 2 * body._WIDTH * body._VOCAB
        max_size = _HEADER.size + _MAX_META + _MAX_GRAPH + (body._PROJECTIONS + 1) * _ALIGN + payload
        if not _HEADER.size + payload < size <= max_size:
            raise ValueError("Unexpected mapped file size")
        raw = np.memmap(f, mode="r", dtype="u1", shape=(size,))
        if sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("Mapped model SHA-256 mismatch")
        magic, meta_size, graph_size = _HEADER.unpack_from(raw)
        split = _HEADER.size + meta_size
        prefix = split + graph_size
        if (magic != _MAGIC or not 0 < meta_size <= _MAX_META or not 0 < graph_size <= _MAX_GRAPH
                or prefix + payload > size):
            raise ValueError("Invalid mapped model header")
        meta, blob = raw[_HEADER.size:split].tobytes(), raw[split:prefix].tobytes()
        shapes = _shapes(blob)
        views = {}
        cursor = prefix
        for name, shape, dtype, start, end in _ranges(shapes, prefix):
            if end > size or raw[cursor:start].any():
                raise ValueError("Truncated matrix or nonzero alignment padding")
            views[name] = raw[start:end].view(dtype).reshape(shape)
            cursor = end
        if cursor != size:
            raise ValueError("Trailing mapped model bytes")
        table = views.pop(body.TABLE)
        layout = _layout(meta, blob, table, shapes)
        if snapshot != _snapshot(os.fstat(f.fileno())) or snapshot != _snapshot(path.stat()):
            raise ValueError("Mapped model changed during verification")

        matrices = {name: _Projection(a) for name, a in views.items()}
        if os.name == "nt":
            # Keep the protected file descriptor, not just the mapped section.
            # Every OrtValue retains a view backed by this same mmap object.
            weakref.finalize(raw.base, f.close)
            f = None
    finally:
        if f is not None:
            f.close()
    return blob, matrices, table, _report(layout, expected_sha256, size, prefix)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="Pinned ONNX path (unused with --archive)")
    p.add_argument("--archive", type=Path, help="Verified AIMON source in place of the ONNX")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        _new(args.report)
        if args.report.resolve() == args.output.resolve():
            raise ValueError("Report and mapped model must be distinct")
        report = pack(args.path, args.output, archive=args.archive)
    except (OSError, ValueError, RecursionError, DecodeError, onnx.checker.ValidationError) as exc:
        print(f"Cannot prepare SmolLM2 image: {exc}", file=sys.stderr)
        return 2
    try:
        write_report(args.report, report)
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        print(f"Verified image published at {args.output}\nSHA-256 {report['mapped']['sha256']}\n"
              f"Cannot publish report {args.report}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
