"""Write a new inline FP32 SmolLM2 ONNX with a single transposed token table.

Re-read and check the weight bits before publication. This does not run the
model or establish equivalence of logits on any particular execution provider.
"""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from google.protobuf.message import DecodeError
import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aim_lang.weights.archive import _check_windows_output
from tools.qwen4 import smol_resident as resident
from tools.qwen4.atomic import write_report
from tools.qwen4.compact_smol import split_model
from tools.qwen4.dense_hf import _snapshot
from tools.qwen4.pack_inline_onnx import _new


_BLOCK = 4 << 20


@contextmanager
def _output_file(path):
    """Keep the original temporary directory entry until the final rename.

    exFAT can assign a different file ID on rename and finalize mtime on close.
    Compare file ID and size before publication, without a second staging move.
    """
    if os.name == "nt":
        _check_windows_output(path)
    f = NamedTemporaryFile(mode="w+b", dir=path.parent, prefix=".aim-smol-", suffix=".tmp", delete=False)
    staged = Path(f.name)
    owner = None
    try:
        with f:
            owner = os.fstat(f.fileno())
            yield f
            f.flush()
            size = os.fstat(f.fileno()).st_size
        _new(path)
        current = staged.lstat()
        if not os.path.samestat(owner, current) or current.st_size != size:
            raise ValueError("Staged ONNX changed before publication")
        if os.name == "nt":
            staged.rename(path)
        else:
            os.link(staged, path)
    finally:
        try:
            if owner is None or os.path.samestat(owner, staged.lstat()):
                staged.unlink()
        except FileNotFoundError:
            pass


def _varint(n):
    encoded = bytearray()
    while n >= 128:
        encoded.append((n & 127) | 128)
        n >>= 7
    encoded.append(n)
    return bytes(encoded)


def _header(field, size):
    return _varint((field << 3) | 2) + _varint(size)


def _plan(model, spans):
    """Serialize only metadata. Append the large initializers to GraphProto."""
    layout = {name: resident.Layout(shape, None) for name, (shape, _, _) in spans.items()}
    model = resident.rewrite(model, layout, external=True)
    tensors = model.graph.initializer
    first = len(tensors) - len(spans)
    if first < 0 or any(t.external_data or t.data_location for t in tensors[:first]):
        raise ValueError("Unexpected external initializers")
    headers = {}
    total = 0
    for tensor, (name, (shape, _, size)) in zip(tensors[first:], spans.items(), strict=True):
        expected = shape[::-1] if name == resident.TABLE else shape
        if (tensor.name != name + ".resident" or tensor.data_type != onnx.TensorProto.FLOAT
                or tensor.data_location != onnx.TensorProto.EXTERNAL or tuple(tensor.dims) != expected
                or size != 4 * expected[0] * expected[1]):
            raise ValueError(f"Unexpected resident tensor: {name}")
        inline = onnx.TensorProto(name=tensor.name, data_type=tensor.data_type, dims=expected)
        meta = inline.SerializeToString() + _header(onnx.TensorProto.RAW_DATA_FIELD_NUMBER, size)
        headers[name] = _header(onnx.GraphProto.INITIALIZER_FIELD_NUMBER, len(meta) + size) + meta
        total += len(headers[name]) + size
    del tensors[first:]
    graph = model.graph.SerializeToString()
    model.ClearField("graph")
    prefix = model.SerializeToString() + _header(onnx.ModelProto.GRAPH_FIELD_NUMBER, len(graph) + total)
    return prefix + graph, headers


def _read(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise ValueError("Truncated SmolLM2 data")
    return data


def _tiles(stream, size, transpose=None):
    """Yield (destination byte offset, data) for a copy or a tiled bit transpose."""
    if transpose is None:
        for i in range(0, size, _BLOCK):
            yield i, _read(stream, min(_BLOCK, size - i))
        return
    rows, cols = transpose
    stride = max(1, _BLOCK // (4 * cols))
    for start in range(0, rows, stride):
        n = min(stride, rows - start)
        raw = _read(stream, 4 * cols * n)
        tile = np.frombuffer(raw, "<u4").reshape(n, cols)
        for column, values in enumerate(tile.T):
            yield 4 * (column * rows + start), values.tobytes()


def _write(stream, data):
    if stream.write(data) != len(data):
        raise OSError("Incomplete ONNX write")


def _emit(src, out, spans, prefix, headers):
    _write(out, prefix)
    for name, (shape, offset, size) in spans.items():
        _write(out, headers[name])
        start = out.tell()
        src.seek(offset)
        transpose = shape if name == resident.TABLE else None
        for rel, data in _tiles(src, size, transpose):
            out.seek(start + rel)
            _write(out, data)
        out.seek(start + size)
    out.flush()


def _check_table(src, out, shape):
    # Read a stripe across output rows, so there are ~15k seeks instead of
    # 1.4M seeks into the wider dimension. Rebuild source rows in small batches.
    rows, cols = shape
    start = out.tell()
    stride = max(1, _BLOCK // (4 * cols))
    for i in range(0, rows, stride):
        n = min(stride, rows - i)
        restored = np.empty((n, cols), dtype="<u4")
        for j in range(cols):
            out.seek(start + 4 * (j * rows + i))
            restored[:, j] = np.frombuffer(_read(out, n * 4), dtype="<u4")
        if _read(src, restored.nbytes) != restored.tobytes():
            raise ValueError("FP32 weight mismatch: token table")
    out.seek(start + 4 * rows * cols)


def _verify(src, out, spans, prefix, headers):
    out.seek(0)
    if _read(out, len(prefix)) != prefix:
        raise ValueError("Graph metadata mismatch")
    for name, (shape, offset, size) in spans.items():
        header = headers[name]
        if _read(out, len(header)) != header:
            raise ValueError(f"Initializer metadata mismatch: {name}")
        # Reverse the actual output layout. Compare every word, including NaNs
        # and signed zeros, against its original position in the pinned file.
        src.seek(offset)
        if name == resident.TABLE:
            _check_table(src, out, shape)
            continue
        for _, data in _tiles(out, size):
            if _read(src, len(data)) != data:
                raise ValueError(f"FP32 weight mismatch: {name}")
    if out.read(1):
        raise ValueError("Unexpected trailing bytes")
    size = out.tell()
    out.seek(0)
    digest = sha256()
    for chunk in iter(lambda: out.read(_BLOCK), b""):
        digest.update(chunk)
    if out.tell() != size:
        raise ValueError("Output changed during verification")
    return size, digest.hexdigest()


def pack(path, output):
    """Publish a verified, self-contained FP32 ONNX at a new path."""
    path, output = Path(path), Path(output)
    _new(output)
    snapshot = resident.pin(path)
    model, spans = split_model(path)
    prefix, headers = _plan(model, spans)
    with _output_file(output) as out, path.open("rb") as src:
        if _snapshot(os.fstat(src.fileno())) != snapshot:
            raise ValueError("ONNX source changed before packing")
        _emit(src, out, spans, prefix, headers)
        size, digest = _verify(src, out, spans, prefix, headers)
        if _snapshot(os.fstat(src.fileno())) != snapshot or resident.pin(path) != snapshot:
            raise ValueError("ONNX source changed before publication")
    shape = spans[resident.TABLE][0]
    return dict(source_sha256=resident.MODEL, output_sha256=digest, source_bytes=snapshot[-1],
                output_bytes=size, matrix_count=len(spans), fp32_matrix_bytes=sum(s[2] for s in spans.values()),
                table_shape=list(shape), shared_table_shape=list(shape[::-1]), weights_exact=True,
                inference_tested=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        _new(args.report)
        if args.report.resolve() == args.output.resolve():
            raise ValueError("Report and model paths must be distinct")
        report = pack(args.path, args.output)
        try:
            write_report(args.report, report)
        except OSError as exc:
            raise OSError(f"Verified ONNX published at {args.output}, cannot publish report: {exc}") from exc
    except (DecodeError, onnx.checker.ValidationError, ValueError, OSError) as exc:
        print(f"Cannot pack SmolLM2: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
