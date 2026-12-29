"""Find existing sharing and exact, reversible payload copies in an ONNX file.

Targets are dense initializers and tensor-valued Constants of the main graph.
The optional JSON plan reconstructs original bytes before execution. It never
rewires the graph, runs ONNX or assumes a runtime can share device buffers.
"""

import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from hashlib import sha256
import math
import os
from pathlib import Path
import sys

import numpy as np
from onnx import (AttributeProto as A, GraphProto as G, ModelProto as M, NodeProto as N,
                  TensorProto as T, ValueInfoProto, TensorAnnotation)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import aim_net_external25 as external
from tools.qwen4.atomic import write_report
from tools.qwen4.dense_hf import _fields, _metadata, _snapshot


_CHUNK = 1 << 20
_META = 1 << 20
_DATA = {"raw_data", "float_data", "double_data", "int32_data", "int64_data",
         "uint64_data", "string_data"}


@dataclass
class _Span:
    name: str
    dtype: int
    shape: tuple
    encoding: str
    offset: int
    length: int
    part: external.ExternalRange | None = None
    stamp: tuple | None = None
    digest: str = ""
    signature: tuple = ()

    @property
    def width(self):
        if self.encoding in ("raw_data", "float_data", "double_data"):
            return external._BITS[self.dtype] // 8
        return 0

    @property
    def key(self):
        # A packed protobuf integer list can share only its original encoding.
        return self.dtype, self.encoding if not self.width else "fixed"

    @property
    def matrix(self):
        return bool(self.width and len(self.shape) == 2 and min(self.shape) > 1)

    def record(self):
        return dict(name=self.name, data_type=self.dtype, shape=list(self.shape),
                    encoding=self.encoding, location=self.part.location if self.part else None,
                    offset=self.offset, length=self.length, sha256=self.digest,
                    transpose_supported=self.matrix)


def _initializer(f, start, end, path, *, output=None):
    # Keep packed floating-point payloads on disk too. A protobuf float round
    # trip through Python scalars can change a signaling NaN's payload bits.
    metadata = bytearray()
    data = None
    multiple = False
    for n, wire, tag, pos, stop in _fields(f, start, end):
        field = T.DESCRIPTOR.fields_by_number.get(n)
        if field is not None and field.name in _DATA:
            if data and (field.name != data[0] or field.name == "raw_data"):
                raise ValueError("Mixed or repeated initializer storage")
            multiple |= data is not None
            data = field.name, wire, pos, stop-pos
        else:
            if len(metadata) + stop - tag > _META:
                raise ValueError("Initializer metadata exceeds 1 MiB")
            metadata.extend(_metadata(f, tag, stop))
    t = T.FromString(bytes(metadata))
    if output is not None:
        t.name = output
    shape = tuple(t.dims)
    if (not t.name or len(t.name) > 4096 or t.HasField("segment")
            or len(shape) > 32 or any(d < 0 for d in shape)):
        raise ValueError("Invalid dense initializer metadata")
    if t.external_data or t.data_location != T.DEFAULT:
        if data:
            raise ValueError("Mixed inline and external tensor storage")
        part = external.external_range(t, model_path=path)
        return _Span(t.name, t.data_type, shape, "raw_data", part.offset, part.length, part)
    bits = external._BITS.get(t.data_type)
    if not bits or 0 in shape or multiple:
        return dict(name=t.name, reason="Unsupported type, empty or fragmented payload")
    if not data:
        raise ValueError(f"Missing initializer payload: {t.name}")
    encoding, wire, offset, length = data
    if wire != 2:
        return dict(name=t.name, reason="Unpacked protobuf scalar")
    count = math.prod(shape)
    if encoding == "raw_data" or encoding in ("float_data", "double_data"):
        if (encoding == "float_data" and t.data_type not in (T.FLOAT, T.COMPLEX64)
                or encoding == "double_data" and t.data_type not in (T.DOUBLE, T.COMPLEX128)
                or length != (count*bits + 7)//8):
            raise ValueError(f"Inconsistent initializer size or type: {t.name}")
    elif bits < 8:
        return dict(name=t.name, reason="Packed sub-byte values in typed lists")
    elif (t.data_type in (T.FLOAT, T.DOUBLE, T.COMPLEX64, T.COMPLEX128)
          or encoding != {T.INT64: "int64_data", T.UINT32: "uint64_data",
                          T.UINT64: "uint64_data"}.get(t.data_type, "int32_data")
          or not count <= length <= 10*count):
        raise ValueError(f"Invalid typed initializer: {t.name}")
    return _Span(t.name, t.data_type, shape, encoding, offset, length)


def _node(f, pos, stop):
    parts = list(_fields(f, pos, stop))
    fields = [(tag, last) for k, _, tag, _, last in parts if k in (1, 2, 3, 4, 7)]
    if sum(b-a for a, b in fields) > _META:
        raise ValueError("ONNX node metadata exceeds 1 MiB")
    node = N.FromString(b"".join(_metadata(f, a, b) for a, b in fields))
    value = None
    if node.domain in ("", "ai.onnx") and node.op_type in ("Transpose", "Gemm", "Constant"):
        if node.op_type != "Constant" and stop-pos > _META:
            raise ValueError("Transpose or Gemm metadata exceeds 1 MiB")
        for k, _, _, start, last in parts:
            if k != N.ATTRIBUTE_FIELD_NUMBER:
                continue
            if node.op_type != "Constant":
                node.attribute.add().ParseFromString(_metadata(f, start, last))
                continue
            attr = list(_fields(f, start, last))
            names = [_metadata(f, a, b) for n, _, _, a, b in attr if n == A.NAME_FIELD_NUMBER]
            if names == [b"value"]:
                spans = [(a, b) for n, w, _, a, b in attr if n == A.T_FIELD_NUMBER and w == 2]
                if len(spans) != 1 or len(node.output) != 1 or value is not None:
                    raise ValueError("Ambiguous tensor-valued Constant")
                value = spans[0]
    return node, value


def _index(f, path, size):
    tensors, skipped, nodes, names = [], [], [], set()
    protected, constants = {}, set()
    training = False
    node_bytes = 0

    def add(item):
        name = item.name if isinstance(item, _Span) else item["name"]
        if name in names:
            raise ValueError(f"Duplicate initializer name: {name}")
        names.add(name)
        (tensors if isinstance(item, _Span) else skipped).append(item)

    def walk(message, start, end, depth):
        nonlocal training, node_bytes
        if depth > 64:
            raise ValueError("ONNX nesting exceeds 64 levels")
        graphs = 0
        for n, wire, _, pos, stop in _fields(f, start, end):
            field = message.fields_by_number.get(n)
            if field is None or field.message_type is None:
                continue
            if wire != 2:
                raise ValueError("Invalid ONNX message")
            if depth == 0 and n == M.GRAPH_FIELD_NUMBER:
                graphs += 1
            if depth == 0 and n == M.TRAINING_INFO_FIELD_NUMBER:
                training = True
            main = depth == 1 and message == G.DESCRIPTOR
            if main and n == G.INITIALIZER_FIELD_NUMBER:
                add(_initializer(f, pos, stop, path))
            elif main and n in (G.INPUT_FIELD_NUMBER, G.OUTPUT_FIELD_NUMBER):
                protected[ValueInfoProto.FromString(_metadata(f, pos, stop)).name] = "graph port"
            elif main and n == G.QUANTIZATION_ANNOTATION_FIELD_NUMBER:
                ann = TensorAnnotation.FromString(_metadata(f, pos, stop))
                protected[ann.tensor_name] = "quantization annotation"
                for param in ann.quant_parameter_tensor_names:
                    protected[param.value] = "quantization parameter"
            elif field.message_type == T.DESCRIPTOR:
                # Uncounted tensors must not secretly occupy the same shard.
                for number, _, tag, _, last in _fields(f, pos, stop):
                    if number == T.EXTERNAL_DATA_FIELD_NUMBER or (
                            number == T.DATA_LOCATION_FIELD_NUMBER
                            and T.FromString(_metadata(f, tag, last)).data_location != T.DEFAULT):
                        raise ValueError("External data outside dense main-graph initializers")
            else:
                if main and n == G.NODE_FIELD_NUMBER:
                    node, value = _node(f, pos, stop)
                    node_bytes += node.ByteSize()
                    if node_bytes > 64 << 20:
                        raise ValueError("ONNX node index exceeds 64 MiB")
                    nodes.append(node)
                    if value is not None:
                        constants.add(node.output[0])
                        add(_initializer(f, *value, path, output=node.output[0]))
                walk(field.message_type, pos, stop, depth+1)
        if depth == 0 and graphs != 1:
            raise ValueError("Expected one ONNX graph")

    walk(M.DESCRIPTOR, 0, size, 0)
    if training:
        protected.update(dict.fromkeys(names, "training graph"))
    return sorted(tensors, key=lambda t: t.name), nodes, skipped, constants, protected


@contextmanager
def _open(model, span):
    source = (external._opened(model.name, span.part, external.MAX_RANGE_BYTES)
              if span.part else nullcontext(model))
    with source as f:
        stamp = _snapshot(os.fstat(f.fileno()))
        if span.stamp is not None and stamp != span.stamp:
            raise ValueError("Weight source changed between reads")
        span.stamp = stamp
        yield f
        if _snapshot(os.fstat(f.fileno())) != stamp:
            raise ValueError("Weight source changed during inspection")


def _read(f, offset, size):
    f.seek(offset)
    raw = f.read(size)
    if len(raw) != size:
        raise ValueError("Short ONNX payload read")
    return raw


def _fingerprint(model, span):
    digest = sha256()
    total = items = 0
    width = span.width
    varints = span.encoding in ("int32_data", "int64_data", "uint64_data")
    with _open(model, span) as f:
        for i in range(0, span.length, _CHUNK):
            raw = _read(f, span.offset+i, min(_CHUNK, span.length-i))
            digest.update(raw)
            if varints:
                items += int(np.count_nonzero(np.frombuffer(raw, "u1") < 128))
            if span.matrix:
                total += int(np.frombuffer(raw, "u1").sum(dtype="u8"))
        if varints and (items != math.prod(span.shape) or raw[-1] >= 128):
            raise ValueError(f"Invalid packed integer count: {span.name}")
        if span.matrix:
            # Cheap transpose-invariant filter only. Every hit is compared in full.
            span.signature = (total, _read(f, span.offset, width),
                              _read(f, span.offset+span.length-width, width))
    span.digest = digest.hexdigest()


def _tile(f, span, row, col, height, width):
    stride = span.shape[1]
    element = span.width
    dtype = f"V{element}"  # Opaque elements preserve signed zeros and NaN bits.
    offset = span.offset + (row*stride+col)*element
    if width == stride:
        return np.frombuffer(_read(f, offset, height*width*element), dtype).reshape(height, width)
    out = np.empty((height, width), dtype)
    for i in range(height):
        out[i] = np.frombuffer(_read(f, offset+i*stride*element, width*element), dtype)
    return out


def _equal(model, x, y, transpose=False):
    if transpose and x.shape[0] < x.shape[1]:
        x, y = y, x
    with _open(model, x) as a, _open(model, y) as b:
        if not transpose:
            for i in range(0, x.length, _CHUNK):
                n = min(_CHUNK, x.length-i)
                if _read(a, x.offset+i, n) != _read(b, y.offset+i, n):
                    return False
            return True
        rows, cols = x.shape
        limit = _CHUNK // x.width
        block = cols if cols <= math.isqrt(limit) else math.isqrt(limit)
        height = limit // block
        for r in range(0, rows, height):
            for c in range(0, cols, block):
                h, w = min(height, rows-r), min(block, cols-c)
                left = _tile(a, x, r, c, h, w)
                right = _tile(b, y, c, r, w, h)
                if left.T.tobytes() != right.tobytes():
                    return False
        return True


def _protect_quantization_and_views(nodes, protected):
    # Propagate exclusions backwards in ONNX topological order. A scalar scale or
    # a per-channel vector can reach a quantizer through a chain of views
    # even when matrix-orientation reporting below cannot describe that chain.
    views = {"Identity", "Transpose", "Reshape", "Squeeze", "Unsqueeze", "Flatten", "Cast"}
    for node in reversed(nodes):
        op = node.op_type.lower()
        if (any(k in op for k in ("quant", "qlinear", "nbits", "integer", "qgemm"))
                or op.startswith("qordered")
                or op in {"qattention", "qembedlayernormalization", "qmoe", "matmulfpq4"}):
            for value in node.input:
                if value:
                    protected.setdefault(value, "quantized operator")
        if (node.domain in ("", "ai.onnx") and node.op_type in views and node.input
                and node.input[0] and len(node.output) == 1 and node.output[0] in protected):
            # Only input 0 carries the value. Shape and axes are metadata.
            protected.setdefault(node.input[0], protected[node.output[0]])


def _usages(tensors, nodes, protected):
    _protect_quantization_and_views(nodes, protected)
    bases = {t.name: (t, False) for t in tensors}
    uses, views = defaultdict(list), defaultdict(list)
    for i, node in enumerate(nodes):
        standard = node.domain in ("", "ai.onnx")
        op = node.op_type
        attrs = {a.name: a for a in node.attribute}
        if len(attrs) != len(node.attribute):
            raise ValueError(f"Duplicate operator attribute at node {i}")
        for slot, name in enumerate(node.input):
            if name not in bases:
                continue
            tensor, flipped = bases[name]
            key = tensor.name
            use = dict(node=i, name=node.name, op=op, domain=node.domain, input=slot, value=name)
            if (standard and (op == "Identity" or op == "Transpose" and len(tensor.shape) == 2)
                    and len(node.input) == len(node.output) == 1):
                out = node.output[0]
                if not out or out in bases:
                    raise ValueError("Invalid or repeated tensor view")
                if op == "Transpose":
                    a = attrs.get("perm")
                    perm = list(a.ints) if a is not None else [1, 0]
                    if (a is not None and a.type != A.INTS) or perm not in ([0, 1], [1, 0]):
                        raise ValueError("Invalid rank-two Transpose permutation")
                    flipped ^= perm == [1, 0]
                    use["perm"] = perm
                bases[out] = tensor, flipped
                views[key].append(dict(use, output=out, transposed=flipped))
                continue
            if standard and op == "Gemm" and slot in (0, 1) and len(tensor.shape) == 2:
                flag = "transA" if slot == 0 else "transB"
                a = attrs.get(flag)
                if a is not None and (a.type != A.INT or a.i not in (0, 1)):
                    raise ValueError(f"Invalid Gemm {flag}")
                use[flag] = int(a.i) if a is not None else 0
                flipped ^= bool(use[flag])
            uses[key].append(dict(use, transposed=flipped))
    out = []
    for t in tensors:
        consumers = uses[t.name]
        if len(consumers) > 1 or views[t.name] or any(u["transposed"] for u in consumers):
            out.append(dict(name=t.name, shape=list(t.shape), bytes=t.length, consumers=consumers,
                            views=views[t.name], shared=len(consumers) > 1, avoidable_bytes=0))
    return out


def _storage(span):
    # st_ino can be zero on filesystems without stable file IDs.
    dev, ino = span.stamp[:2]
    return (dev, ino) if ino else os.path.normcase(span.part.location if span.part else "")


def _ranges(spans):
    ranges = defaultdict(list)
    for s in spans:
        ranges[_storage(s)].append((s.offset, s.offset+s.length))
    merged = defaultdict(list)
    for key, group in ranges.items():
        out = merged[key]
        for left, right in sorted(group):
            if not out or left > out[-1][1]:
                out.append([left, right])
            else:
                out[-1][1] = max(right, out[-1][1])
    return merged


def _union(spans):
    return sum(b-a for group in _ranges(spans).values() for a, b in group)


def _omissions(spans, retained):
    # Every retained interval lies wholly inside one merged source range.
    # Removing complete targets would corrupt the retained prefix of an alias.
    locations = {_storage(t): t.part.location if t.part else None for t in spans}
    keep = _ranges(retained)
    for key, group in _ranges(spans).items():
        j = 0
        for start, end in group:
            while j < len(keep[key]) and keep[key][j][0] < end:
                a, b = keep[key][j]
                if a > start:
                    yield dict(location=locations[key], offset=start, length=a-start)
                start = b
                j += 1
            if start < end:
                yield dict(location=locations[key], offset=start, length=end-start)


def _relations(model, spans, protected):
    # First collapse aliases and equal orientations, then match the remaining
    # matrices. A symmetric matrix therefore has a single deterministic meaning.
    aliases, duplicates, transposes = [], [], []
    storage, exact, opposite = {}, {}, {}
    distinct, retained = [], []
    for span in spans:
        if span.name in protected:
            distinct.append(span)
            continue
        physical = _storage(span), span.offset, span.length, span.key, span.shape
        other = storage.get(physical)
        if other is not None:
            if span.digest != other.digest:
                raise ValueError("Conflicting bytes for a single physical range")
            aliases.append(dict(source=other.name, target=span.name, bytes=span.length, avoidable_bytes=0))
            continue
        storage[physical] = span
        key = span.key, span.shape, span.length, span.digest
        other = exact.get(key)
        if other is None:
            exact[key] = span
            distinct.append(span)
        else:
            if not _equal(model, other, span):
                raise ValueError("Equal digests failed full payload comparison")
            duplicates.append(dict(source=other.name, target=span.name, bytes=span.length))

    for span in distinct:
        if span.name in protected or not span.matrix:
            retained.append(span)
            continue
        key = span.key, span.shape, span.signature
        other = opposite.get(key)
        for candidate in other or ():
            if _equal(model, candidate, span, transpose=True):
                transposes.append(dict(source=candidate.name, target=span.name, bytes=span.length))
                break
        else:
            opposite.setdefault((span.key, span.shape[::-1], span.signature), []).append(span)
            retained.append(span)
    return aliases, duplicates, transposes, _union(distinct), retained


def analyze(path, *, include_plan=True):
    """Return JSON-ready evidence. No model or shard is written or executed."""
    path = Path(path)
    source = _snapshot(external._plain(path))
    with path.open("rb") as model:
        if _snapshot(os.fstat(model.fileno())) != source:
            raise ValueError("ONNX model changed during opening")
        digest = sha256()
        while raw := model.read(_CHUNK):
            digest.update(raw)
        spans, nodes, skipped, constants, protected = _index(model, path, source[-1])
        reuse = _usages(spans, nodes, protected)
        shards = {}
        for span in spans:
            _fingerprint(model, span)
            if span.part:
                first = shards.setdefault(span.part.location, span)
                if first.stamp != span.stamp:
                    raise ValueError("ONNX shard changed during inspection")
        aliases, duplicates, transposes, distinct, survivors = _relations(model, spans, protected)
        for span in shards.values():
            with _open(model, span):
                pass
        if _snapshot(os.fstat(model.fileno())) != source or _snapshot(external._plain(path)) != source:
            raise ValueError("ONNX model changed during inspection")
    total = sum(t.length for t in spans)
    unique = _union(spans)
    retained = _union(survivors)
    report = dict(schema="aimonnx-sharing-v1", complete=True, optimization_accepted=False,
                  scope="Dense main-graph initializers and tensor-valued Constant nodes only. "
                        "payload_bytes counts logical references. Savings compare physical unions per file, "
                        "excluding headers, padding and plan costs. Transposes require fixed-width whole-byte "
                        "elements and two nontrivial axes. No execution, training, RAM or device memory claim.",
                  model_sha256=digest.hexdigest(), model_bytes=source[-1],
                  initializer_count=len(spans)+len(skipped)-len(constants), constant_count=len(constants),
                  analyzed_count=len(spans), payload_bytes=total, unique_payload_bytes=unique,
                  already_shared_bytes=total-unique, retained_payload_bytes=retained,
                  duplicate_savings_bytes=unique-distinct, transpose_savings_bytes=distinct-retained,
                  avoidable_bytes=unique-retained, reuse=reuse, storage_aliases=aliases,
                  duplicates=duplicates, transposes=transposes, skipped=skipped,
                  tensors=[dict(t.record(), kind="constant" if t.name in constants else "initializer",
                                excluded_from_plan=protected.get(t.name)) for t in spans])
    if include_plan:
        # A duplicate may depend on the result of a transposition.
        report["omit_ranges"] = list(_omissions(spans, survivors))
        if sum(r["length"] for r in report["omit_ranges"]) != report["avoidable_bytes"]:
            raise ValueError("Inconsistent storage plan")
        report["plan"] = [dict(operation=op, **row)
                          for op, group in (("transpose", transposes), ("copy", duplicates))
                          for row in group]
        report["plan_scope"] = ("Offline inference only. Omit only omit_ranges, where null location denotes "
                                "the model. Reconstruct in plan order at original offsets, verifying tensor "
                                "SHA-256 and final model SHA-256. No graph rewrite or tied updates.")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--no-plan", action="store_true")
    args = p.parse_args(argv)
    try:
        if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
            raise ValueError("Expected a new report in an existing directory")
        write_report(args.output, analyze(args.model, include_plan=not args.no_plan))
    except Exception as exc:
        print(f"ONNX sharing inspection failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
