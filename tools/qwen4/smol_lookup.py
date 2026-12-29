"""Alternative token lookups over SmolLM2's single FP32 [width, vocab] table.

nd reads (feature, token) pairs directly. flat uses a 1D view plus scalar
indices. Constant folding that view can duplicate the table in a runtime.
Neither file contains a second table. Measure provider placement separately.
"""

import argparse
from io import BytesIO
import os
from pathlib import Path
import sys

from google.protobuf.message import DecodeError
import numpy as np
import onnx
from onnx import helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4 import pack_smol_shared as shared
from tools.qwen4 import smol_resident as resident
from tools.qwen4.atomic import write_report
from tools.qwen4.dense_hf import _fields, _snapshot


MODES = ("nd", "flat")
_TABLE = resident.TABLE + ".resident"


def _lookup(graph, shape, mode):
    vocab, width = shape
    nodes = list(graph.node)
    matches = [i for i, n in enumerate(nodes)
               if n.op_type == "Gather" and n.input[0] == _TABLE]
    if len(matches) != 1 or matches[0] + 1 >= len(nodes):
        raise ValueError("Expected one shared-table lookup")
    i = matches[0]
    gather, transpose = nodes[i:i + 2]
    if (gather.domain or transpose.domain or transpose.op_type != "Transpose"
            or list(gather.output) != list(transpose.input)
            or {a.name: helper.get_attribute_value(a) for a in gather.attribute} != {"axis": 1}
            or {a.name: helper.get_attribute_value(a) for a in transpose.attribute} != {"perm": [1, 2, 0]}):
        raise ValueError("Unexpected shared-table lookup layout")
    ids, output = gather.input[1], transpose.output[0]
    ports = [p.type.tensor_type for p in graph.input if p.name == ids]
    if len(ports) != 1 or ports[0].elem_type != onnx.TensorProto.INT64 or len(ports[0].shape.dim) != 2:
        raise ValueError("Expected rank-2 INT64 input token IDs")

    ops = []
    prefix = "aim/lookup/"

    def const(name, values, dtype):
        key = prefix + name
        graph.initializer.append(numpy_helper.from_array(np.asarray(values, dtype=dtype), key))
        return key

    def op(kind, name, *inputs, final=False, **attrs):
        key = prefix + name
        out = output if final else key
        ops.append(helper.make_node(kind, inputs, [out], name=key, **attrs))
        return out

    if mode == "nd":
        # [B,S,1,1] and [W,1] broadcast to [B,S,W,2]. No reshape of W
        # and no arithmetic on IDs (including negative Gather indices).
        ids = op("Unsqueeze", "tokens", ids, const("axes", [2, 3], "<i8"))
        feature = const("feature", np.arange(width)[:, None], "<i8")
        pair = op("Where", "pair", const("is_token", [False, True], "?"), ids, feature)
        op("GatherND", "read", _TABLE, pair, final=True)
    elif mode == "flat":
        if width * vocab > 2**31:
            raise ValueError("Table exceeds INT32 index range")
        # A tiny axis-0 gather wraps legal negative IDs and retains the
        # original bounds check before adding the per-feature row offset.
        vocab_ids = const("vocab_ids", np.arange(vocab, dtype="<i4"), "<i4")
        normalized = op("Gather", "normalize", vocab_ids, ids, axis=0)
        cols = op("Unsqueeze", "tokens", normalized, const("axes", [2], "<i8"))
        index = op("Add", "index", cols, const("offsets", np.arange(width) * vocab, "<i4"))
        view = op("Reshape", "view", _TABLE, const("shape", [-1], "<i8"))
        op("Gather", "read", view, index, axis=0, final=True)
    else:
        raise ValueError("Unknown lookup mode")
    del graph.node[:]
    graph.node.extend(nodes[:i] + ops + nodes[i + 2:])


def _plan(model, spans, mode):
    # The shared writer appends a final graph field and omits the resident
    # initializer records from its prefix. Keep those exact record headers
    # and recompute the graph length after replacing just the lookup.
    prefix, headers = shared._plan(model, spans)
    tail = sum(len(headers[k]) + span[2] for k, span in spans.items())
    size = len(prefix) + tail
    field = onnx.ModelProto.GRAPH_FIELD_NUMBER
    graphs = [(tag, start, end) for n, wire, tag, start, end in _fields(BytesIO(prefix), 0, size)
              if n == field and wire == 2]
    if len(graphs) != 1 or graphs[0][2] != size:
        raise ValueError("Expected the shared writer's trailing graph field")
    tag, start, _ = graphs[0]
    graph = onnx.GraphProto.FromString(prefix[start:])
    _lookup(graph, spans[resident.TABLE][0], mode)
    data = graph.SerializeToString()
    return prefix[:tag] + shared._header(field, len(data) + tail) + data, headers


def pack(path, output, mode="nd"):
    """Build from the pinned original. Publish only after verifying FP32 bits."""
    if mode not in MODES:
        raise ValueError("Unknown lookup mode")
    path, output = Path(path), Path(output)
    shared._new(output)
    snapshot = resident.pin(path)
    model, spans = shared.split_model(path)
    prefix, headers = _plan(model, spans, mode)
    with shared._output_file(output) as out, path.open("rb") as src:
        if _snapshot(os.fstat(src.fileno())) != snapshot:
            raise ValueError("ONNX source changed before packing")
        shared._emit(src, out, spans, prefix, headers)
        size, digest = shared._verify(src, out, spans, prefix, headers)
        if _snapshot(os.fstat(src.fileno())) != snapshot or resident.pin(path) != snapshot:
            raise ValueError("ONNX source changed before publication")
    shape = spans[resident.TABLE][0]
    return dict(mode=mode, source_sha256=resident.MODEL, output_sha256=digest,
                source_bytes=snapshot[-1], output_bytes=size, matrix_count=len(spans),
                fp32_matrix_bytes=sum(s[2] for s in spans.values()),
                table_shape=list(shape), shared_table_shape=list(shape[::-1]),
                lookup_index_bytes_per_token=shape[1] * (16 if mode == "nd" else 4),
                table_reshape=mode == "flat", weights_exact=True, inference_tested=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--mode", choices=MODES, default="nd")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        shared._new(args.report)
        if args.report.resolve() == args.output.resolve():
            raise ValueError("Report and model paths must be distinct")
        result = pack(args.path, args.output, args.mode)
        try:
            write_report(args.report, result)
        except OSError as exc:
            raise OSError(f"Verified ONNX published at {args.output}, cannot publish report: {exc}") from exc
    except (DecodeError, onnx.checker.ValidationError, ValueError, OSError) as exc:
        print(f"Cannot pack SmolLM2 lookup: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
