"""Adapt the pinned SmolLM2 graph to caller-owned DirectML matrices.

The language-model head shares its table with the token lookup. Keep one
transposed copy, gather only the prompt columns, and reuse it at the head.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
import onnxruntime as ort

from tools.qwen4.compact_smol import split_model
from tools.qwen4.dense_hf import _snapshot
from tools.qwen4.probe_smol_generation import MODEL


TABLE = "model.embed_tokens.weight"
HEAD = TABLE + "_transposed"
MODES = ("bound", "half", "mlp", "projections")


@dataclass
class Layout:
    shape: tuple
    scale: np.ndarray | None


def pin(path):
    path = Path(path)
    snapshot = _snapshot(path.stat())
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if snapshot != _snapshot(path.stat()) or h.hexdigest() != MODEL:
        raise ValueError("Unexpected SmolLM2 file or SHA-256")
    return snapshot


def split_file(path, sink):
    """Stream original matrices into the caller, preserving ONNX storage order."""
    before = pin(path)
    model, spans = split_model(path)
    with path.open("rb") as f:
        for name, (shape, offset, length) in spans.items():
            f.seek(offset)
            a = np.fromfile(f, dtype="<f4", count=length // 4).reshape(shape)
            sink(name, a)
            del a
    if before != _snapshot(path.stat()) or pin(path) != before:
        raise ValueError("ONNX file changed during upload")
    return model, {"sha256": MODEL}


def payload(name, matrix, mode):
    if mode not in MODES or matrix.ndim != 2 or matrix.dtype != np.float32:
        raise ValueError("Expected FP32 matrix and a known layout")
    result = None
    if mode == "half" or (mode == "mlp" and ".mlp." in name) or (mode == "projections" and name != TABLE):
        from tools.qwen4.half_exact import encode
        result = encode(matrix)
    data, scale = (matrix, None) if result is None else result
    if scale is not None:
        scale = np.asarray(scale, dtype=np.float32)
        if scale.size == 1:
            scale = scale.reshape(())
        if (data.dtype != np.float16 or data.shape != matrix.shape or
                scale.shape not in ((), (1, data.shape[1]), (data.shape[0], 1))):
            raise ValueError("Invalid scaled FP16 result")
        # Check the emitted representation in bounded batches, including signed zeros.
        for start in range(0, len(matrix), 256):
            sl = slice(start, start + 256)
            factor = scale[sl] if scale.shape == (len(matrix), 1) else scale
            restored = data[sl].astype("f4") * factor
            if not np.array_equal(restored.view("u4"), matrix[sl].view("u4")):
                raise ValueError("Inexact weight reconstruction")
    return np.ascontiguousarray(data.T if name == TABLE else data), Layout(matrix.shape, scale)


def rewrite(model, layout, *, post=False, external=False):
    """Place explicit reconstruction before each use, retaining FP32 MatMul."""
    graph = model.graph
    if TABLE not in layout or len(layout[TABLE].shape) != 2:
        raise ValueError("Expected a rank-2 token table")
    nodes = []
    used = set()
    for name, spec in layout.items():
        dtype = T.FLOAT if spec.scale is None else T.FLOAT16
        shape = spec.shape[::-1] if name == TABLE else spec.shape
        if external:
            t = graph.initializer.add(name=name + ".resident", data_type=dtype, dims=shape,
                                      data_location=T.EXTERNAL)
            t.external_data.add(key="location", value="aim-resident.bin")
            t.external_data.add(key="length", value=str(int(np.prod(shape)) * (4 if dtype == T.FLOAT else 2)))
        else:
            graph.input.append(helper.make_tensor_value_info(name + ".resident", dtype, shape))
        if spec.scale is not None:
            scale = spec.scale.T if name == TABLE else spec.scale
            graph.initializer.append(numpy_helper.from_array(scale, name + ".scale"))

    def op(kind, inputs, out, **attrs):
        nodes.append(helper.make_node(kind, inputs, [out], name="aim/" + out, **attrs))
        return out

    def decode(name, data, factor, out):
        used.add(name)
        if layout[name].scale is None:
            return data
        val = op("Cast", [data], out + ".cast", to=T.FLOAT)
        return op("Mul", [val, factor], out)

    lookups = heads = transposes = 0
    for node in graph.node:
        if node.op_type == "Gather" and node.input and node.input[0] == TABLE:
            if (node.domain not in ("", "ai.onnx") or len(node.input) != 2 or len(node.output) != 1
                    or len(node.attribute) > 1 or any(a.name != "axis" or a.type != onnx.AttributeProto.INT
                                                     or a.i not in (0, -2) for a in node.attribute)):
                raise ValueError("Expected Gather on the vocabulary axis of the token table")
            lookups += 1
            ids, out = node.input[1], node.output[0]
            ports = [v.type.tensor_type for v in graph.input if v.name == ids]
            if (len(ports) != 1 or ports[0].elem_type not in (T.INT32, T.INT64)
                    or len(ports[0].shape.dim) != 2):
                raise ValueError("Expected rank-2 INT32 or INT64 token indices")
            col = op("Gather", [TABLE + ".resident", ids], TABLE + ".columns", axis=1)
            scale = layout[TABLE].scale
            factor = TABLE + ".scale"
            if scale is not None and scale.ndim:
                # The gathered table has shape [width, batch, sequence].
                if scale.shape[1] == 1:
                    factor = op("Gather", [factor, ids], TABLE + ".selected_scale", axis=1)
                else:
                    factor = TABLE + ".column_scale"
                    graph.initializer.append(numpy_helper.from_array(scale.reshape(-1, 1, 1), factor))
            rows = decode(TABLE, col, factor, TABLE + ".rows")
            op("Transpose", [rows], out, perm=[1, 2, 0])
            continue
        if node.op_type == "Transpose" and node.input and node.input[0] == TABLE:
            if (node.domain not in ("", "ai.onnx") or len(node.input) != 1 or list(node.output) != [HEAD]
                    or len(node.attribute) > 1 or any(a.name != "perm" or a.type != onnx.AttributeProto.INTS
                                                     or list(a.ints) != [1, 0] for a in node.attribute)):
                raise ValueError("Expected a transposed token table for the language-model head")
            transposes += 1
            continue
        if node.op_type == "MatMul":
            if (len(node.input) != 2 or len(node.output) != 1 or TABLE in node.input
                    or node.input[0] in layout or node.input[0] == HEAD):
                raise ValueError("Unexpected MatMul operand for a resident matrix")
            rhs = node.input[1]
            name = TABLE if rhs == HEAD else rhs
            if name in layout:
                if node.domain not in ("", "ai.onnx") or node.attribute:
                    raise ValueError("Expected a standard MatMul for resident weights")
                if rhs == HEAD:
                    heads += 1
                scale = layout[name].scale
                if scale is not None and name == TABLE:
                    scale = scale.T
                if post and scale is not None and (not scale.ndim or scale.shape[0] == 1):
                    used.add(name)
                    node.input[1] = op("Cast", [name + ".resident"], rhs + ".cast", to=T.FLOAT)
                    output = node.output[0]
                    node.output[0] = output + ".unscaled"
                    nodes.append(node)
                    op("Mul", [node.output[0], name + ".scale"], output)
                    continue
                node.input[1] = decode(name, name + ".resident", name + ".scale", rhs)
        if any(x in layout or x == HEAD for x in node.input) and node.op_type != "MatMul":
            raise ValueError("Unexpected use of a resident matrix")
        nodes.append(node)
    if used != set(layout) or (lookups, heads, transposes) != (1, 1, 1):
        raise ValueError("Unexpected SmolLM2 weight consumers")
    del graph.node[:]
    graph.node.extend(nodes)
    # Discard stale type hints for removed initializer values.
    kept = [v for v in graph.value_info if v.name not in layout and v.name != HEAD]
    del graph.value_info[:]
    graph.value_info.extend(kept)
    # This pinned export uses ORT's SimplifiedLayerNormalization in the
    # standard opset 14 namespace, where the ONNX checker has no schema.
    # Check topology on a copy with just that extension marked as custom.
    checked = onnx.ModelProto()
    checked.CopyFrom(model)
    for node in checked.graph.node:
        if node.op_type == "SimplifiedLayerNormalization" and not node.domain:
            node.domain = "com.microsoft"
    # In-memory external bindings have no file. Type-check them as inputs.
    for t in list(checked.graph.initializer):
        if t.data_location == T.EXTERNAL:
            checked.graph.input.append(helper.make_tensor_value_info(t.name, t.data_type, list(t.dims)))
            checked.graph.initializer.remove(t)
    onnx.checker.check_model(checked)
    return model


def build(path, mode, device, *, archive=None, external=False, post=False):
    if mode not in MODES:
        raise ValueError("Unknown residency mode")
    resident, layout = {}, {}
    total = packed = scaled = 0

    def upload(name, matrix):
        nonlocal total, packed, scaled
        data, spec = payload(name, matrix, mode)
        key = name + ".resident"
        if key in resident:
            raise ValueError("Duplicate resident weight")
        resident[key] = (ort.OrtValue.ortvalue_from_numpy(data) if external
                         else ort.OrtValue.ortvalue_from_numpy(data, "dml", device))
        layout[name] = spec
        total += matrix.nbytes
        packed += data.nbytes
        if spec.scale is not None:
            scaled += spec.scale.nbytes

    if archive:
        from tools.qwen4.compact_smol import split_archive
        model, proof = split_archive(archive, MODEL, upload)
    else:
        model, proof = split_file(path, upload)
    if len(layout) != 211 or total != 537919488:
        raise ValueError(f"Unexpected SmolLM2 weight coverage: {len(layout)} matrices, {total} bytes")
    blob = rewrite(model, layout, post=post, external=external).SerializeToString()
    return blob, resident, dict(matrix_count=len(layout), fp32_matrix_bytes=total,
                                resident_bytes=packed, scale_bytes=scaled, graph_bytes=len(blob),
                                compact_count=sum(x.scale is not None for x in layout.values()),
                                graph_sha256=sha256(blob).hexdigest(), source=proof)
