"""Reattach a single FP32 token table to a verified mapped SmolLM2 body.

The projection OrtValues keep their mapped storage. The only new large
allocation is the high-word table expanded directly into its FP32 destination.
Keep the returned bindings alive through ORT session construction.
"""

from hashlib import sha256

import numpy as np
import onnx
from onnx import helper, TensorProto as T
import onnxruntime as ort

from tools.qwen4 import smol_body as body, smol_mapped


_TABLE = body.TABLE + ".resident"
_COLUMNS = body.TABLE + ".columns"


def _expand(table):
    if (not isinstance(table, np.ndarray) or table.dtype != np.uint16
            or table.shape != (body._WIDTH, body._VOCAB) or not table.flags.c_contiguous):
        raise ValueError("Invalid mapped token table")
    result = np.empty(table.shape, dtype=np.float32)
    np.left_shift(table, 16, dtype=np.uint32, out=result.view(np.uint32))
    for start in range(0, len(result), 16):
        if not np.isfinite(result[start:start + 16]).all():
            raise ValueError("Nonfinite mapped token table")
    return result


def _graph(blob, projections):
    model = onnx.ModelProto.FromString(blob)
    g = model.graph
    inputs = [p for p in g.input if p.name == "inputs_embeds"]
    outputs = [p for p in g.output if p.name == "hidden"]
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Missing or repeated SmolLM2 body port")
    for p in (*inputs, *outputs):
        spec = p.type.tensor_type
        if spec.elem_type != T.FLOAT or len(spec.shape.dim) != 3 or spec.shape.dim[-1].dim_value != body._WIDTH:
            raise ValueError("Unexpected SmolLM2 body port type or width")
    reserved = {"input_ids", "logits", _TABLE, _COLUMNS}
    used = {p.name for p in (*g.input, *g.output, *g.initializer, *g.value_info)}
    used.update(name for node in g.node for name in (*node.input, *node.output))
    if (reserved & used or {t.name for t in g.initializer if t.data_location == T.EXTERNAL} != projections.keys()
            or len(projections) != body._PROJECTIONS or not any("inputs_embeds" in n.input for n in g.node)
            or sum("hidden" in n.output for n in g.node) != 1):
        raise ValueError("Inconsistent mapped graph or projection bindings")

    # Preserve the original ordering, batch and sequence dimension symbols.
    inputs[0].name = "input_ids"
    inputs[0].type.tensor_type.elem_type = T.INT64
    del inputs[0].type.tensor_type.shape.dim[-1]
    outputs[0].name = "logits"
    outputs[0].type.tensor_type.shape.dim[-1].dim_value = body._VOCAB
    tensor = g.initializer.add(name=_TABLE, data_type=T.FLOAT, dims=[body._WIDTH, body._VOCAB],
                               data_location=T.EXTERNAL)
    tensor.external_data.add(key="location", value="aim-body.bin")
    tensor.external_data.add(key="length", value=str(4 * body._WIDTH * body._VOCAB))
    g.node.insert(0, helper.make_node("Gather", [_TABLE, "input_ids"], [_COLUMNS],
                                      name="aim/" + _COLUMNS, axis=1))
    g.node.insert(1, helper.make_node("Transpose", [_COLUMNS], ["inputs_embeds"],
                                      name="aim/inputs_embeds", perm=[1, 2, 0]))
    g.node.append(helper.make_node("MatMul", ["hidden", _TABLE], ["logits"], name="aim/lm_head/MatMul"))
    return model.SerializeToString()


def build(path, digest):
    """Return ONNX bytes, external CPU OrtValues and a JSON-serializable layout."""
    original, matrices, table, image = smol_mapped.load(path, digest)
    blob = _graph(original, matrices)
    expanded = _expand(table)
    value = ort.OrtValue.ortvalue_from_numpy(expanded)
    if value.data_ptr() != expanded.ctypes.data:
        raise RuntimeError("ORT did not retain the restored FP32 token table")
    bindings = {**matrices, _TABLE: value}
    total = image["external_bytes"] + expanded.nbytes
    if total != image["fp32_matrix_bytes"]:
        raise ValueError("Inconsistent FP32 weight coverage")
    layout = dict(image=image, source=image["source"], mapped=image["mapped"],
                  matrix_count=len(bindings), external_count=len(bindings), external_bytes=total,
                  fp32_matrix_bytes=total, resident_bytes=total, compact_count=0, scale_bytes=0,
                  table_shape=list(expanded.shape), table_bytes=expanded.nbytes,
                  table_sha256=sha256(expanded).hexdigest(),
                  graph_bytes=len(blob), graph_sha256=sha256(blob).hexdigest())
    return blob, bindings, layout
