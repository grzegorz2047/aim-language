"""Pinned SmolLM2 transformer with external FP32 projections and a separate high-16 table."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, TensorProto as T
import onnxruntime as ort

from tools.qwen4 import compact_smol, smol_resident
from tools.qwen4.smol_resident import HEAD, MODEL, TABLE


_WIDTH = 576
_VOCAB = 49152
_PROJECTIONS = 210
_TOTAL = 537919488


def _high16(matrix):
    if matrix.shape != (_VOCAB, _WIDTH) or matrix.dtype != np.float32 or not matrix.flags.c_contiguous:
        raise ValueError("Unexpected token table layout")
    table = np.empty((_WIDTH, _VOCAB), dtype=np.uint16)
    for i in range(0, _VOCAB, 512):
        part = matrix[i:i + 512]
        bits = part.view(np.uint32)
        if not np.isfinite(part).all() or np.any(bits & 0xffff):
            raise ValueError("Token table requires finite FP32 with zero low 16 bits")
        table[:, i:i + len(part)] = (bits >> 16).T
    return table


def _rewrite(model, shapes):
    g = model.graph
    lookup = [n for n in g.node if n.op_type == "Gather" and list(n.input) == [TABLE, "input_ids"]]
    transpose = [n for n in g.node if n.op_type == "Transpose" and list(n.input) == [TABLE]
                 and list(n.output) == [HEAD]]
    head = [n for n in g.node if n.op_type == "MatMul" and len(n.input) == 2 and n.input[1] == HEAD
            and list(n.output) == ["logits"]]
    if len(lookup) != 1 or len(transpose) != 1 or len(head) != 1 or len(lookup[0].output) != 1:
        raise ValueError("Unexpected token lookup, transpose or language-model head")
    if (any(n.domain not in ("", "ai.onnx") for n in (lookup[0], transpose[0], head[0]))
            or any(attr.name == "axis" and attr.i != 0 for attr in lookup[0].attribute)
            or any(attr.name == "perm" and list(attr.ints) != [1, 0] for attr in transpose[0].attribute)):
        raise ValueError("Unexpected token table orientation")
    embedding, hidden = lookup[0].output[0], head[0].input[0]
    inputs = [p for p in g.input if p.name == "input_ids"]
    outputs = [p for p in g.output if p.name == "logits"]
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Missing token or logits port")
    dims = ["batch_size", "sequence_length", _WIDTH]
    inputs[0].CopyFrom(helper.make_tensor_value_info("inputs_embeds", T.FLOAT, dims))
    outputs[0].CopyFrom(helper.make_tensor_value_info("hidden", T.FLOAT, dims))
    for node in (lookup[0], transpose[0], head[0]):
        g.node.remove(node)
    used = set()
    renames = {embedding: "inputs_embeds", hidden: "hidden"}
    for node in g.node:
        for i, name in enumerate(node.input):
            if name in (TABLE, HEAD, "input_ids", "logits"):
                raise ValueError("Unexpected use of the token table or removed port")
            if name in shapes:
                if node.op_type != "MatMul" or i != 1:
                    raise ValueError("Unexpected projection consumer")
                used.add(name)
            if name in renames:
                node.input[i] = renames[name]
        for i, name in enumerate(node.output):
            if name == hidden:
                node.output[i] = "hidden"
    if used != shapes.keys():
        raise ValueError("Unused projection")
    removed = {TABLE, HEAD, embedding, hidden, "input_ids", "logits", *shapes}
    keep = [v for v in g.value_info if v.name not in removed]
    del g.value_info[:]
    g.value_info.extend(keep)

    # Check topology with in-memory bindings as typed inputs, as in smol_resident.
    checked = onnx.ModelProto()
    checked.CopyFrom(model)
    for node in checked.graph.node:
        if node.op_type == "SimplifiedLayerNormalization" and not node.domain:
            node.domain = "com.microsoft"
    for name, shape in shapes.items():
        checked.graph.input.append(helper.make_tensor_value_info(name, T.FLOAT, shape))
        tensor = g.initializer.add(name=name, dims=shape, data_type=T.FLOAT, data_location=T.EXTERNAL)
        tensor.external_data.add(key="location", value="aim-body.bin")
        tensor.external_data.add(key="length", value=str(4 * shape[0] * shape[1]))
    onnx.checker.check_model(checked)
    return model.SerializeToString()


def build(path, *, archive=None):
    """Return ONNX bytes, CPU OrtValues, transposed high words and storage metadata."""
    matrices, shapes = {}, {}
    table = None
    total = 0

    def upload(name, matrix):
        nonlocal table, total
        if matrix.ndim != 2 or matrix.dtype != np.float32 or not matrix.flags.c_contiguous:
            raise ValueError("Expected contiguous FP32 matrices")
        total += matrix.nbytes
        if name == TABLE:
            if table is not None:
                raise ValueError("Duplicate token table")
            table = _high16(matrix)
        else:
            if name in matrices or not name.endswith(".MatMul.weight"):
                raise ValueError("Duplicate or unknown SmolLM2 projection")
            shapes[name] = matrix.shape
            matrices[name] = ort.OrtValue.ortvalue_from_numpy(matrix)

    if archive is None:
        model, proof = smol_resident.split_file(Path(path), upload)
    else:
        model, proof = compact_smol.split_archive(archive, MODEL, upload)
    if table is None or total != _TOTAL or len(matrices) != _PROJECTIONS:
        raise ValueError("Unexpected SmolLM2 weight coverage")
    blob = _rewrite(model, shapes)
    external = total - 2 * table.nbytes
    layout = dict(matrix_count=len(matrices) + 1, fp32_matrix_bytes=total, external_count=len(matrices),
                  external_bytes=external, table_bytes=table.nbytes, table_fp32_bytes=2 * table.nbytes,
                  table_shape=list(table.shape), table_sha256=sha256(table).hexdigest(),
                  resident_bytes=external + table.nbytes, scale_bytes=0, compact_count=1,
                  graph_bytes=len(blob), graph_sha256=sha256(blob).hexdigest(), source=proof)
    return blob, matrices, table, layout
