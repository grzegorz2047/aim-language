"""Profile the first SmolLM2 MLP on 16 independent one-token prompts.

Inputs come from the original attention and post-attention normalization.
The MLP runs the six original FP32 operations and exposes their outputs. The
BF16 high words are returned separately for comparison with another backend.
"""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, TensorProto as T
import onnxruntime as ort

from tools.qwen4 import probe_smol_generation as smol
from tools.qwen4.smol_bf16 import WIDTH, VOCAB


HIDDEN = 1536
_SAMPLES = 16
_INPUT = "/model/layers.0/post_attention_layernorm/output_0"
_WEIGHTS = tuple(f"model.layers.0.mlp.{role}_proj.MatMul.weight" for role in ("gate", "up", "down"))
_ATTN = tuple(f"model.layers.0.attn.{role}_proj.MatMul.weight" for role in "qkvo")
_KV = ("0.key", "0.value")
_STAGES = ("gate", "up", "sigmoid", "silu", "product", "down")


def _port(name, width):
    return helper.make_tensor_value_info(name, T.FLOAT, ["batch_size", "sequence_length", width])


def _graphs(blob):
    """Slice the validated mapped body, preserving names, opsets and MatMul orientation."""
    model = onnx.ModelProto.FromString(blob)
    g = model.graph
    cut = [i + 1 for i, n in enumerate(g.node) if _INPUT in n.output]
    if len(cut) != 1:
        raise ValueError("Missing or repeated first post-attention state")
    prefix = g.node[:cut[0]]
    mlp = g.node[cut[0]:cut[0]+6]
    if (len(mlp) != 6 or any(len(n.output) != 1 or not n.output[0] or n.domain or n.attribute for n in mlp)
            or [n.op_type for n in mlp] != ["MatMul", "MatMul", "Sigmoid", "Mul", "Mul", "MatMul"]):
        raise ValueError("Unexpected first MLP operations")
    names = [n.output[0] for n in mlp]
    gate, up, sigmoid, silu, product, _ = names
    expected = [[_INPUT, _WEIGHTS[0]], [_INPUT, _WEIGHTS[1]], [gate],
                [gate, sigmoid], [silu, up], [product, _WEIGHTS[2]]]
    if [list(n.input) for n in mlp] != expected or len(set(names)) != 6:
        raise ValueError("Unexpected first MLP connections")

    def part(nodes, tag, inputs, outputs, weights):
        needed = {x for n in nodes for x in n.input if x}
        produced = {x for n in nodes for x in n.output if x}
        tensors = [t for t in g.initializer if t.name in needed]
        externals = [t.name for t in tensors if t.data_location == T.EXTERNAL]
        if (sorted(externals) != sorted(weights) or not {p.name for p in outputs} <= produced
                or needed - produced - {p.name for p in inputs} - {t.name for t in tensors}):
            raise ValueError(f"Incomplete {tag} graph or external weights")
        hints = [v for v in g.value_info if v.name in produced - {p.name for p in outputs}]
        graph = helper.make_graph(nodes, tag, inputs, outputs, tensors, value_info=hints)
        return helper.make_model(graph, opset_imports=model.opset_import,
                                 ir_version=model.ir_version).SerializeToString()

    ports = {p.name: p for p in [*g.input, *g.output]}
    feed = ["inputs_embeds", "position_ids", "attention_mask", *("past_key_values." + n for n in _KV)]
    cache = ["present." + n for n in _KV]
    if any(n not in ports for n in feed + cache):
        raise ValueError("Missing first-layer input or KV port")
    state = _port(_INPUT, WIDTH)
    first = part(prefix, "attention", [ports[n] for n in feed], [state, *(ports[n] for n in cache)], _ATTN)
    stages = [_port(name, WIDTH if name == names[-1] else HIDDEN) for name in names]
    second = part(mlp, "mlp", [state], stages, _WEIGHTS)
    return first, second, [n.name for n in mlp if n.op_type == "MatMul"]


def _high_words(value, shape):
    a = value.numpy()
    if (a.shape != shape or a.dtype != np.float32 or not a.flags.c_contiguous
            or not np.isfinite(a).all() or np.any(a.view("u4") & 0xffff)):
        raise ValueError("Expected finite, exactly BF16-representable FP32 projection")
    return (a.view("u4") >> 16).astype("u2")


def _row(a, width):
    if (not isinstance(a, np.ndarray) or a.shape != (1, 1, width)
            or a.dtype != np.float32 or not np.isfinite(a).all()):
        raise ValueError("Invalid one-token FP32 vector")
    return a[0, 0]


def _prefix_step(session, embedding):
    binding = session.io_binding()
    binding.bind_cpu_input("inputs_embeds", embedding)
    binding.bind_cpu_input("attention_mask", np.ones((1, 1), "i8"))
    binding.bind_cpu_input("position_ids", np.zeros((1, 1), "i8"))
    binding.bind_output(_INPUT, "cpu")
    # Both ports must use the same allocation. Never reuse a previous token's KV.
    cache = [ort.OrtValue.ortvalue_from_numpy(np.zeros((1, 3, 1, 64), "f4"), "dml", 0) for _ in _KV]
    for name, value in zip(_KV, cache, strict=True):
        binding.bind_ortvalue_input("past_key_values." + name, value)
        binding.bind_ortvalue_output("present." + name, value)
    session.run_with_iobinding(binding)
    return _row(binding.get_outputs()[0].numpy(), WIDTH).copy()


def _profile(events, names=None):
    placement = smol._placement(events, _SAMPLES)
    if not placement["heavy_on_gpu"]:
        raise RuntimeError(f"Unverified DirectML execution: {placement['cpu_compute']}")
    if names is not None:
        runs = sorted((e["ts"], e["ts"] + e["dur"]) for e in events
                      if e.get("cat") == "Session" and e["name"] == "model_run")
        hits = [e for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")
                and e["args"].get("provider") == smol.gpu.PROVIDER and e["args"].get("op_name") == "MatMul"]
        if len(set(names)) != 3 or len(hits) != 3 * _SAMPLES:
            raise RuntimeError("Missing DirectML MLP MatMul dispatches")
        for i, (start, end) in enumerate(runs):
            found = [e["name"].removesuffix("_kernel_time") for e in hits
                     if start <= e["ts"] and e["ts"] + e["dur"] <= end]
            if start >= end or (i and runs[i-1][1] > start) or sorted(found) != sorted(names):
                raise RuntimeError(f"Expected gate, up and down MatMul on DirectML at sample {i}")
        placement.update(matmul_names=names, matmuls_per_step=[3] * len(runs))
    return placement


def reference(blob, matrices, table, ids, profile_directory):
    """Return inputs, concatenated outputs, packed weights and two placement summaries."""
    if (not isinstance(ids, list) or len(ids) != _SAMPLES
            or any(type(i) is not int or not 0 <= i < VOCAB for i in ids)):
        raise ValueError("Expected 16 valid token IDs")
    if (not isinstance(table, np.ndarray) or table.dtype != np.uint16 or table.shape != (WIDTH, VOCAB)
            or not table.flags.c_contiguous or any(n not in matrices for n in _ATTN + _WEIGHTS)):
        raise ValueError("Invalid SmolLM2 token table or missing weights")
    first, second, names = _graphs(blob)
    weights = tuple(_high_words(matrices[n], (HIDDEN, WIDTH) if n == _WEIGHTS[-1] else (WIDTH, HIDDEN))
                    for n in _WEIGHTS)
    embeddings = (table[:, ids].T.astype("u4") << 16).view("f4")
    if not np.isfinite(embeddings).all():
        raise ValueError("Nonfinite token embedding")
    inputs = np.empty((_SAMPLES, WIDTH), "f4")
    outputs = np.empty((_SAMPLES, HIDDEN * 5 + WIDTH), "f4")
    with smol.gpu._profile_directory(Path(profile_directory)) as tmp:
        session = smol._session(first, 0, tmp / "prefix", fp32=True,
                                external={n: matrices[n] for n in _ATTN})
        try:
            for i, x in enumerate(embeddings):
                inputs[i] = _prefix_step(session, x.reshape(1, 1, WIDTH))
        finally:
            trace = session.end_profiling()
            del session
        prefix = _profile(json.loads(Path(trace).read_text("utf8")))

        session = smol._session(second, 0, tmp / "mlp", fp32=True,
                                external={n: matrices[n] for n in _WEIGHTS})
        try:
            for i, x in enumerate(inputs):
                stages = session.run(None, {_INPUT: x.reshape(1, 1, WIDTH)})
                if len(stages) != 6:
                    raise ValueError("Expected all six MLP outputs")
                outputs[i] = np.concatenate([_row(y, HIDDEN if j < 5 else WIDTH)
                                             for j, y in enumerate(stages)])
        finally:
            trace = session.end_profiling()
            del session
        mlp = _profile(json.loads(Path(trace).read_text("utf8")), names)

    info = dict(provider=smol.gpu.PROVIDER, device=0, ort=ort.__version__, settings=smol._settings(0, True),
                ids=list(ids), sequence_length=1, fresh_kv=True, stages=list(_STAGES), prefix=prefix, mlp=mlp,
                inputs_sha256=sha256(inputs).hexdigest(), outputs_sha256=sha256(outputs).hexdigest(),
                weights_sha256=[sha256(w).hexdigest() for w in weights])
    return inputs, outputs, weights, info
