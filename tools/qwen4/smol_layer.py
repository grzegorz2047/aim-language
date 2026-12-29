"""One SmolLM2 block, ending at the residual output of the next fused norm.

For a fixed prefix length, every call replaces the same final KV slot. A
diagnostic call additionally copies every stage and both complete caches.
The ordinary call returns only the final 576-component residual to the CPU.
"""

from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
import onnxruntime as ort

from tools.qwen4 import probe_smol_generation as smol
from tools.qwen4 import probe_smol_context
from tools.qwen4 import smol_mlp as mlp


WIDTH, HIDDEN, VOCAB = mlp.WIDTH, mlp.HIDDEN, mlp.VOCAB
MAX_CAPACITY = 8192
STAGES = ("norm", "q", "k", "v", "q_rot", "k_rot", "gqa", "o", "residual", "post_norm",
          "gate", "up", "sigmoid", "silu", "product", "down", "next_norm", "hidden")
WIDTHS = (WIDTH, WIDTH, 192, 192, WIDTH, 192, WIDTH, WIDTH, WIDTH, WIDTH,
          HIDDEN, HIDDEN, HIDDEN, HIDDEN, HIDDEN, WIDTH, WIDTH, WIDTH)
OUT = sum(WIDTHS)
_PROJECTIONS = mlp._ATTN + mlp._WEIGHTS
_SHAPES = ((WIDTH, WIDTH), (WIDTH, 192), (WIDTH, 192), (WIDTH, WIDTH),
           (WIDTH, HIDDEN), (WIDTH, HIDDEN), (HIDDEN, WIDTH))
_CONSTANTS = ("model.layers.0.input_layernorm.weight", "model.layers.0.post_attention_layernorm.weight",
              "model.layers.1.input_layernorm.weight", "cos_cache", "sin_cache")
_PAST = ("past_key_values.0.key", "past_key_values.0.value")
_PRESENT = ("present.0.key", "present.0.value")
_PORTS = ("inputs_embeds", "position_ids", "attention_mask", *_PAST)
_OPS = ("Shape", "ReduceSum", "Gather", "SimplifiedLayerNormalization", "Sub", "Cast",
        "MatMul", "MatMul", "MatMul", "Cast", "RotaryEmbedding", "RotaryEmbedding",
        "GroupQueryAttention", "MatMul", "SkipSimplifiedLayerNormalization",
        "MatMul", "MatMul", "Sigmoid", "Mul", "Mul", "MatMul", "SkipSimplifiedLayerNormalization")


def _topology(nodes):
    if (tuple(n.op_type for n in nodes) != _OPS or any(not n.output or not n.output[0] for n in nodes)
            or any(len(nodes[i].output) != 4 or not nodes[i].output[3] for i in (14, 21))
            or list(nodes[12].output[1:]) != list(_PRESENT)
            or len(nodes[1].input) != 2 or len(nodes[2].input) != 2):
        raise ValueError("Unexpected SmolLM2 block structure")
    out = [n.output[0] for n in nodes]
    q, k, v, o, gate, up, down = _PROJECTIONS
    norm, post, next_norm, cos, sin = _CONSTANTS
    residual = nodes[14].output[3]
    axes, scalar = nodes[1].input[1], nodes[2].input[1]
    expected = [
        ["attention_mask"], ["attention_mask", axes], [out[0], scalar], ["inputs_embeds", norm],
        [out[1], axes], [out[2]], [out[3], q], [out[3], k], [out[3], v], [out[4]],
        [out[6], "position_ids", cos, sin], [out[7], "position_ids", cos, sin],
        [out[10], out[11], out[8], *_PAST, out[9], out[5], "", ""], [out[12], o],
        ["inputs_embeds", out[13], post], [out[14], gate], [out[14], up], [out[15]],
        [out[15], out[17]], [out[18], out[16]], [out[19], down], [residual, out[20], next_norm],
    ]
    if [list(n.input) for n in nodes] != expected:
        raise ValueError("Unexpected SmolLM2 block connections")
    for i, n in enumerate(nodes):
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        if i in (3, 14, 21) and (attrs.get("epsilon") != float(np.float32(1e-5))
                                 or attrs.get("axis", -1) != -1 or attrs.get("stash_type", T.FLOAT) != T.FLOAT):
            raise ValueError("Unexpected normalization")
        if i in (10, 11) and any(attrs.get(key, 0) for key in ("interleaved", "rotary_embedding_dim", "num_heads")):
            raise ValueError("Unexpected rotary layout")
        if i == 12 and attrs != dict(num_heads=9, kv_num_heads=3, scale=.125, local_window_size=-1,
                                     softcap=0., do_rotary=0, rotary_interleaved=0):
            raise ValueError("Unexpected GQA parameters")
    return [out[3], *out[6:9], *out[10:14], residual, *out[14:22], nodes[21].output[3]]


def _check(a, shape, dtype=np.float32):
    if (not isinstance(a, np.ndarray) or a.shape != shape or a.dtype != dtype
            or not a.flags.c_contiguous or not np.isfinite(a).all()):
        raise ValueError(f"Expected contiguous finite {np.dtype(dtype)} array {shape}")
    return a


def prepare(blob, matrices):
    """Extract nodes 0..21 of a pinned smol_mapped body and the 12 shader inputs."""
    model = onnx.ModelProto.FromString(blob)
    g = model.graph
    nodes = g.node[:22]
    names = _topology(nodes)
    ports = {v.name: v for v in [*g.input, *g.output]}
    needed = {x for n in nodes for x in n.input if x}
    tensors = {t.name: t for t in g.initializer if t.name in needed}
    if (not set(_PORTS + _PRESENT) <= ports.keys() or not set(_CONSTANTS) <= tensors.keys()
            or {n for n, t in tensors.items() if t.data_location == T.EXTERNAL} != set(_PROJECTIONS)
            or not set(_PROJECTIONS) <= matrices.keys()):
        raise ValueError("Missing or unexpected block ports or weights")
    weights = []
    for name, shape in zip(_PROJECTIONS, _SHAPES, strict=True):
        if tensors[name].data_type != T.FLOAT or tuple(tensors[name].dims) != shape:
            raise ValueError("Unexpected projection shape or type")
        weights.append(mlp._high_words(matrices[name], shape))
    for name in _CONSTANTS:
        shape = (MAX_CAPACITY, 32) if name.endswith("_cache") else (WIDTH,)
        weights.append(_check(numpy_helper.to_array(tensors[name]), shape))
    outputs = [mlp._port(name, width) for name, width in zip(names, WIDTHS, strict=True)]
    produced = {x for n in nodes for x in n.output if x}
    if needed - produced - set(_PORTS) - tensors.keys():
        raise ValueError("Unbound input in block")
    hints = [v for v in g.value_info if v.name in produced - set(names) - set(_PRESENT)]
    graph = helper.make_graph(nodes, "SmolLM2-0", [ports[n] for n in _PORTS],
                              outputs + [ports[n] for n in _PRESENT], list(tensors.values()), value_info=hints)
    result = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    return result, tuple(weights)


def _capacity(context):
    if type(context) is not int or not 0 <= context < MAX_CAPACITY:
        raise ValueError("Expected 0 to 8191 past positions")
    return context + 1


def sample(table, token, context, seed=25):
    """Actual token embedding, seeded synthetic KV history and one empty final slot."""
    capacity = _capacity(context)
    if (type(token) is not int or not 0 <= token < VOCAB or type(seed) is not int or seed < 0
            or not isinstance(table, np.ndarray) or table.shape != (WIDTH, VOCAB)
            or table.dtype != np.uint16 or not table.flags.c_contiguous):
        raise ValueError("Invalid token, table or seed")
    x = (table[:, token].astype("u4") << 16).view("f4")
    # Prefixes of different lengths share all earlier positions for the same seed.
    history = np.random.default_rng(seed).standard_normal((context, 2, 3, 64), dtype="f4")
    k = np.zeros((3, capacity, 64), "f4")
    v = np.zeros_like(k)
    k[:, :context], v[:, :context] = history.transpose(1, 2, 0, 3)
    return _check(x, (WIDTH,)), k, v


def _residual_model(model):
    reduced = onnx.ModelProto()
    reduced.CopyFrom(model)
    graph = reduced.graph
    graph.value_info.extend(graph.output[:-3])
    del graph.output[:-3]  # Keep the residual and both resident KV outputs.
    return reduced


def _bind_cache(binding, k, v):
    cache = [ort.OrtValue.ortvalue_from_numpy(a[None], "dml", 0) for a in (k, v)]
    for past, present, value in zip(_PAST, _PRESENT, cache, strict=True):
        binding.bind_ortvalue_input(past, value)
        binding.bind_ortvalue_output(present, value)
    return cache


def real_prefix(model, matrices, table, context, profile_directory):
    """Run one native FP32 prefill over repeated probe IDs, reserving a decode slot."""
    capacity = _capacity(context)
    k = np.zeros((3, capacity, 64), "f4")
    v = np.zeros_like(k)
    ids = np.resize(np.asarray(probe_smol_context.IDS, dtype="<i8"), context)
    info = dict(source="empty" if not context else "SmolLM2 layer 0 DirectML prefill",
                context=context, capacity=capacity, token_cycle=list(probe_smol_context.IDS),
                ids_sha256=sha256(ids).hexdigest(), placement=None)
    if context:
        if (not isinstance(table, np.ndarray) or table.shape != (WIDTH, VOCAB)
                or table.dtype != np.uint16 or not table.flags.c_contiguous
                or ids.min() < 0 or ids.max() >= VOCAB):
            raise ValueError("Invalid token table or prefill IDs")
        embeddings = (table[:, ids].T.astype("u4") << 16).view("f4")[None]
        _check(embeddings, (1, context, WIDTH))
        if not embeddings.any(axis=-1).all():
            raise ValueError("Empty token embedding in prefill")
        mask = np.ones((1, capacity), "i8")
        mask[0, -1] = 0
        reduced = _residual_model(model)
        with smol.gpu._profile_directory(profile_directory) as tmp:
            session = smol._session(reduced.SerializeToString(), 0, tmp / "prefill", fp32=True,
                                    external={name: matrices[name] for name in _PROJECTIONS})
            try:
                binding = session.io_binding()
                binding.bind_cpu_input("inputs_embeds", embeddings)
                binding.bind_cpu_input("attention_mask", mask)
                binding.bind_cpu_input("position_ids", np.arange(context, dtype="i8")[None])
                binding.bind_output(reduced.graph.output[0].name, "cpu")
                cache = _bind_cache(binding, k, v)
                session.run_with_iobinding(binding)
                hidden, key, value = binding.copy_outputs_to_cpu()
                del binding, cache
            finally:
                trace = session.end_profiling()
                del session
            info["placement"] = _profile(json.loads(Path(trace).read_text("utf8")), 1, True)
        if not _check(hidden, (1, context, WIDTH)).any(axis=-1).all():
            raise ValueError("Empty prefill residual")
        for src, dst in ((key, k), (value, v)):
            live = _check(src, (1, 3, capacity, 64))[0, :, :context]
            if not live.any(axis=-1).all():
                raise ValueError("Incomplete prefill KV history")
            dst[:, :context] = live
            dst[:, -1] = 0
        info.update(provider=smol.gpu.PROVIDER, device=0, settings=smol._settings(0, True),
                    embeddings_sha256=sha256(embeddings).hexdigest(), hidden_sha256=sha256(hidden).hexdigest())
    info.update(key_sha256=sha256(k).hexdigest(), value_sha256=sha256(v).hexdigest())
    return k, v, info


def _difference(a, b):
    a, b = a.reshape(-1), b.reshape(-1)
    mask = a.view("u4") != b.view("u4")
    count = int(mask.sum())
    first = None
    if count:
        i = int(mask.argmax())
        first = dict(index=i, dml_bits=int(a.view("u4")[i]), shader_bits=int(b.view("u4")[i]))
    return dict(elements=a.size, different=count, first=first, max_abs=float(np.max(np.abs(a.astype("f8") - b))),
                dml_sha256=sha256(a).hexdigest(), shader_sha256=sha256(b).hexdigest())


def compare(expected, actual):
    """Compare diagnostic tuples in shader order. Count signed zeros as different."""
    if len(expected) != 3 or len(actual) != 3:
        raise ValueError("Expected two diagnostic triples")
    shape = expected[1].shape
    if len(shape) != 3 or shape[0] != 3 or not 1 <= shape[1] <= MAX_CAPACITY or shape[2] != 64:
        raise ValueError("Invalid KV shape")
    for values in (expected, actual):
        _check(values[0], (OUT,))
        _check(values[1], shape)
        _check(values[2], shape)
    stages = {}
    start = 0
    for name, width in zip(STAGES, WIDTHS, strict=True):
        sl = slice(start, start + width)
        stages[name] = _difference(expected[0][sl], actual[0][sl])
        start += width
    kv = {name: _difference(expected[i], actual[i]) for i, name in enumerate(("key", "value"), 1)}
    first = next((name for name, item in {**stages, **kv}.items() if item["different"]), None)
    return dict(same_bits=first is None, first_drift=first, stages=stages, kv=kv)


def _profile(events, count, strict):
    placement = smol._placement(events, count)
    if not placement["heavy_on_gpu"]:
        raise RuntimeError(f"Unverified DirectML block placement: {placement['cpu_compute']}")
    if strict:
        runs = [r for r in events if r.get("cat") == "Session" and r["name"] == "model_run"]
        for run in runs:
            ops = [e["args"].get("op_name") for e in events
                   if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")
                   and e["args"].get("provider") == smol.gpu.PROVIDER
                   and run["ts"] <= e["ts"] and e["ts"] + e["dur"] <= run["ts"] + run["dur"]]
            if ops.count("MatMul") != 7 or ops.count("GroupQueryAttention") != 1:
                raise RuntimeError(f"Missing per-token MatMul or GQA on DirectML: {ops}")
    return placement


class DirectML:
    """Fixed-context one-token evaluation. Call reset before run and finish after use."""

    def __init__(self, model, matrices, context, profile_directory=None, *, diagnostic=False, fp32=True):
        self.capacity = _capacity(context)
        self.diagnostic = diagnostic
        self.fp32 = fp32
        self.profiled = profile_directory is not None
        self.calls = 0
        self.binding = self.cache = None
        if not diagnostic:
            model = _residual_model(model)
        self.names = [p.name for p in model.graph.output[:-2]]
        profile = Path(profile_directory) / f"layer-{uuid4().hex}" if self.profiled else None
        self.session = smol._session(model.SerializeToString(), 0, profile, fp32=fp32,
                                     external={n: matrices[n] for n in _PROJECTIONS})

    def reset(self, k, v):
        if self.session is None:
            raise RuntimeError("Closed layer session")
        shape = (3, self.capacity, 64)
        for a in (k, v):
            _check(a, shape)
        binding = self.session.io_binding()
        binding.bind_cpu_input("position_ids", np.array([[self.capacity-1]], "i8"))
        binding.bind_cpu_input("attention_mask", np.ones((1, self.capacity), "i8"))
        for name in self.names:
            binding.bind_output(name, "cpu")
        cache = _bind_cache(binding, k, v)
        self.cache, self.binding = cache, binding

    def run(self, x):
        if self.binding is None:
            raise RuntimeError("Reset the KV buffers before running the layer")
        self.binding.bind_cpu_input("inputs_embeds", _check(x, (WIDTH,)).reshape(1, 1, WIDTH))
        self.session.run_with_iobinding(self.binding)
        self.calls += 1
        if not self.diagnostic:
            return mlp._row(self.binding.get_outputs()[0].numpy(), WIDTH).copy()
        *outputs, key, value = self.binding.copy_outputs_to_cpu()
        stages = np.concatenate([mlp._row(a, w) for a, w in zip(outputs, WIDTHS, strict=True)])
        shape = (1, 3, self.capacity, 64)
        return stages, _check(key, shape)[0].copy(), _check(value, shape)[0].copy()

    def finish(self):
        session, self.session = self.session, None
        self.cache = self.binding = None
        if session is None or not self.profiled:
            return None
        trace = Path(session.end_profiling())
        if not self.calls:
            raise RuntimeError("No layer calls to profile")
        return _profile(json.loads(trace.read_text("utf8")), self.calls, self.fp32)
