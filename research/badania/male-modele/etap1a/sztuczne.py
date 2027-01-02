"""Pomniejszone grafy w stylu eksportu onnxruntime-genai: K2 (2 grupy normy), K2 jak 0.9B, Nanbeige (pętla).

Wagi losowe i małe. Grafy służą tylko do sprawdzenia struktury, nie do liczenia.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

H, HEADS, KV, HD, FF, VOCAB = 64, 4, 2, 16, 128, 256
rng = np.random.default_rng(0)


class B:
    def __init__(self, name):
        self.name = name
        self.nodes, self.inits, self.vi = [], {}, []
        self.inputs = [helper.make_tensor_value_info("input_ids", T.INT64, ["batch", "seq"]),
                       helper.make_tensor_value_info("position_ids", T.INT64, ["batch", "seq"]),
                       helper.make_tensor_value_info("seqlens_k", T.INT32, ["batch"]),
                       helper.make_tensor_value_info("total_sequence_length", T.INT32, [])]
        self.outputs = []
        self.const("cos_cache", rng.standard_normal((64, HD // 2)).astype("f"))
        self.const("sin_cache", rng.standard_normal((64, HD // 2)).astype("f"))

    def const(self, name, array):
        if name not in self.inits:
            self.inits[name] = numpy_helper.from_array(np.asarray(array), name)
        return name

    def w(self, name, shape):
        return self.const(name, (rng.standard_normal(shape) * 0.02).astype("f"))

    def node(self, op, inputs, name, outputs=1, domain="", shape=None, **attrs):
        outs = [f"{name}/output_{k}" for k in range(outputs)]
        self.nodes.append(helper.make_node(op, inputs, outs, name=name, domain=domain, **attrs))
        if shape is not None:
            self.vi.append(helper.make_tensor_value_info(outs[0], T.FLOAT, shape))
        return outs[0] if outputs == 1 else outs

    def plain_norm(self, x, path, weight):
        return self.node("SimplifiedLayerNormalization", [x, self.w(weight, (H,))], f"{path}/LayerNorm",
                         axis=-1, epsilon=1e-6, stash_type=1)

    def grouped_norm(self, x, path, weight):
        self.vi.append(helper.make_tensor_value_info(x, T.FLOAT, ["batch", "seq", H]))
        r = self.node("Reshape", [x, self.const("/model/constants/INT64/[0, 0, 2, 32]",
                                                 np.array([0, 0, 2, H // 2], np.int64))],
                      f"{path}/Reshape_1", shape=["batch", "seq", 2, H // 2])
        n = self.node("SimplifiedLayerNormalization", [r, self.const("/model/constants/ones32",
                                                                     np.ones(H // 2, "f"))],
                      f"{path}/LayerNorm", axis=-1, epsilon=1e-6, stash_type=1)
        b = self.node("Reshape", [n, self.const("/model/constants/INT64/[0, 0, 64]",
                                                 np.array([0, 0, H], np.int64))],
                      f"{path}/Reshape_2", shape=["batch", "seq", H])
        return self.node("Mul", [b, self.w(weight, (H,))], f"{path}/Mul")

    def layer(self, h, i, kv, norm, wl):
        p = f"/model/layers.{i}"
        x = norm(h, f"{p}/input_layernorm", f"model.layers.{wl}.input_layernorm.weight")
        q = self.node("MatMul", [x, self.w(f"model.layers.{wl}.attn.q_proj.weight", (H, H))], f"{p}/attn/q_proj/MatMul")
        k = self.node("MatMul", [x, self.w(f"model.layers.{wl}.attn.k_proj.weight", (H, KV * HD))], f"{p}/attn/k_proj/MatMul")
        v = self.node("MatMul", [x, self.w(f"model.layers.{wl}.attn.v_proj.weight", (H, KV * HD))], f"{p}/attn/v_proj/MatMul")
        q = self.node("RotaryEmbedding", [q, "position_ids", "cos_cache", "sin_cache"], f"{p}/attn/q_rotary/RotaryEmbedding",
                      domain="com.microsoft", interleaved=0, num_heads=HEADS)
        k = self.node("RotaryEmbedding", [k, "position_ids", "cos_cache", "sin_cache"], f"{p}/attn/k_rotary/RotaryEmbedding",
                      domain="com.microsoft", interleaved=0, num_heads=KV)
        for part in ("key", "value"):
            self.inputs.append(helper.make_tensor_value_info(f"past_key_values.{kv}.{part}", T.FLOAT,
                                                             ["batch", KV, "past", HD]))
        name = f"{p}/attn/GroupQueryAttention"
        outs = [f"{name}/output_0", f"present.{kv}.key", f"present.{kv}.value"]
        self.nodes.append(helper.make_node("GroupQueryAttention",
                                           [q, k, v, f"past_key_values.{kv}.key", f"past_key_values.{kv}.value",
                                            "seqlens_k", "total_sequence_length"], outs, name=name,
                                           domain="com.microsoft", num_heads=HEADS, kv_num_heads=KV,
                                           scale=1 / HD ** 0.5, local_window_size=-1))
        for part in ("key", "value"):
            self.outputs.append(helper.make_tensor_value_info(f"present.{kv}.{part}", T.FLOAT,
                                                              ["batch", KV, "total", HD]))
        o = self.node("MatMul", [outs[0], self.w(f"model.layers.{wl}.attn.o_proj.weight", (H, H))], f"{p}/attn/o_proj/MatMul")
        h = self.node("Add", [h, o], f"{p}/Add_1")
        x = norm(h, f"{p}/post_attention_layernorm", f"model.layers.{wl}.post_attention_layernorm.weight")
        g = self.node("MatMul", [x, self.w(f"model.layers.{wl}.mlp.gate_proj.weight", (H, FF))], f"{p}/mlp/gate_proj/MatMul")
        u = self.node("MatMul", [x, self.w(f"model.layers.{wl}.mlp.up_proj.weight", (H, FF))], f"{p}/mlp/up_proj/MatMul")
        s = self.node("Sigmoid", [g], f"{p}/mlp/act_fn/Sigmoid")
        a = self.node("Mul", [g, s], f"{p}/mlp/act_fn/Mul")
        m = self.node("Mul", [a, u], f"{p}/mlp/Mul")
        d = self.node("MatMul", [m, self.w(f"model.layers.{wl}.mlp.down_proj.weight", (FF, H))], f"{p}/mlp/down_proj/MatMul")
        return self.node("Add", [h, d], f"{p}/Add_2")

    def model(self, layers, loops, norm):
        h = self.node("Gather", [self.w("model.embed_tokens.weight", (VOCAB, H)), "input_ids"], "/model/embed_tokens/Gather")
        step = 0
        for loop in range(loops):
            for i in range(layers):
                h = self.layer(h, step, loop * layers + i, norm, i)
                step += 1
            h = norm(h, f"/model/layers.{step}/final_norm_layernorm" if loop == loops - 1 else
                     f"/model/loop_{loop}/final_norm_layernorm", "model.norm.weight")
        logits = self.node("MatMul", [h, self.w("lm_head.weight", (H, VOCAB))], "logits")
        self.outputs.insert(0, helper.make_tensor_value_info(logits, T.FLOAT, ["batch", "seq", VOCAB]))
        graph = helper.make_graph(self.nodes, self.name, self.inputs, self.outputs, list(self.inits.values()),
                                  value_info=self.vi)
        return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21),
                                                       helper.make_opsetid("com.microsoft", 1)], ir_version=10)


def build(kind):
    b = B(kind)
    if kind == "k2":
        return b.model(36, 1, b.grouped_norm)
    if kind == "k2-09":
        return b.model(28, 1, b.plain_norm)
    if kind == "nanbeige":
        return b.model(22, 2, b.plain_norm)
    raise SystemExit(kind)


def shuffled(model, seed=1):
    """Ten sam graf z inną, nadal poprawną kolejnością węzłów (przemieszane warstwy)."""
    nodes = list(model.graph.node)
    producer = {o: k for k, n in enumerate(nodes) for o in n.output}
    preds = [{producer[v] for v in n.input if v in producer} for n in nodes]
    r = np.random.default_rng(seed)
    done, out = set(), []
    ready = [k for k, p in enumerate(preds) if not p]
    while ready:
        k = ready.pop(int(r.integers(len(ready))))
        out.append(nodes[k])
        done.add(k)
        ready += [j for j, p in enumerate(preds) if j not in done and j not in ready and p <= done]
    copy = onnx.ModelProto()
    copy.CopyFrom(model)
    del copy.graph.node[:]
    copy.graph.node.extend(out)
    return copy


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    for kind in ("k2", "k2-09", "nanbeige"):
        model = build(kind)
        onnx.save(model, dest / f"{kind}.onnx")
        onnx.save(shuffled(model), dest / f"{kind}-tasowany.onnx")
        print(kind, len(model.graph.node), "węzłów")
