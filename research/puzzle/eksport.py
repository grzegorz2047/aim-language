"""SmolLM2 z safetensors jako graf ONNX z osobnym plikiem wag FP32. python eksport.py MODEL KATALOG"""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from smol import Smol

MAX = 1024


def main(folder, out):
    m, out = Smol(folder), Path(out)
    out.mkdir(parents=True)
    nodes, inits, blob = [], [], open(out / "wagi.bin", "wb")

    def weight(name, a):
        a = np.ascontiguousarray(a, "<f4")
        t = T(name=name, data_type=T.FLOAT, dims=a.shape, data_location=T.EXTERNAL)
        for k, v in (("location", "wagi.bin"), ("offset", blob.tell()), ("length", a.nbytes)):
            t.external_data.add(key=k, value=str(v))
        blob.write(a.tobytes())
        inits.append(t)
        return name

    def const(name, a):
        inits.append(nh.from_array(np.asarray(a), name))
        return name

    def op(kind, *x, out, **kw):
        nodes.append(h.make_node(kind, x, [out], name=out, **kw))
        return out

    d, H, KV, dh = m.d, m.H, m.KV, m.dh
    E = weight("slownik", m.E)
    f = 1.0 / m.theta ** (np.arange(0, dh, 2, dtype=np.float32) / dh)
    a = np.outer(np.arange(MAX, dtype=np.float32), f.astype(np.float32))
    const("cos", np.cos(a).astype("f4")), const("sin", np.sin(a).astype("f4"))
    const("eps", m.eps), const("skala", np.float32(np.sqrt(dh))), const("minus_inf", np.float32(-np.inf))
    const("ax2", np.array([2])), const("ks", np.array([0, 0, KV, 1, dh])), const("qs", np.array([0, 0, H, dh]))
    const("vs", np.array([0, 0, KV, dh])), const("razy", np.array([1, 1, H // KV, 1, 1]))
    const("hs", np.array([0, H, -1, dh])), const("ds", np.array([0, 0, d])), const("i0", np.int64(0))
    const("i1", np.int64(1)), const("ax0", np.array([0])), const("polowa", np.array([dh // 2, dh // 2]))
    op("Shape", "ids", out="ksztalt")
    op("Gather", "ksztalt", "i1", out="t")
    op("Range", "i0", "t", "i1", out="poz")
    op("Gather", "cos", "poz", out="c"), op("Gather", "sin", "poz", out="s")
    const("ax1", np.array([1]))
    op("Unsqueeze", "poz", "ax1", out="poz_i"), op("Unsqueeze", "poz", "ax0", out="poz_k")
    op("LessOrEqual", "poz_k", "poz_i", out="wolno")
    x = op("Gather", E, "ids", out="x0")

    def rms(x, g, n):
        op("Mul", x, x, out=n + ".kw"), op("ReduceMean", n + ".kw", out=n + ".sr", axes=[-1], keepdims=1)
        op("Add", n + ".sr", "eps", out=n + ".se"), op("Sqrt", n + ".se", out=n + ".pi")
        op("Div", x, n + ".pi", out=n + ".d")
        return op("Mul", n + ".d", g, out=n)

    def rope(x, n):
        nodes.append(h.make_node("Split", [x, "polowa"], [n + ".a", n + ".b"], name=n + ".split", axis=-1))
        op("Mul", n + ".a", "c", out=n + ".ac"), op("Mul", n + ".b", "s", out=n + ".bs")
        op("Mul", n + ".b", "c", out=n + ".bc"), op("Mul", n + ".a", "s", out=n + ".as")
        op("Sub", n + ".ac", n + ".bs", out=n + ".l"), op("Add", n + ".bc", n + ".as", out=n + ".r")
        return op("Concat", n + ".l", n + ".r", out=n, axis=-1)

    for l, w in enumerate(m.W):
        p = f"w{l}"
        W = {k: weight(f"{p}.{k}", w[k].T if w[k].ndim == 2 else w[k]) for k in w}
        n = rms(x, W["n1"], p + ".norma1")
        op("MatMul", n, W["q"], out=p + ".q0"), op("Reshape", p + ".q0", "qs", out=p + ".q1")
        op("Transpose", p + ".q1", out=p + ".q2", perm=[0, 2, 1, 3])
        q = rope(p + ".q2", p + ".q_poz")
        kv = {}
        for k in "kv":
            op("MatMul", n, W[k], out=f"{p}.{k}0"), op("Reshape", f"{p}.{k}0", "vs", out=f"{p}.{k}1")
            kv[k] = op("Transpose", f"{p}.{k}1", out=f"{p}.{k}2", perm=[0, 2, 1, 3])
        kv["k"] = rope(kv["k"], p + ".k_poz")
        for k in "kv":
            op("Unsqueeze", kv[k], "ax2", out=f"{p}.{k}3"), op("Tile", f"{p}.{k}3", "razy", out=f"{p}.{k}4")
            kv[k] = op("Reshape", f"{p}.{k}4", "hs", out=f"{p}.{k}5")
        op("Transpose", kv["k"], out=p + ".kt", perm=[0, 1, 3, 2])
        op("MatMul", q, p + ".kt", out=p + ".oceny0"), op("Div", p + ".oceny0", "skala", out=p + ".oceny")
        op("Where", "wolno", p + ".oceny", "minus_inf", out=p + ".maska")
        op("Softmax", p + ".maska", out=p + ".uwaga", axis=-1)
        op("MatMul", p + ".uwaga", kv["v"], out=p + ".z0")
        op("Transpose", p + ".z0", out=p + ".z1", perm=[0, 2, 1, 3]), op("Reshape", p + ".z1", "ds", out=p + ".z")
        op("MatMul", p + ".z", W["o"], out=p + ".glowice")
        x = op("Add", x, p + ".glowice", out=p + ".x1")
        y = rms(x, W["n2"], p + ".norma2")
        op("MatMul", y, W["g"], out=p + ".bramka"), op("Sigmoid", p + ".bramka", out=p + ".sig")
        op("Mul", p + ".bramka", p + ".sig", out=p + ".silu"), op("MatMul", y, W["u"], out=p + ".gora")
        op("Mul", p + ".silu", p + ".gora", out=p + ".gu"), op("MatMul", p + ".gu", W["dn"], out=p + ".mlp")
        x = op("Add", x, p + ".mlp", out=p + ".x2")
    y = rms(x, weight("norma_g", m.norm), "norma")
    op("MatMul", y, weight("slownik_t", m.E.T), out="logity")
    blob.close()
    g = h.make_graph(nodes, "smol", [h.make_tensor_value_info("ids", T.INT64, ["b", "t"])],
                     [h.make_tensor_value_info("logity", T.FLOAT, ["b", "t", m.V])], inits)
    onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=9), out / "smol.onnx")
    print(sha256((out / "smol.onnx").read_bytes()).hexdigest(), len(nodes), "działań")


if __name__ == "__main__":
    main(*sys.argv[1:])
