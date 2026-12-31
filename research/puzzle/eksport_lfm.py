"""Warstwy PIERWSZA..OSTATNIA modelu LFM3 jako graf ONNX z osobnym plikiem wag FP32.

Wejście: tokeny (tylko dla opisu) i zapis przed pierwszą warstwą. Wyjście: zapis za ostatnią warstwą.
python eksport_lfm.py MODEL KATALOG PIERWSZA OSTATNIA
"""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from lfm import Lfm

MAX = 1024


def main(folder, out, first, last):
    m, out = Lfm(folder), Path(out)
    out.mkdir(parents=True)
    nodes, inits, blob = [], [], open(out / "wagi.bin", "wb")
    d, H, KV, dh, K = m.d, m.H, m.KV, m.dh, m.K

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

    def op(kind, *x, out, **kw):
        nodes.append(h.make_node(kind, x, [out], name=out, **kw))
        return out

    layers = range(int(first), int(last) + 1)
    for t in {m.types[l] for l in layers} - {"conv"}:
        a = np.outer(np.arange(MAX, dtype=np.float32), m.freq[t])
        const(f"{t}.cos", np.cos(a)), const(f"{t}.sin", np.sin(a))
    const("eps", m.eps), const("skala", np.float32(dh ** -0.5)), const("minus_inf", np.float32(-np.inf))
    const("ax0", np.array([0])), const("ax1", np.array([1])), const("ax2", np.array([2])), const("ax3", np.array([3]))
    const("qs", np.array([0, 0, H, dh])), const("vs", np.array([0, 0, KV, dh])), const("razy", np.array([1, 1, H // KV, 1, 1]))
    const("hs", np.array([0, H, -1, dh])), const("ds", np.array([0, 0, H * dh])), const("i0", np.int64(0)), const("i1", np.int64(1))
    const("polowa", np.array([dh // 2, dh // 2])), const("trzy", np.array([d, d, d])), const("okno", np.int64(m.window))
    op("Shape", "ids", out="ksztalt"), op("Gather", "ksztalt", "i1", out="t"), op("Range", "i0", "t", "i1", out="poz")
    op("Unsqueeze", "poz", "ax1", out="poz_i"), op("Unsqueeze", "poz", "ax0", out="poz_k")
    op("Sub", "poz_i", "poz_k", out="odleglosc"), op("GreaterOrEqual", "odleglosc", "i0", out="full_attention.wolno")
    op("Less", "odleglosc", "okno", out="blisko"), op("And", "full_attention.wolno", "blisko", out="sliding_attention.wolno")
    for t in ("full_attention", "sliding_attention"):
        if t in {m.types[l] for l in layers}:
            op("Gather", f"{t}.cos", "poz", out=f"{t}.c"), op("Gather", f"{t}.sin", "poz", out=f"{t}.s")

    def rms(x, g, n):
        op("Mul", x, x, out=n + ".kw"), op("ReduceMean", n + ".kw", out=n + ".sr", axes=[-1], keepdims=1)
        op("Add", n + ".sr", "eps", out=n + ".se"), op("Sqrt", n + ".se", out=n + ".pi")
        op("Div", x, n + ".pi", out=n + ".d")
        return op("Mul", n + ".d", g, out=n)

    def rope(x, n, t):
        nodes.append(h.make_node("Split", [x, "polowa"], [n + ".a", n + ".b"], name=n + ".split", axis=-1))
        op("Mul", n + ".a", f"{t}.c", out=n + ".ac"), op("Mul", n + ".b", f"{t}.s", out=n + ".bs")
        op("Mul", n + ".b", f"{t}.c", out=n + ".bc"), op("Mul", n + ".a", f"{t}.s", out=n + ".as")
        op("Sub", n + ".ac", n + ".bs", out=n + ".l"), op("Add", n + ".bc", n + ".as", out=n + ".r")
        return op("Concat", n + ".l", n + ".r", out=n, axis=-1)

    x = "zapis"
    for l in layers:
        p, w, t = f"w{l}", m.W[l], m.types[l]
        W = {k: weight(f"{p}.{k}", w[k].T if w[k].ndim == 2 else w[k]) for k in w}
        n = rms(x, W["n1"], p + ".norma1")
        if t == "conv":
            op("MatMul", n, W["i"], out=p + ".wej")
            nodes.append(h.make_node("Split", [p + ".wej", "trzy"], [p + ".b", p + ".przepust", p + ".x"], name=p + ".split", axis=-1))
            op("Mul", p + ".b", p + ".x", out=p + ".zbior0"), op("Transpose", p + ".zbior0", out=p + ".zbior", perm=[0, 2, 1])
            op("Conv", p + ".zbior", W["c"], out=p + ".splot0", group=d, kernel_shape=[K], pads=[K - 1, 0])
            op("Transpose", p + ".splot0", out=p + ".splot", perm=[0, 2, 1])
            op("Mul", p + ".przepust", p + ".splot", out=p + ".z")
        else:
            op("MatMul", n, W["q"], out=p + ".q0"), op("Reshape", p + ".q0", "qs", out=p + ".q1")
            q = rope(op("Transpose", rms(p + ".q1", W["qn"], p + ".norma_q"), out=p + ".q2", perm=[0, 2, 1, 3]), p + ".q_poz", t)
            kv = {}
            for k in "kv":
                op("MatMul", n, W[k], out=f"{p}.{k}0")
                y = op("Reshape", f"{p}.{k}0", "vs", out=f"{p}.{k}1")
                y = rms(y, W["kn"], p + ".norma_k") if k == "k" else y
                y = op("Transpose", y, out=f"{p}.{k}2", perm=[0, 2, 1, 3])
                y = rope(y, p + ".k_poz", t) if k == "k" else y
                op("Unsqueeze", y, "ax2", out=f"{p}.{k}3"), op("Tile", f"{p}.{k}3", "razy", out=f"{p}.{k}4")
                kv[k] = op("Reshape", f"{p}.{k}4", "hs", out=f"{p}.{k}5")
            op("Transpose", kv["k"], out=p + ".kt", perm=[0, 1, 3, 2])
            op("MatMul", q, p + ".kt", out=p + ".oceny0"), op("Mul", p + ".oceny0", "skala", out=p + ".oceny")
            op("Where", f"{t}.wolno", p + ".oceny", "minus_inf", out=p + ".maska")
            op("Softmax", p + ".maska", out=p + ".uwaga", axis=-1)
            op("MatMul", p + ".uwaga", kv["v"], out=p + ".z0")
            op("MatMul", n, W["gate"], out=p + ".bramki0"), op("Sigmoid", p + ".bramki0", out=p + ".bramki1")
            op("Transpose", p + ".bramki1", out=p + ".bramki2", perm=[0, 2, 1])
            op("Unsqueeze", p + ".bramki2", "ax3", out=p + ".bramki"), op("Mul", p + ".z0", p + ".bramki", out=p + ".z1")
            op("Transpose", p + ".z1", out=p + ".z2", perm=[0, 2, 1, 3]), op("Reshape", p + ".z2", "ds", out=p + ".z")
        op("MatMul", p + ".z", W["o"], out=p + ".wynik0")
        x = op("Add", x, rms(p + ".wynik0", W["p1"], p + ".wynik"), out=p + ".x1")
        y = rms(x, W["n2"], p + ".norma2")
        op("MatMul", y, W["g"], out=p + ".bramka"), op("Sigmoid", p + ".bramka", out=p + ".sig")
        op("Mul", p + ".bramka", p + ".sig", out=p + ".silu"), op("MatMul", y, W["u"], out=p + ".gora")
        op("Mul", p + ".silu", p + ".gora", out=p + ".gu"), op("MatMul", p + ".gu", W["dn"], out=p + ".mlp0")
        last_one = l == layers[-1]
        x = op("Add", x, rms(p + ".mlp0", W["p2"], p + ".mlp"), out="wynik" if last_one else p + ".x2")
    blob.close()
    g = h.make_graph(nodes, "smol", [h.make_tensor_value_info("ids", T.INT64, ["b", "t"]),
                                     h.make_tensor_value_info("zapis", T.FLOAT, ["b", "t", d])],
                     [h.make_tensor_value_info("wynik", T.FLOAT, ["b", "t", d])], inits)
    onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=9), out / "smol.onnx")
    print(sha256((out / "smol.onnx").read_bytes()).hexdigest(), len(nodes), "działań")


if __name__ == "__main__":
    main(*sys.argv[1:])
