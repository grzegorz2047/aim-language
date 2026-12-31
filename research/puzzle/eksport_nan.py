"""Użycia warstw PIERWSZE..OSTATNIE modelu Nanbeige jako graf ONNX z osobnym plikiem wag FP32.

Wejście: tokeny (tylko dla opisu) i zapis przed pierwszym użyciem. Wyjście: zapis za ostatnim użyciem.
Warstwa użyta w obu przejściach ma w pliku jeden komplet wag. Dołącza też tabele ważnych i pospolitych słów.
python eksport_nan.py MODEL KATALOG PIERWSZE OSTATNIE
"""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from nanbeige import NAMES, Nanbeige
from nan_test import saved_words

MAX, PAGE = 1024, 65536


def main(folder, out, first, last):
    m, out = Nanbeige(folder), Path(out)
    out.mkdir(parents=True)
    nodes, inits, blob, ready = [], [], open(out / "wagi.bin", "wb"), set()
    d, H, KV, dh = m.d, m.H, m.KV, m.dh

    def weight(name, a):
        if name not in ready:
            ready.add(name)
            a = np.ascontiguousarray(a, "<f4")
            blob.write(b"\0" * (-blob.tell() % PAGE))
            t = T(name=name, data_type=T.FLOAT, dims=a.shape, data_location=T.EXTERNAL)
            for k, v in (("location", "wagi.bin"), ("offset", blob.tell()), ("length", a.nbytes)):
                t.external_data.add(key=k, value=str(v))
            a.tofile(blob)
            blob.flush()
            inits.append(t)
        return name

    def const(name, a):
        inits.append(nh.from_array(np.asarray(a), name))

    def op(kind, *x, out, **kw):
        nodes.append(h.make_node(kind, x, [out], name=out, **kw))
        return out

    a = np.outer(np.arange(MAX, dtype=np.float32), m.freq)
    const("cos", np.cos(a)), const("sin", np.sin(a))
    const("eps", m.eps), const("skala", np.float32(np.sqrt(dh))), const("minus_inf", np.float32(-np.inf))
    const("ax0", np.array([0])), const("ax1", np.array([1])), const("ax2", np.array([2]))
    const("qs", np.array([0, 0, H, dh])), const("vs", np.array([0, 0, KV, dh])), const("razy", np.array([1, 1, H // KV, 1, 1]))
    const("hs", np.array([0, H, -1, dh])), const("ds", np.array([0, 0, H * dh])), const("i0", np.int64(0)), const("i1", np.int64(1))
    const("polowa", np.array([dh // 2, dh // 2]))
    for n, t in zip(("wazne_slowa", "pospolite_slowa"), saved_words()):
        const(n, t)
    op("Shape", "ids", out="ksztalt"), op("Gather", "ksztalt", "i1", out="t"), op("Range", "i0", "t", "i1", out="poz")
    op("Unsqueeze", "poz", "ax1", out="poz_i"), op("Unsqueeze", "poz", "ax0", out="poz_k")
    op("LessOrEqual", "poz_k", "poz_i", out="wolno")
    op("Gather", "cos", "poz", out="c"), op("Gather", "sin", "poz", out="s")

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

    x, first, last = "zapis", int(first), int(last)
    for l in range(first, last + 1):
        p, r = f"w{l}", l % m.real
        W = {}
        for k in NAMES:
            if f"waga{r}.{k}" not in ready:
                a = m.weight(l, k)
                weight(f"waga{r}.{k}", a.T if a.ndim == 2 else a)
            W[k] = f"waga{r}.{k}"
        n = rms(x, W["n1"], p + ".norma1")
        op("MatMul", n, W["q"], out=p + ".q0"), op("Reshape", p + ".q0", "qs", out=p + ".q1")
        q = rope(op("Transpose", p + ".q1", out=p + ".q2", perm=[0, 2, 1, 3]), p + ".q_poz")
        kv = {}
        for k in "kv":
            op("MatMul", n, W[k], out=f"{p}.{k}0"), op("Reshape", f"{p}.{k}0", "vs", out=f"{p}.{k}1")
            y = op("Transpose", f"{p}.{k}1", out=f"{p}.{k}2", perm=[0, 2, 1, 3])
            y = rope(y, p + ".k_poz") if k == "k" else y
            op("Unsqueeze", y, "ax2", out=f"{p}.{k}3"), op("Tile", f"{p}.{k}3", "razy", out=f"{p}.{k}4")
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
        between = r == m.real - 1       # norma na końcu przejścia
        x = op("Add", x, p + ".mlp", out="wynik" if l == last and not between else p + ".x2")
        if between:
            x = rms(x, weight("norma_g", m.norm), "wynik" if l == last else p + ".przejscie")
    blob.close()
    g = h.make_graph(nodes, "smol", [h.make_tensor_value_info("ids", T.INT64, ["b", "t"]),
                                     h.make_tensor_value_info("zapis", T.FLOAT, ["b", "t", d])],
                     [h.make_tensor_value_info("wynik", T.FLOAT, ["b", "t", d])], inits)
    onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=9), out / "smol.onnx")
    print(sha256((out / "smol.onnx").read_bytes()).hexdigest(), len(nodes), "działań")


if __name__ == "__main__":
    main(*sys.argv[1:])
