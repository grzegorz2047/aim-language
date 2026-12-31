"""Małe sztuczne sieci dla działań z TinyASR: co przyjmie `aim convert`, a co da się przepisać bez zmiany bitów.

Użycie: python -I proby.py KATALOG_AIM NOWY_KATALOG WYNIK.json MODEL.onnx (dopisuje dział „proby”)
Każda sieć ma jedno badane działanie i losowe wagi. Z MODEL.onnx pochodzą tylko atrybuty,
kształty i stałe całkowite działań. AIM nigdy nie dostaje prawdziwego modelu ani jego wag.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T, helper, numpy_helper

F, I = T.FLOAT, T.INT64
RNG = np.random.default_rng(7)
n = helper.make_node


def f(*shape, scale=0.3):
    return (RNG.normal(0, scale, shape)).astype(np.float32)


def ints(*v):
    return np.array(v, np.int64)


def net(nodes, x, y, weights=None, *, ytype=F, domains=(), inputs=None, outputs=None):
    vi = helper.make_tensor_value_info
    graph = helper.make_graph(nodes, "proba", inputs or [vi("x", F, x)], outputs or [vi("y", ytype, y)],
                              [numpy_helper.from_array(np.asarray(a), k) for k, a in (weights or {}).items()])
    return helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 18),
                             *(helper.make_opsetid(d, 1) for d in domains)])


def single():
    """Każde działanie z obu plików ONNX, z atrybutami jak w TinyASR."""
    c = np.float32
    one = {op: net([n(op, ["x"], ["y"], **a)], [4, 6], [4, 6]) for op, a in (
        ("Abs", {}), ("Neg", {}), ("Relu", {}), ("Tanh", {}), ("Sigmoid", {}), ("Identity", {}),
        ("Softmax", dict(axis=-1)), ("Sign", {}), ("Atan", {}), ("Sin", {}), ("Cos", {}))}
    one.update({op: net([n("Sigmoid", ["x"], ["p"]), n(op, ["p"], ["y"])], [4, 6], [4, 6]) for op in ("Log", "Sqrt")})
    one.update({op: net([n(op, ["x", "w"], ["y"])], [4, 6], [4, 6], {"w": np.abs(f(6)) + c(1)}) for op in ("Add", "Sub", "Mul", "Div")})
    one["Exp"] = net([n("Abs", ["x"], ["a"]), n("Neg", ["a"], ["b"]), n("Exp", ["b"], ["y"])], [4, 6], [4, 6])
    w2 = f(5, 6)
    one.update({
        "MatMul": net([n("MatMul", ["x", "w"], ["y"])], [4, 6], [4, 5], {"w": w2.T}),
        "Gemm": net([n("Gemm", ["x", "w", "b"], ["y"], transB=1, transA=0, alpha=1.0, beta=1.0)], [4, 6], [4, 5], {"w": w2, "b": f(5)}),
        "Transpose": net([n("Transpose", ["x"], ["y"], perm=[1, 0])], [4, 6], [6, 4]),
        "Reshape": net([n("Reshape", ["x", "s"], ["y"], allowzero=0)], [4, 6], [4, 2, 3], {"s": ints(-1, 2, 3)}),
        "Flatten": net([n("Flatten", ["x"], ["y"], axis=1)], [4, 2, 3], [4, 6]),
        "Unsqueeze": net([n("Unsqueeze", ["x", "a"], ["y"])], [4, 6], [1, 4, 6], {"a": ints(0)}),
        "Squeeze": net([n("Squeeze", ["x"], ["y"])], [1, 6], [6]),
        "Concat": net([n("Concat", ["x", "w"], ["y"], axis=1)], [4, 6], [4, 9], {"w": f(4, 3)}),
        "Gather, wektor numerów": net([n("Gather", ["x", "i"], ["y"], axis=1)], [4, 6], [4, 3], {"i": ints(5, 0, 2)}),
        "Gather, jeden numer": net([n("Gather", ["x", "i"], ["y"], axis=0)], [4, 6], [6], {"i": np.array(0, np.int64)}),
        "ReduceMean": net([n("ReduceMean", ["x", "a"], ["y"], keepdims=1, noop_with_empty_axes=0)], [4, 6], [4, 1], {"a": ints(-1)}),
        "ReduceSum": net([n("ReduceSum", ["x", "a"], ["y"], keepdims=0, noop_with_empty_axes=0)], [4, 2, 6], [4, 6], {"a": ints(1)}),
        "ArgMax": net([n("ArgMax", ["x"], ["y"], axis=1, keepdims=0, select_last_index=0)], [4, 6], [4], ytype=I),
        "ArgMax wektora, axis=0": net([n("ArgMax", ["x"], ["y"], axis=0, keepdims=0, select_last_index=0)], [6], [], ytype=I),
        "Squeeze liczby całkowitej": net([n("ArgMax", ["x"], ["k"], axis=1, keepdims=0), n("Squeeze", ["k"], ["y"])], [1, 6], [], ytype=I),
        "Identity liczby całkowitej": net([n("ArgMax", ["x"], ["k"], axis=1, keepdims=0), n("Identity", ["k"], ["y"])], [4, 6], [4], ytype=I),
        "Gather z listy numerów": net([n("ArgMax", ["x"], ["k"], axis=1, keepdims=0), n("Gather", ["ids", "k"], ["t"], axis=0), n("Gather", ["t", "zero"], ["y"], axis=0)], [1, 6], [], {"ids": np.arange(0, 12, 2), "zero": np.array(0, np.int64)}, ytype=I),
        "Gather ramki o policzonym numerze": net([n("ArgMax", ["x"], ["k"], axis=1, keepdims=0), n("Gather", ["w", "k"], ["y"], axis=0)], [1, 6], [1, 5], {"w": f(6, 5)}),
        "Cast": net([n("Cast", ["x"], ["y"], to=I)], [4, 6], [4, 6], ytype=I),
        "Clip z pustym argumentem": net([n("Clip", ["x", "lo", ""], ["y"])], [4, 6], [4, 6], {"lo": c(0.1)}),
        "Clip bez pustego argumentu": net([n("Clip", ["x", "lo"], ["y"])], [4, 6], [4, 6], {"lo": c(0.1)}),
        "Split": net([n("Split", ["x"], ["a", "b"], axis=-1, num_outputs=2), n("Mul", ["a", "b"], ["y"])], [4, 6], [4, 3]),
        "Slice": net([n("Slice", ["x", "s", "e", "a"], ["y"])], [4, 6], [4, 3], {"s": ints(1), "e": ints(4), "a": ints(1)}),
        "Pad z pustym argumentem": net([n("Pad", ["x", "p", ""], ["y"], mode="constant")], [4, 6], [4, 8], {"p": ints(0, 2, 0, 0)}),
        "Pad bez pustego argumentu": net([n("Pad", ["x", "p"], ["y"], mode="constant")], [4, 6], [4, 8], {"p": ints(0, 2, 0, 0)}),
        "Shape": net([n("Shape", ["x"], ["y"], start=0)], [4, 6], [2], ytype=I),
        "Range": net([n("Range", ["a", "b", "d"], ["r"]), n("Mul", ["x", "r"], ["y"])], [4, 6], [4, 6], {"a": c(0), "b": c(6), "d": c(1)}),
        "ConstantOfShape": net([n("ConstantOfShape", ["s"], ["r"], value=numpy_helper.from_array(np.ones(1, c))), n("Mul", ["x", "r"], ["y"])], [4, 6], [4, 6], {"s": ints(4, 6)}),
        "Less": net([n("Less", ["x", "w"], ["y"])], [4, 6], [4, 6], {"w": f(6)}, ytype=T.BOOL),
        "Equal": net([n("Equal", ["x", "w"], ["y"])], [4, 6], [4, 6], {"w": np.ones(6, c)}, ytype=T.BOOL),
        "GreaterOrEqual": net([n("GreaterOrEqual", ["x", "w"], ["y"])], [4, 6], [4, 6], {"w": f(6)}, ytype=T.BOOL),
        "Not": net([n("Cast", ["x"], ["b"], to=T.BOOL), n("Not", ["b"], ["y"])], [4, 6], [4, 6], ytype=T.BOOL),
        "MatMulNBits": net([n("MatMulNBits", ["x", "q", "s"], ["y"], domain="com.microsoft", K=32, N=5, bits=4, block_size=32, accuracy_level=4)],
                           [4, 32], [4, 5], {"q": RNG.integers(0, 256, (5, 1, 16), np.uint8), "s": np.abs(f(5, 1))}, domains=["com.microsoft"]),
        "LSTM (nie ma w TinyASR)": net([n("LSTM", ["x", "w", "r"], ["y"], hidden_size=3)], [2, 1, 6], [2, 1, 1, 3], {"w": f(1, 12, 6), "r": f(1, 12, 3)}),
    })
    # Sploty z rozmiarami i grupami z pliku. Relu jest potrzebne, bo cały graf nie może być fragmentem.
    for name, x, w, a in (("Conv 1D 400, krok 160", [1, 1, 1200], f(8, 1, 400), dict(strides=[160], pads=[0, 0], group=1)),
                          ("Conv 2D 3x3", [1, 1, 12, 16], f(8, 1, 3, 3), dict(strides=[1, 1], pads=[0, 1, 0, 1], group=1)),
                          ("Conv 2D 7x7 po kanałach", [1, 8, 12, 9], f(8, 1, 7, 7), dict(strides=[1, 1], pads=[3, 3, 3, 3], group=8)),
                          ("Conv 1D 31 po kanałach", [1, 8, 40], f(8, 1, 31), dict(strides=[1], pads=[15, 15], group=8)),
                          ("Conv 1D 2, grupy po 4", [1, 16, 2], f(16, 4, 2), dict(strides=[1], pads=[0, 0], group=4))):
        d = [1] * (len(x) - 2)
        shape = [1, w.shape[0], *((s - k + a["pads"][i] + a["pads"][i + len(d)]) // a["strides"][i] + 1 for i, (s, k) in enumerate(zip(x[2:], w.shape[2:])))]
        one[name] = net([n("Conv", ["x", "w"], ["h"], kernel_shape=list(w.shape[2:]), dilations=d, auto_pad="NOTSET", **a), n("Relu", ["h"], ["y"])], x, shape, {"w": w})
    vi = helper.make_tensor_value_info
    then = helper.make_graph([n("Neg", ["x"], ["p"])], "t", [], [vi("p", F, [4, 6])])
    other = helper.make_graph([n("Abs", ["x"], ["q"])], "e", [], [vi("q", F, [4, 6])])
    one["If"] = net([n("ReduceSum", ["x"], ["s"], keepdims=0), n("Less", ["s", "z"], ["c"]), n("If", ["c"], ["y"], then_branch=then, else_branch=other)], [4, 6], [4, 6], {"z": c(0)})
    body = helper.make_graph([n("Tanh", ["v"], ["v2"]), n("Identity", ["go"], ["go2"])], "b",
                             [vi("i", I, []), vi("go", T.BOOL, []), vi("v", F, [4, 6])], [vi("go2", T.BOOL, []), vi("v2", F, [4, 6])])
    one["Loop"] = net([n("Loop", ["m", "g", "x"], ["y"], body=body)], [4, 6], [4, 6], {"m": np.array(3, np.int64), "g": np.array(True)})
    mul = [n("Mul", ["x", "w"], ["y"])]
    one["dwa wejścia"] = net(mul, None, None, inputs=[vi("x", F, [4, 6]), vi("w", F, [4, 6])], outputs=[vi("y", F, [4, 6])])
    one["dwa wyjścia"] = net([*mul, n("Neg", ["y"], ["z"])], [4, 6], None, {"w": f(6)}, outputs=[vi("y", F, [4, 6]), vi("z", F, [4, 6])])
    one["zmienny wymiar"] = net(mul, ["samples", 6], ["samples", 6], {"w": f(6)})
    one["Gemm z opisem jak w pliku TinyASR"] = net([n("Gemm", ["x", "w", "b"], ["y"], transB=1, doc_string="fused Matmul and Add")], [4, 6], [4, 5], {"w": w2, "b": f(5)})
    one["nieużywana waga"] = net(mul, [4, 6], [4, 6], {"w": f(6), "zbedna": f(3)})
    one["jedna obca domena ai.onnx.ml"] = net(mul, [4, 6], [4, 6], {"w": f(6)}, domains=["ai.onnx.ml"])
    one["puste domeny jak w pliku TinyASR"] = net(mul, [4, 6], [4, 6], {"w": f(6)}, domains=["com.microsoft", "com.microsoft.experimental", "ai.onnx.ml"])
    return one


def pairs():
    """(wzorzec z działaniami TinyASR, ten sam rachunek z działań przyjmowanych przez net)"""
    c = np.float32
    r = lambda a, b: np.arange(a, b, dtype=np.int64)
    out = {}
    w, b = f(384, 192, scale=0.1), f(384, scale=0.1)
    glu = [n("Gemm", ["x", "w", "b"], ["g"], transB=1)]
    tail = [n("Sigmoid", ["q"], ["s"]), n("Mul", ["p", "s"], ["y"])]
    out["Split na 2 -> Gather"] = (net([*glu, n("Split", ["g"], ["p", "q"], axis=-1, num_outputs=2), *tail], [50, 192], [50, 192], {"w": w, "b": b}),
                                    net([*glu, n("Gather", ["g", "i"], ["p"], axis=1), n("Gather", ["g", "j"], ["q"], axis=1), *tail], [50, 192], [50, 192], {"w": w, "b": b, "i": r(0, 192), "j": r(192, 384)}))
    for d, kernel in ((192, 31), (384, 15), (512, 15)):
        half = kernel // 2
        cw, cb = f(d, 1, half + 1), f(d)
        conv = lambda s, p: n("Conv", [s, "w", "b"], ["h"], group=d, kernel_shape=[half + 1], strides=[1], dilations=[1], pads=p, auto_pad="NOTSET")
        ws = {"w": cw, "b": cb}
        base = net([n("Pad", ["x", "p", ""], ["z"], mode="constant"), conv("z", [0, 0]), n("Tanh", ["h"], ["y"])], [1, d, 100], [1, d, 100], {**ws, "p": ints(0, 0, half, 0, 0, 0)})
        out[f"Pad + splot przyczynowy {d}x{half + 1} -> Concat z zerami"] = (base, net([n("Concat", ["o", "x"], ["z"], axis=2), conv("z", [0, 0]), n("Tanh", ["h"], ["y"])], [1, d, 100], [1, d, 100], {**ws, "o": np.zeros((1, d, half), c)}))
        out[f"Pad + splot przyczynowy {d}x{half + 1} -> pads=[{half},0] w Conv"] = (base, net([conv("x", [half, 0]), n("Tanh", ["h"], ["y"])], [1, d, 100], [1, d, 100], ws))
    out["Clip bez górnej granicy + Log -> Max"] = (net([n("Mul", ["x", "x"], ["q"]), n("Clip", ["q", "e", ""], ["m"]), n("Log", ["m"], ["y"])], [50, 80], [50, 80], {"e": c(1.1920929e-07)}),
                                                    net([n("Mul", ["x", "x"], ["q"]), n("Max", ["q", "e"], ["m"]), n("Log", ["m"], ["y"])], [50, 80], [50, 80], {"e": c(1.1920929e-07)}))
    size = 1600
    left, right = np.arange(119, -1, -1), np.arange(size - 1, size - 201, -1)
    out["Clip bez górnej granicy + Log -> Clip bez pustego argumentu"] = (out["Clip bez górnej granicy + Log -> Max"][0],
        net([n("Mul", ["x", "x"], ["q"]), n("Clip", ["q", "e"], ["m"]), n("Log", ["m"], ["y"])], [50, 80], [50, 80], {"e": c(1.1920929e-07)}))
    out["odbicie brzegów próbek (Slice) -> Gather"] = (
        net([n("Slice", ["x", "a", "e", "o", "o"], ["r1"]), n("Slice", ["r1", "m", "z", "o", "m"], ["r"]), n("Slice", ["x", "s", "t", "o", "o"], ["l1"]), n("Slice", ["l1", "m", "z", "o", "m"], ["l"]),
             n("Concat", ["l", "x", "r"], ["y"], axis=1)], [1, size], [1, size + 320],
            {"a": ints(-200), "e": ints(2**63 - 1), "o": ints(1), "m": ints(-1), "z": ints(-2**63 + 1), "s": ints(0), "t": ints(120)}),
        net([n("Gather", ["x", "i"], ["y"], axis=1)], [1, size], [1, size + 320], {"i": np.concatenate([left, np.arange(size), right]).astype(np.int64)}))
    t = 40
    tilt = {"p": ints(0, 0, 0, 0, 0, 1), "a": ints(t - 1), "m": ints(-1), "o": ints(1), "s": ints(4, t, -1), "z": ints(0), "e": ints(t), "two": ints(2)}
    q = np.arange(t)[:, None]
    index = ((q * (2 * t - 1)) + (t - 1 - q) + np.arange(t)).reshape(-1)
    out["przesunięcie pozycji w uwadze (Pad, Slice) -> Gather"] = (
        net([n("Softmax", ["x"], ["v"], axis=-1), n("Pad", ["v", "p", ""], ["b"], mode="constant"), n("Flatten", ["b"], ["c"], axis=1), n("Slice", ["c", "a", "m", "o", "o"], ["d"]),
             n("Reshape", ["d", "s"], ["g"], allowzero=0), n("Slice", ["g", "z", "e", "two", "o"], ["y"])], [4, t, 2 * t - 1], [4, t, t], tilt),
        net([n("Softmax", ["x"], ["v"], axis=-1), n("Reshape", ["v", "f"], ["c"]), n("Gather", ["c", "i"], ["d"], axis=1), n("Reshape", ["d", "s"], ["y"])], [4, t, 2 * t - 1], [4, t, t],
            {"f": ints(4, -1), "i": index.astype(np.int64), "s": ints(4, t, t)}))
    # Krok dekodera: wektor tokenu, poprzedni wektor, h i c. Wejścia i wyjścia są sklejone w jeden wektor.
    d = 512
    rows = 1568
    ws = {"emb": f(rows, d, scale=0.1), "cw": f(d, 4, 2, scale=0.1), "gw": f(4 * d, 2 * d, scale=0.05), "gb": f(4 * d, scale=0.1), "lp": f(d, d, scale=0.05), "dw": f(d, d, scale=0.05), "db": f(d, scale=0.1), "a2": ints(2), "s2": ints(1, d), "flat": ints(1)}

    def step(piece, gate):
        return [*piece("tok", 0, 1), *piece("prev", 1, d + 1), *piece("h", d + 1, 2 * d + 1), *piece("c", 2 * d + 1, 3 * d + 1),
                n("Reshape", ["tok", "flat"], ["tok1"]), n("Cast", ["tok1"], ["id"], to=I), n("Gather", ["emb", "id"], ["cur"], axis=0), n("Unsqueeze", ["cur", "a2"], ["cu"]), n("Unsqueeze", ["prev", "a2"], ["pu"]),
                n("Concat", ["pu", "cu"], ["pc"], axis=2), n("Conv", ["pc", "cw"], ["cv"], group=128, kernel_shape=[2]), n("Reshape", ["cv", "s2"], ["cr"]), n("Relu", ["cr"], ["st"]),
                n("Concat", ["cur", "h"], ["ch"], axis=1), n("Gemm", ["ch", "gw", "gb"], ["g"], transB=1),
                *gate("gi", 0), *gate("go", 1), *gate("gf", 2), *gate("gc", 3), n("Tanh", ["gc"], ["nc"]), n("Sigmoid", ["gi"], ["si"]), n("Mul", ["si", "nc"], ["ic"]), n("Sigmoid", ["gf"], ["sf"]), n("Mul", ["sf", "c"], ["fc"]),
                n("Add", ["fc", "ic"], ["c2"]), n("Tanh", ["c2"], ["tc"]), n("Sigmoid", ["go"], ["so"]), n("Mul", ["so", "tc"], ["h2"]), n("Gemm", ["h2", "lp", "st"], ["dy"]), n("Gemm", ["dy", "dw", "db"], ["yy"], transB=1)]
    cut = {}

    def by_slice(name, a, b):
        cut.update({f"{name}a": ints(a), f"{name}b": ints(b), "ax": ints(1)})
        return [n("Slice", ["x", f"{name}a", f"{name}b", "ax"], [name])]

    def by_gather(name, a, b):
        pick[f"{name}i"] = r(a, b)
        return [n("Gather", ["x", f"{name}i"], [name], axis=1)]

    pick = {}

    def gate_slice(name, i):
        cut.update({f"{name}a": ints(i * d), f"{name}b": ints((i + 1) * d), "ax": ints(1)})
        return [n("Slice", ["g", f"{name}a", f"{name}b", "ax"], [name])]

    def gate_gather(name, i):
        pick[f"{name}i"] = r(i * d, (i + 1) * d)
        return [n("Gather", ["g", f"{name}i"], [name], axis=1)]

    end = [n("Concat", ["yy", "cur", "h2", "c2"], ["y"], axis=1)]
    a, z = [*step(by_slice, gate_slice), *end], [*step(by_gather, gate_gather), *end]
    for title, table in (("krok dekodera ze stanem LSTM w jednym wektorze", ws["emb"]), ("ten sam krok z tabelą 64 kawałków", ws["emb"][:64])):
        more = {**ws, "emb": table}
        out[title] = (net(a, [1, 3 * d + 1], [1, 4 * d], {**more, **cut}), net(z, [1, 3 * d + 1], [1, 4 * d], {**more, **pick}))
    # Krok łącznika: ramka kodera i y w jednym wektorze, na wyjściu token, skok dla blank i skok dla tokenu.
    ids = np.sort(RNG.permutation(rows)[:1172]).astype(np.int64)
    ws = {"tw": f(1172, d), "tb": f(1172), "dw": f(5, d), "db": f(5), "ids": ids, "one": ints(1)}
    joint = [n("Add", ["e", "y0"], ["s"]), n("Tanh", ["s"], ["j"]), n("Gemm", ["j", "tw", "tb"], ["al"], transB=1), n("ArgMax", ["al"], ["k"], axis=1, keepdims=0),
             n("Gather", ["ids", "k"], ["token"], axis=0), n("Gemm", ["j", "dw", "db"], ["dl"], transB=1), n("ArgMax", ["dl"], ["j0"], axis=1, keepdims=0)]
    end = [n("ArgMax", ["d1"], ["j1"], axis=1, keepdims=0), n("Add", ["j1", "one"], ["j2"]), n("Concat", ["token", "j2", "j0"], ["y"], axis=0)]
    out["krok łącznika TDT, trzy numery na wyjściu"] = (
        net([n("Slice", ["x", "z0", "m0", "one"], ["e"]), n("Slice", ["x", "m0", "e0", "one"], ["y0"]), *joint, n("Slice", ["dl", "one", "e0", "one"], ["d1"]), *end], [1, 2 * d], [3], {**ws, "z0": ints(0), "m0": ints(d), "e0": ints(2 * d)}, ytype=I),
        net([n("Gather", ["x", "i0"], ["e"], axis=1), n("Gather", ["x", "i1"], ["y0"], axis=1), *joint, n("Gather", ["dl", "i2"], ["d1"], axis=1), *end], [1, 2 * d], [3], {**ws, "i0": r(0, d), "i1": r(d, 2 * d), "i2": r(1, 5)}, ytype=I))
    # INT4 z accuracy_level=4 zaokrągla także wejście, więc mnożenie przez odtworzone wagi to inny rachunek.
    for size, width in ((192, 192), (256, 256), (384, 512), (512, 192)):
        blocks = size // 32
        q4, s4 = RNG.integers(0, 256, (width, blocks, 16), np.uint8), np.abs(f(width, blocks, scale=0.02)) + c(0.01)
        codes = np.stack([q4 & 15, q4 >> 4], -1).reshape(width, blocks, 32).astype(np.float32) - 8
        dense = (codes * s4[:, :, None]).reshape(width, size).T
        for level in (4, 1):
            out[f"MatMulNBits {size}->{width}, accuracy_level={level} -> MatMul z odtworzonymi wagami"] = (
                net([n("MatMulNBits", ["x", "q", "s"], ["y"], domain="com.microsoft", K=size, N=width, bits=4, block_size=32, accuracy_level=level)], [50, size], [50, width], {"q": q4, "s": s4}, domains=["com.microsoft"]),
                net([n("MatMul", ["x", "w"], ["y"])], [50, size], [50, width], {"w": dense}))
    return out


def rewrite(node, shape, consts, x="v0", y="h"):
    """Slice, Split, Pad i Clip z zamrożonego kodera zapisane przez Gather, Concat i Clip bez pustego argumentu."""
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    get = lambda i: consts[node.input[i]] if len(node.input) > i and node.input[i] else None
    nodes, weights = [], {}
    if node.op_type == "Slice":
        start, end = get(1), get(2)
        axes = get(3) if get(3) is not None else np.arange(len(start))
        steps = get(4) if get(4) is not None else np.ones(len(start), np.int64)
        for j, (s, e, axis, step) in enumerate(zip(*(v.tolist() for v in (start, end, axes, steps)))):
            out = y if j == len(start) - 1 else f"{y}_{j}"
            weights[f"{y}i{j}"] = np.arange(shape[axis], dtype=np.int64)[s:e:step]
            nodes.append(n("Gather", [x, f"{y}i{j}"], [out], axis=int(axis) % len(shape)))
            x = out
    elif node.op_type == "Split":
        axis = attrs.get("axis", 0) % len(shape)
        sizes = get(1).tolist() if get(1) is not None else [len(p) for p in np.array_split(np.arange(shape[axis]), len(node.output))]
        for j, (a, size) in enumerate(zip(np.cumsum([0, *sizes]), sizes)):
            weights[f"{y}i{j}"] = np.arange(a, a + size, dtype=np.int64)
            nodes.append(n("Gather", [x, f"{y}i{j}"], [f"{y}{j}"], axis=axis))
    elif node.op_type == "Pad":
        pads, shape = get(1).tolist(), list(shape)
        assert attrs.get("mode", b"constant") == b"constant" and min(pads) >= 0 and get(3) is None
        todo = [k for k in range(len(shape)) if pads[k] or pads[k + len(shape)]]
        for j, axis in enumerate(todo):
            names = [x]
            for size, where in ((pads[axis], 0), (pads[axis + len(shape)], 1)):
                if size:
                    weights[f"{y}z{j}{where}"] = np.zeros([size if k == axis else v for k, v in enumerate(shape)], np.float32)
                    names.insert(0 if where == 0 else len(names), f"{y}z{j}{where}")
            out = y if j == len(todo) - 1 else f"{y}_{j}"
            nodes.append(n("Concat", names, [out], axis=axis))
            shape[axis] += pads[axis] + pads[axis + len(shape)]
            x = out
    else:
        assert get(1) is not None and get(2) is None
        weights["low"] = get(1)
        nodes.append(n("Clip", [x, "low"], [y]))
    return nodes, weights


def signatures(path):
    """Po jednej sztucznej sieci na każdy różny sposób użycia działania w zamrożonym koderze."""
    from collections import Counter
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.dont_write_bytecode = True
    from zamrozenie import encoder
    _, _, left, fixed, known, values = encoder(onnx.load(path), 10240)
    known = {**{k: v for k, v in values.items() if k in fixed}, **known}
    values["input_values"] = np.zeros((1, 10240), np.float32)
    found, counts, extra = {}, Counter(), 0
    for node in left:
        attrs = tuple(sorted((a.name, str(helper.get_attribute_value(a))) for a in node.attribute))
        move = node.op_type in ("Slice", "Split", "Pad", "Clip")
        key = [node.op_type, attrs, len(node.output)]
        for k in node.input:
            v = known.get(k) if k in fixed or k in known else values.get(k)
            constant = k in known
            key.append(None if not k else (constant, str(v.dtype), v.shape if move else v.ndim,
                                           tuple(v.ravel().tolist()) if constant and move else None))
        key = tuple(key)
        found.setdefault(key, node)
        counts[key] += 1
        if move:
            extra += len(rewrite(node, values[node.input[0]].shape, known)[0]) - 1
    tests = []
    for i, (key, node) in enumerate(found.items()):
        op, weights, names, dynamic = node.op_type, {}, [], []
        for j, k in enumerate(node.input):
            if not k:
                names.append("")
            elif k in known:
                v = known[k]
                weights[f"w{j}"] = f(*v.shape) if v.dtype == np.float32 and v.size > 1 else v
                names.append(f"w{j}")
            else:
                if k not in dynamic:
                    dynamic.append(k)
                names.append(f"v{dynamic.index(k)}")
        # Jedno wejście x, a gdy działanie łączy dwa wyniki, x jest cięte na części.
        nodes, at = [], 0
        x = list(values[dynamic[0]].shape) if len(dynamic) == 1 else [1, sum(values[k].size for k in dynamic)]
        for j, k in enumerate(dynamic):
            assert values[k].dtype == np.float32
            source = "x"
            if len(dynamic) > 1:
                weights[f"i{j}"], weights[f"s{j}"] = np.arange(at, at + values[k].size, dtype=np.int64), ints(*values[k].shape)
                nodes += [n("Gather", ["x", f"i{j}"], [f"g{j}"], axis=1), n("Reshape", [f"g{j}", f"s{j}"], [f"r{j}"])]
                at, source = at + values[k].size, f"r{j}"
            # Sondy AIM mają wartości od -1 do 255, a log, pierwiastek i dzielenie potrzebują dodatnich.
            nodes.append(n("Sigmoid" if op in ("Log", "Sqrt", "Div", "Exp") else "Identity", [source], [f"v{j}"]))
        shape = list(values[node.output[0]].shape)
        outs = ["h"] if len(node.output) == 1 else [f"h{j}" for j in range(len(node.output))]
        same = helper.make_node(op, names, outs)
        same.attribute.extend(node.attribute)
        if len(outs) > 1:
            axis = {a.name: helper.get_attribute_value(a) for a in node.attribute}.get("axis", 0)
            shape[axis] = values[node.input[0]].shape[axis]
            last = [n("Concat", outs[::-1], ["y"], axis=axis)]
        else:
            last = [n("Relu" if op == "Conv" else "Identity", ["h"], ["y"])]
        original = net([*nodes, same, *last], x, shape, weights)
        changed = None
        if op in ("Slice", "Split", "Pad", "Clip"):
            more, extra_weights = rewrite(node, values[node.input[0]].shape, known)
            keep = {k: v for k, v in weights.items() if k[0] != "w"}
            changed = net([*nodes, *more, *last], x, shape, {**keep, **extra_weights})
        tests.append((i, op, counts[key], original, changed))
    return tests, dict(nodes=len(left), nodes_after_rewrite=len(left) + extra)


def rewritten_size(path):
    """Ile trzeba podać w --max-weights po przepisaniu Slice, Split, Pad i Clip. To rachunek, AIM tu nie działa."""
    from zamrozenie import encoder
    model, result = onnx.load(path), []
    for seconds in (0.64, 5, 10, 20):
        _, _, left, fixed, known, values = encoder(model, round(seconds * 16000))
        constants = {**{k: v for k, v in values.items() if k in fixed}, **known}
        values["input_values"] = np.zeros((1, round(seconds * 16000)), np.float32)
        numbers, weights, used, steps, moved = values["input_values"].size, 0, set(), 0, set()
        for node in left:
            if node.op_type in ("Slice", "Split", "Pad", "Clip"):
                # Kształty po drodze wyznaczają same tablice numerów i zer.
                nodes, extra = rewrite(node, values[node.input[0]].shape, constants)
                numbers += sum(v.size for v in extra.values())
                weights += sum(v.nbytes for v in extra.values())
                steps += len(nodes)
                shape = list(values[node.input[0]].shape)
                for step in nodes[:-1] if node.op_type != "Split" else []:
                    axis = step.attribute[0].i
                    shape[axis] = extra[step.input[1]].size if step.op_type == "Gather" else shape[axis] + sum(extra[k].shape[axis] for k in step.input if k in extra)
                    numbers += int(np.prod(shape))
                moved.update(k for k in node.input[1:] if k)
            else:
                steps += 1
                used.update(k for k in node.input if k in constants)
            numbers += sum(values[k].size for k in node.output)
        numbers += sum(constants[k].size for k in used)
        weights += sum(constants[k].nbytes for k in used)
        kept = {k for n_ in left for k in n_.input if k in known}
        result.append(dict(seconds=seconds, steps=steps, weights_mib=round(weights / 2**20, 2), tensor_values=int(numbers),
                           max_weights_mib=int(-(-max(weights, numbers) // 2**20)), initializers=len(model.graph.initializer),
                           initializers_still_used=len(kept)))
    return result


def compare(original, data, make, cases):
    """Ten sam wynik co do bitu? Bez optymalizacji ONNX Runtime i z nimi."""
    result = {}
    for optimize in (False, True):
        a_run, b_run = session(original.SerializeToString(), optimize), session(data, optimize)
        different, infinite, largest = 0, 0, 0.0
        for j in range(cases):
            x = make(j)
            a, b = a_run.run(None, {"x": x})[0], b_run.run(None, {"x": x})[0]
            different += a.shape != b.shape or a.tobytes() != b.tobytes()
            finite = np.isfinite(a) & np.isfinite(b)
            infinite += not finite.all()
            largest = max(largest, float(np.abs(np.where(finite, a, 0) - np.where(finite, b, 0)).max()))
        result["optymalizacja" if optimize else "bez optymalizacji"] = dict(cases=cases, not_identical=different, not_finite=infinite, max_difference=largest)
    return result


def inputs(model, token=False):
    shape = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    rng = np.random.default_rng(11)

    def make(j):
        x = rng.normal(0, [0.05, 1, 5][j % 3], shape).astype(np.float32)
        if token:
            x[0, 0] = rng.integers(0, 64)
        return x
    return make


def check_signature(args):
    root, work, (i, op, count, original, changed) = args
    path, target = work / f"s{i}.onnx", work / f"s{i}_net.aim"
    path.write_bytes(original.SerializeToString())
    code, message = aim(root, "convert", path, "-o", target)
    row = dict(op=op, count=count, convert=code, message=message if code else "")
    if code == 0:
        row["fragments"] = sum(line.startswith("graph ") for line in target.read_text(encoding="utf-8").splitlines())
        row["build"] = aim(root, "build", target)[0]
        if row["build"] == 0:
            row["result"] = compare(original, target.with_suffix(".onnx").read_bytes(), inputs(original), 3)
    if changed is not None:
        path.write_bytes(changed.SerializeToString())
        target = work / f"r{i}_net.aim"
        row["rewrite_convert"], message = aim(root, "convert", path, "-o", target)
        if row["rewrite_convert"]:
            row["rewrite_message"] = message
        else:
            row["rewrite_build"] = aim(root, "build", target)[0]
            row["rewrite_result"] = compare(original, target.with_suffix(".onnx").read_bytes(), inputs(original), 3)
    return row


def check_limits(root, work):
    result = {}
    chain = net([n("Tanh", ["x" if i == 0 else f"h{i}"], [f"h{i + 1}" if i < 2048 else "y"]) for i in range(2049)], [1, 4], [1, 4])
    heavy = net([n("MatMul", ["x", "w"], ["y"])], [1, 4096], [1, 4200], {"w": f(4096, 4200)})
    size = 2**22
    wide = net([n("Tanh", ["x" if i == 0 else f"h{i}"], [f"h{i + 1}" if i < 19 else "y"]) for i in range(20)], [1, size], [1, size])
    fragment = net([n("Conv", ["x", "w"], ["y"], kernel_shape=[3])], [1, 1, 9], [1, 1, 7], {"w": f(1, 1, 3)})
    for name, model, extra in (("2049 działań", chain, ()), ("2049 działań, --max-steps 3000", chain, ("--max-steps", "3000")),
                               ("waga 66 MiB", heavy, ()), ("waga 66 MiB, --max-weights 128MiB", heavy, ("--max-weights", "128MiB")),
                               ("20 tensorów po 4 Mi liczb, bez wag", wide, ()), ("sam Conv", fragment, ()),
                               ("multi, 2049 działań", chain, ("--multi",)), ("multi, waga 66 MiB w pliku ONNX", heavy, ("--multi",)),
                               ("multi, waga 66 MiB w osobnym pliku", heavy, ("--multi",))):
        path = work / "limit.onnx"
        if "osobnym" in name:
            path = work / "osobno.onnx"
            onnx.save_model(model, path, save_as_external_data=True, location="osobno.bin", size_threshold=1024)
        else:
            path.write_bytes(model.SerializeToString())
        target = work / f"limit{len(result)}.aim"
        code, message = aim(root, "convert", path, *extra, "-o", target)
        result[name] = dict(convert=code, message=message.replace(f"{work}/", "") if code else "")
        if "--multi" in extra and code == 0:
            result[name]["build"] = aim(root, "build", target)[0]
    return result


def aim(root, *args):
    done = subprocess.run([sys.executable, str(root / "aim.py"), *map(str, args)], capture_output=True, text=True, cwd=root, timeout=300)
    lines = [x for x in (done.stderr or done.stdout).strip().splitlines() if x.strip()]
    return done.returncode, lines[-1][:300] if lines else ""


def session(data, optimize):
    options = ort.SessionOptions()
    options.log_severity_level, options.intra_op_num_threads = 3, 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimize else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])


def check_single(args):
    root, work, i, name, model = args
    path = work / f"d{i}.onnx"
    path.write_bytes(model.SerializeToString())
    result = {}
    for mode, extra in (("convert", []), ("strict", ["--strict"]), ("multi", ["--multi"])):
        if mode == "strict" and result["convert"]["code"]:
            result[mode] = dict(code=result["convert"]["code"], message="odmowa już bez --strict")
            continue
        target = work / f"d{i}_{mode}.aim"
        code, message = aim(root, "convert", path, *extra, "-o", target)
        result[mode] = dict(code=code, message=message.replace(str(work), "").replace(str(root), ""))
        if mode == "convert" and code == 0:
            report = json.loads(target.with_suffix(".report.json").read_text())
            result[mode].update(mode=report.get("mode") or report.get("conversion", {}).get("mode"), fragments=len(report.get("fragments", report.get("conversion", {}).get("fragments", []))))
        if mode == "multi" and code == 0:
            result["multi_build"] = aim(root, "build", target)[0]
    return name, result


def check_pair(args):
    root, work, i, name, (original, rewritten) = args
    path, target = work / f"p{i}.onnx", work / f"p{i}_net.aim"
    path.write_bytes(rewritten.SerializeToString())
    code, message = aim(root, "convert", path, "-o", target)
    result = dict(convert=code, message=message.replace(str(work), "") if code else "")
    if "64 kawałków" in name:
        # Własne przykłady zastępują automatyczne, więc numer tokenu pozostaje w tabeli.
        cases, make = work / "tokeny.npy", inputs(rewritten, True)
        np.save(cases, np.stack([make(j) for j in range(8)]))
        code, message = aim(root, "convert", path, "--cases", cases, "-o", target)
        result.update(convert_with_cases=code, message_with_cases=message.replace(str(work), "") if code else "")
    if code == 0:
        built, message = aim(root, "build", target)
        result["build"] = built
        if built == 0:
            result.update(compare(original, target.with_suffix(".onnx").read_bytes(), inputs(original, "krok dekodera" in name or "64 kawałków" in name), 20))
    return name, result


if __name__ == "__main__":
    root, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    work.mkdir(parents=True)
    tests, size = signatures(sys.argv[4])
    with ThreadPoolExecutor(4) as pool:
        limit = pool.submit(check_limits, root, work)
        sizes = pool.submit(rewritten_size, sys.argv[4])
        first = dict(pool.map(check_single, [(root, work, i, k, m) for i, (k, m) in enumerate(single().items())]))
        second = dict(pool.map(check_pair, [(root, work, i, k, m) for i, (k, m) in enumerate(pairs().items())]))
        third = list(pool.map(check_signature, [(root, work, t) for t in tests]))
    out = Path(sys.argv[3])
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    data["proby"] = dict(ort=ort.__version__, onnx=onnx.__version__, single=first, rewrites=second, limits=limit.result(), encoder_size=size, encoder_after_rewrite=sizes.result(), encoder_uses=third)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for k, v in first.items():
        c = v["convert"]
        print(f"{k:36} convert={c['code']} {c.get('mode', '')} strict={v['strict']['code']} multi={v['multi']['code']}/{v.get('multi_build')} {c['message'][:90] if c['code'] else ''}")
    for k, v in (*second.items(), *limit.result().items()):
        print(k, json.dumps(v, ensure_ascii=False)[:420])
    print(size, *data["proby"]["encoder_after_rewrite"], sep="\n")
    for op in dict.fromkeys(r["op"] for r in third):
        rows = [r for r in third if r["op"] == op]
        good = lambda r, k: k in r and all(v["not_identical"] == 0 for v in r[k].values())
        print(op, "użycia", sum(r["count"] for r in rows), "odmiany", len(rows), "convert ok", sum(r["convert"] == 0 for r in rows),
              "bity ok", sum(good(r, "result") for r in rows), "przepisane ok", sum(good(r, "rewrite_result") for r in rows),
              {r["message"][:120] for r in rows if r["message"]}, {r.get("rewrite_message", "")[:120] for r in rows if r.get("rewrite_message")})
