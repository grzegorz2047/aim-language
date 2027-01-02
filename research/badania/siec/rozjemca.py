"""Rozjemca: to samo miejsce liczone w 64 bitach po obu stronach. Szum zaokrągleń znika, a błąd zostaje.

Korzystają z niego z_onnx.py i proby_onnx.py, gdy różnica w 32 bitach jest większa niż zwykle.
"""
import copy
import math

import numpy as np
import onnx
from onnx import TensorProto as TP, helper as h, numpy_helper as nh

import siec
from graf_onnx import Nie, atr


def oryginal64(wz, wezly):
    """Oryginał liczony w 64 bitach. Zmienia typ liczb. Działania, których ONNX Runtime nie liczy w 64 bitach, rozpisuje na proste."""
    g, w = copy.copy(wz), []
    g.ini, g.typ, g.wejscia = dict(wz.ini), dict(wz.typ), []
    for n, t in list(g.ini.items()):
        if t.data_type != TP.FLOAT: continue
        if math.prod(t.dims) < 1_000_000: g.ini[n] = nh.from_array(np.array(wz.tablica(n), np.float64), n)
        else:
            u = TP(); u.CopyFrom(t); u.name = n + "/32"
            g.ini[u.name] = u; del g.ini[n]
            w.append(h.make_node("Cast", [u.name], [n], to=TP.DOUBLE))
    for i in wz.wejscia:
        j = onnx.ValueInfoProto(); j.CopyFrom(i)
        if j.type.tensor_type.elem_type == TP.FLOAT: j.type.tensor_type.elem_type = TP.DOUBLE; g.typ[j.name] = TP.DOUBLE
        g.wejscia.append(j)
    ile = [0]

    def st(x):
        ile[0] += 1; n = f"stala64/{ile[0]}"; g.ini[n] = nh.from_array(np.float64(x), n); return n

    def d(op, *we, **a):
        ile[0] += 1; w.append(h.make_node(op, list(we), [f"d64/{ile[0]}"], **a)); return w[-1].output[0]
    def i8(*v):
        ile[0] += 1; n = f"stala64/{ile[0]}"; g.ini[n] = nh.from_array(np.array(v, np.int64), n); return n

    def srednia(x): return d("ReduceMean", x, i8(-1)) if wz.opset >= 18 else d("ReduceMean", x, axes=[-1])

    def norma(x, skala, eps): return d("Mul", d("Div", x, d("Sqrt", d("Add", srednia(d("Mul", x, x)), st(np.float32(eps))))), skala)

    def os(x, k): return d("Gather", d("Shape", x), i8(k))

    def obrot(x, poz, cos, sin):                        # x: [przykład, miejsce, głowica, liczby]
        c, s = (d("Unsqueeze", d("Gather", t, poz), i8(2)) for t in (cos, sin))
        pol = os(cos, 1)
        p, q = d("Slice", x, i8(0), pol, i8(3)), d("Slice", x, pol, i8(1 << 40), i8(3))
        return d("Concat", d("Sub", d("Mul", p, c), d("Mul", q, s)), d("Add", d("Mul", q, c), d("Mul", p, s)), axis=3)

    def glowy(x, ile_g): return d("Reshape", x, i8(0, 0, ile_g, -1))
    for n in wezly:
        n = onnx.NodeProto.FromString(n.SerializeToString()); a, x, o = atr(n), n.input[0] if n.input else "", n.output[0]
        for q in n.attribute:
            if n.op_type == "Cast" and q.name == "to" and q.i == TP.FLOAT: q.i = TP.DOUBLE
            if n.op_type == "ConstantOfShape" and q.name == "value" and q.t.data_type == TP.FLOAT: q.t.CopyFrom(nh.from_array(nh.to_array(q.t).astype(np.float64)))
        erf = lambda v: d("Cast", d("Erf", d("Cast", v, to=TP.FLOAT)), to=TP.DOUBLE)      # ORT nie ma Erf w 64 bitach, więc ta jedna funkcja zostaje w 32
        if n.op_type == "Erf": y = erf(x)
        elif n.op_type == "Gelu" and a.get("approximate", b"none") in (b"none", "none"): y = d("Mul", d("Mul", x, st(.5)), d("Add", erf(d("Mul", x, st(math.sqrt(.5)))), st(1)))
        elif n.op_type == "Gelu": y = d("Mul", d("Mul", x, st(.5)), d("Add", d("Tanh", d("Mul", d("Add", x, d("Mul", d("Mul", d("Mul", x, x), x), st(.044715))), st(math.sqrt(2 / math.pi)))), st(1)))
        elif n.op_type == "LeakyRelu": y = d("Add", d("Max", x, st(0)), d("Mul", d("Min", x, st(0)), st(np.float32(a.get("alpha", .01)))))
        elif n.op_type == "HardSigmoid": y = d("Max", d("Min", d("Add", d("Mul", x, st(np.float32(a.get("alpha", .2)))), st(np.float32(a.get("beta", .5)))), st(1)), st(0))
        elif n.op_type == "HardSwish": y = d("Mul", x, d("Max", d("Min", d("Add", d("Mul", x, st(1 / 6)), st(.5)), st(1)), st(0)))
        elif n.op_type == "Softplus": y = d("Add", d("Max", x, st(0)), d("Log", d("Add", d("Exp", d("Neg", d("Abs", x))), st(1))))
        elif n.op_type == "DequantizeLinear" and len(n.input) > 1 and n.input[1] in wz.ini and math.prod(wz.ini[n.input[1]].dims) == 1:
            y = d("Cast", x, to=TP.DOUBLE)
            if len(n.input) > 2 and n.input[2]: y = d("Sub", y, d("Cast", n.input[2], to=TP.DOUBLE))
            y = d("Mul", y, n.input[1])
        elif n.op_type == "SimplifiedLayerNormalization" and a.get("axis", -1) == -1: y = norma(x, n.input[1], a.get("epsilon", 1e-5))
        elif n.op_type == "SkipSimplifiedLayerNormalization" and len(n.input) == 3:
            suma = d("Add", x, n.input[1]); y = norma(suma, n.input[2], a.get("epsilon", 1e-5))
            if len(n.output) > 3 and n.output[3]: w.append(h.make_node("Identity", [suma], [n.output[3]]))
        elif n.op_type == "RotaryEmbedding" and n.domain == "com.microsoft" and not a.get("interleaved", 0) and not a.get("rotary_embedding_dim", 0) and a.get("scale", 1.0) == 1.0:
            hd = 2 * wz.ini[n.input[2]].dims[1]
            y = d("Reshape", obrot(d("Reshape", x, i8(0, 0, -1, hd)), n.input[1], n.input[2], n.input[3]), d("Shape", x))
        elif n.op_type == "GroupQueryAttention" and not a.get("do_rotary", 0) and a.get("local_window_size", -1) == -1:
            G, K = a["num_heads"], a["kv_num_heads"]
            q, k, v = (d("Transpose", glowy(t, z), perm=[0, 2, 1, 3]) for t, z in zip(n.input[:3], (G, K, K)))
            ks = d("Concat", os(q, 0), i8(G), os(k, 2), os(k, 3), axis=0)      # każdą parę klucz i treść powtarzamy G/K razy
            pow_ = lambda t: d("Reshape", d("Tile", d("Unsqueeze", t, i8(2)), i8(1, 1, G // K, 1, 1)), ks)
            oc = d("MatMul", q, d("Transpose", pow_(k), perm=[0, 1, 3, 2]))
            oc = d("Mul", oc, st(np.float32(a["scale"]))) if a.get("scale") else d("Div", oc, d("Sqrt", d("Cast", os(k, 3), to=TP.DOUBLE)))
            m = d("Trilu", d("ConstantOfShape", d("Concat", os(q, 2), os(q, 2), axis=0), value=nh.from_array(np.array([-1e300]))), i8(1))
            y = d("Reshape", d("Transpose", d("MatMul", d("Softmax", d("Add", oc, m), axis=-1), pow_(v)), perm=[0, 2, 1, 3]), i8(0, 0, -1))
        else: w.append(n); continue
        w.append(h.make_node("Identity", [y], [o]))
    from z_onnx import Liczy
    return Liczy(g, w)


class Liczenie64(siec.Liczenie):
    """Kod szkicu w 64 bitach: te same działania i wagi, mniejsze zaokrąglenia."""
    def waga(self, nazwa, ks): return super().waga(nazwa, ks).astype(np.float64)

    def liczba(self, x): return np.float64(x)

    def __call__(self, op, a, ks, **k):
        a = [x.astype(np.float64) if isinstance(x, (np.ndarray, np.generic)) and x.dtype == np.float32 else x for x in a]
        x = a[0]
        if op == "gelu": return .5 * x * (1 + siec.erf(x / math.sqrt(2)))
        if op == "rotary":
            d = k["d"]
            kat = np.arange(x.shape[1])[:, None] * k["baza"] ** (-np.arange(0, d, 2) / d)
            p, q, c, s = x[..., :d // 2], x[..., d // 2:], np.cos(kat), np.sin(kat)
            return np.concatenate([p * c - q * s, q * c + p * s], -1)
        return super().__call__(op, a, ks, **k)


def kod64(prog, dane):
    zwykly, siec.Liczenie = siec.Liczenie, Liczenie64
    try: return prog.licz(*dane)
    finally: siec.Liczenie = zwykly


KROTNOSC = 8                                            # ile razy gorszy od samego oryginału w 32 bitach może być program w spornym miejscu


class Rozjemca:
    """Rozstrzyga miejsce, w którym różnica jest za duża. Wzorcem jest oryginał w 64 bitach. Program musi spełnić oba warunki:

    1. Policzony w 64 bitach daje to samo co wzorzec. Inaczej to inny rachunek, a nie szum.
    2. W postaci, w jakiej działa, myli się wobec wzorca najwyżej o granicę kolumny albo o KROTNOSC razy tyle, co oryginał w 32 bitach.
       Bez tego przeszedłby program poprawny na papierze, a chwiejny w działaniu.

    spokojne: wejścia, na których zwykły oryginał nie jest chwiejny. Na nich sprawdzamy samego rozjemcę."""
    def __init__(self, wz, wezly, prog, dane, spokojne):
        from z_onnx import Liczy, TOL, rozbiez
        self.w64, self.w32, self.prog, self.dane = oryginal64(wz, wezly), Liczy(wz, wezly), prog, dane
        if not spokojne: raise Nie("wszystkie próby są chwiejne")
        for we in spokojne[:3]:
            w = self.w32(we)
            if not rozbiez(self.w64(we), w)[0] <= TOL * max(float(np.abs(w[np.isfinite(w)]).max(initial=0)), 1e-6): raise Nie("oryginał w 64 bitach nie zgadza się ze zwykłym na spokojnej próbie")

    def szum(self, we):
        """Ile w tym miejscu myli się sam oryginał w 32 bitach, w każdej kolumnie. Liczby na wejściu przesuwamy też o jeden bit, bo jedna próba może trafić na zero."""
        from z_onnx import rozbiez
        s = rozbiez(self.w32(we), self.w64(we))[1]
        ulamki = [n for n, x in we.items() if np.asarray(x).dtype == np.float32]
        for kier in (-math.inf, math.inf) if ulamki else ():
            q = {n: np.nextafter(x, np.float32(kier)) if n in ulamki else x for n, x in we.items()}
            s = np.maximum(s, rozbiez(self.w32(q), self.w64(q))[1])
        return s

    def __call__(self, we, silnik, granica):
        """(czy to tylko szum, różnica programu w 64 bitach, różnica działającego programu, szum oryginału), wszystko wobec wzorca."""
        from z_onnx import KOL, rozbiez
        w = self.w64(we); dane = self.dane(we)
        q64, d64, sk = rozbiez(np.asarray(kod64(self.prog, dane)).reshape(w.shape), w)
        q32, d32, _ = rozbiez(np.asarray(silnik(*dane)).reshape(w.shape), w); s = self.szum(we)
        g = np.minimum(granica, 2 * KOL * sk)           # rozrzut małej kolumny w 32 bitach może być samym szumem
        return bool((d64 <= g).all() and (d32 <= np.maximum(g, KROTNOSC * s)).all()), q64, q32, float(s.max())
