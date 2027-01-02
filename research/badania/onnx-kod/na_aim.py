"""ONNX -> prawdziwy kod AIM (ramka rekordu, same liczby całkowite).

Użycie:  python na_aim.py MODEL.onnx WYNIK.aim [--wynik klasa|liczby] [--mnoznik 1/16]
                          [--ksztalt 1,64] [--bity N] [--opis]

Każdy element tensora jest tu sumą z wagami  c0*z0 + c1*z1 + ... + b.  Działania liniowe
(warstwa gęsta, splot, średnia, normalizacja, przestawienia, dodawanie gałęzi) łączą takie sumy.
Jedyne działanie nieliniowe to próg  prog(x) = x, gdy x > 0, w przeciwnym razie 0.
Relu, LeakyRelu, Clip, Abs, Max i MaxPool zapisujemy progami. Wszystko inne jest odmową.
"""
import argparse
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

GRANICA = 2**31 - 1          # największa liczba w ramce AIM
DZIALANIA = 4096             # limit działań jednej ramki
MAKS_LICZB = 200_000         # powyżej tego nie próbujemy nawet rozwijać
MAKS_ZMIENNYCH = 6000
RADA = "Splot liczy się osobno w każdym miejscu obrazu. Pomaga mniejszy obraz, większy krok albo mniej filtrów."


class Odmowa(Exception):
    pass


def wymagaj(warunek, tekst):
    if not warunek:
        raise Odmowa(tekst)


# Które wejścia mogą zależeć od danych. "jedno" oznacza najwyżej jedno naraz.
LINIOWE = {
    "Add": "wszystkie", "Sub": "wszystkie", "Sum": "wszystkie", "Mean": "wszystkie", "Concat": "wszystkie",
    "Neg": (0,), "Identity": (0,), "Mul": "jedno", "Div": (0,), "MatMul": "jedno", "Gemm": "gemm",
    "Conv": (0,), "AveragePool": (0,), "GlobalAveragePool": (0,), "ReduceMean": (0,), "ReduceSum": (0,),
    "BatchNormalization": (0,), "Reshape": (0,), "Flatten": (0,), "Transpose": (0,), "Squeeze": (0,),
    "Unsqueeze": (0,), "Slice": (0,), "Gather": (0,), "Split": (0,), "Expand": (0,), "Tile": (0,), "Pad": (0,),
}
# Stałe dodawane do wyniku. Przy odczycie wag zastępujemy je zerami, żeby duża stała nie zgubiła małej wagi.
DODAWANE = {"Add": None, "Sub": None, "Sum": None, "Mean": None, "Concat": None, "Gemm": (2,), "Conv": (2,), "Pad": (2,)}
WAZONE = {"MatMul", "Gemm", "Conv", "AveragePool", "GlobalAveragePool", "ReduceMean", "ReduceSum"}
KSZTALT = {"Identity", "Squeeze", "Reshape", "Flatten", "Unsqueeze"}
KONCOWE = {"Softmax", "LogSoftmax", "ArgMax"}


class Siec:
    """Zmienne: najpierw wejścia, potem progi. Wiersz to (współczynniki, wyraz wolny)."""

    def __init__(self, ile, mnoznik):
        self.ile = ile
        self.mnoznik = float(mnoznik)
        self.progi = []                      # wiersze [c..., b] dla kolejnych progów
        self.gora = [255.0 * abs(self.mnoznik)] * ile
        self.dol = [0.0] * ile
        self.pamiec = {}
        self.zrodla = []                     # nazwa węzła, z którego pochodzi próg

    @property
    def n(self):
        return self.ile + len(self.progi)

    def zakres(self, w):
        c = w[:-1]
        g = np.array(self.gora[:len(c)])
        return float(np.minimum(c, 0) @ g + w[-1]), float(np.maximum(c, 0) @ g + w[-1])

    def suma(self, w, skad):
        """Suma pośrednia jako osobna zmienna, przesunięta tak, żeby nigdy nie była ujemna."""
        if np.count_nonzero(w[:-1]) < 2:
            return w
        lo, _ = self.zakres(w)
        x = w.copy()
        x[-1] -= lo
        r = self.prog(x, skad, True).copy()
        r[-1] += lo
        return r

    def prog(self, w, skad, zawsze=False):
        """Wiersz oznaczający prog(w), szerokości n+1 po ewentualnym dodaniu zmiennej."""
        lo, hi = self.zakres(w)
        if lo >= 0 and not zawsze:
            return w
        if hi <= 0:
            return np.zeros(1)
        klucz = np.trim_zeros(w[:-1], "b").tobytes() + b"|" + np.float64(w[-1]).tobytes()
        if klucz not in self.pamiec:
            wymagaj(self.n < MAKS_ZMIENNYCH, f"Sieć jest za duża: ponad {MAKS_ZMIENNYCH} progów, a jeden program AIM mieści około 2000 mnożeń. " + RADA)
            self.pamiec[klucz] = self.n
            self.progi.append(w.copy())
            self.gora.append(hi)
            self.dol.append(0.0)
            self.zrodla.append(skad)
        r = np.zeros(self.pamiec[klucz] + 2)
        r[-2] = 1
        return r


def poszerz(m, n):
    """[..., k+1] -> [..., n+1], wyraz wolny zawsze na końcu."""
    if m.shape[-1] == n + 1:
        return m
    r = np.zeros(m.shape[:-1] + (n + 1,))
    r[..., :m.shape[-1] - 1] = m[..., :-1]
    r[..., -1] = m[..., -1]
    return r


def zloz(wiersze, ksztalt, n):
    return np.stack([poszerz(w, n) for w in wiersze]).reshape(tuple(ksztalt) + (n + 1,)) if wiersze else np.zeros(tuple(ksztalt) + (n + 1,))


def sesja(model):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.log_severity_level = 1, 4
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL     # optymalizacja potrafi zmienić wynik o 1%
    return ort.InferenceSession(model.SerializeToString(), o, providers=["CPUExecutionProvider"])


def samokontrola(model, s, Z, mnoznik, ksztalt, koniec, ile=200):
    """Rozłożona sieć musi dać te same liczby co oryginał w ONNX Runtime, także przed końcowym Softmax albo ArgMax."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    if koniec:
        m.graph.output.append(onnx.ValueInfoProto(name=koniec[2]))
    ses = sesja(m)
    we = ses.get_inputs()[0]
    typ = {"tensor(float)": np.float32, "tensor(double)": np.float64, "tensor(uint8)": np.uint8, "tensor(int64)": np.int64, "tensor(int32)": np.int32}[we.type]
    r = np.random.default_rng(0)
    X = r.integers(0, 256, (ile, s.ile))
    X[0], X[1] = 0, 255
    X[2:40] = r.choice([0, 255], (38, s.ile))
    X[40:80] = np.where(r.random((40, s.ile)) < .8, 0, X[40:80])
    a = licz_float(s, Z, X)
    W = [ses.run(None, {we.name: (x * float(mnoznik)).astype(typ).reshape(ksztalt)}) for x in X]
    b = np.stack([np.asarray(v[-1], np.float64).reshape(-1) for v in W])
    wymagaj(np.isfinite(b).all(), "ONNX Runtime zwraca nieskończoność albo NaN dla zwykłych wejść.")
    wymagaj(a.shape == b.shape, "Samokontrola: inna liczba wyników niż w ONNX Runtime.")
    skala = np.abs(Z[:, :-1]) @ np.array(s.gora) + np.abs(Z[:, -1])
    wymagaj((np.abs(a - b) <= 1e-4 * skala + 1e-30).all(), "Samokontrola: po rozłożeniu sieć daje inne liczby niż ONNX Runtime. Nie zapisuję kodu.")
    if koniec and koniec[0] == "ArgMax":
        c = [np.asarray(v[0]).reshape(-1) for v in W]
        wymagaj(all(x.size == 1 for x in c), "Samokontrola: ArgMax daje więcej niż jedną liczbę.")
        u = np.sort(a, 1)
        pewne = u[:, -1] - u[:, -2] > 1e-4 * skala.max() if a.shape[1] > 1 else np.zeros(ile, bool)
        wymagaj((a.argmax(1) == np.concatenate(c))[pewne].all(), "Samokontrola: inny numer wyniku niż w ONNX Runtime.")


class Wykonawca:
    def __init__(self, model):
        self.opset = [o for o in model.opset_import if o.domain in ("", "ai.onnx")]
        wymagaj(len({o.version for o in self.opset}) == 1, "Brak jednej wersji zestawu działań ONNX.")
        self.wersja = self.opset[0].version
        self.ir = model.ir_version

    def ort(self, wezel, wejscia):
        """Jedno działanie w ONNX Runtime."""
        nazwy = list(dict.fromkeys(x for x in wezel.input if x))
        vi = [helper.make_tensor_value_info(x, helper.np_dtype_to_tensor_dtype(np.asarray(wejscia[x]).dtype), list(np.shape(wejscia[x]))) for x in nazwy]
        g = helper.make_graph([wezel], "g", vi, [onnx.ValueInfoProto(name=x) for x in wezel.output if x])
        try:
            ses = sesja(helper.make_model(g, opset_imports=self.opset, ir_version=self.ir))
            return lambda d: ses.run(None, {x: np.asarray(d[x]) for x in nazwy})
        except Exception as e:
            raise Odmowa(f"ONNX Runtime nie uruchamia działania {wezel.op_type} ({str(e).splitlines()[0][:150]}).")

    def stala(self, wezel, wejscia):
        if wezel.op_type == "Constant":
            return ReferenceEvaluator(self.maly(wezel, {})).run(None, {})
        return self.ort(wezel, wejscia)(wejscia)

    def maly(self, wezel, wejscia):
        vi = [helper.make_tensor_value_info(x, helper.np_dtype_to_tensor_dtype(wejscia[x].dtype), None) for x in dict.fromkeys(x for x in wezel.input if x)]
        return helper.make_model(helper.make_graph([wezel], "g", vi, [onnx.ValueInfoProto(name=x) for x in wezel.output if x]), opset_imports=self.opset, ir_version=self.ir)

    def liniowe(self, wezel, wejscia, gdzie):
        """Działanie liniowe w float64. Wzorcowa implementacja biblioteki onnx myli się w kilku miejscach
        (normalizacja, okna, stare wersje), dlatego każde działanie porównujemy na liczbach z ONNX Runtime.
        Zwraca f(dane, stale): przy stale=False bez stałych dodawanych do wyniku, czyli same wagi."""
        op, skad = wezel.op_type, list(wezel.input)
        nd = onnx.NodeProto()                     # każde miejsce ma własną nazwę, bo ta sama stała bywa wagą i wyrazem wolnym
        nd.CopyFrom(wezel)
        del nd.input[:]
        nd.input.extend(f"we{i}" if x else "" for i, x in enumerate(skad))
        miejsca = [i for i, x in enumerate(skad) if x]
        uloz = lambda d: {f"we{i}": np.asarray(d[skad[i]]) for i in miejsca}
        maly = lambda d: {x: (v.astype(np.float32) if v.dtype.kind == "f" else v) for x, v in d.items()}
        wzor = uloz(wejscia)
        w_ort = self.ort(nd, maly(wzor))
        if op == "BatchNormalization":
            eps = next((a.f for a in wezel.attribute if a.name == "epsilon"), float(np.float32(1e-5)))
            def licz(d, stale):
                x, sk, b, sr, war = (np.asarray(d[f"we{i}"], np.float64) for i in range(5))
                k = (-1,) + (1,) * (x.ndim - 2)
                m = (sk / np.sqrt(war + eps)).reshape(k)
                return [x * m + ((b.reshape(k) - sr.reshape(k) * m) if stale else 0)]
        elif op in ("AveragePool", "GlobalAveragePool"):
            obraz = wzor["we0"].shape[2:]
            n = int(np.prod(obraz))
            wymagaj(n <= 5000, f"{gdzie}: za duży obraz.")
            jeden = np.eye(n, dtype=np.float32).reshape((n, 1) + obraz)
            t = np.asarray(self.ort(nd, {"we0": jeden})({"we0": jeden})[0], np.float64)
            po, t = t.shape[2:], t.reshape(n, -1)
            waga = np.zeros_like(t)               # waga to dokładnie 1/liczba pól, a nie jej zapis w float32
            waga[t > 0] = 1 / np.rint(1 / t[t > 0])
            licz = lambda d, stale: [(d["we0"].reshape(-1, n) @ waga).reshape(d["we0"].shape[:2] + po)]
        else:
            ktore = DODAWANE.get(op, ())
            zera = [i for i in miejsca if (ktore is None or i in ktore) and skad[i] in self.stale_we]
            if op == "Gemm" and skad[0] in self.stale_we and skad[1] in self.stale_we:
                zera = [0]                        # od danych zależy tylko C, więc A*B jest stałą
            goly = onnx.NodeProto()
            goly.CopyFrom(nd)
            if op == "Pad":                       # do wersji 10 wypełnienie jest atrybutem
                for a in goly.attribute:
                    if a.name == "value":
                        a.f = 0.0
            pelny, bez = ReferenceEvaluator(self.maly(nd, wzor)), ReferenceEvaluator(self.maly(goly, wzor))
            def licz(d, stale):
                if stale:
                    return pelny.run(None, d)
                return bez.run(None, {**d, **{f"we{i}": np.zeros_like(d[f"we{i}"]) for i in zera}})
        f = lambda d, stale=True: licz(uloz(d), stale)
        r = np.random.default_rng(3)
        d = {x: (np.asarray(v) if x in self.stale_we else r.standard_normal(np.shape(v))) for x, v in wejscia.items()}
        d0 = {x: (v if x in self.stale_we else np.zeros_like(v)) for x, v in d.items()}
        try:
            a, b, c, wagi, zero = f(d), w_ort(maly(uloz(d))), f(d0), f(d, False), f(d0, False)
        except Exception as e:
            raise Odmowa(f"Nie umiem policzyć działania {gdzie} ({str(e).splitlines()[0][:150]}).")
        zgodne = len(a) == len(b) and all(np.shape(x) == np.shape(y) and np.allclose(x, y, rtol=1e-3, atol=1e-4 * (1e-30 + np.abs(y).max(initial=0))) for x, y in zip(a, b))
        wymagaj(zgodne, f"{gdzie}: biblioteka onnx i ONNX Runtime liczą to działanie różnie.")
        # Całość = wagi razy dane + stała. Gdyby stała przeciekła do wag, tutaj to widać.
        liniowe = all(not np.any(o) and np.allclose(x - y, w, rtol=0, atol=1e-9 * (np.abs(x).max(initial=0) + np.abs(y).max(initial=0) + np.abs(w).max(initial=0)))
                      for x, y, w, o in zip(a, c, wagi, zero))
        wymagaj(liniowe, f"{gdzie}: nie umiem oddzielić wag od stałych.")
        return f


def staly(d):
    """Rozmiar podany na stałe. Zero i liczby ujemne (-1) oznaczają rozmiar dowolny."""
    return d.HasField("dim_value") and d.dim_value > 0


def rozloz(model, mnoznik=1.0, ksztalt=None, posrednie=False):
    """Zwraca (siec, wiersze wyniku, kształt wyniku, uwagi, koniec). Pośrednie: sumy wchodzące do kolejnej warstwy są zmiennymi."""
    g = model.graph
    obce = sorted({f"{n.domain}.{n.op_type}" for n in g.node if n.domain not in ("", "ai.onnx")})
    wymagaj(not obce, f"Graf używa działań spoza standardu ONNX: {', '.join(obce[:5])}. Wyeksportuj samą sieć, a przygotowanie danych zrób przed nią.")
    wymagaj(not g.sparse_initializer, "Rzadkie wagi nie są obsługiwane.")
    wymagaj(not any(t.data_location == onnx.TensorProto.EXTERNAL for t in g.initializer),
            "Wagi leżą w osobnym pliku. Ten konwerter jest dla małych sieci w jednym pliku.")
    liczb = sum(int(np.prod(t.dims, dtype=np.int64)) for t in g.initializer)
    wymagaj(liczb <= MAKS_LICZB, f"Sieć ma {liczb:,} liczb. Jeden program AIM ma {DZIALANIA} działań, ".replace(",", " ") +
            f"więc mieści około {DZIALANIA // 2} wag.")
    stale = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    wej = [v for v in g.input if v.name not in stale]
    wymagaj(len(wej) == 1, f"Potrzebne jest dokładnie jedno wejście, a graf ma {len(wej)}.")
    wymagaj(len(g.output) == 1, f"Potrzebne jest dokładnie jedno wyjście, a graf ma {len(g.output)}: {', '.join(v.name for v in g.output[:6])}. Zostaw jedno, najlepiej wynik przed Softmax.")
    t = wej[0].type.tensor_type
    wymagaj(t.HasField("shape"), "Wejście nie ma podanego kształtu.")
    if ksztalt is None:
        ksztalt = [d.dim_value if staly(d) else (1 if i == 0 else 0) for i, d in enumerate(t.shape.dim)]
        wymagaj(all(k > 0 for k in ksztalt), f"Kształt wejścia nie jest ustalony. Podaj go, np. --ksztalt {",".join(str(k or 8) for k in ksztalt)}.")
    else:
        wymagaj(len(ksztalt) == len(t.shape.dim) and all(k > 0 and (not staly(d) or d.dim_value == k)
                for d, k in zip(t.shape.dim, ksztalt)), "Podany kształt nie pasuje do wejścia modelu.")
    ile = int(np.prod(ksztalt))
    wymagaj(1 <= ile <= 4096, f"Wejście ma {ile} liczb, a rekord AIM mieści do 4096 bajtów.")
    s = Siec(ile, mnoznik)
    # Zmienną jest sam bajt, mnożnik wchodzi do współczynnika.
    s.gora = [255.0] * ile
    m = np.zeros((ile, ile + 1))
    m[np.arange(ile), np.arange(ile)] = float(mnoznik)
    TP = onnx.TensorProto
    ulamki, calk = {TP.FLOAT, TP.DOUBLE}, {TP.UINT8: (0, 255), TP.INT32: (-2**31, 2**31 - 1), TP.INT64: (-2**63, 2**63 - 1)}
    wymagaj(t.elem_type in ulamki or t.elem_type in calk, "Nieobsługiwany typ wejścia (float16 zaokrągla po drodze, więc odmawiam).")
    wymagaj(t.elem_type in ulamki or float(mnoznik) == 1.0, "Model sam przyjmuje bajty (liczby całkowite), więc pomiń --mnoznik.")
    zm = {wej[0].name: m.reshape(tuple(ksztalt) + (ile + 1,))}
    calkowite = {wej[0].name} if t.elem_type in calk else set()
    w = Wykonawca(model)
    potrzebne = {g.output[0].name}                # działania, od których wynik nie zależy, pomijamy
    zywe = set()
    for i in range(len(g.node) - 1, -1, -1):
        if potrzebne & set(x for x in g.node[i].output if x):
            zywe.add(i)
            potrzebne |= set(g.node[i].input)
    uwagi, kon = [], {}                           # kon: tensor za Softmax/ArgMax -> (działanie, opis, tensor przed nim)
    if len(zywe) < len(g.node):
        uwagi.append(f"Pominięte działania, od których wynik nie zależy: {len(g.node) - len(zywe)}.")
    losowe = ("RandomNormal", "RandomUniform", "RandomNormalLike", "RandomUniformLike", "Bernoulli", "Multinomial", "If", "Loop", "Scan")
    for nr, nd in enumerate(g.node):
        if nr not in zywe:
            continue
        op, gdzie = nd.op_type, f"{nd.op_type} ({nd.name or 'działanie ' + str(nr)})"
        uzyte = [x for x in nd.input if x]
        wyjscia = [x for x in nd.output if x]
        for x in uzyte:
            wymagaj(x in stale or x in zm, f"{gdzie}: nieznane wejście {x!r}.")
        sym = [i for i, x in enumerate(nd.input) if x in zm]
        if not sym:
            wymagaj(op not in losowe, f"Nieobsługiwane działanie: {gdzie}.")
            for nazwa, v in zip(wyjscia, w.stala(nd, {x: stale[x] for x in uzyte})):
                stale[nazwa] = np.asarray(v)
            continue
        at = {a.name: helper.get_attribute_value(a) for a in nd.attribute}
        we = nd.input[sym[0]]
        X = zm[we]
        ks = X.shape[:-1]
        if op in ("Shape", "Size"):               # znane z góry, nie zależą od liczb
            stale[wyjscia[0]] = np.array(ks, np.int64)[slice(at.get("start", 0), at.get("end"))] if op == "Shape" else np.array(int(np.prod(ks)), np.int64)
            continue
        k = next((kon[x] for x in uzyte if x in kon), None)
        if k:
            po = op in KSZTALT or op == "Cast" and (at["to"] in ulamki or k[0] == "ArgMax" and at["to"] in calk)
            wymagaj(sym == [0] and (po or op == "ArgMax" and k[0] != "ArgMax"),
                    f"Po {k[0]} jest jeszcze {gdzie}. {k[0]} umiemy pominąć tylko na samym końcu.")
            if op != "ArgMax":
                kon[wyjscia[0]] = k
        if op == "Dropout":
            wymagaj(sym == [0] and not (len(nd.input) > 2 and nd.input[2] and bool(np.any(stale[nd.input[2]]))) and
                    not (w.wersja < 7 and not at.get("is_test", 0)), f"{gdzie}: tryb uczenia.")
            wymagaj(len(wyjscia) == 1, f"{gdzie}: użyta maska.")
            zm[wyjscia[0]] = X
            continue
        if op == "Cast":
            cel = at["to"]
            wymagaj(cel in ulamki or cel in calk, f"{gdzie}: ten typ liczb zaokrągla albo ucina wartości.")
            if cel in calk and not (k and k[0] == "ArgMax"):
                wymagaj(we in calkowite, f"{gdzie}: zamiana na liczby całkowite ucina ułamki.")
                a, b = calk[cel]
                for x in X.reshape(-1, X.shape[-1]):
                    lo, hi = s.zakres(x)
                    wymagaj(a <= lo and hi <= b, f"{gdzie}: wartości nie mieszczą się w nowym typie.")
            if cel in calk:
                calkowite.add(wyjscia[0])
            zm[wyjscia[0]] = X
            continue
        if op in KONCOWE:
            os_ = at.get("axis", 0 if op == "ArgMax" else (-1 if w.wersja >= 13 else 1))
            wymagaj(-len(ks) <= os_ < max(1, len(ks)), f"{gdzie}: zła oś.")
            dl = int(np.prod(ks[os_:])) if op != "ArgMax" and w.wersja < 13 else (ks[os_] if ks else 1)
            wymagaj(dl == int(np.prod(ks)), f"{gdzie}: nie obejmuje całego wyniku.")
            wymagaj(not at.get("select_last_index", 0), f"{gdzie}: remis wygrywa ostatni indeks.")
            wymagaj(we not in calkowite, f"{gdzie}: rachunek na liczbach całkowitych.")
            kon[wyjscia[0]] = (op, gdzie, k[2] if k else we)
            uwagi.append(f"{op} na końcu pominięty: nie zmienia numeru największego wyniku.")
            zm[wyjscia[0]] = X
            continue
        if op in LINIOWE:
            wymagaj(we not in calkowite or op in KSZTALT | {"Transpose", "Slice", "Gather", "Concat", "Split"} or k,
                    f"{gdzie}: rachunek na liczbach całkowitych.")
            if k and k[0] == "ArgMax":            # jedna liczba, zmienia się tylko kształt
                zm[wyjscia[0]] = X
                continue
            r = LINIOWE[op]
            dozw = (len(sym) == 1 if r == "jedno" else r == "wszystkie" or
                    (not {0, 1} <= set(sym) if r == "gemm" else set(sym) <= set(r)))
            wymagaj(dozw, f"{gdzie}: mnoży lub dzieli przez wartość zależną od danych.")
            if op == "BatchNormalization":
                wymagaj(not at.get("training_mode", 0) and len(wyjscia) == 1 and w.wersja >= 9 and len(uzyte) == 5, f"{gdzie}: tryb uczenia albo stara wersja.")
            if posrednie and op in WAZONE:
                for x in {nd.input[i] for i in sym}:
                    zm[x] = zloz([s.suma(v, gdzie) for v in zm[x].reshape(-1, zm[x].shape[-1])], zm[x].shape[:-1], s.n)
            n = s.n
            d0 = {x: (stale[x].astype(np.float64) if stale[x].dtype.kind == "f" or op == "Concat" else stale[x]) for x in uzyte if x in stale}
            Y = {x: poszerz(zm[x], n) for x in uzyte if x in zm}
            w.stale_we = set(d0)
            f = w.liniowe(nd, {**d0, **{x: v[..., n] for x, v in Y.items()}}, gdzie)
            wolne = [np.asarray(v, np.float64) for v in f({**d0, **{x: v[..., n] for x, v in Y.items()}})]
            wyn = [np.zeros(v.shape + (n + 1,)) for v in wolne]
            for j in range(n):
                kol = {x: v[..., j] for x, v in Y.items()}
                if any(v.any() for v in kol.values()):
                    for y, o in zip(f({**d0, **kol}, False), wyn):
                        o[..., j] = y
            for nazwa, o, v in zip(wyjscia, wyn, wolne):
                o[..., n] = v
                wymagaj(np.isfinite(o).all(), f"{gdzie}: nieskończona albo nieokreślona waga.")
                wymagaj(np.abs(o).max(initial=0) <= 1e12, f"{gdzie}: liczby większe niż 1e12 gubią małe wagi.")
                zm[nazwa] = o
                if we in calkowite:
                    calkowite.add(nazwa)
            continue
        wymagaj(not (set(nd.input) & calkowite), f"{gdzie}: rachunek na liczbach całkowitych.")
        plaskie = X.reshape(-1, X.shape[-1])
        if op in ("Relu", "LeakyRelu", "PRelu", "Abs", "Clip"):
            wymagaj(sym == [0], f"{gdzie}: parametr zależny od danych.")
            a = None
            if op == "PRelu":
                a = np.broadcast_to(stale[nd.input[1]].astype(float), ks).reshape(-1)
            elif op == "LeakyRelu":
                a = np.full(len(plaskie), float(at.get("alpha", 0.01)))
            wymagaj(a is None or np.isfinite(a).all() and np.abs(a).max(initial=0) <= 1e12, f"{gdzie}: nieskończony parametr.")
            if op == "Clip":
                gr = [at.get("min"), at.get("max")]
                for i in (1, 2):
                    if len(nd.input) > i and nd.input[i]:
                        v = np.asarray(stale[nd.input[i]]).reshape(-1)
                        wymagaj(v.size == 1, f"{gdzie}: granica musi być jedną liczbą.")
                        gr[i - 1] = float(v[0])
                lo, hi = (-np.inf if gr[0] is None else gr[0]), (np.inf if gr[1] is None else gr[1])
                wymagaj(lo <= hi, f"{gdzie}: dolna granica ponad górną.")
            wyn = []
            for i, x in enumerate(plaskie):
                if op == "Clip":                      # granicy, której wartość nie przekroczy, nie ruszamy
                    if s.zakres(x)[0] < lo:
                        y = x.copy(); y[-1] -= lo
                        x = s.prog(y, gdzie).copy(); x[-1] += lo
                    if s.zakres(x)[1] > hi:           # min(x, hi) = hi - prog(hi - x)
                        y = -x; y[-1] += hi
                        x = -s.prog(y, gdzie); x[-1] += hi
                    wyn.append(x)
                    continue
                p = s.prog(x, gdzie)
                if op == "Relu":
                    wyn.append(p)
                else:
                    k1, k2 = (a[i], 1 - a[i]) if op != "Abs" else (-1.0, 2.0)
                    wyn.append(k1 * poszerz(x, s.n) + k2 * poszerz(p, s.n))
            zm[wyjscia[0]] = zloz(wyn, ks, s.n)
        elif op in ("Max", "Min", "MaxPool", "GlobalMaxPool", "ReduceMax"):
            znak = -1.0 if op == "Min" else 1.0
            n = s.n
            if op in ("Max", "Min"):
                wart = [poszerz(zm[x], n) if x in zm else
                        np.concatenate([np.zeros(stale[x].shape + (n,)), stale[x].astype(float)[..., None]], -1) for x in nd.input]
                kss = np.broadcast_shapes(*[v.shape[:-1] for v in wart])
                wart = [np.broadcast_to(v, kss + (n + 1,)).reshape(-1, n + 1) for v in wart]
                grupy = [[v[i] for v in wart] for i in range(int(np.prod(kss)))]
            else:
                wymagaj(sym == [0] and len(wyjscia) == 1, f"{gdzie}: nieobsługiwana postać.")
                d0 = {x: stale[x] for x in uzyte if x in stale}
                f = w.ort(nd, {**d0, we: np.zeros(ks, np.float32)})
                grupy = None
                for i in range(len(plaskie)):
                    e = np.zeros(len(plaskie), np.float32); e[i] = 1
                    y = np.asarray(f({**d0, we: e.reshape(ks)})[0])
                    if grupy is None:
                        kss, grupy = y.shape, [[] for _ in range(y.size)]
                    for j in np.flatnonzero(y.reshape(-1) > .5):
                        grupy[j].append(plaskie[i])
                wymagaj(all(grupy), f"{gdzie}: puste okno.")
            wyn = []
            for gr in grupy:
                b = None
                for x in gr:
                    x = znak * x
                    wymagaj(not np.isnan(x).any() and x[-1] != np.inf, f"{gdzie}: nieskończona albo nieokreślona wartość.")
                    if x[-1] == -np.inf:              # nigdy nie wygra
                        continue
                    if b is None:
                        b = x
                        continue
                    q = max(len(b), len(x)) - 1
                    d = poszerz(x, q) - poszerz(b, q)
                    lo, hi = s.zakres(d)
                    if lo >= 0:
                        b = x
                    elif hi > 0:                      # max(b, x) = b + prog(x - b)
                        p = s.prog(d, gdzie)
                        b = poszerz(b, s.n) + poszerz(p, s.n)
                wymagaj(b is not None, f"{gdzie}: nieskończona wartość.")
                wyn.append(znak * b)
            zm[wyjscia[0]] = zloz(wyn, kss, s.n)
        else:
            wymagaj(op != "Sigmoid" or wyjscia[0] != g.output[0].name, f"{gdzie} na końcu: usuń je z modelu. "
                    "Wynik większy od 0 znaczy to samo co prawdopodobieństwo większe od 50%.")
            raise Odmowa(f"AIM nie ma odpowiednika działania {gdzie}. Obsługiwane są sumy z wagami i progi "
                         "(warstwy gęste, sploty, Relu, Clip, Max, średnie, przestawienia).")
        wymagaj(np.isfinite(zm[wyjscia[0]]).all() and np.abs(zm[wyjscia[0]]).max(initial=0) <= 1e12, f"{gdzie}: za duże albo nieokreślone liczby.")
    nazwa = g.output[0].name
    wymagaj(nazwa in zm, "Wynik nie zależy od wejścia.")
    Z = poszerz(zm[nazwa], s.n)
    return s, Z.reshape(-1, s.n + 1), Z.shape[:-1], uwagi, kon.get(nazwa)


def wejscie_ksztalt(model):
    stale = {t.name for t in model.graph.initializer}
    v = next(v for v in model.graph.input if v.name not in stale)
    return [d.dim_value if staly(d) else 1 for d in v.type.tensor_type.shape.dim]


def licz_float(s, Z, X):
    """Sieć po rozłożeniu, policzona w float64 (do sprawdzenia samego rozkładu)."""
    V = np.zeros((len(X), s.n))
    V[:, :s.ile] = X
    for i, r in enumerate(s.progi):
        k = len(r) - 1
        V[:, s.ile + i] = np.maximum(V[:, :k] @ r[:k] + r[-1], 0)
    return V @ Z[:, :-1].T + Z[:, -1]


class Calkowita:
    """Ta sama sieć w liczbach całkowitych, z udowodnioną górną granicą błędu."""

    def __init__(self, s, Z, bity, bity_h):
        self.s, self.Z = s, Z
        n = s.n
        uz = set(np.flatnonzero(Z[:, :-1].any(0)).tolist())
        for v in range(n - 1, s.ile - 1, -1):          # tylko progi potrzebne do wyniku
            if v in uz:
                uz |= set(np.flatnonzero(s.progi[v - s.ile][:-1]).tolist())
        self.uzyte = sorted(v for v in uz if v >= s.ile)
        self.S = np.ones(n)                             # liczba całkowita = wartość * S
        self.maks = np.full(n, 255.0)                   # górna granica, którą zna kompilator
        self.blad = np.zeros(n)
        self.w = {}
        grupy = defaultdict(list)                       # ten sam filtr w wielu miejscach
        poziom = np.zeros(n, int)
        for v in self.uzyte:
            r = s.progi[v - s.ile]
            nz = np.flatnonzero(r[:-1])
            poziom[v] = 1 + max((poziom[k] for k in nz), default=0)
            grupy[(poziom[v], r[nz].tobytes(), r[-1].tobytes())].append(v)
        self.poziom = poziom
        self.grupa = {}
        for (p, _, _), lista in sorted(grupy.items(), key=lambda x: (x[0][0], x[1][0])):
            # Wspólna skala wejść w grupie jest potrzebna, żeby filtr miał te same liczby.
            kolumny = [np.flatnonzero(s.progi[v - s.ile][:-1]) for v in lista]
            if len(lista) > 1 and any((self.S[k] != self.S[kolumny[0]]).any() for k in kolumny):
                podzial = defaultdict(list)
                for v, k in zip(lista, kolumny):
                    podzial[self.S[k].tobytes()].append(v)
                czesci = list(podzial.values())
            else:
                czesci = [lista]
            for cz in czesci:
                self._progi(cz, bity, bity_h)
        self.A = min(self._skala(Z[i], bity) for i in range(len(Z)))
        if self.A == np.inf:
            self.A = 2.0**20
        wymagaj(0 < self.A < 1e30, "Wagi są zbyt małe albo zbyt duże, żeby zapisać je liczbami całkowitymi.")
        self.wynik = [self._calk(Z[i], self.A) for i in range(len(Z))]
        self.blad_wyniku = np.array([self._blad(Z[i], *self.wynik[i][:3], self.A) for i in range(len(Z))])

    def _skala(self, r, bity):
        nz = np.flatnonzero(r[:-1])
        if not len(nz):
            return 2**30 / abs(r[-1]) if r[-1] else np.inf     # wiersz zerowy nie ogranicza skali
        c = np.abs(r[nz]) / self.S[nz]
        return min((2**bity - 1) / c.max(), 2**30 / (c @ self.maks[nz] + abs(r[-1])))

    def _calk(self, r, A):
        nz = np.flatnonzero(r[:-1])
        w = np.rint(r[nz] * A / self.S[nz]).astype(np.int64)
        return nz[w != 0], w[w != 0], int(np.rint(r[-1] * A)), nz

    def _blad(self, r, k, w, b, A):
        d = -r[:-1].copy()
        d[k] += w * self.S[k] / A
        g = np.array(self.s.gora[:len(d)])
        stala = b / A - r[-1]
        return (np.abs(w * self.S[k] / A) @ self.blad[k]
                + max(np.maximum(d, 0) @ g + stala, np.maximum(-d, 0) @ g - stala)) * (1 + 1e-9) + 1e-11 * (np.abs(r[:-1]) @ g + abs(r[-1]))

    def _progi(self, lista, bity, bity_h):
        s = self.s
        A = min(self._skala(s.progi[v - s.ile], bity) for v in lista)
        wymagaj(0 < A < 1e30, "Wagi są zbyt małe albo zbyt duże, żeby zapisać je liczbami całkowitymi.")
        cal = {v: self._calk(s.progi[v - s.ile], A) for v in lista}
        gora = max(int(max(np.maximum(w, 0) @ self.maks[k] + b, np.maximum(-w, 0) @ self.maks[k] - b)) for k, w, b, _ in cal.values())
        D = max(1, -(-gora // 2**bity_h))
        for v, (k, w, b, _) in cal.items():
            r = s.progi[v - s.ile]
            self.blad[v] = self._blad(r, k, w, b, A) + (0.5 * D / A if D > 1 else 0)
            self.S[v] = A / D
            m = max(int(np.maximum(w, 0) @ self.maks[k] + b + D // 2), int(np.maximum(-w, 0) @ self.maks[k] - b - D // 2), 0)
            self.maks[v] = m // D
            self.w[v] = (k, w, b + (D // 2 if D > 1 else 0), D)
            self.grupa[v] = lista[0] if len(lista) > 1 else None

    def licz(self, X):
        V = np.zeros((len(X), self.s.n), np.int64)
        V[:, :self.s.ile] = X
        for v in self.uzyte:
            k, w, b, D = self.w[v]
            V[:, v] = np.maximum(V[:, k] @ w + b, 0) // D
        return np.stack([V[:, k] @ w + b for k, w, b, _ in self.wynik], 1)


def w_gore(x):
    """Trzy cyfry, zaokrąglone w górę, żeby podana granica była prawdziwa."""
    t = f"{x:.3g}"
    return t if float(t) >= x else f"{x * 1.01:.3g}"


def suma(k, w, b, nazwa):
    """Najpierw składniki dodatnie, potem odejmowane: AIM mnoży tylko liczby nieujemne."""
    cz = []
    for znak in (1, -1):
        for v, x in zip(k, w):
            if x * znak > 0:
                cz.append(("+" if znak > 0 else "-", nazwa(v) if abs(x) == 1 else f"{nazwa(v)} * {abs(x)}"))
    if b > 0 or not cz:
        cz.insert(0, ("+", str(b)))
    elif b < 0:
        cz.append(("-", str(-b)))
    if cz[0][0] == "-":
        cz.insert(0, ("+", "0"))
    return cz


def zawin(poczatek, cz, koniec="", wciecie=8, szer=110):
    linie, l = [], poczatek
    for i, (z, t) in enumerate(cz):
        d = t if i == 0 else f" {z} {t}" if z else " " + t
        if len(l) + len(d) > szer:
            linie.append(l)
            l = " " * wciecie + d.lstrip()
        else:
            l += d
    return "\n".join(linie + [l + koniec])


def bity_typu(m):
    return max(1, int(m).bit_length())


def napisz(c, plik, wynik, uwagi, mnoznik):
    s = c.s
    wart = {v: f"w{i}" for i, v in enumerate(c.uzyte)}
    nazwa = lambda v: f"x.p[{v}]" if v < s.ile else wart[v]
    plik = "".join(z if z.isprintable() else "?" for z in plik)
    t = [f"# Sieć z pliku {plik} zapisana jako zwykły kod AIM. Wygenerowane przez na_aim.py.",
         f"# Wejście: liczba bajtów {s.ile}. Progi (neurony): {len(c.uzyte)}. Liczba wyników: {len(c.wynik)}.",
         f"# Wagi są zaokrąglone. Wynik * {float(c.A)!r} = liczba całkowita, błąd najwyżej {w_gore(c.blad_wyniku.max())}."]
    if mnoznik != 1:
        t.append(f"# Sieć dostaje bajt pomnożony przez {mnoznik}.")
    t += ["# " + u for u in uwagi]
    t += ["", f"record Wejscie {{ p: [u8; {s.ile}] }}", ""]
    if c.uzyte:
        t += ["# Próg: liczby ujemne zamienia na 0.",
              "immutable fn prog(n: i32) -> u31 { return if n > 0 { abs(n) } else { 0 } }", ""]
    filtry, wywolania = {}, {}
    for v in c.uzyte:
        g = c.grupa[v]
        k, w, b, D = c.w[v]
        if g is None or len(k) < 2 or len(k) > 64:
            continue
        klucz = (g, w.tobytes(), b, D)
        filtry.setdefault(klucz, []).append(v)
    nr = 0
    for (g, _, b, D), lista in filtry.items():
        if len(lista) < 2:
            continue
        k0, w = c.w[lista[0]][:2]
        typy = [f"u{max(bity_typu(c.maks[c.w[v][0][i]]) for v in lista)}" for i in range(len(k0))]
        par = [f"a{i}" for i in range(len(k0))]
        gora = max(int(c.maks[v]) for v in lista)
        # Granica liczona z typów parametrów, bo tyle wie kompilator wewnątrz funkcji.
        t.append(f"# Ten sam filtr w {len(lista)} miejscach.")
        t.append(zawin(f"immutable fn filtr{nr}(", [("", f"{p}: {y}" + ("," if i < len(par) - 1 else "")) for i, (p, y) in enumerate(zip(par, typy))], ") -> u31 {"))
        t.append(zawin("    return prog(", suma(range(len(k0)), w, b, lambda i: par[i]), ")" + (f" / {D}" if D > 1 else "")))
        t.append("}")
        for v in lista:
            wywolania[v] = f"filtr{nr}"
        nr += 1
    t += ["", f"frame x: Wejscie output {4 if wynik == 'klasa' else 256} {{"]
    for p in sorted(set(int(c.poziom[v]) for v in c.uzyte)):
        t.append(f"    # Warstwa {p}")
        for v in c.uzyte:
            if c.poziom[v] != p:
                continue
            k, w, b, D = c.w[v]
            if v in wywolania:
                t.append(zawin(f"    let {wart[v]} = {wywolania[v]}(", [("", nazwa(j) + ("," if i < len(k) - 1 else "")) for i, j in enumerate(k)], ")"))
            else:
                t.append(zawin(f"    let {wart[v]} = prog(", suma(k, w, b, nazwa), ")" + (f" / {D}" if D > 1 else "")))
    t.append("    # Wyniki")
    for i, (k, w, b, _) in enumerate(c.wynik):
        t.append(zawin(f"    let z{i} = ", suma(k, w, b, nazwa)))
    if wynik == "klasa":
        t.append("    # Numer największego wyniku. Remis wygrywa mniejszy numer.")
        n = len(c.wynik)
        m, kl = "z0", "0"
        for i in range(1, n):
            t.append(f"    let k{i} = if z{i} > {m} {{ {i} }} else {{ {kl} }}")
            if i < n - 1:
                t.append(f"    let m{i} = max({m}, z{i})")
            m, kl = f"m{i}", f"k{i}"
        t.append(f"    print {kl}")
    else:
        for i in range(len(c.wynik)):
            t.append(f"    print z{i}")
            t.append('    print "' + (" " if i < len(c.wynik) - 1 else "\\n") + '"')
    t.append("}")
    return "\n".join(t) + "\n"


def aim():
    here = Path(__file__).resolve().parents[2]
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from aim_lang.records.source import compile_record
    return compile_record


def mnozen(s, Z):
    uz = set(np.flatnonzero(Z[:, :-1].any(0)).tolist())
    n = np.count_nonzero(Z[:, :-1])
    for v in range(s.n - 1, s.ile - 1, -1):
        if v in uz:
            k = np.flatnonzero(s.progi[v - s.ile][:-1])
            n += len(k)
            uz |= set(k.tolist())
    return n


def konwertuj(model, plik="model.onnx", wynik=None, mnoznik=Fraction(1), ksztalt=None, bity=None, kompiluj=True):
    try:
        sesja(model)
    except Exception as e:
        raise Odmowa(f"ONNX Runtime nie uruchamia tego modelu: {str(e).splitlines()[0][:200]}")
    s, Z, ks, uwagi, koniec = rozloz(model, mnoznik, ksztalt)
    try:                                          # druga próba: sumy pośrednie jako zmienne, czasem dużo krócej
        inne = rozloz(model, mnoznik, ksztalt, True)
        if mnozen(inne[0], inne[1]) < mnozen(s, Z):
            s, Z, ks, uwagi, koniec = inne
    except Odmowa:
        pass
    samokontrola(model, s, Z, mnoznik, ksztalt or wejscie_ksztalt(model), koniec)
    if wynik is None:
        wynik = "klasa" if koniec or len(Z) > 1 else "liczby"
    wymagaj(wynik == "klasa" or not koniec, f"Końcowe {koniec and koniec[0]} wymaga --wynik klasa.")
    wymagaj(wynik == "liczby" or sum(k > 1 for k in ks) <= 1, f"Wynik ma kształt {'x'.join(map(str, ks))}, a klasa wymaga jednej listy wyników. "
            "Wyeksportuj model dla jednego przykładu (partia 1) albo użyj --wynik liczby.")
    wymagaj(wynik == "liczby" or 2 <= len(Z) <= 256, "Klasa wymaga od 2 do 256 wyników.")
    wymagaj(wynik == "klasa" or len(Z) <= 20, "Liczby mieszczą się w odpowiedzi dla najwyżej 20 wyników.")
    for b in ([bity] if bity else (16, 14, 12, 11, 10, 9, 8, 7, 6, 5, 4)):
        c = min((Calkowita(s, Z, b, h) for h in range(8, 22, 2)), key=lambda c: c.blad_wyniku.max())
        wag = sum(len(c.w[v][0]) for v in c.uzyte) + sum(len(x[0]) for x in c.wynik)
        if wag > DZIALANIA:
            continue
        c.tryb = wynik
        kod = napisz(c, plik, wynik, uwagi, mnoznik)
        if not kompiluj:
            return kod, c, None, b
        try:
            return kod, c, aim()(kod), b
        except ValueError as e:
            if "4096 operacji" not in str(e):
                raise
    raise Odmowa(f"Sieć wymaga {mnozen(s, Z)} mnożeń, a jeden program AIM mieści ich około 2000 (limit {DZIALANIA} działań razem z dodawaniem). " +
                 RADA + (" Pomiń też --bity, wtedy konwerter sam spróbuje krótszych wag." if bity else ""))


def porownanie(c, ile=4000):
    """Kod całkowity i sieć na losowych bajtach. Sieć po rozłożeniu sprawdziła wcześniej samokontrola."""
    X = np.random.default_rng(7).integers(0, 256, (ile, c.s.ile))
    a, q = licz_float(c.s, c.Z, X), c.licz(X)
    if c.tryb == "liczby":
        l = [f"Tryb: liczby. Program wypisuje liczby całkowite, wynik sieci to liczba podzielona przez {float(c.A)!r}."]
        r, roz = np.abs(q / c.A - a).max(0), np.ptp(a, 0)
        i = int(np.argmax(r / np.maximum(roz, 1e-300)))
        l.append(f"Na {ile} losowych wejściach największa różnica: {r[i]:.3g}, gdy sam wynik zmienia się w zakresie {roz[i]:.3g}.")
        if r[i] > .01 * roz[i]:
            l.append("UWAGA: zaokrąglenia zmieniają wynik o ponad 1% jego zakresu.")
        return l
    te_same = int((a.argmax(1) == q.argmax(1)).sum())
    u = np.sort(q, 1)
    pewne = int(((u[:, -1] - u[:, -2]) / c.A > 2 * c.blad_wyniku.max()).sum())
    l = ["Tryb: klasa. Program wypisuje numer największego wyniku. Jeśli potrzebujesz samych wartości, użyj --wynik liczby.",
         f"Na {ile} losowych wejściach ten sam numer co w sieci: {te_same}. Z gwarancją z rachunku błędu: {pewne}."]
    if te_same < .99 * ile:
        l.append("UWAGA: zaokrąglenia często zmieniają odpowiedź. Nie używaj tego kodu zamiast sieci.")
    return l


def ulamek(t):
    try:
        x = Fraction(t)
        if float(x) and abs(float(x)) < 1e12 or x == 0:
            return x
    except (ValueError, ZeroDivisionError, OverflowError):
        pass
    raise argparse.ArgumentTypeError(f"niepoprawny mnożnik {t!r}")


def wymiary(t):
    try:
        return [int(x) for x in t.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{t!r}: podaj liczby po przecinku, np. 1,1,8,8")


def main():
    np.seterr(all="ignore")                       # nieskończoności sprawdzamy sami i kończymy odmową
    for f in (sys.stdout, sys.stderr):
        if hasattr(f, "reconfigure"):
            f.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="Zamienia małą sieć ONNX na zwykły kod AIM. Wejściem programu są bajty 0-255.")
    p.add_argument("model", help="plik .onnx z jednym wejściem i jednym wyjściem")
    p.add_argument("wynik_aim", help="plik .aim do utworzenia")
    p.add_argument("--wynik", choices=("klasa", "liczby"), help="klasa: numer największego wyniku; liczby: same wartości (domyślnie klasa, gdy wyników jest kilka)")
    p.add_argument("--mnoznik", type=ulamek, default=Fraction(1), help="sieć dostaje bajt razy ta liczba, np. 1/255")
    p.add_argument("--ksztalt", type=wymiary, help="kształt wejścia, gdy model go nie ustala, np. 1,1,8,8")
    p.add_argument("--bity", type=int, choices=range(2, 21), metavar="2-20", help="długość wag; domyślnie najdłuższe, które się mieszczą")
    a = p.parse_args()
    cel = Path(a.wynik_aim)
    try:
        wymagaj(not cel.exists(), f"Plik {cel} już istnieje. Podaj inną nazwę.")
        wymagaj(cel.parent.is_dir(), f"Folder {cel.parent} nie istnieje.")
        rozmiar = Path(a.model).stat().st_size
        wymagaj(rozmiar <= 8 * 2**20, f"Plik ma {rozmiar / 2**20:.0f} MB. Jeden program AIM mieści około {DZIALANIA // 2} wag, czyli kilka kilobajtów.")
        try:
            model = onnx.load(a.model)
            onnx.checker.check_model(model)
        except OSError:
            raise
        except Exception as e:
            raise Odmowa(f"To nie jest poprawny plik ONNX ({str(e).splitlines()[0][:150]}).")
        kod, c, _, b = konwertuj(model, Path(a.model).name, a.wynik, a.mnoznik, a.ksztalt, a.bity)
        cel.write_text(kod, encoding="utf-8", newline="\n")
    except (Odmowa, OSError) as e:
        print("ODMOWA:", e, file=sys.stderr)
        return 2
    except Exception as e:                        # błąd konwertera: bez pliku, ale z nazwą błędu
        print(f"ODMOWA: nieoczekiwany błąd konwertera, {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    print(f"Zapisano {cel}: {len(kod.splitlines())} wierszy, wagi do {b} bitów, "
          f"błąd wyniku najwyżej {w_gore(c.blad_wyniku.max())}. Sprawdzono kompilacją AIM.")
    for linia in porownanie(c):
        print(linia)
    return 0


if __name__ == "__main__":
    sys.exit(main())
