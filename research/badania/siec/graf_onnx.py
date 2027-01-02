"""Pierwsza połowa zamiany ONNX na kod: czyta graf, uruchamia go na kilku długościach i tłumaczy na działania szkicu.

Nazwy węzłów nie mają tu znaczenia. Rozmiary i wartości zależne tylko od długości wejścia są zmierzone, a nie odgadnięte.
Czego nie da się wiernie zapisać, to kończy się odmową (Nie).
"""
import copy
import math
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as TP, helper as h, numpy_helper as nh
from onnx.external_data_helper import _get_all_tensors

DUZO = 1_000_000            # od tylu liczb stała jest liczona dopiero na żądanie


class Nie(Exception):
    """Tego modelu nie umiemy zapisać. Tekst mówi dlaczego."""


# ---------------------------------------------------------------- wczytanie bez trzymania wag w pamięci
def _warint(b, i):
    x = p = 0
    while True:
        c = b[i]; i += 1
        x |= (c & 127) << p; p += 7
        if c < 128:
            return x, i
        if p > 63:
            raise Nie("plik ONNX jest uszkodzony")


def _pola(b, i, kon):
    """Pola protobuf: numer, rodzaj, początek pola, początek treści, koniec."""
    while i < kon:
        p = i
        t, i = _warint(b, i)
        r = t & 7
        if r == 0: j, kk = i, _warint(b, i)[1]
        elif r == 1: j, kk = i, i + 8
        elif r == 5: j, kk = i, i + 4
        elif r == 2:
            n, j = _warint(b, i); kk = j + n
        else:
            raise Nie("plik ONNX jest uszkodzony")
        if kk > kon:
            raise Nie("plik ONNX jest ucięty")
        yield t >> 3, r, p, j, kk
        i = kk


def _dl(x):
    b = b""
    while x > 127:
        b += bytes([x & 127 | 128]); x >>= 7
    return b + bytes([x])


def wczytaj(sciezka):
    """Model, w którym duże wagi są tylko wskazane w pliku na dysku."""
    sciezka = Path(sciezka)
    b = np.memmap(sciezka, np.uint8, "r")
    kaw = lambda a, k: b[a:k].tobytes()
    maly = memoryview(b)
    wynik = []
    for nr, r, p, i, k in _pola(maly, 0, len(b)):
        if nr != 7 or r != 2:
            wynik.append(kaw(p, k)); continue
        g = []
        for nr2, r2, p2, i2, k2 in _pola(maly, i, k):
            if nr2 != 5 or r2 != 2 or k2 - i2 < 4096:
                g.append(kaw(p2, k2)); continue
            t, gdzie = [], None
            for nr3, r3, p3, i3, k3 in _pola(maly, i2, k2):
                if nr3 == 9 and k3 - i3 >= 2048: gdzie = (i3, k3 - i3)
                else: t.append(kaw(p3, k3))
            tt = TP.FromString(b"".join(t))
            if gdzie:
                tt.data_location = TP.EXTERNAL
                for a, c in (("location", sciezka.name), ("offset", gdzie[0]), ("length", gdzie[1])):
                    tt.external_data.add(key=a, value=str(c))
            t = tt.SerializeToString()
            g.append(b"\x2a" + _dl(len(t)) + t)
        g = b"".join(g)
        wynik.append(b"\x3a" + _dl(len(g)) + g)
    try:
        m = onnx.ModelProto.FromString(b"".join(wynik))
    except Exception:
        raise Nie("to nie jest poprawny plik ONNX")
    if not m.graph.node:
        raise Nie("plik nie zawiera grafu ONNX")
    return m


def sesja(m, folder, optymalizacje=False, watki=None):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.log_severity_level = 4
    if watki: o.intra_op_num_threads = watki
    if not optymalizacje:
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        o.add_session_config_entry("session.disable_prepacking", "1")
    o.enable_mem_pattern = False
    o.add_session_config_entry("session.model_external_initializers_file_folder_path", str(Path(folder).resolve()))
    try:
        return ort.InferenceSession(m.SerializeToString(), o, providers=["CPUExecutionProvider"])
    except Exception as e:
        raise Nie(f"ONNX Runtime nie otwiera grafu: {str(e).splitlines()[0][:200]}")


def atr(n):
    return {a.name: h.get_attribute_value(a) for a in n.attribute}


# ---------------------------------------------------------------- wyrażenia
class E:
    """Działanie szkicu. Rozmiar to krotka krotek: dla każdego wymiaru długość w każdej próbie."""
    __slots__ = ("op", "a", "k", "ks", "nr")

    def __init__(self, op, a, k, ks, nr):
        self.op, self.a, self.k, self.ks, self.nr = op, a, k, ks, nr

    def __repr__(self):
        return f"{self.op}{list(self.a) if self.a else ''}{self.k if self.k else ''}"


PRZEMIENNE = "+*"
SKALARY = ("num",)


class Budowa:
    """Tworzy wyrażenia bez powtórzeń i od razu je upraszcza."""
    def __init__(self, prob):
        self.prob, self.spis, self.stale, self.znane, self.droga = prob, {}, {}, {}, {}
        self.jeden = (1,) * prob

    def surowe(self, op, a=(), k=(), ks=()):
        klucz = (op, tuple(x.nr for x in a), k, ks)
        if klucz not in self.spis:
            self.spis[klucz] = E(op, tuple(a), k, tuple(ks), len(self.spis))
        return self.spis[klucz]

    def st(self, *ks):
        return tuple((k,) * self.prob for k in ks)

    def num(self, x):
        return self.surowe("num", (), (float(x),), ())

    def stala(self, klucz, ks, daj, nazwa=""):
        """Tablica wag. daj() zwraca ją jako float32, dopiero gdy jest potrzebna."""
        ks = tuple(int(k) for k in ks)
        while len(ks) > 1 and ks[0] == 1:
            ks = ks[1:]
        if klucz not in self.stale:
            self.stale[klucz] = (ks, daj, nazwa)
        return self.surowe("stala", (), (klucz,), self.st(*ks))

    def pochodna(self, e, jak, ks, f):
        """Nowa stała policzona z innej stałej."""
        klucz = e.k[0]
        _, daj, nazwa = self.stale[klucz]
        opis = "transpozycja" if jak == "transpose" else f"kolumny {jak[1][0]}-{jak[1][-1]}" if jak[0] == "kolumny" else "przeliczona skalą" if jak[0] == "skala" else "przeliczona"
        self.droga[(jak, klucz)] = self.droga.get(klucz, ()) + (opis,)
        return self.stala((jak, klucz), ks, lambda: f(daj()), nazwa)

    def zrodlo(self, klucz):
        """Skąd wzięła się waga: nazwa w pliku ONNX i to, co z nią zrobiono."""
        n = self.stale[klucz][2] or "liczba wpisana w graf"
        return n + (f" ({', '.join(self.droga[klucz])})" if klucz in self.droga else "")

    # --- rozmiary
    def razem(self, a, b):
        dl, kr = (a, b) if len(a) >= len(b) else (b, a)
        w = list(dl)
        for i in range(1, len(kr) + 1):
            x, y = dl[-i], kr[-i]
            if x != y and self.jeden not in (x, y):
                raise Nie(f"rozmiary {pokaz(a)} i {pokaz(b)} nie pasują do siebie")
            w[-i] = y if x == self.jeden else x
        return tuple(w)

    # --- działania
    def dwa(self, op, a, b):
        if a.op == "num" and b.op == "num":
            x, y = a.k[0], b.k[0]
            if op == "/" and y == 0:
                raise Nie("dzielenie przez zero")
            return self.num(x + y if op == "+" else x - y if op == "-" else x * y if op == "*" else x / y)
        if op in PRZEMIENNE and a.op in ("num", "stala") and b.op not in ("num", "stala"):
            a, b = b, a
        if b.op == "num":
            y = b.k[0]
            if op in "+-" and y == 0 or op in "*/" and np.float32(y) == 1:
                return a
            if op == "-" and y < 0: return self.dwa("+", a, self.num(-y))
            if op == "+" and y < 0: return self.dwa("-", a, self.num(-y))
            if op in "*/" and a.op in ("*", "/") and a.a[1].op == "num":   # x * 2 / 4
                z = a.a[1].k[0]
                c = (z if a.op == "*" else 1 / z) * (y if op == "*" else 1 / y)
                return self.dwa("*", a.a[0], self.num(c))
        if op == "+" and a.op == "neg": return self.dwa("-", b, a.a[0])
        if op == "+" and b.op == "neg": return self.dwa("-", a, b.a[0])
        if op == "*":
            for x, y in ((a, b), (b, a)):               # x * (1 / y)
                if y.op == "/" and y.a[0].op == "num" and x.op != "num":
                    return self.dwa("/", self.dwa("*", x, y.a[0]), y.a[1])
            z = self.krzywe(a, b)
            if z is not None:
                return z
        if op == "/" and a.op == "suma" and b.op == "ile" and a.k[0] == b.k[0]:
            return self.jeden_op("mean", a.a[0])
        return self.surowe(op, (a, b), (), self.razem(a.ks, b.ks))

    def czynniki(self, e, g=0):
        """Rozkłada iloczyn na liczbę i czynniki."""
        if e.op == "num": return e.k[0], []
        if g < 8 and e.op == "*":
            (c, l), (d, m) = self.czynniki(e.a[0], g + 1), self.czynniki(e.a[1], g + 1)
            return c * d, l + m
        if g < 8 and e.op == "/" and e.a[1].op == "num":
            c, l = self.czynniki(e.a[0], g + 1)
            return c / e.a[1].k[0], l
        if e.op == "neg":
            c, l = self.czynniki(e.a[0], g + 1)
            return -c, l
        return 1.0, [e]

    def iloczyn(self, c, l):
        w = l[0]
        for x in l[1:]: w = self.dwa("*", w, x)
        return self.dwa("*", w, self.num(c)) if c != 1 else w

    def krzywe(self, a, b):
        """x * (1 + erf(x / sqrt 2)) / 2 to gelu(x), a x * sigmoid(x) to silu(x)."""
        c, l = self.czynniki(self.surowe("*", (a, b), (), self.razem(a.ks, b.ks)))
        for i, f in enumerate(l):
            reszta = l[:i] + l[i + 1:]
            if f.op == "+" and f.a[1].op == "num" and f.a[1].k[0] == 1 and f.a[0].op == "erf":
                d, u = self.czynniki(f.a[0].a[0])
                if abs(d * math.sqrt(2) - 1) < 1.2e-4 and u:
                    x = self.iloczyn(1.0, u)
                    e, xs = self.czynniki(x)
                    for y in ([x], xs):
                        if all(q in reszta for q in y) and (len(y) == 1 or len(set(y)) == len(y)):
                            r = [q for q in reszta if q not in y]
                            return self.iloczyn(2 * c, [self.surowe("gelu", (x,), (), x.ks)] + r) if abs(2 * c - 1) > 1e-7 else \
                                self.iloczyn(1.0, [self.surowe("gelu", (x,), (), x.ks)] + r)
            if f.op == "sigmoid":
                x = f.a[0]
                e, xs = self.czynniki(x)
                if e == 1 and all(q in reszta for q in xs) and len(set(xs)) == len(xs):
                    r = [q for q in reszta if q not in xs]
                    if len(r) + len(xs) == len(reszta):
                        return self.iloczyn(c, [self.surowe("silu", (x,), (), x.ks)] + r)
        return None

    def jeden_op(self, op, x, *k):
        """Działania z jednym argumentem. Czynniki liczbowe wychodzą na zewnątrz, żeby kod był krótszy."""
        ks = x.ks
        if x.op == "num" and op in ("neg", "sqrt", "exp", "tanh", "sigmoid", "relu"):
            y = x.k[0]
            f = dict(neg=lambda: -y, sqrt=lambda: math.sqrt(y), exp=lambda: math.exp(y), tanh=lambda: math.tanh(y),
                     sigmoid=lambda: 1 / (1 + math.exp(-y)), relu=lambda: max(y, 0.0))[op]
            try:
                return self.num(f())
            except (ValueError, OverflowError):
                raise Nie("działanie na liczbie poza zakresem")
        uklad = op in ("transpose", "split_heads", "join_heads", "repeat_heads", "wycinek", "wiersz", "kolumny")
        if uklad and x.op in ("*", "/") and x.a[1].op == "num":
            return self.dwa(x.op, self.jeden_op(op, x.a[0], *k), x.a[1])
        if op == "neg":
            if x.op == "neg": return x.a[0]
            if x.op in ("*", "/") and x.a[1].op == "num": return self.dwa(x.op, x.a[0], self.num(-x.a[1].k[0]))
        if op == "transpose":
            if len(ks) < 2: raise Nie("transpozycja wymaga dwóch wymiarów")
            if x.op == "transpose": return x.a[0]
            ks = ks[:-2] + (ks[-1], ks[-2])
        elif op == "split_heads":
            g = k[0]
            d = dziel(ks[1], g)
            ks = (g, ks[0], d)
            if x.op == "join_heads" and x.a[0].ks == ks: return x.a[0]
        elif op == "join_heads":
            ks = (ks[1], razy(ks[0], ks[2]))
            if x.op == "split_heads" and x.a[0].ks == ks: return x.a[0]
        elif op == "repeat_heads":
            ks = (razy(ks[0], k[0]),) + ks[1:]
        elif op in ("mean", "suma"):
            if op == "suma": k = (ks[-1],)
            ks = ks[:-1] + (self.jeden,)
        elif op == "wycinek":
            a, b = k
            if a == (0,) * self.prob and b == ks[0]: return x
            ks = (tuple(q - p for p, q in zip(a, b)),) + ks[1:]
        elif op == "wiersz":
            ks = ks[1:]
        elif op == "kolumny":
            return self.kolumny(x, k[0])
        return self.surowe(op, (x,), tuple(k), ks)

    def kolumny(self, x, idx):
        """Wybór kolumn. Wchodzi w głąb aż do wag, bo tam można po prostu wyciąć kolumny."""
        n = len(idx)
        if idx == tuple(range(x.ks[-1][0])) and len(set(x.ks[-1])) == 1: return x
        wyb = lambda e: self.pochodna(e, ("kolumny", idx), [k[0] for k in e.ks[:-1]] + [n], lambda t, i=list(idx): t[..., i])
        if x.op == "stala": return wyb(x)
        if x.op in "+-*/" and len(x.op) == 1:
            a, b = (y if not y.ks or y.ks[-1] == self.jeden else self.kolumny(y, idx) for y in x.a)
            return self.dwa(x.op, a, b)
        if x.op == "@": return self.macierz(x.a[0], self.kolumny(x.a[1], idx))
        if x.op in ("relu", "gelu", "silu", "sigmoid", "tanh", "exp", "sqrt", "neg"): return self.jeden_op(x.op, self.kolumny(x.a[0], idx))
        if x.op == "kolumny": return self.kolumny(x.a[0], tuple(x.k[0][i] for i in idx))
        return self.surowe("kolumny", (x,), (idx,), x.ks[:-1] + self.st(n))

    def macierz(self, a, b):
        c = 1.0
        for i in (0, 1):                                # liczby na zewnątrz: (q * c) @ (k * c)
            x = (a, b)[i]
            if x.op in ("*", "/") and x.a[1].op == "num":
                c *= x.a[1].k[0] if x.op == "*" else 1 / x.a[1].k[0]
                a, b = (x.a[0], b) if i == 0 else (a, x.a[0])
        if not a.ks or not b.ks or len(b.ks) == 1 and self.jeden not in (a.ks[-1], b.ks[0]) and a.ks[-1] != b.ks[0]: raise Nie("mnożenie przez tablicę o szerokości 1, której szkic nie odróżnia od zwykłej liczby")
        if not a.ks or len(b.ks) < 2 or a.ks[-1] != b.ks[-2] or len(b.ks) > 2 and a.ks[:-2] != b.ks[:-2] or len(a.ks) == 1 and len(b.ks) != 2:
            raise Nie(f"tego mnożenia macierzy szkic nie ma: {pokaz(a.ks)} @ {pokaz(b.ks)}")
        r = self.surowe("@", (a, b), (), a.ks[:-1] + (b.ks[-1],))
        return self.dwa("*", r, self.num(c)) if c != 1 else r


def razy(a, b): return tuple(x * y for x, y in zip(a, b))


def dziel(a, b):
    if any(y == 0 or x % y for x, y in zip(a, b)):
        raise Nie("rozmiar nie dzieli się na głowice")
    return tuple(x // y for x, y in zip(a, b))


def pokaz(ks):
    return "[" + ", ".join(str(k[0]) if len(set(k)) == 1 else "/".join(map(str, k)) for k in ks) + "]"


# ---------------------------------------------------------------- układ: jak tensor ONNX leży względem wyrażenia
class T:
    """Wyrażenie i dla każdego wymiaru ONNX lista kawałków (wymiar wyrażenia, krok, długość). Wymiar "r" to powtórzenie."""
    __slots__ = ("e", "g", "q")

    def __init__(self, e, g, q=None):
        self.e, self.g, self.q = e, g, q                # q: znacznik liczb całkowitych z kwantyzacji


class Uklad:
    def __init__(self, b): self.b = b

    def z(self, e, ks):
        """Tensor ONNX o rozmiarze ks, taki sam jak e z dokładnością do początkowych jedynek."""
        ile = len(ks) - len(e.ks)
        g = [[] for _ in range(max(ile, 0))] + [[(i, self.b.jeden, k)] if k != self.b.jeden else [] for i, k in enumerate(e.ks)][max(-ile, 0):]
        t = T(e, g)
        if self.ks(t) != tuple(ks):
            raise Nie(f"rozmiar {pokaz(ks)} nie zgadza się z {pokaz(e.ks)}")
        return t

    def ks(self, t):
        w = []
        for g in t.g:
            k = self.b.jeden
            for a in g: k = razy(k, a[2])
            w.append(k)
        return tuple(w)

    def sklej(self, g):
        w = []
        for a in g:
            if w and w[-1][0] == a[0] != "r" and w[-1][1] == razy(a[1], a[2]): w[-1] = (a[0], a[1], razy(w[-1][2], a[2]))
            else: w.append(a)
        return w

    def przeloz(self, t, ks):
        """Reshape: te same liczby w tej samej kolejności, inne wymiary."""
        at = [a for g in t.g for a in g]
        g = []
        for k in ks:
            grupa, brak = [], k
            while brak != self.b.jeden:
                if not at: raise Nie("nieznana zmiana układu tablicy")
                a = at.pop(0)
                if all(x % y == 0 for x, y in zip(brak, a[2])):
                    grupa.append(a); brak = tuple(x // y for x, y in zip(brak, a[2]))
                elif all(y % x == 0 for x, y in zip(brak, a[2])):
                    r = tuple(y // x for x, y in zip(brak, a[2]))
                    grupa.append((a[0], razy(a[1], r), brak)); at.insert(0, (a[0], a[1], r)); brak = self.b.jeden
                else:
                    raise Nie("tablica jest przekładana tak, że mieszają się wymiary")
            g.append(self.sklej(grupa))
        if at: raise Nie("nieznana zmiana układu tablicy")
        return T(t.e, g, t.q)

    def rozciagnij(self, t, ks):
        g = [[] for _ in range(len(ks) - len(t.g))] + t.g
        jest = self.ks(T(t.e, g))
        w = []
        for a, x, y in zip(g, jest, ks):
            if x == y: w.append(a)
            elif x == self.b.jeden: w.append([("r", self.b.jeden, y)])
            else: raise Nie("nieznane rozciągnięcie tablicy")
        return T(t.e, w, t.q)

    def zwykly(self, t):
        """Wyrażenie, które leży dokładnie tak jak tensor ONNX (poza początkowymi jedynkami)."""
        b, j = self.b, self.b.jeden
        cel = [tuple(self.sklej(g)) for g in t.g]
        while cel and not cel[0]: cel.pop(0)

        def gotowe(e, c):
            d = [((i, j, k),) if k != j else () for i, k in enumerate(e.ks)]
            while d and not d[0]: d.pop(0)
            return d == c
        kolej, byly = [(t.e, cel)], set()
        for _ in range(6):
            dalej = []
            for e, c in kolej:
                if gotowe(e, c): return e
                znak = (e.nr, tuple(c))
                if znak in byly: continue
                byly.add(znak)
                r = len(e.ks)
                at = [a for g in c for a in g]

                def zmien(f):
                    try:
                        return [tuple(self.sklej([f(a) for a in g])) for g in c]
                    except Nie:
                        return None
                if r == 3 and any(a[0] == "r" for a in at):
                    p = next(a[2] for a in at if a[0] == "r")
                    n = zmien(lambda a: (0, j, p) if a[0] == "r" else (0, razy(a[1], p), a[2]) if a[0] == 0 else a)
                    if sum(a[0] == "r" for a in at) == 1: dalej.append((b.jeden_op("repeat_heads", e, p), n))
                    continue
                if r == 2 and any(a[0] == "r" for a in at) and e.op != "split_heads":    # jedna głowica, która będzie powielona
                    n = zmien(lambda a: a if a[0] == "r" else (a[0] + 1,) + a[1:])
                    dalej.append((b.jeden_op("split_heads", e, j), n))
                if r == 2:
                    for a in at:                        # najbardziej zewnętrzny kawałek ostatniego wymiaru
                        if a[0] == 1 and a[1] != j and razy(a[1], a[2]) == e.ks[1]:
                            d = a[1]

                            def f(x):
                                if x[0] == 0: return (1,) + x[1:]
                                if x[0] == "r": return x
                                if all(p <= q for p, q in zip(razy(x[1], x[2]), d)): return (2,) + x[1:]
                                return (0, dziel(x[1], d), x[2])
                            n = zmien(f)
                            if n is not None: dalej.append((b.jeden_op("split_heads", e, a[2]), n))
                if r == 3:
                    d = e.ks[2]
                    n = zmien(lambda a: a if a[0] == "r" else (1, razy(a[1], d), a[2]) if a[0] == 0 else (0,) + a[1:] if a[0] == 1 else (1,) + a[1:])
                    dalej.append((b.jeden_op("join_heads", e), n))
                if r >= 2:
                    n = zmien(lambda a: a if a[0] == "r" else ({r - 1: r - 2, r - 2: r - 1}.get(a[0], a[0]),) + a[1:])
                    dalej.append((b.jeden_op("transpose", e), n))
            kolej = dalej
        raise Nie(f"układu {pokaz(self.ks(t))} nie da się zapisać przez transpose, split_heads i join_heads")


# ---------------------------------------------------------------- graf: gałęzie, założenia o wejściach, próby
class Graf:
    def __init__(self, sciezka, role=None, wynik=None):
        self.sciezka = Path(sciezka)
        self.folder = self.sciezka.parent
        self.m = wczytaj(sciezka)
        self.zmiany, self.zalozenia, self.zakazane = [], [], {}
        g = self.m.graph
        self.obce = sorted({e.value for t in _get_all_tensors(self.m) for e in t.external_data if e.key == "location"} - {self.sciezka.name})     # wagi w osobnych plikach
        self.opset = next((o.version for o in self.m.opset_import if o.domain in ("", "ai.onnx")), 1)
        nazwy = [t.name for t in g.initializer] + [o for n in g.node for o in n.output if o]
        if len(set(nazwy)) != len(nazwy): raise Nie("plik jest niepoprawny: dwie tablice mają tę samą nazwę")
        if not g.output: raise Nie("sieć nie ma wyjścia")
        if self.m.functions: raise Nie("plik ma własne funkcje ONNX, a tego jeszcze nie obsługuję")
        if len({i.name for i in g.input}) != len(g.input): raise Nie("dwa wejścia mają tę samą nazwę")
        self.ini = {t.name: t for t in g.initializer}
        if g.sparse_initializer: raise Nie("plik ma wagi rzadkie")
        self.wejscia = [i for i in g.input if i.name not in self.ini]
        domyslne = [i.name for i in g.input if i.name in self.ini] if self.m.ir_version >= 4 else []
        if domyslne:
            self.zalozenia.append(f"Wejścia z wartością domyślną mają tę wartość na stałe: {', '.join(domyslne[:3])}{f' i {len(domyslne) - 3} dalszych' if len(domyslne) > 3 else ''}.")
        self.wyjscie = wynik or next((o.name for o in g.output if o.type.tensor_type.elem_type in (TP.FLOAT, TP.FLOAT16)), g.output[0].name)
        if self.wyjscie not in {o.name for o in g.output}:
            raise Nie(f"nie ma wyjścia {self.wyjscie!r}. Są: {', '.join(o.name for o in g.output[:6])}")
        if len(g.output) > 1:
            self.zmiany.append(f"Liczy tylko wyjście {self.wyjscie}. Pozostałe pominięto ({len(g.output) - 1}).")
        self.nazwij_role(role or {})
        self.stale_z_wezlow(g.node)
        self.przytnij()                                 # pętla, z której wynik nie korzysta, nie przeszkadza
        self.galezie()
        self.przytnij()
        self.maski(role or {})
        self.opisz_zalozenia()

    # --- wejścia
    def nazwij_role(self, role):
        zle = set(role) - {i.name for i in self.wejscia}
        if zle: raise Nie(f"nie ma wejścia {sorted(zle)[0]!r}")
        self.role, self.wym, self.typ = {}, {}, {}
        for i in self.wejscia:
            t = i.type.tensor_type
            if not i.type.HasField("tensor_type"): raise Nie(f"wejście {i.name} nie jest zwykłą tablicą")
            n, calk = i.name.lower(), t.elem_type in (TP.INT64, TP.INT32)
            self.typ[i.name] = t.elem_type
            self.wym[i.name] = [d.dim_param or (d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else f"?{i.name}{k}") for k, d in enumerate(t.shape.dim)]
            if i.name in role:
                r = role[i.name]
                if r in ("tokens", "positions") and not calk or r == "float" and t.elem_type not in (TP.FLOAT, TP.FLOAT16): raise Nie(f"rola {r} nie pasuje do typu wejścia {i.name}")
            elif t.elem_type == TP.BOOL: r = "false" if "cache" in n or "past" in n else "ones"
            elif ("past" in n or "cache" in n) and not calk and len(self.wym[i.name]) >= 4: r = "empty_past"
            elif "mask" in n: r = "ones"
            elif "position" in n and calk: r = "positions"
            elif ("token_type" in n or "segment" in n) and calk: r = "zeros"
            elif calk: r = "tokens"
            elif t.elem_type in (TP.FLOAT, TP.FLOAT16): r = "float"
            else: raise Nie(f"wejście {i.name} ma typ, którego szkic nie zna")
            self.role[i.name] = r
        glowne = [n for n, r in self.role.items() if r in ("tokens", "float")]
        if not glowne: raise Nie("sieć nie ma wejścia z danymi")
        self.glowne = glowne
        if any(not self.wym[n] for n in glowne): raise Nie("wejście jest pojedynczą liczbą albo plik nie podaje jego rozmiaru")
        w0 = self.wym[glowne[0]]
        self.wsad = w0[0] if isinstance(w0[0], str) and (len(w0) > 1 or "batch" in w0[0].lower()) else None
        if self.wsad and self.wsad[0] == "?":           # pierwszy wymiar bez nazwy w każdym wejściu to też numer przykładu
            for n in self.role:
                if len(self.wym[n]) > 1 and str(self.wym[n][0])[0] == "?": self.wym[n][0] = self.wsad
        elif self.wsad:                                 # inna nazwa tego samego: unk__10 i unk__11
            for n in self.role:
                d = str(self.wym[n][0]).lower() if len(self.wym[n]) > 1 else ""
                if "batch" in d or d.startswith(("?", "unk__")) : self.wym[n][0] = self.wsad
        self.dlugosci = []                              # nazwy zmiennych długości, w kolejności N, M, ...
        for n in glowne:
            for d in self.wym[n]:
                if isinstance(d, str) and d != self.wsad and d not in self.dlugosci: self.dlugosci.append(d)

    def maski(self, role):
        """Czy 1 w masce znaczy „miejsce zajęte”, czy odwrotnie „pomiń”. Sprawdzone na oryginale, bo nazwa tego nie mówi."""
        self.odwrotne, los = set(), np.random.default_rng(9)
        dl = {n: x for n, x in zip(self.dlugosci, (7, 9, 5))}
        for n, r in self.role.items():
            if r != "ones" or n in role or n not in self.uzyte or not self.wym[n]: continue

            def ruch(jedna, reszta):
                """Jak bardzo wynik zależy od danych w środkowym miejscu, gdy maska ma tam liczbę jedna, a wszędzie indziej reszta."""
                a = self.dane(dl, los)
                ile = a[n].shape[-1]
                j = ile // 2
                m = np.full_like(a[n], reszta); m[..., j] = jedna
                a[n] = m
                inne = dict(a)
                for x in self.glowne:
                    if a[x].ndim > 1 and a[x].shape[1] == ile:
                        inne[x] = a[x].copy()
                        for _ in range(100):            # na pewno inne dane, nie to samo słowo wylosowane drugi raz
                            inne[x][:, j] = self.dane(dl, los)[x][:, j]
                            if (inne[x][:, j] != a[x][:, j]).any(): break
                        else: raise Nie("nie ma dwóch różnych danych")
                p, q = (self.policz([self.wyjscie], d)[self.wyjscie].astype(np.float64) for d in (a, inne))
                for os in range(1, p.ndim):             # własny wiersz tego miejsca zawsze się zmienia
                    if p.shape[os] == ile: p, q = np.delete(p, j, os), np.delete(q, j, os)
                r = np.abs(p - q)[np.isfinite(p) & np.isfinite(q)]
                return float(r.max(initial=0)) / max(float(np.abs(p[np.isfinite(p)]).max(initial=0)), 1e-9)
            try: zwykla, na_opak = (max(ruch(*x) for _ in range(4)) for x in ((0, 1), (1, 0)))
            except (Nie, IndexError): continue
            if max(na_opak, zwykla) < 1e-6: raise Nie(f"nie udało się ustalić, co znaczy 1 w masce {n}. Podaj to: --wejscie {n}=ones (1 to miejsce zajęte) albo {n}=zeros (1 to miejsce do pominięcia)")
            if na_opak < 1e-6 and zwykla > 1e-4:        # maska, która służy tylko do policzenia miejsc, przy samych zerach nie działa
                try: dziala = ruch(0, 0) > 1e-4
                except Nie: dziala = False
                if dziala: self.role[n] = "zeros"; self.odwrotne.add(n)

    def opisz_zalozenia(self):
        slowa = {"ones": "same jedynki, czyli wszystkie miejsca są zajęte", "zeros": "same zera", "positions": "kolejne numery 0, 1, 2, ...",
                 "empty_past": "puste, czyli bez pamięci poprzednich słów", "false": "wyłączone"}
        grupy = {}
        for n, r in self.role.items():
            if r in slowa and n not in self.odwrotne: grupy.setdefault(r, []).append(n)
        for r, l in grupy.items():
            self.zalozenia.append(f"{', '.join(l[:3])}{f' i {len(l) - 3} dalszych' if len(l) > 3 else ''}: {slowa[r]}.")
        for n in sorted(self.odwrotne): self.zalozenia.append(f"{n}: same zera, czyli wszystkie miejsca są zajęte. W tym pliku 1 oznacza miejsce do pominięcia.")
        if self.wsad: self.zalozenia.append(f"Jeden przykład naraz, czyli pierwszy wymiar wejścia{chr(32) + self.wsad if self.wsad[0] != chr(63) else str()} równy 1.")

    def rozmiar_wejscia(self, n, dl):
        """Rozmiar wejścia przy danych długościach, np. {'sequence_length': 7}."""
        r, w = self.role[n], []
        pierwsza = dl[self.dlugosci[0]] if self.dlugosci else 1
        for k, d in enumerate(self.wym[n]):
            if not isinstance(d, str): w.append(d)
            elif d == self.wsad or k == 0 and r != "tokens" and r != "float": w.append(1)
            elif d in dl: w.append(dl[d])
            elif r == "empty_past": w.append(0)
            elif r in ("ones", "zeros", "positions"):
                enk = [x for x in self.dlugosci if re.search("(?<!qu)enc", x.lower())]      # „sequence” też ma w sobie „enc”
                w.append(dl[enk[0]] if re.search("(?<!qu)enc", n.lower()) and enk else pierwsza)
            else: w.append(1)
        return w

    def dane(self, dl, los, dodatkowe=None):
        """Wejścia do jednej próby."""
        we = {}
        for n, r in self.role.items():
            ks = self.rozmiar_wejscia(n, dl)
            typ = h.tensor_dtype_to_np_dtype(self.typ[n])
            if dodatkowe and n in dodatkowe: x = np.asarray(dodatkowe[n]).reshape(ks)
            elif r == "tokens":
                x = los.integers(0, self.ile_slow(n), ks)
                for z in self.zakazane.get(n, ()):
                    x = np.where(x == z, (z + 1 + los.integers(0, max(self.ile_slow(n) - 1, 1), ks)) % self.ile_slow(n), x)
                if self.zakazane.get(n) and np.isin(x, list(self.zakazane[n])).any():
                    wolne = [i for i in range(self.ile_slow(n)) if i not in self.zakazane[n]]
                    if not wolne: raise Nie(f"wejście {n} nie ma żadnego dozwolonego numeru")
                    x = np.where(np.isin(x, list(self.zakazane[n])), wolne[0], x)
            elif r == "float": x = los.normal(0, 1, ks)
            elif r == "positions": x = np.broadcast_to(np.arange(ks[-1]), ks)
            elif r == "ones": x = np.ones(ks)
            else: x = np.zeros(ks)
            we[n] = np.ascontiguousarray(x, typ)
        return we

    def ile_slow(self, n):
        """Ile numerów przyjmuje wejście: liczba wierszy tablicy, z której wybiera."""
        if not hasattr(self, "_slow"): self._slow = {}
        if n not in self._slow:
            zrodla, ile = {n}, []
            for w in self.m.graph.node:
                if w.op_type in ("Cast", "Identity", "Reshape", "Unsqueeze", "Squeeze", "Flatten") and w.input[0] in zrodla: zrodla.add(w.output[0])
                if w.op_type == "Gather" and w.input[1] in zrodla and not atr(w).get("axis", 0):
                    x, tr = w.input[0], False
                    while x in self.skad and self.skad[x].op_type in ("DequantizeLinear", "Cast", "Identity"): x = self.skad[x].input[0]
                    if x in self.ini and len(self.ini[x].dims) >= 1: ile.append(self.ini[x].dims[0])
                    elif x in self.skad:                # tablica policzona ze stałych, np. pomnożona przez liczbę
                        s = h.make_node("Shape", [x], ["ile_slow/ks"])
                        try: ile.append(int(self.policz(["ile_slow/ks"], {}, list(self.m.graph.node) + [s])["ile_slow/ks"][0]))
                        except Nie: pass
            self._slow[n] = min(ile) if ile else 2
        return self._slow[n]

    # --- porządkowanie grafu
    def stale_z_wezlow(self, wezly):
        reszta = []
        for n in wezly:
            if n.op_type == "Constant" and n.domain in ("", "ai.onnx"):
                a = n.attribute[0]
                v = h.get_attribute_value(a)
                if a.name == "value": t = TP(); t.CopyFrom(v)
                elif a.name in ("value_float", "value_floats"): t = nh.from_array(np.array(v, np.float32))
                elif a.name in ("value_int", "value_ints"): t = nh.from_array(np.array(v, np.int64))
                else: raise Nie(f"stała rodzaju {a.name}")
                t.name = n.output[0]
                self.ini[t.name] = t
            else: reszta.append(n)
        nowe = [onnx.NodeProto.FromString(n.SerializeToString()) for n in reszta]
        del self.m.graph.node[:]
        self.m.graph.node.extend(nowe)
        self.odswiez()

    def odswiez(self):
        self.skad = {o: n for n in self.m.graph.node for o in n.output if o}

    def model(self, wyjscia, wezly=None):
        """Nowy model liczący tylko podane tensory."""
        potrzebne, wez = set(wyjscia), []
        for n in reversed(wezly if wezly is not None else self.m.graph.node):
            if potrzebne & set(n.output):
                wez.append(n)
                potrzebne |= set(n.input) | uzywane_w_srodku(n)
        gr = h.make_graph(wez[::-1], "g", [i for i in self.wejscia if i.name in potrzebne],
                          [onnx.ValueInfoProto(name=o) for o in wyjscia], [t for n, t in self.ini.items() if n in potrzebne])
        return h.make_model(gr, opset_imports=self.m.opset_import, ir_version=max(self.m.ir_version, 8) if self.m.ir_version < 11 else self.m.ir_version)

    def na32(self):
        """Kopia grafu, w której liczby 16-bitowe są 32-bitowe, i jej węzły. Bez takich liczb: to samo."""
        g = copy.copy(self)
        g.ini, g.typ, przod = dict(self.ini), dict(self.typ), []
        wezly = [onnx.NodeProto.FromString(n.SerializeToString()) for n in self.m.graph.node]
        g.f16 = any(t.data_type == TP.FLOAT16 for t in g.ini.values()) or TP.FLOAT16 in g.typ.values()
        if not g.f16: return g, wezly
        for n, t in list(g.ini.items()):
            if t.data_type != TP.FLOAT16: continue
            if math.prod(t.dims) < 1_000_000: g.ini[n] = nh.from_array(np.array(g.tablica(n), np.float32), n)
            else:
                u = TP(); u.CopyFrom(t); u.name = n + "/16"
                g.ini[u.name] = u; del g.ini[n]
                przod.append(h.make_node("Cast", [u.name], [n], to=TP.FLOAT))
        g.wejscia = []
        for i in self.wejscia:
            j = onnx.ValueInfoProto(); j.CopyFrom(i)
            if j.type.tensor_type.elem_type == TP.FLOAT16: j.type.tensor_type.elem_type = TP.FLOAT; g.typ[j.name] = TP.FLOAT
            g.wejscia.append(j)
        for n in wezly:
            for a in n.attribute:
                if n.op_type == "Cast" and a.name == "to" and a.i == TP.FLOAT16: a.i = TP.FLOAT
                if n.op_type == "ConstantOfShape" and a.name == "value" and a.t.data_type == TP.FLOAT16: a.t.CopyFrom(nh.from_array(nh.to_array(a.t).astype(np.float32)))
        return g, przod + wezly

    def policz(self, wyjscia, we, wezly=None):
        wyjscia = list(dict.fromkeys(wyjscia))
        proste = {o: self.tablica(o) for o in wyjscia if o in self.ini}
        proste.update({o: we[o] for o in wyjscia if o in we})
        reszta = [o for o in wyjscia if o not in proste]
        if reszta:
            s = sesja(self.model(reszta, wezly), self.folder)
            try:
                r = s.run(None, {i.name: we[i.name] for i in s.get_inputs()})
            except Exception as e:
                raise Nie(f"oryginał nie liczy się na próbnym wejściu: {str(e).splitlines()[0][:220]}")
            proste.update(zip(reszta, r))
        return proste

    def galezie(self):
        """If z warunkiem niezależnym od danych zastępujemy właściwą gałęzią."""
        for _ in range(20):
            w = next((n for n in self.m.graph.node if n.op_type in ("If", "Loop", "Scan")), None)
            if w is None: return
            if w.op_type != "If": raise Nie(f"sieć ma pętlę {w.op_type} wewnątrz ONNX, a szkic nie umie pętli po długości wejścia")
            brak = [NIEUMIANE & w_galezi(g) for g in atr(w).values() if isinstance(g, onnx.GraphProto)]
            if all(brak): raise Nie("szkic nie ma działań: " + ", ".join(sorted(set().union(*brak))))
            zal = self.zaleznosci()
            if zal.get(w.input[0], 0) == 2: raise Nie("sieć wybiera gałąź If zależnie od danych")
            war = self.warunek(w.input[0])
            nazwa = "then_branch" if war else "else_branch"
            g = atr(w)[nazwa]
            ini0 = dict(self.ini)
            for t in g.initializer:
                if t.name in ini0: raise Nie("nazwy w gałęzi If powtarzają się")
                self.ini[t.name] = t
            zmiana = {a.name: b for a, b in zip(g.output, w.output) if b}
            w_srodku = {o for n in g.node for o in n.output}
            zajete = {o for n in self.m.graph.node for o in n.output} | set(self.ini) - {t.name for t in g.initializer}
            wezly = []
            for n in self.m.graph.node:
                if n is not w: wezly.append(n); continue
                for x in g.node:
                    x = onnx.NodeProto.FromString(x.SerializeToString())
                    if uzywane_w_srodku(x) & set(zmiana): raise Nie("zagnieżdżone gałęzie If")
                    for i, y in enumerate(x.input):
                        if y in zmiana and y in w_srodku: x.input[i] = zmiana[y]
                    for i, y in enumerate(x.output):
                        if y in zmiana: x.output[i] = zmiana[y]
                        elif y and y in zajete: raise Nie("nazwy w gałęzi If powtarzają się")
                    wezly.append(x)
                for a, b in zmiana.items():
                    if a not in w_srodku: wezly.append(h.make_node("Identity", [a], [b]))
            self.zmiany.append(f"Zostaje jedna gałąź If ({nazwa.split('_')[0]}), właściwa dla podanych założeń.")
            self.stale_z_wezlow(wezly)
        raise Nie("za dużo gałęzi If")

    def warunek(self, nazwa):
        """Wartość warunku If, jednakowa dla wszystkich długości. Gdy zmienia się dopiero powyżej 600, powstaje założenie o długości."""
        los, dl = np.random.default_rng(0), self.dlugosci
        s = sesja(self.model([nazwa]), self.folder)
        we = [i.name for i in s.get_inputs()]

        def ile(*x):
            d = self.dane({n: x[i % len(x)] for i, n in enumerate(dl)}, los)
            try: return bool(np.asarray(s.run(None, {n: d[n] for n in we})[0]).reshape(-1)[0])
            except Exception: return None               # oryginał nie przyjmuje tej długości
        l = [(n,) for n in range(1, 601)]
        if len(dl) > 1: l += [(a, b) for a in (1, 2, 3, 6, 40, 600) for b in (1, 2, 3, 6, 40, 600)] + [tuple(int(x) for x in los.integers(1, 601, len(dl))) for _ in range(200)]
        war = {ile(*x) for x in (l if dl else [(1,)])} - {None}
        if not war: raise Nie("warunku If nie da się policzyć")
        if len(war) != 1: raise Nie("sieć wybiera gałąź If zależnie od długości wejścia")
        war = war.pop()
        for n in (700, 1000, 1025, 1500, 2049, 4097, 8193, 16385, 32769, 131073) if dl else ():
            if ile(n) not in (war, None):
                a, b = 600, n
                while b - a > 1:
                    c = (a + b) // 2
                    if ile(c) in (war, None): a = c
                    else: b = c
                self.zalozenia.append(f"Wejście ma najwyżej {a} miejsc. Dla dłuższych oryginał wybiera inną gałąź obliczeń.")
                break
        return war

    def przytnij(self):
        potrzebne, wez = {self.wyjscie}, []
        for n in reversed(self.m.graph.node):
            if potrzebne & set(n.output):
                wez.append(n); potrzebne |= set(n.input) | uzywane_w_srodku(n)
        wez = [onnx.NodeProto.FromString(n.SerializeToString()) for n in wez[::-1]]
        del self.m.graph.node[:]
        self.m.graph.node.extend(wez)
        self.odswiez()
        self.uzyte = potrzebne

    def zaleznosci(self):
        """0: stałe, 1: zależy najwyżej od długości wejścia, 2: zależy od danych."""
        z = {n: 0 for n in self.ini}
        z[""] = 0
        z.update({n: 2 if r in ("tokens", "float") else 1 for n, r in self.role.items()})
        ids = {n for n, r in self.role.items() if r == "tokens"}
        for n in self.m.graph.node:
            if any(i not in z for i in n.input): raise Nie("węzły grafu nie są w kolejności obliczeń")
            if n.op_type in ("Shape", "Size"): k = min(1, z[n.input[0]])
            elif n.op_type in ("RandomNormal", "RandomUniform", "RandomNormalLike", "RandomUniformLike", "Multinomial", "Bernoulli"): raise Nie("sieć losuje liczby")
            else: k = max([z[i] for i in n.input] + [z.get(i, 0) for i in uzywane_w_srodku(n)], default=0)
            if n.input and n.input[0] in ids and (n.op_type == "Identity" or n.op_type == "Cast" and atr(n)["to"] in (TP.INT32, TP.INT64, TP.FLOAT, TP.DOUBLE)): ids.add(n.output[0])
            if k == 2 and n.op_type == "Equal":         # numery porównywane ze znakiem wypełnienia
                for a, b in (n.input, n.input[::-1]):
                    if a in ids and z[b] == 0 and b in self.ini and math.prod(self.ini[b].dims) == 1:
                        x = a
                        while x in self.skad: x = self.skad[x].input[0]
                        ile = int(self.tablica(b).reshape(-1)[0])
                        if ile not in self.zakazane.setdefault(x, set()):
                            self.zakazane[x].add(ile)
                            self.zalozenia.append(f"{x} nie zawiera numeru {ile} (zapewne wypełnienie).")
                        k = 1
                        break
            for o in n.output: z[o] = k
        return z

    # --- liczby
    def tablica(self, nazwa):
        t = self.ini[nazwa]
        if t.data_location == TP.EXTERNAL:
            o = {e.key: e.value for e in t.external_data}
            typ = h.tensor_dtype_to_np_dtype(t.data_type)
            if t.data_type in (TP.INT4, TP.UINT4, TP.BFLOAT16): raise Nie("wagi w typie, którego jeszcze nie obsługuję")
            p = (self.folder / o["location"]).resolve()
            if self.folder.resolve() not in p.parents: raise Nie("plik z wagami leży poza folderem modelu")
            ile = math.prod(t.dims)
            return np.memmap(p, typ, "r", offset=int(o.get("offset", 0)), shape=(ile,)).reshape(t.dims) if ile else np.zeros(t.dims, typ)
        return nh.to_array(t)

    def rozmiar_stalej(self, n):
        """Górne oszacowanie liczby elementów w stałych, z których powstaje n."""
        pam = self.__dict__.setdefault("_rozm", {})
        if n in self.ini: return math.prod(self.ini[n].dims)
        if n not in pam: pam[n] = max((self.rozmiar_stalej(i) for i in self.skad[n].input if i), default=1) if n in self.skad else 1
        return pam[n]


NIEUMIANE = {"Conv", "ConvTranspose", "ConvInteger", "LSTM", "GRU", "RNN", "STFT", "MaxPool", "AveragePool", "BatchNormalization", "Resize"}


def w_galezi(g):
    """Rodzaje działań w podgrafie, razem z zagnieżdżonymi."""
    w = {n.op_type for n in g.node}
    for n in g.node:
        for x in atr(n).values():
            if isinstance(x, onnx.GraphProto): w |= w_galezi(x)
    return w


def uzywane_w_srodku(n):
    """Tensory z zewnątrz użyte w podgrafach węzła."""
    w = set()
    for a in n.attribute:
        for g in ([a.g] if a.type == onnx.AttributeProto.GRAPH else list(a.graphs)):
            lok = {o for x in g.node for o in x.output} | {t.name for t in g.initializer} | {i.name for i in g.input}
            for x in g.node: w |= (set(x.input) | uzywane_w_srodku(x)) - lok
            w |= {o.name for o in g.output} - lok
    return w
