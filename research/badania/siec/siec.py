"""Szkic: program AIM opisujący dużą sieć. Kod mówi, co sieć liczy, a liczby leżą w osobnym pliku SafeTensors.

To próba poza AIM. Dzisiejszy AIM czyta z SafeTensors tylko proste klasyfikatory i nie zna zapisu z tego szkicu.

python siec.py check PROGRAM.aim               sprawdza kod i zgodność z plikiem wag, bez liczenia
python siec.py build PROGRAM.aim WYNIK.onnx    zapisuje ONNX, który korzysta z tego samego pliku wag
python siec.py test PROGRAM.aim                liczy przykłady z bloków test w obu silnikach
python siec.py run PROGRAM.aim 1,2,3           liczy w NumPy i pokazuje początek wyniku
"""
import json
import math
import re
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np

MAKS_KROKOW = 256          # tyle samo, co w pętlach dzisiejszego AIM
MAKS_DZIALAN = 100_000
MAKS_WYWOLAN = 16
MAKS_PRACY = 1_000_000     # wszystkie kroki sprawdzania razem
MAKS_LICZBA = 2**62
MAKS_LANCUCH = 200         # tyle znaków + albo * w jednym ciągu


class Blad(Exception):
    def __init__(self, wiersz, tekst):
        super().__init__(f"wiersz {wiersz}: {tekst}" if wiersz else tekst)
        self.wiersz = wiersz


# ---------------------------------------------------------------- rozmiary: liczba albo np. N, 2*N+1
class R:
    __slots__ = ("k", "s")

    def __init__(self, k=0, s=()):
        self.k, self.s = k, tuple(sorted((n, c) for n, c in dict(s).items() if c))

    def __eq__(self, o):
        return isinstance(o, R) and (self.k, self.s) == (o.k, o.s)

    def __hash__(self):
        return hash((self.k, self.s))

    def plus(self, o, z=1):
        d = dict(self.s)
        for n, c in o.s:
            d[n] = d.get(n, 0) + z * c
        return R(self.k + z * o.k, d)

    def za_duze(self):
        return abs(self.k) > MAKS_LICZBA or any(abs(c) > MAKS_LICZBA for _, c in self.s)

    def razy(self, c):
        return R(self.k * c, {n: a * c for n, a in self.s})

    @property
    def staly(self):
        return not self.s

    def licz(self, env):
        return self.k + sum(c * env[n] for n, c in self.s)

    def __repr__(self):
        t = [n if c == 1 else f"{c}*{n}" for n, c in self.s]
        if self.k or not t:
            t.append(str(self.k))
        return "+".join(t).replace("+-", "-")


def opis(ks):
    return "[" + ", ".join(map(repr, ks)) + "]" if len(ks) else "jedna liczba"


Tablica = namedtuple("Tablica", "ks v rodzaj")      # rodzaj: f32 albo token
Rekord = namedtuple("Rekord", "nazwa pola")
Lista = namedtuple("Lista", "elementy")
Typ = namedtuple("Typ", "rodzaj wymiary wiersz")    # rodzaj: f32, u8, token albo nazwa rekordu

# ---------------------------------------------------------------- czytanie tekstu
WZOR = re.compile(r"(?P<odstep>[ \t\r]+|#[^\n]*)|(?P<nl>\n)|(?P<liczba>\d+\.\d+(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+|\d+)|(?P<nazwa>[^\W\d]\w*)"
                  r"|(?P<tekst>\"[^\"\n]*\")|(?P<znak>->|\.\.|==|[-+*/@=(){}\[\],;:.])")
SLOWA = {"const", "record", "model", "from", "fn", "net", "let", "for", "in", "return", "immutable"}
W = namedtuple("W", "op a wiersz")


class Czytnik:
    def __init__(self, tekst):
        self.t, w, i = [], 1, 0
        while i < len(tekst):
            m = WZOR.match(tekst, i)
            if not m:
                raise Blad(w, f"nieznany znak {tekst[i]!r}")
            i = m.end()
            if m.lastgroup == "nl":
                w += 1
            elif m.lastgroup != "odstep":
                self.t.append((m.lastgroup, m.group(), w))
        self.t.append(("koniec", "koniec pliku", w))
        self.i = 0
        self.glebokosc = 0

    @property
    def w(self):
        return self.t[self.i][2]

    def jest(self, x):
        return self.t[self.i][1] == x and self.t[self.i][0] in ("znak", "nazwa")

    def wez(self, x):
        if self.jest(x):
            self.i += 1
            return True
        return False

    def musi(self, x):
        if not self.wez(x):
            raise Blad(self.w, f"oczekiwano {x!r}, jest {self.t[self.i][1]!r}")

    def nazwa(self, pole=False):
        g, x, w = self.t[self.i]
        if g != "nazwa" or x in SLOWA and not pole:
            raise Blad(w, f"oczekiwano nazwy, jest {x!r}")
        self.i += 1
        return x

    def program(self):
        p = dict(const={}, record={}, fn={}, net=None, weights=None, test=[])
        nazwy = set(FUNKCJE) | {"f32", "u8", "token"}

        def nowa(n, w):
            if n in nazwy:
                raise Blad(w, f"nazwa {n!r} jest już zajęta")
            nazwy.add(n)
        while self.t[self.i][0] != "koniec":
            w = self.w
            if self.wez("const"):
                n = self.nazwa(); nowa(n, w); self.musi("=")
                p["const"][n] = self.wyrazenie()
            elif self.wez("record"):
                n = self.nazwa(); nowa(n, w); self.musi("{")
                pola = {}
                while not self.wez("}"):
                    wp, f = self.w, self.nazwa(True)
                    if f in pola:
                        raise Blad(wp, f"pole {f!r} jest podane dwa razy")
                    self.musi(":")
                    pola[f] = self.typ()
                    self.wez(",")
                if not pola:
                    raise Blad(w, "rekord bez pól")
                p["record"][n] = pola
            elif self.wez("model"):
                if p["weights"]:
                    raise Blad(w, "program może mieć jeden plik wag model")
                n = self.nazwa(); nowa(n, w); self.musi(":")
                r = self.nazwa(); self.musi("from")
                p["weights"] = (n, r, self.tekst(), w)
            elif self.jest("test"):
                p["test"].append(self.przyklad())
            elif self.jest("immutable"):
                raise Blad(w, "immutable znaczy w AIM, że funkcja nie dostaje wyniku modelu, więc tu napisz samo fn")
            elif self.jest("fn") or self.jest("net"):
                siec = self.wez("net")
                if not siec:
                    self.musi("fn")
                n = self.nazwa(); nowa(n, w); self.musi("(")
                par = {}
                while not self.wez(")"):
                    wp, a = self.w, self.nazwa()
                    if a in par:
                        raise Blad(wp, f"parametr {a!r} jest podany dwa razy")
                    self.musi(":")
                    par[a] = self.typ()
                    if not self.jest(")"):
                        self.musi(",")
                self.musi("->")
                f = dict(nazwa=n, par=par, wynik=self.typ(), cialo=self.blok(), wiersz=w)
                if siec:
                    if p["net"]:
                        raise Blad(w, "program może mieć jedną sieć net")
                    p["net"] = f
                else:
                    p["fn"][n] = f
            else:
                raise Blad(w, f"oczekiwano const, record, model, fn, net albo test, jest {self.t[self.i][1]!r}")
        if not p["net"]:
            raise Blad(self.w, "brakuje sieci net")
        return p

    def tekst(self):
        g, x, w = self.t[self.i]
        if g != "tekst":
            raise Blad(w, "oczekiwano tekstu w cudzysłowie")
        self.i += 1
        return x[1:-1]

    def lista(self):
        self.musi("[")
        l = []
        while not self.wez("]"):
            znak = -1 if self.wez("-") else 1
            g, x, w = self.t[self.i]
            if g != "liczba":
                raise Blad(w, f"oczekiwano liczby, jest {x!r}")
            self.i += 1
            l.append(znak * (int(x) if x.isdigit() and len(x) < 19 else float(x)))
            if not self.jest("]"):
                self.musi(",")
        return l

    def przyklad(self):
        """test "nazwa" { assert siec([1, 2])[0][0:3] near [0.1, 0.2, 0.3] within 0.001 }   albo   assert argmax(siec([1, 2])[1]) == 7"""
        w = self.w
        self.musi("test")
        nazwa, l = self.tekst(), []
        self.musi("{")
        while not self.wez("}"):
            wa = self.w
            self.musi("assert")
            numer = self.wez("argmax")
            if numer:
                self.musi("(")
            siec, dane, wybor = self.nazwa(), [], []
            self.musi("(")
            while not self.wez(")"):
                dane.append(self.lista())
                if not self.jest(")"):
                    self.musi(",")

            def liczba():
                g, x, wl = self.t[self.i]
                if g != "liczba" or not x.isdigit() or len(x) > 9:
                    raise Blad(wl, f"oczekiwano numeru, jest {x!r}")
                self.i += 1
                return int(x)
            while self.wez("["):
                a = liczba()
                if self.wez(":"):
                    a = slice(a, liczba())
                    if a.stop <= a.start:
                        raise Blad(self.w, "pusty wycinek")
                wybor.append(a)
                self.musi("]")
            if numer:
                self.musi(")"); self.musi("==")
                l.append((wa, siec, dane, wybor, liczba(), None))
            else:
                self.musi("near")
                wzor = self.lista()
                if not wzor:
                    raise Blad(wa, "test nie porównuje żadnej liczby")
                self.musi("within")
                g, x, wl = self.t[self.i]
                if g != "liczba":
                    raise Blad(wl, "po within podaj dopuszczalną różnicę")
                self.i += 1
                l.append((wa, siec, dane, wybor, wzor, float(x)))
        if not l:
            raise Blad(w, "test bez assert")
        return nazwa, l

    def typ(self):
        w = self.w
        if self.wez("["):
            r = self.nazwa(); self.musi(";")
            wym = [self.wyrazenie()]
            while self.wez(","):
                wym.append(self.wyrazenie())
            self.musi("]")
            return Typ(r, wym, w)
        return Typ(self.nazwa(), [], w)

    def blok(self):
        self.musi("{")
        l = []
        while not self.wez("}"):
            w = self.w
            if l and l[-1][0] == "return":
                raise Blad(w, "po return nic już nie może stać")
            if self.wez("let"):
                n = self.nazwa(); self.musi("=")
                l.append(("let", n, self.wyrazenie(), w))
            elif self.wez("return"):
                l.append(("return", self.wyrazenie(), w))
            elif self.wez("for"):
                n = self.nazwa(); self.musi("in")
                a = self.wyrazenie()
                b = self.wyrazenie() if self.wez("..") else None
                self.glebokosc += 1
                if self.glebokosc > 50:
                    raise Blad(w, "za głębokie zagnieżdżenie")
                l.append(("for", n, a, b, self.blok(), w))
                self.glebokosc -= 1
            else:
                n = self.nazwa(); self.musi("=")
                l.append(("zmien", n, self.wyrazenie(), w))
        return l

    def wyrazenie(self):
        self.glebokosc += 1
        if self.glebokosc > 50:
            raise Blad(self.w, "za głębokie zagnieżdżenie")
        x, ile = self.iloczyn(), 0
        while self.jest("+") or self.jest("-"):
            ile = self.lancuch(ile)
            _, z, w = self.t[self.i]; self.i += 1
            x = W(z, (x, self.iloczyn()), w)
        self.glebokosc -= 1
        return x

    def lancuch(self, ile):
        if ile >= MAKS_LANCUCH:
            raise Blad(self.w, f"ponad {MAKS_LANCUCH} działań w jednym ciągu, podziel je przez let")
        return ile + 1

    def iloczyn(self):
        x, ile = self.znak(), 0
        while self.jest("*") or self.jest("/") or self.jest("@"):
            ile = self.lancuch(ile)
            _, z, w = self.t[self.i]; self.i += 1
            x = W(z, (x, self.znak()), w)
        return x

    def znak(self):
        w, ile = self.w, 0
        while self.wez("-"):
            ile += 1
        x = self.dalej()
        return W("neg", (x,), w) if ile % 2 else x

    def dalej(self):
        g, x, w = self.t[self.i]
        if g == "liczba":
            self.i += 1
            if len(x) > 40 or x.isdigit() and int(x) > MAKS_LICZBA or abs(float(x)) > 3.4e38:
                raise Blad(w, "za duża liczba")
            e = W("liczba", (int(x) if x.isdigit() else float(x),), w)
        elif self.wez("("):
            e = self.wyrazenie(); self.musi(")")
        else:
            n = self.nazwa()
            if self.wez("("):
                a = []
                while not self.wez(")"):
                    a.append(self.wyrazenie())
                    if not self.jest(")"):
                        self.musi(",")
                e = W("wolaj", (n, a), w)
            else:
                e = W("nazwa", (n,), w)
        while True:
            w = self.w
            if self.wez("."):
                e = W("pole", (e, self.nazwa(True)), w)
            elif self.wez("["):
                a = self.wyrazenie()
                b = self.wyrazenie() if self.wez(":") else None
                self.musi("]")
                e = W("indeks", (e, a, b), w)
            else:
                return e


# ---------------------------------------------------------------- działania na tablicach
# Każde działanie ma regułę rozmiarów (tutaj) i trzy wykonania: brak (samo sprawdzanie), NumPy, ONNX.
def _ten_sam(n):
    def f(s, w, x):
        return s.tab(x.ks, n, [x])
    return f


def _calk(s, w, x, co):
    if not (isinstance(x, R) and x.staly and x.k > 0):
        raise Blad(w, f"{co} musi być stałą liczbą całkowitą większą od zera")
    return x.k


def f_mean(s, w, x):
    s.nie_puste(w, x)
    return s.tab(x.ks[:-1] + (R(1),), "mean", [x])


def f_softmax(s, w, x):
    s.nie_puste(w, x)
    return s.tab(x.ks, "softmax", [x])


def f_transpose(s, w, x):
    if len(x.ks) < 2:
        raise Blad(w, f"transpose wymaga co najmniej dwóch wymiarów, jest {opis(x.ks)}")
    return s.tab(x.ks[:-2] + (x.ks[-1], x.ks[-2]), "transpose", [x])


def f_split(s, w, x, h):
    h = _calk(s, w, h, "liczba głowic")
    if len(x.ks) != 2 or not x.ks[1].staly or x.ks[1].k % h:
        raise Blad(w, f"nie da się podzielić {opis(x.ks)} na {h} równych głowic")
    return s.tab((R(h), x.ks[0], R(x.ks[1].k // h)), "split_heads", [x], h=h, d=x.ks[1].k // h)


def f_join(s, w, x):
    if len(x.ks) != 3 or not x.ks[0].staly or not x.ks[2].staly:
        raise Blad(w, f"join_heads wymaga [głowice, N, rozmiar], jest {opis(x.ks)}")
    return s.tab((x.ks[1], R(x.ks[0].k * x.ks[2].k)), "join_heads", [x], d=x.ks[0].k * x.ks[2].k)


def f_repeat(s, w, x, ile):
    ile = _calk(s, w, ile, "liczba powtórzeń")
    if len(x.ks) != 3 or not x.ks[0].staly:
        raise Blad(w, f"repeat_heads wymaga [głowice, N, rozmiar], jest {opis(x.ks)}")
    if x.ks[0].k * ile > 4096:
        raise Blad(w, "za dużo głowic")
    return s.tab((R(x.ks[0].k * ile),) + x.ks[1:], "repeat_heads", [x], h=x.ks[0].k, ile=ile)


def f_rotary(s, w, x, baza):
    baza = s.liczba(w, baza, "podstawa rotary")
    if len(x.ks) != 3 or not x.ks[2].staly or x.ks[2].k % 2:
        raise Blad(w, f"rotary wymaga [głowice, N, parzysty rozmiar], jest {opis(x.ks)}")
    if not 1 <= baza <= 1e30:
        raise Blad(w, "podstawa rotary musi leżeć między 1 a 1e30")
    return s.tab(x.ks, "rotary", [x], baza=float(baza), d=x.ks[2].k)


def f_hide(s, w, x):
    if len(x.ks) < 2 or x.ks[-1] != x.ks[-2]:
        raise Blad(w, f"hide_future wymaga kwadratu [.., N, N], jest {opis(x.ks)}")
    return s.tab(x.ks, "hide_future", [x])


FUNKCJE = {n: (_ten_sam(n), 1) for n in ("relu", "gelu", "silu", "sigmoid", "tanh", "exp", "sqrt")}
FUNKCJE.update(mean=(f_mean, 1), softmax=(f_softmax, 1), transpose=(f_transpose, 1), split_heads=(f_split, 2), join_heads=(f_join, 1),
               repeat_heads=(f_repeat, 2), rotary=(f_rotary, 2), hide_future=(f_hide, 1))


class Brak:
    """Samo sprawdzanie rozmiarów."""
    def waga(self, *_): return None
    def liczba(self, *_): return None
    def __call__(self, *_, **__): return None


class Slad:
    """Zamiast liczyć, zapamiętuje, co z czego powstało. Potem widać, czego wynik nie potrzebuje."""
    def __init__(self):
        self.w = [("liczba", None, ())]             # rodzaj, nazwa albo wiersz, z czego

    def nowy(self, *x):
        self.w.append(x)
        return len(self.w) - 1

    def waga(self, nazwa, ks): return self.nowy("waga", nazwa, ())
    def wejscie(self, nazwa): return self.nowy("wejście", nazwa, ())
    def liczba(self, x): return 0
    def __call__(self, op, a, ks, **k): return self.nowy("działanie", self.wiersz, tuple(a))

    def zbedne(self, wynik):
        potrzebne, stos = {0}, [wynik]
        while stos:
            x = stos.pop()
            if x not in potrzebne:
                potrzebne.add(x); stos += self.w[x][2]
        return [x[:2] for i, x in enumerate(self.w) if i not in potrzebne]


class Liczenie:
    """Wprost w NumPy, float32."""
    def __init__(self, plik, env):
        self.plik, self.env = plik, env

    def waga(self, nazwa, ks):
        return self.plik.tablica(nazwa)

    def liczba(self, x):
        return np.float32(x)

    def __call__(self, op, a, ks, **k):
        x = a[0]
        y = a[1] if len(a) > 1 else None
        if op == "+": return x + y
        if op == "-": return x - y
        if op == "*": return x * y
        if op == "/": return x / y
        if op == "@": return x @ y
        if op == "neg": return -x
        if op == "relu": return np.maximum(x, 0)
        if op == "sigmoid": return 1 / (1 + np.exp(-x))
        if op == "silu": return x / (1 + np.exp(-x))
        if op == "tanh": return np.tanh(x)
        if op == "exp": return np.exp(x)
        if op == "sqrt": return np.sqrt(x)
        if op == "gelu": return (.5 * x * (1 + erf(x / math.sqrt(2)))).astype(np.float32)
        if op == "mean": return x.mean(-1, keepdims=True)
        if op == "softmax":
            e = np.exp(x - x.max(-1, keepdims=True))
            return e / e.sum(-1, keepdims=True)
        if op == "transpose": return np.swapaxes(x, -1, -2)
        if op == "split_heads": return x.reshape(len(x), k["h"], k["d"]).transpose(1, 0, 2)
        if op == "join_heads": return x.transpose(1, 0, 2).reshape(x.shape[1], k["d"])
        if op == "repeat_heads": return np.repeat(x, k["ile"], 0)
        if op == "hide_future":
            n = x.shape[-1]
            return np.where(np.triu(np.ones((n, n), bool), 1), np.float32(-np.inf), x)
        if op == "rotary":
            d = k["d"]
            kat = np.arange(x.shape[1])[:, None] * k["baza"] ** (-np.arange(0, d, 2) / d)
            c, s = np.cos(kat).astype(np.float32), np.sin(kat).astype(np.float32)
            p, q = x[..., :d // 2], x[..., d // 2:]
            return np.concatenate([p * c - q * s, q * c + p * s], -1)
        if op == "wez":
            if y.min(initial=0) < 0 or y.max(initial=0) >= x.shape[0]:
                raise Blad(k["wiersz"], f"numer spoza tablicy: dozwolone 0..{x.shape[0] - 1}")
            return x[y]
        if op == "wycinek":
            od, do = k["od"].licz(self.env), k["do"].licz(self.env)
            if not 0 <= od < do <= x.shape[0]:
                raise Blad(k["wiersz"], f"wycinek {od}:{do} jest pusty albo wychodzi poza {x.shape[0]} wierszy")
            return x[od:do]
        if op == "wiersz":
            i = k["i"].licz(self.env)
            if not 0 <= i < x.shape[0]:
                raise Blad(k["wiersz"], f"wiersz {i} nie istnieje, jest ich {x.shape[0]}")
            return x[i]
        raise AssertionError(op)


def erf(x):
    """Funkcja błędu w float64 (szereg blisko zera, ułamek łańcuchowy dalej)."""
    return np.vectorize(math.erf, otypes=[np.float64])(x)


class Onnx:
    """Ta sama sieć jako graf ONNX. Wagi zostają w pliku SafeTensors, graf tylko wskazuje miejsca."""
    def __init__(self, plik, dlugosc):
        from onnx import helper, numpy_helper, TensorProto
        self.h, self.nh, self.T = helper, numpy_helper, TensorProto
        self.plik, self.dlugosc = plik, dlugosc     # dlugosc: nazwa wymiaru -> skalar int64 w grafie
        self.wezly, self.stale, self.pamiec, self.nr = [], [], {}, 0

    def n(self, op, we, **a):
        self.nr += 1
        w = f"t{self.nr}"
        self.wezly.append(self.h.make_node(op, we, [w], **a))
        return w

    def c(self, x, typ=np.int64):
        x = np.asarray(x, typ)
        klucz = (x.dtype.str, x.shape, x.tobytes())
        if klucz not in self.pamiec:
            self.pamiec[klucz] = f"c{len(self.pamiec)}"
            self.stale.append(self.nh.from_array(x, self.pamiec[klucz]))
        return self.pamiec[klucz]

    def liczba(self, x):
        return self.c(x, np.float32)

    def waga(self, nazwa, ks):
        w = "waga/" + nazwa                         # własny przedrostek, żeby nie zderzyć się z wejściem ani działaniem
        if w not in self.pamiec:
            self.pamiec[w] = w
            od, ile, wym = self.plik.miejsce(nazwa)
            t = self.T(name=w, data_type=self.T.FLOAT, dims=wym, data_location=self.T.EXTERNAL)
            for k, v in (("location", self.plik.sciezka.name), ("offset", od), ("length", ile)):
                t.external_data.add(key=k, value=str(v))
            self.stale.append(t)
        return w

    def rozmiar(self, r):
        if r.staly:
            return self.c(r.k)
        w = None if not r.k else self.c(r.k)
        for nazwa, c in r.s:
            x = self.dlugosc[nazwa] if c == 1 else self.n("Mul", [self.dlugosc[nazwa], self.c(c)])
            w = x if w is None else self.n("Add", [w, x])
        return w

    def pilnuj(self, x, warunki):
        """Zwraca x, a gdy któryś warunek nie zachodzi, ONNX Runtime przerywa liczenie (Gather poza tablicą)."""
        n, c = self.n, self.c
        ok = warunki[0]
        for w in warunki[1:]:
            ok = n("And", [ok, w])
        return n("Gather", [n("Unsqueeze", [x, c([0])]), n("Where", [ok, c(0), c(1)])], axis=0)

    def wierszy(self, x):
        return self.n("Gather", [self.n("Shape", [x]), self.c(0)], axis=0)

    def sprawdz_wejscie(self, x, ks):
        """Wejście z rozmiarem innym niż zapisany w programie albo puste ma przerwać liczenie, tak jak w NumPy."""
        n, c = self.n, self.c
        jest = n("Shape", [x])
        warunki = [n("Greater", [n("Size", [x]), c(0)])]
        warunki += [n("Equal", [n("Gather", [jest, c(i)], axis=0), self.rozmiar(k)]) for i, k in enumerate(ks)]
        return n("Reshape", [x, self.pilnuj(jest, warunki)])

    def zakres(self, x, os):
        klucz = ("zakres", x, os)                   # 0, 1, .. długość-1
        if klucz not in self.pamiec:
            n = self.n("Gather", [self.n("Shape", [x]), self.c(os)], axis=0)
            self.pamiec[klucz] = self.n("Range", [self.c(0), n, self.c(1)])
        return self.pamiec[klucz]

    def __call__(self, op, a, ks, **k):
        n, c, f = self.n, self.c, lambda x: self.c(x, np.float32)
        x = a[0]
        proste = {"+": "Add", "-": "Sub", "*": "Mul", "/": "Div", "@": "MatMul", "neg": "Neg", "relu": "Relu", "sigmoid": "Sigmoid",
                  "tanh": "Tanh", "exp": "Exp", "sqrt": "Sqrt"}
        if op in proste: return n(proste[op], a)
        if op == "silu": return n("Mul", [x, n("Sigmoid", [x])])
        if op == "gelu":
            e = n("Erf", [n("Div", [x, f(math.sqrt(2))])])
            return n("Mul", [n("Mul", [x, f(.5)]), n("Add", [e, f(1)])])
        if op == "mean": return n("ReduceMean", [x], axes=[-1], keepdims=1)
        if op == "softmax": return n("Softmax", [x], axis=-1)
        if op == "transpose":
            r = len(ks)
            return n("Transpose", [x], perm=list(range(r - 2)) + [r - 1, r - 2])
        if op == "split_heads": return n("Transpose", [n("Reshape", [x, c([-1, k["h"], k["d"]])])], perm=[1, 0, 2])
        if op == "join_heads": return n("Reshape", [n("Transpose", [x], perm=[1, 0, 2]), c([-1, k["d"]])])
        if op == "repeat_heads": return n("Gather", [x, c(np.repeat(np.arange(k["h"]), k["ile"]))], axis=0)
        if op == "hide_future":
            i = self.zakres(x, len(ks) - 1)
            przyszle = n("Less", [n("Unsqueeze", [i, c([1])]), n("Unsqueeze", [i, c([0])])])
            return n("Where", [przyszle, f(-np.inf), x])
        if op == "rotary":
            d = k["d"]
            i = n("Cast", [self.zakres(x, 1)], to=self.T.DOUBLE)
            kat = n("Mul", [n("Unsqueeze", [i, c([1])]), c(k["baza"] ** (-np.arange(0, d, 2) / d), np.float64)])
            cs, sn = (n("Cast", [n(z, [n("Cast", [kat], to=self.T.FLOAT)])], to=self.T.FLOAT) for z in ("Cos", "Sin"))
            self.nr += 2
            p, q = f"t{self.nr - 1}p", f"t{self.nr}q"
            self.wezly.append(self.h.make_node("Split", [x, c([d // 2, d // 2])], [p, q], axis=-1))
            return n("Concat", [n("Sub", [n("Mul", [p, cs]), n("Mul", [q, sn])]), n("Add", [n("Mul", [q, cs]), n("Mul", [p, sn])])], axis=-1)
        if op == "wez":                             # numer -1 znaczy w ONNX ostatni wiersz, więc zamieniamy go na za duży
            return n("Gather", [x, n("Where", [n("Less", [a[1], c(0)]), self.wierszy(x), a[1]])], axis=0)
        if op == "wycinek":
            od, do = self.rozmiar(k["od"]), self.rozmiar(k["do"])
            od = self.pilnuj(od, [n("GreaterOrEqual", [od, c(0)]), n("Less", [od, do]), n("LessOrEqual", [do, self.wierszy(x)])])
            return n("Slice", [x, n("Unsqueeze", [od, c([0])]), n("Unsqueeze", [do, c([0])]), c([0])])
        if op == "wiersz":
            i = self.rozmiar(k["i"])
            return n("Gather", [x, self.pilnuj(i, [n("GreaterOrEqual", [i, c(0)]), n("Less", [i, self.wierszy(x)])])], axis=0)
        raise AssertionError(op)


# ---------------------------------------------------------------- plik wag
class Plik:
    def __init__(self, sciezka):
        self.sciezka = Path(sciezka)
        try:
            rozmiar = self.sciezka.stat().st_size
            with open(self.sciezka, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                if not 2 <= n <= min(rozmiar - 8, 100_000_000):
                    raise ValueError
                def bez_powtorek(l):
                    if len(dict(l)) != len(l):
                        raise ValueError
                    return dict(l)
                self.opis = json.loads(f.read(n).decode("utf-8"), object_pairs_hook=bez_powtorek)
            self.opis.pop("__metadata__", None)
            self.start, koniec = 8 + n, 0
            for o in sorted(self.opis.values(), key=lambda o: o["data_offsets"]):
                a, b = o["data_offsets"]
                if type(a) is not int or type(b) is not int or a != koniec or b < a:
                    raise ValueError                # tablice mają leżeć jedna za drugą, bez dziur i nakładania
                koniec = b
                if any(type(x) is not int or x < 0 for x in o["shape"]) or \
                        o["dtype"] == "F32" and b - a != 4 * math.prod(o["shape"]):
                    raise ValueError
            if koniec != rozmiar - self.start:
                raise ValueError
        except OSError:
            raise Blad(0, f"nie ma pliku wag {self.sciezka.name}")
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            raise Blad(0, f"{self.sciezka.name} nie jest poprawnym plikiem SafeTensors")
        self.mapa = None

    def zamknij(self):
        """Zwalnia plik. Wcześniej wydane tablice też muszą być już nieużywane."""
        self.mapa = None

    def miejsce(self, nazwa):
        o = self.opis[nazwa]
        return self.start + o["data_offsets"][0], o["data_offsets"][1] - o["data_offsets"][0], o["shape"]

    def tablica(self, nazwa):
        od, ile, ks = self.miejsce(nazwa)
        if self.mapa is None:
            self.mapa = np.memmap(self.sciezka, np.uint8, "r")
        return np.frombuffer(self.mapa[od:od + ile], "<f4").reshape(ks)


# ---------------------------------------------------------------- znaczenie programu
class Wykonanie:
    def __init__(self, p, silnik):
        self.p, self.be, self.ile, self.praca, self.stos, self.wiersz = p, silnik, 0, 0, [], 0
        self.stale, self.liczone = {}, set()
        for n in p["const"]:
            self.stala(n)

    def stala(self, n):
        if n not in self.stale:
            if n in self.liczone:
                raise Blad(self.p["const"][n].wiersz, f"stała {n} zależy od samej siebie")
            self.liczone.add(n)
            v = self.wyr(self.p["const"][n], {})
            if not isinstance(v, float) and not (isinstance(v, R) and v.staly):
                raise Blad(self.p["const"][n].wiersz, f"stała {n} musi być liczbą")
            self.stale[n] = v
        return self.stale[n]

    # --- pomocnicze
    def krok(self, w):
        self.praca += 1
        if self.praca > MAKS_PRACY:
            raise Blad(w, "program jest za duży do sprawdzenia (za dużo powtórzeń)")

    def tab(self, ks, op, a, **k):
        self.ile += 1
        if self.ile > MAKS_DZIALAN:
            raise Blad(0, f"program ma ponad {MAKS_DZIALAN} działań na tablicach")
        self.be.wiersz = self.wiersz
        return Tablica(tuple(ks), self.be(op, [x.v for x in a], ks, **k), "f32")

    def nie_puste(self, w, x):
        if not x.ks:
            raise Blad(w, "to działanie wymaga tablicy, a jest jedna liczba")

    def liczba(self, w, x, co):
        if isinstance(x, R) and x.staly:
            return x.k
        if isinstance(x, float):
            return x
        raise Blad(w, f"{co} musi być stałą liczbą" + (f", a {x} zależy od wejścia" if isinstance(x, R) else ""))

    def jako_tab(self, w, x):
        if isinstance(x, Tablica):
            if x.rodzaj != "f32":
                raise Blad(w, "numery (token) służą tylko do wybierania wierszy")
            return x
        return Tablica((), self.be.liczba(self.liczba(w, x, "to wyrażenie")), "f32")

    def wymiar(self, e, nowe=None):
        """Rozmiar w typie. Nieznana nazwa w parametrze funkcji oznacza dowolny rozmiar."""
        if nowe is not None and e.op == "nazwa" and e.a[0] not in self.p["const"]:
            return nowe.get(e.a[0], e.a[0])
        v = self.wyr(e, {k: x for k, x in (nowe or {}).items()})
        if not isinstance(v, R) or v.staly and v.k < 1:
            raise Blad(e.wiersz, "rozmiar musi być liczbą całkowitą większą od zera")
        return v

    # --- wagi
    def zbuduj_wagi(self, typ, nazwa, spis, gdzie=()):
        self.krok(typ.wiersz)
        if typ.rodzaj == "f32":
            ks = tuple(self.wymiar(e) for e in typ.wymiary)
            if not ks:
                raise Blad(typ.wiersz, "wagi muszą być tablicą, np. [f32; 10]")
            spis[nazwa] = (tuple(k.k for k in ks), typ.wiersz)
            return Tablica(ks, self.be.waga(nazwa, ks), "f32")
        if typ.rodzaj not in self.p["record"]:
            raise Blad(typ.wiersz, f"nieznany typ {typ.rodzaj!r} (wagi mają typ f32)")
        if typ.rodzaj in gdzie:
            raise Blad(typ.wiersz, f"rekord {typ.rodzaj} zawiera sam siebie")
        kropka = nazwa + "." if nazwa else ""
        jeden = lambda n: Rekord(typ.rodzaj, {f: self.zbuduj_wagi(t, (n + "." if n else "") + f, spis, gdzie + (typ.rodzaj,))
                                              for f, t in self.p["record"][typ.rodzaj].items()})
        if not typ.wymiary:
            return jeden(nazwa)
        if len(typ.wymiary) != 1:
            raise Blad(typ.wiersz, "lista rekordów ma jeden rozmiar")
        ile = self.wymiar(typ.wymiary[0])
        if ile.k > MAKS_KROKOW:
            raise Blad(typ.wiersz, f"lista może mieć najwyżej {MAKS_KROKOW} rekordów")
        return Lista([jeden(kropka + str(i)) for i in range(ile.k)])

    def rekord_wzor(self, typ):
        """Rekord bez pliku, do sprawdzania samej funkcji."""
        return self.zbuduj_wagi(typ, "", {})

    # --- wywołania
    def dopasuj(self, w, typ, x, wym, co):
        if typ.rodzaj in self.p["record"]:
            if typ.wymiary:
                raise Blad(typ.wiersz, "przekaż jeden rekord, a listę obsłuż pętlą for")
            if not isinstance(x, Rekord) or x.nazwa != typ.rodzaj:
                raise Blad(w, f"{co}: oczekiwano rekordu {typ.rodzaj}, jest {x.nazwa if isinstance(x, Rekord) else 'coś innego'}")
            return x
        if typ.rodzaj != "f32":
            raise Blad(typ.wiersz, f"typ {typ.rodzaj!r} jest dozwolony tylko na wejściu sieci net")
        x = self.jako_tab(w, x)
        ks = []
        if len(typ.wymiary) != len(x.ks):
            raise Blad(w, f"{co}: oczekiwano {len(typ.wymiary)} wymiarów, jest {opis(x.ks)}")
        for e, k in zip(typ.wymiary, x.ks):
            v = self.wymiar(e, wym)
            if isinstance(v, str):
                wym[v] = v = k
            ks.append(v)
        if tuple(ks) != x.ks:
            raise Blad(w, f"{co}: oczekiwano {opis(ks)}, jest {opis(x.ks)}")
        return x

    def wolaj(self, f, arg, w):
        if len(arg) != len(f["par"]):
            raise Blad(w, f"{f['nazwa']} przyjmuje {len(f['par'])} argumentów, podano {len(arg)}")
        if f["nazwa"] in self.stos:
            raise Blad(w, f"funkcja {f['nazwa']} wywołuje samą siebie")
        if len(self.stos) >= MAKS_WYWOLAN:
            raise Blad(w, f"ponad {MAKS_WYWOLAN} poziomów wywołań")
        wym, zm = {}, {}
        for (n, t), x in zip(f["par"].items(), arg):
            zm[n] = self.dopasuj(w, t, x, wym, f"{f['nazwa']}, parametr {n}")
        return self.cialo(f, zm, wym, w)

    def cialo(self, f, zm, wym, w):
        for n in (*wym, *zm):
            self.wolna(f["wiersz"], n)
            if n in wym and n in zm:
                raise Blad(f["wiersz"], f"{n!r} jest naraz rozmiarem i parametrem")
        self.stos.append(f["nazwa"])
        r = self.blok(f["cialo"], [{**wym, **zm}], w)
        self.stos.pop()
        if r is None:
            raise Blad(f["wiersz"], f"{f['nazwa']} nie kończy się na return")
        t = f["wynik"]
        if t.rodzaj != "f32":
            raise Blad(t.wiersz, "wynik musi mieć typ f32")
        r = self.jako_tab(f["cialo"][-1][-1], r)
        ks = []
        for e in t.wymiary:
            v = self.wymiar(e, wym)
            if isinstance(v, str):
                raise Blad(t.wiersz, f"nieznany rozmiar {v!r} w wyniku")
            ks.append(v)
        if tuple(ks) != r.ks:
            raise Blad(f["cialo"][-1][-1], f"{f['nazwa']} ma zwrócić {opis(ks)}, a zwraca {opis(r.ks)}")
        return r

    def wolna(self, w, n, zakresy=()):
        if any(n in z for z in zakresy) or n in FUNKCJE or n in self.p["const"] or n in self.p["fn"] or n in self.p["record"] or \
                self.p["weights"] and n == self.p["weights"][0]:
            raise Blad(w, f"nazwa {n!r} jest już zajęta")

    def blok(self, cialo, zakresy, w0):
        for s in cialo:
            w = s[-1]
            if s[0] == "let":
                self.wolna(w, s[1], zakresy)
                zakresy[-1][s[1]] = self.wyr(s[2], zakresy)
            elif s[0] == "zmien":
                z = next((z for z in reversed(zakresy) if s[1] in z), None)
                if z is None:
                    raise Blad(w, f"nie ma zmiennej {s[1]!r}, użyj let")
                if not isinstance(z[s[1]], Tablica):
                    raise Blad(w, f"{s[1]!r} nie jest tablicą, nie można jej zmienić")
                nowe = self.jako_tab(w, self.wyr(s[2], zakresy))
                if nowe.ks != z[s[1]].ks or z[s[1]].rodzaj != "f32":
                    raise Blad(w, f"{s[1]!r} ma rozmiar {opis(z[s[1]].ks)}, a nowa wartość {opis(nowe.ks)}")
                z[s[1]] = nowe
            elif s[0] == "return":
                if len(zakresy) > 1:
                    raise Blad(w, "return wewnątrz pętli nie jest dozwolone")
                return self.wyr(s[1], zakresy)
            else:
                a = self.wyr(s[2], zakresy)
                self.wolna(w, s[1], zakresy)
                if s[3] is None:
                    if not isinstance(a, Lista):
                        raise Blad(w, "for .. in wymaga listy rekordów albo zakresu 0..6")
                    kroki = a.elementy
                else:
                    b = self.wyr(s[3], zakresy)
                    if not all(isinstance(x, R) and x.staly for x in (a, b)) or not 1 <= b.k - a.k <= MAKS_KROKOW:
                        raise Blad(w, f"pętla musi mieć od 1 do {MAKS_KROKOW} kroków")
                    kroki = [R(i) for i in range(a.k, b.k)]
                for x in kroki:
                    self.krok(w)
                    self.blok(s[4], zakresy + [{s[1]: x}], w)
        return None

    # --- wyrażenia
    def wyr(self, e, zakresy):
        w = self.wiersz = e.wiersz
        self.krok(w)
        if isinstance(zakresy, dict):
            zakresy = [zakresy]
        if e.op == "liczba":
            return R(e.a[0]) if isinstance(e.a[0], int) else e.a[0]
        if e.op == "nazwa":
            n = e.a[0]
            for z in reversed(zakresy):
                if n in z:
                    return z[n]
            if n in self.p["const"]:
                return self.stala(n)
            if self.p["weights"] and n == self.p["weights"][0]:
                if self.stos[-1:] != [self.p["net"]["nazwa"]]:
                    raise Blad(w, "wagi podaj funkcji jako parametr, bezpośrednio widzi je tylko net")
                return self.wagi
            raise Blad(w, f"nieznana nazwa {n!r}")
        if e.op == "pole":
            x = self.wyr(e.a[0], zakresy)
            if not isinstance(x, Rekord) or e.a[1] not in x.pola:
                raise Blad(w, f"nie ma pola {e.a[1]!r}" + (f" w rekordzie {x.nazwa}, są: {', '.join(x.pola)}" if isinstance(x, Rekord) else ""))
            return x.pola[e.a[1]]
        if e.op == "indeks":
            return self.indeks(w, self.wyr(e.a[0], zakresy), self.wyr(e.a[1], zakresy), e.a[2] and self.wyr(e.a[2], zakresy))
        if e.op == "wolaj":
            n, arg = e.a
            arg = [self.wyr(a, zakresy) for a in arg]
            if n in FUNKCJE:
                f, ile = FUNKCJE[n]
                if len(arg) != ile:
                    raise Blad(w, f"{n} przyjmuje {ile} argumentów, podano {len(arg)}")
                if n == "sqrt" and not isinstance(arg[0], Tablica):
                    x = self.liczba(w, arg[0], "sqrt")
                    if x < 0:
                        raise Blad(w, "pierwiastek z liczby ujemnej")
                    return math.sqrt(x)
                return f(self, w, self.jako_tab(w, arg[0]), *arg[1:])
            if n in self.p["fn"]:
                return self.wolaj(self.p["fn"][n], arg, w)
            raise Blad(w, f"nieznana funkcja {n!r}")
        if e.op == "neg":
            x = self.wyr(e.a[0], zakresy)
            if isinstance(x, Tablica):
                return self.tab(x.ks, "neg", [self.jako_tab(w, x)])
            return x.razy(-1) if isinstance(x, R) else -self.liczba(w, x, "to wyrażenie")
        a, b = (self.wyr(x, zakresy) for x in e.a)
        if e.op == "/" and (b == R(0) if isinstance(b, R) else isinstance(b, float) and b == 0):
            raise Blad(w, "dzielenie przez zero")
        if not isinstance(a, Tablica) and not isinstance(b, Tablica):
            return self.liczby(w, e.op, a, b)
        a, b = self.jako_tab(w, a), self.jako_tab(w, b)
        if e.op == "@":
            return self.tab(self.macierz(w, a.ks, b.ks), "@", [a, b])
        return self.tab(self.razem(w, e.op, a.ks, b.ks), e.op, [a, b])

    def liczby(self, w, op, a, b):
        if op == "@":
            raise Blad(w, "@ mnoży macierze, a tu są liczby")
        if isinstance(a, R) and isinstance(b, R):
            r = a.plus(b, 1 if op == "+" else -1) if op in "+-" else None
            if op == "*" and (a.staly or b.staly):
                r = b.razy(a.k) if a.staly else a.razy(b.k)
            if r:
                if r.za_duze():
                    raise Blad(w, "za duża liczba")
                return r
            if op == "/" and a.staly and b.staly:
                if not b.k or a.k % b.k:
                    raise Blad(w, f"{a} / {b} nie dzieli się bez reszty (dla ułamka napisz {a}.0)")
                return R(a.k // b.k)
            raise Blad(w, f"nie umiem policzyć {a} {op} {b} na rozmiarach")
        a, b = self.liczba(w, a, "to wyrażenie"), self.liczba(w, b, "to wyrażenie")
        r = float(a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a / b)
        if not abs(r) < 3.4e38:
            raise Blad(w, "za duża liczba")
        return r

    def razem(self, w, op, a, b):
        """Rozmiary muszą być równe. Krótszy zapis pasuje do końca dłuższego, a 1 pasuje do wszystkiego."""
        dl, kr = (a, b) if len(a) >= len(b) else (b, a)
        wyn = list(dl)
        for i in range(1, len(kr) + 1):
            x, y = dl[-i], kr[-i]
            if x != y and R(1) not in (x, y):
                raise Blad(w, f"rozmiary nie pasują: {opis(a)} {op} {opis(b)}")
            wyn[-i] = y if x == R(1) else x
        return tuple(wyn)

    def macierz(self, w, a, b):
        zle = Blad(w, f"rozmiary nie pasują: {opis(a)} @ {opis(b)}")
        if not a or len(b) < 2 or a[-1] != b[-2]:
            raise zle
        if len(a) == 1:
            if len(b) != 2:
                raise zle
            return (b[-1],)
        if len(b) > 2 and a[:-2] != b[:-2]:
            raise zle
        return a[:-1] + (b[-1],)

    def indeks(self, w, x, a, b):
        if isinstance(x, Lista):
            if b is not None or not (isinstance(a, R) and a.staly and 0 <= a.k < len(x.elementy)):
                raise Blad(w, f"numer rekordu musi być liczbą 0..{len(x.elementy) - 1}")
            return x.elementy[a.k]
        x = self.jako_tab(w, x)
        self.nie_puste(w, x)
        if b is None and isinstance(a, Tablica):
            if a.rodzaj != "token":
                raise Blad(w, "wiersze wybiera się numerami (token)")
            return self.tab(a.ks + x.ks[1:], "wez", [x, a], wiersz=w)
        for i in (a, b):
            if i is not None and not isinstance(i, R):
                raise Blad(w, "numer wiersza musi być całkowity")
        n = x.ks[0]
        if b is None:
            if a.staly and (a.k < 0 or n.staly and a.k >= n.k):
                raise Blad(w, f"wiersz {a} nie istnieje, rozmiar to {n}")
            if n.staly and not a.staly or not n.staly and not (a.staly or a.plus(n, -1).staly and a.plus(n, -1).k < 0):
                raise Blad(w, f"nie wiadomo, czy wiersz {a} mieści się w {n}")
            return self.tab(x.ks[1:], "wiersz", [x], i=a, wiersz=w)
        ile = b.plus(a, -1)
        ponad = b.plus(n, -1)
        if a.staly and a.k < 0 or ile.staly and ile.k < 1 or ponad.staly and ponad.k > 0:
            raise Blad(w, f"wycinek {a}:{b} nie pasuje do rozmiaru {n}")
        return self.tab((ile,) + x.ks[1:], "wycinek", [x], od=a, do=b, wiersz=w)


class Program:
    def __init__(self, sciezka, wagi=None):
        try:
            self.wczytaj(Path(sciezka), wagi)
        except RecursionError:
            raise Blad(0, "program jest za głęboko zagnieżdżony")

    def wczytaj(self, sciezka, wagi):
        self.sciezka = sciezka
        try:
            tekst = self.sciezka.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as e:
            raise Blad(0, f"nie umiem przeczytać programu ({type(e).__name__})")
        if len(tekst) > 2**20:
            raise Blad(0, "program ma ponad 1 MiB")
        self.wierszy = sum(bool(l.split("#")[0].strip()) for l in tekst.splitlines())
        self.p = p = Czytnik(tekst).program()
        self.net = p["net"]
        s = Wykonanie(p, Brak())
        for f in p["fn"].values():                  # każda funkcja sama w sobie, także nieużywana
            wym, zm = {}, {}
            for n, t in f["par"].items():
                if t.rodzaj in p["record"]:
                    if t.wymiary:
                        raise Blad(t.wiersz, "przekaż jeden rekord, a listę obsłuż pętlą for")
                    zm[n] = s.rekord_wzor(t)
                    continue
                if t.rodzaj != "f32":
                    raise Blad(t.wiersz, f"typ {t.rodzaj!r} jest dozwolony tylko na wejściu sieci net")
                zm[n] = Tablica(self.rozmiary(s, t, wym), None, "f32")
            s.cialo(f, zm, wym, f["wiersz"])
        self.spis, self.plik = {}, None
        if p["weights"]:
            n, r, plik, w = p["weights"]
            if r not in p["record"]:
                raise Blad(w, f"nieznany rekord {r!r}")
            folder = self.sciezka.resolve().parent
            if wagi is None and (not plik or re.search(r"[:\\]|^/|(^|/)\.\.(/|$)", plik) or folder not in (folder / plik).resolve().parents):
                raise Blad(w, "plik wag musi leżeć w folderze programu")
            s.zbuduj_wagi(Typ(r, [], w), "", self.spis)
            self.plik = Plik(wagi or self.sciezka.parent / plik)
            self.porownaj_plik()
        self.uruchom(Brak(), None)
        slad = Slad()
        zbedne = slad.zbedne(self.uruchom(slad, slad.wejscie).v)
        for rodzaj, jak in (("waga", "wagi {!r} nie wpływają"), ("wejście", "wejście {!r} nie wpływa"), ("działanie", "to działanie nie wpływa")):
            z = [n for r, n in zbedne if r == rodzaj]
            if z:
                w = self.spis[z[0]][1] if rodzaj == "waga" else self.net["par"][z[0]].wiersz if rodzaj == "wejście" else z[0]
                raise Blad(w, jak.format(z[0]) + " na wynik" + (f" (i jeszcze {len(z) - 1})" if len(z) > 1 else ""))
        for _, l in p["test"]:
            for a in l:
                if a[1] != self.net["nazwa"]:
                    raise Blad(a[0], f"test wywołuje {a[1]!r}, a sieć nazywa się {self.net['nazwa']!r}")

    def testy(self, licz=None):
        """Zwraca listę (nazwa, wiersz, czy dobrze, opis)."""
        r = []
        for nazwa, l in self.p["test"]:
            for w, _, dane, wybor, wzor, ile in l:
                y = (licz or self.licz)(*[np.array(d) for d in dane])
                try:
                    for i in wybor:
                        if isinstance(i, slice) and i.stop > len(y):
                            raise IndexError        # NumPy przyciąłby taki wycinek po cichu
                        y = y[i]
                except IndexError:
                    raise Blad(w, f"test wybiera numer, którego nie ma w wyniku {list(np.shape(y))}")
                if ile is None:
                    if np.ndim(y) != 1 or not len(y):
                        raise Blad(w, "argmax wymaga jednego wiersza wyniku")
                    r.append((nazwa, w, int(np.argmax(y)) == wzor and np.isfinite(y).all(), f"jest {int(np.argmax(y))}, miało być {wzor}"))
                else:
                    if np.shape(y) != (len(wzor),):
                        raise Blad(w, f"wynik ma rozmiar {list(np.shape(y))}, a wzór {len(wzor)}")
                    d = float(np.abs(y - np.array(wzor)).max(initial=0))
                    r.append((nazwa, w, d <= ile, f"największa różnica {d:.3g}, dozwolona {ile:g}"))
        return r

    @staticmethod
    def rozmiary(s, t, wym):
        ks = []
        for e in t.wymiary:
            v = s.wymiar(e, wym)
            if isinstance(v, str):
                wym[v] = v = R(0, {v: 1})
            ks.append(v)
        return tuple(ks)

    def porownaj_plik(self):
        for n, (ks, w) in self.spis.items():
            o = self.plik.opis.get(n)
            if o is None:
                raise Blad(w, f"w pliku {self.plik.sciezka.name} nie ma wag {n!r}")
            if o["dtype"] != "F32":
                raise Blad(w, f"wagi {n!r} mają w pliku typ {o['dtype']}, a potrzebny jest F32")
            if tuple(o["shape"]) != ks:
                raise Blad(w, f"wagi {n!r}: kod mówi {list(ks)}, a w pliku jest {o['shape']}")
        nadmiar = sorted(set(self.plik.opis) - set(self.spis))
        if nadmiar:
            raise Blad(0, f"plik wag ma {len(nadmiar)} tablic, których kod nie opisuje, np. {nadmiar[0]!r}")

    def uruchom(self, silnik, wejscia):
        """wejscia: None (sprawdzanie), albo funkcja nazwa -> wartość dla silnika."""
        s = Wykonanie(self.p, silnik)
        if self.p["weights"]:
            s.wagi = s.zbuduj_wagi(Typ(self.p["weights"][1], [], 0), "", {})
        wym, zm, self.wejscia = {}, {}, []
        for n, t in self.net["par"].items():
            if t.rodzaj not in ("f32", "u8", "token") or not t.wymiary:
                raise Blad(t.wiersz, "wejście sieci to tablica f32, u8 albo token")
            ks = self.rozmiary(s, t, wym)
            self.wejscia.append((n, t.rodzaj, ks))
            zm[n] = Tablica(ks, wejscia and wejscia(n), "token" if t.rodzaj == "token" else "f32")
        r = s.cialo(self.net, zm, wym, self.net["wiersz"])
        self.dzialan, self.wynik = s.ile, r.ks
        return r

    def licz(self, *dane):
        if len(dane) != len(self.wejscia):
            raise Blad(0, f"sieć ma {len(self.wejscia)} wejść, podano {len(dane)}")
        env, v = {}, {}
        for (n, rodzaj, ks), x in zip(self.wejscia, dane):
            x = np.asarray(x)
            if x.ndim != len(ks) or not x.size:
                raise Blad(0, f"wejście {n} ma mieć rozmiar {opis(ks)} i nie może być puste")
            if rodzaj != "f32" and x.dtype.kind not in "iu" or rodzaj == "u8" and x.size and (x.min() < 0 or x.max() > 255):
                raise Blad(0, f"wejście {n} musi mieć liczby całkowite" + (" 0..255" if rodzaj == "u8" else ""))
            for k, d in zip(ks, x.shape):
                if not k.staly and k.s[0][0] not in env:
                    env[k.s[0][0]] = d
                if k.licz(env) != d:
                    raise Blad(0, f"wejście {n} ma mieć rozmiar {opis(ks)}, jest {list(x.shape)}")
            v[n] = x.astype(np.int64 if rodzaj == "token" else np.float32)
        with np.errstate(all="ignore"):
            return np.asarray(self.uruchom(Liczenie(self.plik, env), v.get).v)

    def sesja(self):
        """Funkcja licząca w ONNX Runtime, z wagami branymi wprost z pliku."""
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.log_severity_level = 4
        if self.plik:
            o.add_session_config_entry("session.model_external_initializers_file_folder_path", str(self.plik.sciezka.resolve().parent))
        s = ort.InferenceSession(self.onnx().SerializeToString(), o, providers=["CPUExecutionProvider"])
        typy = {"token": np.int64, "u8": np.uint8, "f32": np.float32}
        return lambda *dane: s.run(None, {"wejscie_" + n: np.asarray(x).astype(typy[r]) for (n, r, _), x in zip(self.wejscia, dane)})[0]

    def onnx(self):
        import onnx
        from onnx import TensorProto as T, helper as h
        dl = {}
        be = Onnx(self.plik, dl)
        v, we = {}, []
        for n, rodzaj, ks in self.wejscia:
            typ = {"token": T.INT64, "u8": T.UINT8, "f32": T.FLOAT}[rodzaj]
            nazwa = "wejscie_" + n
            we.append(h.make_tensor_value_info(nazwa, typ, [k.k if k.staly else repr(k) for k in ks]))
            v[n] = be.n("Cast", [nazwa], to=T.FLOAT) if rodzaj == "u8" else nazwa
            for i, k in enumerate(ks):
                if not k.staly and k.s[0][0] not in dl:
                    dl[k.s[0][0]] = be.n("Gather", [be.n("Shape", [nazwa]), be.c(i)], axis=0)
            v[n] = be.sprawdz_wejscie(v[n], ks)
        r = self.uruchom(be, v.get)
        be.wezly.append(h.make_node("Identity", [r.v], ["wynik"]))
        potrzebne, wezly = {"wynik"}, []             # bez działań, których wynik nie używa
        for w in reversed(be.wezly):
            if potrzebne & set(w.output):
                wezly.append(w); potrzebne |= set(w.input)
        g = h.make_graph(wezly[::-1], self.net["nazwa"], we,
                         [h.make_tensor_value_info("wynik", T.FLOAT, [k.k if k.staly else repr(k) for k in r.ks])],
                         [t for t in be.stale if t.name in potrzebne])
        return h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8, producer_name="szkic-siec")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace"); sys.stderr.reconfigure(errors="replace")
    a = sys.argv[1:]
    if len(a) < 2 or a[0] not in ("check", "build", "run", "test") or len(a) != (2 if a[0] in ("check", "test") else 3):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        p = Program(a[1])
        if a[0] == "check":
            liczb = sum(math.prod(k) for k, _ in p.spis.values())
            print(f"OK: {p.wierszy} wierszy kodu, {len(p.spis)} tablic wag, {liczb:,} liczb, {p.dzialan} działań na tablicach. Wynik {opis(p.wynik)}. Wszystko wpływa na wynik.")
            if not p.p["test"]:
                print("UWAGA: brak bloku test. Zamienionych tablic tej samej wielkości samo sprawdzenie nie wykryje.")
        elif a[0] == "test":
            if not p.p["test"]:
                raise Blad(0, "program nie ma bloku test")
            r = []
            for silnik, licz in (("NumPy", p.licz), ("ONNX", p.sesja())):
                for nazwa, w, dobrze, co in p.testy(licz):
                    r.append((nazwa, w, dobrze))
                    print("OK  " if dobrze else "ŹLE ", f"{silnik}, {nazwa} (wiersz {w}): {co}")
            return 0 if all(x[2] for x in r) else 1
        elif a[0] == "build":
            cel = Path(a[2])
            if cel.exists():
                raise Blad(0, f"plik {cel} już istnieje")
            if p.plik and cel.resolve().parent != p.plik.sciezka.resolve().parent:
                raise Blad(0, "plik ONNX musi leżeć obok pliku wag, bo z niego korzysta")
            m = p.onnx()
            cel.write_bytes(m.SerializeToString())
            print(f"{cel}: {len(m.graph.node)} działań ONNX, {cel.stat().st_size} B. Wagi zostają w {p.plik.sciezka.name if p.plik else '-'}.")
        else:
            try:
                x = np.array([float(z) if "." in z else int(z) for z in a[2].split(",")])
            except ValueError:
                raise Blad(0, "podaj liczby po przecinku")
            y = p.licz(x)
            print(f"wynik {list(y.shape)}: {np.round(y.reshape(-1)[:10], 4).tolist()}, największy numer {int(y.reshape(-1).argmax())}")
    except (Blad, OSError) as e:
        print("BŁĄD:", e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
