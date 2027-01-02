"""Druga część zamiany ONNX na kod: węzeł po węźle zamienia graf na działania szkicu (klasa E z graf_onnx.py)."""
import hashlib
import itertools
import math

import numpy as np

from graf_onnx import DUZO, Budowa, Nie, T, TP, Uklad, atr, dziel, h, pokaz, razy

MASKA = -1e4                # od tej wartości w dół maska znaczy „nie patrz tutaj”
MIKRO = "com.microsoft"


class Zle:
    """Wynik węzła, którego nie umiemy zapisać, razem z powodami."""
    def __init__(self, powody): self.powody = powody


class Tlumacz:
    def __init__(self, graf):
        self.gr = g = graf
        self.zal = g.zaleznosci()
        if self.zal.get(g.wyjscie, 0) != 2: raise Nie("wynik nie zależy od danych wejściowych")
        self.przeglad()
        self.dl = g.dlugosci
        self.g32, self.w32 = g.na32()
        if len(self.dl) > 3: raise Nie("sieć ma więcej niż trzy zmienne długości wejścia")
        self.los = np.random.default_rng(1)
        self.proby_bazowe()
        self.najwieksza_dlugosc()
        self.proby_znanych()
        self.t, self.spec, self.pam_stale, self.pam_znane, self.uwagi, self.klucze, self.katy = {}, {}, {}, {}, [], {}, []
        self.liczby_z_dlugosci, self.tablice_slow = {}, []
        if any(x.data_type == TP.FLOAT16 for x in g.ini.values()) or TP.FLOAT16 in g.typ.values() or any(n.op_type == "Cast" and atr(n)["to"] == TP.FLOAT16 for n in self.dane):
            self.dodaj_uwage("Oryginał liczy na liczbach 16-bitowych, kod na 32-bitowych.")
        self.wejscia = {}
        for n in g.glowne:
            if n in g.uzyte:
                e = self.b.surowe("wejscie", (), (n,), self.bez_jedynek(self.ks[n]))
                self.wejscia[n] = e
                self.t[n] = self.u.z(e, self.ks[n])

    # ------------------------------------------------------------ próby na oryginale
    def przeglad(self):
        """Od razu mówi, których działań brakuje, zanim cokolwiek policzy."""
        brak = {}
        for n in self.gr.m.graph.node:
            if self.zal[n.output[0]] == 2 and not hasattr(self, "op_" + n.op_type):
                brak[n.op_type] = brak.get(n.op_type, 0) + 1
        if brak:
            raise Nie("szkic nie ma działań: " + ", ".join(f"{k} ({v}x)" for k, v in sorted(brak.items(), key=lambda x: -x[1])))

    def proby_bazowe(self):
        g, k = self.gr, len(self.dl)
        zestawy = [[(7, 11, 5), (11, 5, 13), (17, 13, 7), (13, 19, 11), (5, 7, 17)], [(3, 5, 2), (5, 2, 7), (4, 7, 5), (2, 3, 4), (6, 4, 3)]]
        self.granica = {n: 1 for n in ()}
        dane = [n for n in g.m.graph.node if self.zal[n.output[0]] == 2]
        self.dane = dane
        self.brzeg = list(dict.fromkeys(i for n in dane for i in n.input if i and self.zal[i] == 1))
        wyj = list(dict.fromkeys([o for n in dane for o in n.output if o] + self.brzeg))
        stale = [o for n in g.m.graph.node for o in n.output if o and self.zal[o] == 0]
        self.male = [o for o in stale if g.rozmiar_stalej(o) <= DUZO]
        blad = None
        for z in zestawy:
            self.dlb = [dict(zip(self.dl, x[:k])) for x in z[:k + 2 if k else 1]]
            try:
                ksz, wart = [], {o: [] for o in self.brzeg}
                for nr, d in enumerate(self.dlb):
                    we = g.dane(d, self.los)
                    r = g.policz(wyj + (self.male if nr == 0 else []), we)
                    ksz.append({o: r[o].shape for o in wyj} | {n: x.shape for n, x in we.items()})
                    dokladne = self.policz_brzeg(we) if self.g32.f16 and self.brzeg else r
                    for o in self.brzeg: wart[o].append(dokladne[o])
                    if nr == 0: self.w_male = {o: r[o] for o in self.male}
                blad = None
                break
            except Nie as e:
                blad = blad or e
        if blad: raise blad
        if len({len(x) for o in ksz[0] for x in (s[o] for s in ksz)}) and any(len({len(s[o]) for s in ksz}) > 1 for o in ksz[0]):
            raise Nie("liczba wymiarów zależy od długości wejścia")
        self.b = Budowa(len(self.dlb))
        self.u = Uklad(self.b)
        self.ks = {o: tuple(tuple(int(s[o][i]) for s in ksz) for i in range(len(ksz[0][o]))) for o in ksz[0]}
        self.w_brzeg = wart

    def policz_brzeg(self, we):
        """Wartości zależne tylko od długości, policzone na liczbach 32-bitowych także w pliku 16-bitowym."""
        g = self.g32
        return g.policz(self.brzeg, {n: x.astype(h.tensor_dtype_to_np_dtype(g.typ[n])) for n, x in we.items()}, self.w32)

    def najwieksza_dlugosc(self):
        """Do jakiej długości oryginał w ogóle działa, najwyżej 600. Tak daleko sprawdzamy zgodność."""
        g = self.gr
        self.dlugie = []
        if not self.dl: return
        na_miejsce = max(math.prod(k[0] for k in self.ks[g.wyjscie]) / min(self.dlb[0].values()), 1)
        gora = max(24, int(min(600, 25_000_000 / na_miejsce)))
        for n in dict.fromkeys(min(x, gora) for x in (600, 512, 300, 256, 150, 128, 77, 64, 48, 40, 33, 32, 24, 20)):
            try:
                g.policz([g.wyjscie], g.dane({d: max(n - 5 * i, 2) for i, d in enumerate(self.dl)}, self.los))
                break
            except Nie: pass
        else: n = max(max(x.values()) for x in self.dlb)
        self.maks = n
        l = sorted({x for x in (1, 2, 3, 16, 25, 34, n // 2, n) if x <= n})
        self.dlugie = [{d: (x if i == 0 else max(1, n - x + i)) for i, d in enumerate(self.dl)} for x in l]

    def proby_znanych(self):
        """Wartości zależne tylko od długości liczymy także dla wejść krótkich i długich."""
        g = self.gr
        self.tresc, skroty = {}, {o: [] for o in self.brzeg}

        def dodaj(o, x):
            x = np.asarray(x)
            s = hashlib.sha256(repr((x.dtype.str, x.shape)).encode() + x.tobytes()).digest()
            self.tresc.setdefault(s, x)
            skroty[o].append(s)
        for i in range(len(self.dlb)):
            for o in self.brzeg: dodaj(o, self.w_brzeg[o][i])
        if self.brzeg:
            for d in self.dlugie:
                r = self.policz_brzeg(g.dane(d, self.los))
                for o in self.brzeg: dodaj(o, r[o])
        self.skroty = {o: tuple(s) for o, s in skroty.items()}
        self.dlw = self.dlb + (self.dlugie if self.brzeg else [])

    # ------------------------------------------------------------ rozmiary jako a*N + b
    def liniowo(self, v):
        """Krotka długości w próbach -> (b, {nazwa: a})."""
        if len(set(v)) == 1: return v[0], {}
        A = np.array([[1] + [d[n] for n in self.dl] for d in self.dlb], float)
        x = np.rint(np.linalg.lstsq(A, np.array(v, float), rcond=None)[0]).astype(int)
        if (A @ x != np.array(v)).any(): raise Nie("rozmiar nie zależy liniowo od długości wejścia")
        return int(x[0]), {n: int(a) for n, a in zip(self.dl, x[1:]) if a}

    def dla(self, v, d):
        b, a = self.liniowo(v)
        return b + sum(d[n] * c for n, c in a.items())

    # ------------------------------------------------------------ stałe i wartości znane
    def wart(self, nazwa):
        """Małe liczby całkowite albo ułamki znane z góry: po jednej tablicy na próbę bazową."""
        if self.zal[nazwa] == 2: raise Nie("argument działania zależy od danych")
        if self.zal[nazwa] == 1: return self.w_brzeg[nazwa]
        x = self.w_male[nazwa] if nazwa in self.w_male else self.gr.tablica(nazwa) if nazwa in self.gr.ini else self.gr.policz([nazwa], {})[nazwa]
        return [np.asarray(x)] * len(self.dlb)

    def liczby(self, nazwa): return np.asarray(self.wart(nazwa)[0]).reshape(-1).tolist()

    def tab(self, nazwa):
        g = self.gr
        if nazwa in g.ini: return g.tablica(nazwa)
        if nazwa in self.w_male: return self.w_male[nazwa]
        return g.policz([nazwa], {})[nazwa]

    def bez_jedynek(self, ks):
        while len(ks) > 1 and ks[0] == self.b.jeden: ks = ks[1:]
        return () if ks == (self.b.jeden,) else ks

    def stala(self, nazwa):
        """Stała ONNX jako wyrażenie. Transpozycja i skala kwantyzacji zostają rozpoznane, żeby nie powielać wag."""
        if nazwa in self.pam_stale: return self.pam_stale[nazwa]
        g, b = self.gr, self.b
        n = g.skad.get(nazwa)
        e = None
        if n is not None and self.zal[nazwa] == 0:
            if n.op_type == "Transpose" and atr(n).get("perm", [1, 0]) == [1, 0]:
                x = self.stala(n.input[0])
                if len(x.ks) == 2: e = b.jeden_op("transpose", x)
            elif n.op_type == "Identity" or n.op_type == "Cast" and atr(n)["to"] in (TP.FLOAT, TP.FLOAT16): e = self.stala(n.input[0])
            elif n.op_type == "DequantizeLinear" and g.rozmiar_stalej(nazwa) > 4096:
                e = self.odkwantuj(self.stala(n.input[0]), n)
        if e is None:
            if nazwa in g.ini: ks, typ = list(g.ini[nazwa].dims), None
            else: ks = list(np.shape(self.tab(nazwa)))
            if math.prod(ks) == 1:
                x = np.asarray(self.tab(nazwa)).reshape(-1)[0]
                e = b.num(float(x))
            elif math.prod(ks) == 0: raise Nie("pusta tablica stałych")
            else:
                e = b.stala(("onnx", nazwa), ks, lambda: np.asarray(self.tab(nazwa), np.float32).reshape(self.przyciete(ks)), nazwa)
        self.pam_stale[nazwa] = e
        return e

    @staticmethod
    def przyciete(ks):
        ks = list(ks)
        while len(ks) > 1 and ks[0] == 1: ks = ks[1:]
        return ks

    def odkwantuj(self, x, n, na_opak=False):
        """(liczba całkowita minus zero) razy skala, wspólna albo osobna dla każdego wiersza czy kolumny."""
        if x.op == "transpose": return self.b.jeden_op("transpose", self.odkwantuj(x.a[0], n, not na_opak))
        s = np.asarray(self.tab(n.input[1]), np.float32)
        z = np.asarray(self.tab(n.input[2]), np.float32) if len(n.input) > 2 and n.input[2] else np.float32(0)
        self.dodaj_uwage("Wagi zapisane na 8 bitach są rozwinięte do zwykłych liczb.")
        if s.size > 1:
            os = atr(n).get("axis", 1) % 2
            if na_opak: os = 1 - os
            if atr(n).get("block_size", 0) or len(x.ks) != 2 or s.ndim != 1 or s.size != x.ks[os][0] or z.size not in (1, s.size): raise Nie("wagi z nietypową skalą")
            s, z = (np.broadcast_to(y.reshape(-1), s.shape).reshape((-1, 1) if os == 0 else (1, -1)) for y in (s, z))
            return self.b.pochodna(x, ("skala", os, s.tobytes(), z.tobytes()), [k[0] for k in x.ks], lambda t: (t - z) * s)
        s, z = s.reshape(()), z.reshape(-1)[0] if z.size else np.float32(0)
        return self.b.pochodna(x, ("skala", float(s), float(z)), [k[0] for k in x.ks], lambda t: (t - z) * s)

    def dodaj_uwage(self, t):
        if t not in self.uwagi: self.uwagi.append(t)

    def wszystkie(self, klucz): return [self.tresc[s] for s in klucz]

    def znana(self, nazwa):
        """Wartość zależna tylko od długości: liczba, wiersz stały, początek tablicy albo coś do rozpoznania później."""
        klucz = self.skroty[nazwa]
        if klucz not in self.pam_znane:
            A = self.wszystkie(klucz)
            if any(a.size == 0 for a in A): raise Nie("pusta tablica w obliczeniach")
            c = A[0].reshape(-1)[0]
            ks = self.bez_jedynek(self.ks[nazwa])
            if all((a == c).all() for a in A): e = self.b.num(float(c)); self.liczby_z_dlugosci[nazwa] = float(c)
            else:
                self.b.znane[klucz] = nazwa
                e = self.jako_tablica(nazwa, A, ks) or self.b.surowe("znana", (), (klucz,), ks)
            self.pam_znane[klucz] = e
            if e.op != "num": self.klucze[e.nr] = klucz
        return self.pam_znane[klucz]

    def jako_tablica(self, nazwa, A, ks):
        b = self.b
        stala = len({a.shape for a in A}) == 1 and all((a == A[0]).all() for a in A)
        if A[0].dtype.kind != "f" or len(ks) != 2 or len(set(ks[1])) != 1 or len(set(ks[0])) == 1 and (not stala or ks[0] == ks[1]): return None      # kwadrat może być maską
        D = ks[1][0]
        A = [a.reshape(-1, D) for a in A]
        if all((a == A[0][0]).all() for a in A):        # w każdym wierszu to samo
            w = np.array(A[0][0], np.float32)
            return b.stala(("wiersz", w.tobytes()), [D], lambda: w, nazwa)
        for t in self.przodkowie(nazwa):
            if t.op != "stala" or len(t.ks) != 2 or t.ks[1] != ks[1]: continue
            X = b.stale[t.k[0]][1]()
            for od in np.flatnonzero((X == A[0][0].astype(np.float32)).all(1))[:50]:
                if all(od + len(a) <= len(X) and (X[od:od + len(a)] == a.astype(np.float32)).all() for a in A):
                    return b.jeden_op("wycinek", t, (int(od),) * b.prob, tuple(int(od) + k for k in ks[0]))
        if stala:                                       # ta sama tablica przy każdej długości
            self.liczby_z_dlugosci[nazwa] = w = np.array(A[0], np.float32)
            return b.stala(("z długości", w.tobytes()), [k[0] for k in ks], lambda: w, nazwa)
        return None

    def przodkowie(self, nazwa):
        """Stałe tablice, z których powstała wartość."""
        w, stos, byly, dq = [], [nazwa], set(), []
        while stos:
            x = stos.pop()
            if x in byly or not x: continue
            byly.add(x)
            if self.zal[x] == 0: w.append(x)
            elif x in self.gr.skad:
                stos += self.gr.skad[x].input
                if self.gr.skad[x].op_type == "DequantizeLinear": dq.append(self.gr.skad[x])
        r = []
        for x in w:
            try:
                t = self.stala(x)
                r.append(t)
                if t.op in ("stala", "transpose") and x in self.gr.ini and self.gr.ini[x].data_type in (TP.INT8, TP.UINT8): r = [self.odkwantuj(t, n) for n in dq] + r
            except Nie: pass
        return r

    def maska(self, e):
        """Czy to maska zakrywająca dokładnie przyszłe słowa: 0 na przekątnej i niżej, wielka liczba ujemna wyżej."""
        for a in self.wszystkie(e.k[0]):
            a = np.asarray(a, np.float64)
            if a.ndim < 2 or a.shape[-1] != a.shape[-2] or a.size != a.shape[-1] ** 2: return False
            a = a.reshape(a.shape[-2:])
            p = np.triu(np.ones(a.shape, bool), 1)
            if (a[~p] != 0).any() or (a[p] > MASKA).any(): return False
        return True

    def trojkat(self, e, odwrotnie=False):
        """Prawda (1) na przekątnej i niżej, fałsz (0) wyżej. odwrotnie: na opak."""
        for a in self.wszystkie(e.k[0]):
            if a.ndim < 2 or a.shape[-1] != a.shape[-2] or a.size != a.shape[-1] ** 2: return False
            a = a.reshape(a.shape[-2:])
            if ((a != 0) != (np.triu(np.ones(a.shape, bool), 1) if odwrotnie else np.tril(np.ones(a.shape, bool)))).any() or ((a != 0) & (a != 1)).any(): return False
        return True

    def ile(self, e, v):
        """Czy znana wartość jest wszędzie równa rozmiarowi v."""
        return all((np.asarray(a) == self.dla(v, d)).all() for a, d in zip(self.wszystkie(e.k[0]), self.dlw))

    # ------------------------------------------------------------ przebieg
    def tlumacz(self):
        for n in self.dane:
            zle = [self.t[i].powody for i in n.input if isinstance(self.t.get(i), Zle)]
            if zle:
                w = {o: Zle(set().union(*zle)) for o in n.output}
            else:
                try:
                    w = getattr(self, "op_" + n.op_type)(n, atr(n))
                    if not isinstance(w, dict): w = {n.output[0]: w}
                    for o, t in w.items():
                        if isinstance(t, T) and self.u.ks(t) != self.ks[o]:
                            raise Nie(f"wewnętrzna niezgodność rozmiaru {pokaz(self.u.ks(t))} i {pokaz(self.ks[o])}")
                except Nie as e:
                    w = {o: Zle({f"{n.op_type}: {e}"}) for o in n.output}
            self.t.update(w)
        r = self.t[self.gr.wyjscie]
        if isinstance(r, Zle):
            p = sorted(r.powody)
            raise Nie("; ".join(p[:4]) + (f"; i {len(p) - 4} innych" if len(p) > 4 else ""))
        if r is None or r.q: raise Nie("wynik nie jest zwykłą tablicą liczb")
        e = self.zw(r)
        self.niedokonczone(e)
        return e

    def niedokonczone(self, e):
        opisy = dict(znana="wartość zależna od długości wejścia, której nie rozpoznaję", erf="erf poza gelu", suma="suma po zmiennej długości",
                     obrot="obrót połówek poza rotary", kolumny="wybór części kolumn")
        byly, stos = set(), [e]
        while stos:
            x = stos.pop()
            if x.nr in byly: continue
            byly.add(x.nr)
            if x.op in opisy:
                raise Nie(opisy[x.op] + (f" ({self.b.znane.get(x.k[0])}, rozmiar {pokaz(x.ks)})" if x.op == "znana" else ""))
            if x.op == "wejscie" and self.gr.role[x.k[0]] == "tokens" and x is e: raise Nie("wynik to same numery wejścia")
            stos += x.a

    def daj(self, nazwa):
        if self.zal[nazwa] == 2:
            t = self.t.get(nazwa)
            if t is None: raise Nie("wynik pośredni kwantyzacji użyty w nieznany sposób")
            return t
        if self.zal[nazwa] == 0:
            e, ks = self.stala(nazwa), None
            if nazwa in self.gr.ini: ks = self.gr.ini[nazwa].dims
            else: ks = np.shape(self.w_male[nazwa]) if nazwa in self.w_male else None
            if ks is None: ks = [k[0] for k in e.ks]
            ks = self.b.st(*ks)
        else:
            e, ks = self.znana(nazwa), self.ks[nazwa]
            if self.bez_jedynek(ks) != e.ks: ks = e.ks          # ten sam wiersz dla każdego słowa
        if e.op == "num": return T(e, [[] for _ in ks])
        return self.u.z(e, ks)

    def zw(self, t):
        """Zwykłe wyrażenie, z dokończonym wyborem kolumn."""
        if t.q: raise Nie("liczby całkowite z kwantyzacji użyte w nieznany sposób")
        e = self.u.zwykly(t)
        return self.dokoncz(e)

    def dokoncz(self, e):
        if e.op == "kolumny":
            x, idx = e.a[0], e.k[0]
            if x.op == "split_heads" and len(set(x.ks[2])) == 1:
                g, d = x.ks[0][0], x.ks[2][0]
                caly = tuple(i * d + j for i in range(g) for j in idx)
                return self.b.jeden_op("split_heads", self.dokoncz(self.b.kolumny(x.a[0], caly)), x.ks[0])
            return self.b.kolumny(x, idx)
        if e.op == "neg" and e.a[0].op == "kolumny": return self.b.jeden_op("neg", self.dokoncz(e.a[0]))
        return e

    def dop(self, t, nazwa):
        """Ten sam tensor w układzie wyjścia węzła."""
        ks = self.ks[nazwa]
        return t if self.u.ks(t) == ks and len(t.g) == len(ks) else self.u.przeloz(t, ks)

    def wynik(self, e, n, i=0): return self.u.z(self.obetnij(e, self.ks[n.output[i]]), self.ks[n.output[i]])

    def obetnij(self, e, ks): return e

    # ------------------------------------------------------------ układ
    def caly(self, nazwa):
        """Tensor z dokończonym wyborem kolumn, gotowy do zmiany układu."""
        t = self.daj(nazwa)
        return T(self.dokoncz(t.e), t.g, t.q) if t.e.op == "kolumny" else t

    def op_Reshape(self, n, a): return self.dop(self.caly(n.input[0]), n.output[0])
    op_Flatten = op_Squeeze = op_Unsqueeze = op_Reshape

    def op_Identity(self, n, a):
        if n.input[0] in self.spec: self.spec[n.output[0]] = self.spec[n.input[0]]; return None
        return self.daj(n.input[0])

    def op_Dropout(self, n, a): return {n.output[0]: self.daj(n.input[0])}

    def op_Cast(self, n, a):
        x = n.input[0]
        if x in self.spec: self.spec[n.output[0]] = self.spec[x]; return None
        t = self.daj(x)
        calk = t.e.op == "wejscie" and self.gr.role[t.e.k[0]] == "tokens"
        if t.q == "calkowite" and a["to"] in (TP.FLOAT, TP.FLOAT16, TP.DOUBLE): return T(t.e, t.g)
        if a["to"] in (TP.INT64, TP.INT32) and calk or a["to"] in (TP.FLOAT, TP.FLOAT16, TP.DOUBLE) and not calk and not t.q: return t
        raise Nie("zamiana rodzaju liczb w środku sieci")

    def op_Transpose(self, n, a):
        t = self.caly(n.input[0])
        p = a.get("perm", list(range(len(t.g)))[::-1])
        return T(t.e, [t.g[i] for i in p], t.q)

    def op_Expand(self, n, a): return self.u.rozciagnij(self.caly(n.input[0]), self.ks[n.output[0]])

    def op_Tile(self, n, a):
        t, ks = self.daj(n.input[0]), self.ks[n.output[0]]
        if any(x != y and x != self.b.jeden for x, y in zip(self.u.ks(t), ks)): raise Nie("powielanie tablicy")
        return self.u.rozciagnij(t, ks)

    def os_pierwsza(self, t, os):
        """Czy oś jest pierwszą niepustą w tensorze i odpowiada pierwszemu wymiarowi zwykłego wyrażenia."""
        return all(not g for g in t.g[:os]) and t.g[os]

    def fragment(self, t, os, od, do, usun=False):
        """Wycinek od:do na jednej osi. od i do to krotki po jednej liczbie na próbę."""
        k = self.u.ks(t)[os]
        if od == (0,) * self.b.prob and do == k and not usun: return t
        dl = tuple(y - x for x, y in zip(od, do))
        if min(dl) <= 0: raise Nie("pusty wycinek")
        nowy = lambda g: T(g.e, g.g[:os] + g.g[os + 1:], g.q) if usun else g
        if len(set(od + do)) <= 2 and len(set(od)) == len(set(do)) == len(set(k)) == 1:
            idx = tuple(range(od[0], do[0]))
            nz = [i for i, g in enumerate(t.g) if g]
            if nz and nz[-1] == os and not usun:
                try: e = self.u.zwykly(t)
                except Nie: e = None
                if e is not None and len(e.ks) >= 1 and (len(e.ks) > 1 or not self.os_pierwsza(t, os)):
                    r = self.b.surowe("kolumny", (self.dokoncz(e),), (idx,), e.ks[:-1] + (dl,))
                    return self.u.z(r, tuple(x if i != os else dl for i, x in enumerate(self.u.ks(t))))
            ost = len(t.e.ks) - 1
            if t.g[os] and all(a[0] == ost for a in t.g[os]) and len(set(t.e.ks[-1])) == 1 and all(len(set(a[1] + a[2])) <= 2 for a in t.g[os]):
                poz = np.zeros(1, int)                  # numery kolumn wyrażenia leżące pod tą osią
                for a in t.g[os]: poz = (poz[:, None] + np.arange(a[2][0]) * a[1][0]).reshape(-1)
                inne = [a for i, g in enumerate(t.g) if i != os for a in g if a[0] == ost]
                rz = np.zeros(1, int)
                nowe, krok = {}, 1
                for a in sorted(inne, key=lambda a: a[1][0]): nowe[a] = krok; krok *= a[2][0]
                for a in sorted(inne, key=lambda a: -a[1][0]): rz = (rz[:, None] + np.arange(a[2][0]) * a[1][0]).reshape(-1)
                w = poz[list(idx)]
                kol = (rz[:, None] + w).reshape(-1)     # wybrany kawałek jest najszybciej zmienną osią
                e = self.dokoncz(self.b.kolumny(self.dokoncz(t.e), tuple(int(x) for x in kol)))
                d = len(idx)
                j = self.b.jeden
                g = []
                for i, gr in enumerate(t.g):
                    if i == os: g.append([(ost, j, (d,) * self.b.prob)] if d > 1 else [])
                    else: g.append(self.u.sklej([(a[0], (nowe[a] * d,) * self.b.prob, a[2]) if a in nowe else a for a in gr]))
                return nowy(T(e, g))
        if self.os_pierwsza(t, os):
            e = self.zw(t)
            if len(e.ks) >= 2 or usun and len(e.ks) >= 1:
                ks = [x for i, x in enumerate(self.u.ks(t)) if not (usun and i == os)]
                if usun or dl == self.b.jeden and False:
                    if len(e.ks) < 2: raise Nie("wybór jednej liczby z wiersza")
                    self.liniowo(od)
                    return self.u.z(self.b.jeden_op("wiersz", e, od), tuple(ks))
                ks[os] = dl
                self.liniowo(od); self.liniowo(do)
                return self.u.z(self.b.jeden_op("wycinek", e, od, do), tuple(ks))
        raise Nie("wycinek tej osi nie ma odpowiednika w szkicu")

    def op_Slice(self, n, a):
        t = self.daj(n.input[0])
        if "starts" in a:
            od, do = [a["starts"]] * self.b.prob, [a["ends"]] * self.b.prob
            osie, kroki = a.get("axes", list(range(len(a["starts"])))), None
        else:
            od, do = self.wart(n.input[1]), self.wart(n.input[2])
            osie = self.liczby(n.input[3]) if len(n.input) > 3 and n.input[3] else list(range(len(od[0])))
            kroki = self.liczby(n.input[4]) if len(n.input) > 4 and n.input[4] else None
        if kroki and any(k != 1 for k in kroki): raise Nie("wycinek z krokiem innym niż 1")
        for i, os in enumerate(osie):
            os = int(os) % len(t.g)
            k = self.u.ks(t)[os]
            x = tuple(min(max(int(o[i]) + (r if o[i] < 0 else 0), 0), r) for o, r in zip(od, k))
            y = tuple(min(max(int(o[i]) + (r if o[i] < 0 else 0), 0), r) for o, r in zip(do, k))
            t = self.fragment(t, os, x, y)
        return t

    def op_Split(self, n, a):
        t = self.daj(n.input[0])
        os = a.get("axis", 0) % len(t.g)
        w, od = {}, (0,) * self.b.prob
        for o in n.output:
            do = tuple(x + y for x, y in zip(od, self.ks[o][os]))
            w[o] = self.fragment(t, os, od, do)
            od = do
        return w

    def op_Gather(self, n, a):
        os = a.get("axis", 0)
        if self.zal[n.input[1]] == 2:
            if self.zal[n.input[0]] != 0 or os != 0: raise Nie("wybieranie wierszy z tablicy, która nie jest wagą")
            w, i = self.stala(n.input[0]), self.zw(self.daj(n.input[1]))
            if i.op != "wejscie": raise Nie("numery wierszy są przeliczane w środku sieci")
            tr = w.op == "transpose"
            if tr or w.op != "stala" or len(w.ks) != 2: raise Nie("wybieranie wierszy z tablicy o nietypowym układzie")
            e = self.b.surowe("wez", (w, i), (), i.ks + w.ks[1:])
            t = self.u.z(e, self.ks[n.output[0]])
            x = self.gr.ini.get(n.input[0])
            typ = x.data_type if x is not None else h.np_dtype_to_tensor_dtype(np.asarray(self.tab(n.input[0])).dtype)
            if typ in (TP.INT8, TP.UINT8): t.q = "tabela"
            elif typ not in (TP.FLOAT, TP.FLOAT16, TP.DOUBLE): t.q = "calkowite"      # dzielenie takich liczb ucina resztę, więc tylko zamiana na ułamki
            self.tablice_slow.append((w, i.k[0]))
            return t
        t = self.daj(n.input[0])
        os %= len(t.g)
        I = [np.asarray(x) for x in self.wart(n.input[1])]
        k = self.u.ks(t)[os]
        I = [np.where(x < 0, x + r, x) for x, r in zip(I, k)]
        if all(x.size == 1 for x in I):
            od = tuple(int(x.reshape(-1)[0]) for x in I)
            if any(not 0 <= x < r for x, r in zip(od, k)): raise Nie("numer spoza tablicy")
            do = tuple(x + 1 for x in od)
            return self.dop(t if k == self.b.jeden else self.fragment(t, os, od, do, usun=True), n.output[0])
        if all(x.ndim == 1 and (np.diff(x) == 1).all() for x in I):
            return self.fragment(t, os, tuple(int(x[0]) for x in I), tuple(int(x[-1]) + 1 for x in I))
        raise Nie("wybór wierszy w nietypowej kolejności")

    def op_Concat(self, n, a):
        l = [i for i in n.input if not (i in self.ks and any(0 in k for k in self.ks[i]) or self.zal[i] < 2 and all(x.size == 0 for x in self.wart(i)))]
        if len(l) == 1: return self.dop(self.daj(l[0]), n.output[0])
        t = [self.daj(i) for i in l]
        if len(t) == 2 and a["axis"] % len(t[0].g) == len(t[0].g) - 1:
            x, y = (self.u.zwykly(i) for i in t)
            if x.op == "neg" and x.a[0].op == "kolumny" and y.op == "kolumny" and x.a[0].a[0] is y.a[0]:
                z, d = y.a[0], y.a[0].ks[-1][0]
                if y.k[0] == tuple(range(d // 2)) and x.a[0].k[0] == tuple(range(d // 2, d)):
                    return self.u.z(self.b.surowe("obrot", (z,), (), z.ks), self.ks[n.output[0]])
        raise Nie("szkic nie ma sklejania tablic")

    # ------------------------------------------------------------ dwa argumenty
    def dwa(self, n, op):
        b, u = self.b, self.u
        A, B = n.input
        sa, sb = self.spec.get(A), self.spec.get(B)
        if sa or sb: return self.skale(n, op, sa, sb)
        x, y = self.daj(A), self.daj(B)
        o = n.output[0]
        if x.q or y.q: raise Nie("działanie na liczbach całkowitych")
        for t, s, lewy in ((x, y, True), (y, x, False)):
            if s.e.op == "num" and self.u.ks(t) == self.ks[o][len(self.ks[o]) - len(t.g):] and all(k == b.jeden for k in self.ks[o][:len(self.ks[o]) - len(t.g)]):
                e = self.dokoncz(t.e)
                return self.dop(T(b.dwa(op, e, s.e) if lewy else b.dwa(op, s.e, e), t.g), o)
            if s.e.op == "znana" and lewy and op == "/":
                c, l = b.czynniki(t.e)
                if len(l) == 1 and l[0].op == "suma" and self.ile(s.e, l[0].k[0]):
                    return self.dop(T(b.dwa("*", b.jeden_op("mean", l[0].a[0]), b.num(c)), t.g), o)
        if x.g == y.g and op == "+":
            r = self.rotary(x.e, y.e) or self.rotary(y.e, x.e)
            if r is not None:
                o1 = len(r.ks) - len(x.e.ks)            # dołożony wymiar jednej głowicy przesuwa pozostałe
                return self.dop(T(r, [[a if a[0] == "r" else (a[0] + o1,) + a[1:] for a in g] for g in x.g]), o)
        if x.g == y.g and x.e.ks == y.e.ks and "znana" not in (x.e.op, y.e.op) and x.e.op not in ("kolumny",) and y.e.op not in ("kolumny",) and x.e.ks:
            return self.dop(T(b.dwa(op, x.e, y.e), x.g), o)
        try: ex, ey = self.zw(x), self.zw(y)
        except Nie as e:
            return self.inaczej(op, x, y, o, e)
        for p, z in ((ex, ey), (ey, ex)):
            if z.op == "znana" and op == "*" and self.trojkat(z): return self.wynik(b.surowe("*", (p, z), (), b.razem(p.ks, z.ks)), n)
            if z.op == "znana" and (op == "+" or op == "-" and z is ey):
                if op == "+" and self.maska(z) or op == "-" and self.maska_minus(z): return self.wynik(self.zakryj(p, self.sila(z)), n)
        if op == "+":
            r = self.rotary(ex, ey) or self.rotary(ey, ex)
            if r is not None: return self.wynik(r, n)
        return self.wynik(b.dwa(op, ex, ey), n)

    def inaczej(self, op, x, y, o, powod):
        """Działanie element po elemencie nie zależy od kolejności osi, więc próbujemy innej niż w ONNX."""
        r = len(self.ks[o])
        x, y = (T(t.e, [[] for _ in range(r - len(t.g))] + t.g) for t in (x, y))
        for por in self.kolejnosci(r, r - 1):
            try: ex, ey = (self.zw(T(t.e, [t.g[i] for i in por])) for t in (x, y))
            except Nie: continue
            if "znana" in (ex.op, ey.op): break
            d = self.u.z(self.b.dwa(op, ex, ey), tuple(self.ks[o][i] for i in por))
            return T(d.e, [d.g[por.index(i)] for i in range(r)])
        raise powod

    @staticmethod
    def kolejnosci(r, ostatnia):
        return [list(p) + [ostatnia] for p in itertools.permutations([i for i in range(r) if i != ostatnia])]

    def maska_minus(self, z):
        for a in self.wszystkie(z.k[0]):
            a = np.asarray(a, np.float64)
            if a.ndim < 2 or a.shape[-1] != a.shape[-2] or a.size != a.shape[-1] ** 2: return False
            a = a.reshape(a.shape[-2:]); p = np.triu(np.ones(a.shape, bool), 1)
            if (a[~p] != 0).any() or (a[p] < -MASKA).any(): return False
        return True

    def sila(self, z):
        """Najsłabsza liczba, jaką oryginał odejmuje od ocen zakrytych miejsc."""
        w = [np.abs(np.asarray(a, np.float64)) for a in self.wszystkie(z.k[0])]
        return min((float(a[a > 0].min()) for a in w if (a > 0).any()), default=math.inf)

    def zakryj(self, x, sila=math.inf):
        """hide_future. Wcześniejsze mnożenie przez trójkąt jedynek nic już nie zmienia."""
        if sila < 1e30:
            self.dodaj_uwage(f"Oryginał odejmuje {sila:g} od ocen zakrytych miejsc. Kod zakrywa je całkowicie. Przy bardzo dużych liczbach na wejściu wyniki mogą się różnić.")
        if len(x.ks) < 2 or x.ks[-1] != x.ks[-2]: raise Nie("maska na tablicy, która nie jest kwadratowa")
        if x.op == "*" and x.a[1].op == "znana" and self.trojkat(x.a[1]): x = x.a[0]
        return x if x.op == "hide_future" else self.b.surowe("hide_future", (x,), (), x.ks)

    def rotary(self, x, y):
        """x * cos + obrot(x) * sin."""
        if x.op != "*" or y.op != "*": return None
        for c in (0, 1):
            for s in (0, 1):
                C, S, p, o = x.a[c], y.a[s], x.a[1 - c], y.a[1 - s]
                if self.katy_z(C) and self.katy_z(S) and o.op == "obrot" and o.a[0] is p:
                    baza = self.podstawa(C, S, p)
                    if len(p.ks) == 2:                  # jedna głowica
                        p = self.b.jeden_op("split_heads", p, self.b.jeden)
                        return self.b.jeden_op("join_heads", self.b.surowe("rotary", (p,), (baza,), p.ks))
                    return self.b.surowe("rotary", (p,), (baza,), p.ks)
        return None

    def katy_z(self, e):
        """Tablica kątów w każdej próbie: zależna od długości albo stała."""
        if e.nr in self.klucze: return self.wszystkie(self.klucze[e.nr])
        if e.op == "stala" and len(e.ks) == 2: return [self.b.stale[e.k[0]][1]()] * len(self.dlw)

    def podstawa(self, C, S, p):
        if len(p.ks) not in (2, 3) or len(set(p.ks[-1])) != 1: raise Nie("rotary na nietypowym układzie")
        d = p.ks[-1][0]
        pary = []
        for c, s in zip(self.katy_z(C), self.katy_z(S)):
            if c.size != s.size or c.size % d: raise Nie("rotary z nietypową tablicą kątów")
            c, s = c.reshape(-1, d), s.reshape(-1, d)
            if any((np.abs(y[:, :d // 2].astype(np.float64) - y[:, d // 2:]) > 1e-6).any() for y in (c, s)): raise Nie("rotary z innym ułożeniem kątów")
            pary.append((c[:, :d // 2], s[:, :d // 2]))
        for (c, _), dl in zip(pary, self.dlw):
            if len(c) != self.dla(p.ks[-2], dl): raise Nie("rotary z inną liczbą kątów niż słów")
        return self.kat(pary, d)

    def kat(self, pary, d):
        """Podstawa kątów, sprawdzona na wszystkich dostępnych liczbach."""
        c, s = max(pary, key=lambda x: len(x[0]))
        if len(c) < 2: raise Nie("za mało kątów do rozpoznania rotary")
        fi = np.arctan2(s[1].astype(float), c[1].astype(float))
        j = np.arange(1, d // 2)
        if not len(j): raise Nie("rotary na głowicach o rozmiarze 2")
        if (fi[1:] <= 0).any(): raise Nie("rotary z nietypowymi kątami")
        f16 = c.dtype == np.float16 or self.g32.f16
        kand = [float(np.median(fi[1:] ** (-d / (2 * j))))]
        kand = [float(f"{kand[0]:.{q}g}") for q in (1, 2, 3, 4, 5, 6)] + [round(kand[0], 1), kand[0]]
        for baza in kand:
            if not 1 <= baza <= 1e30: continue
            ok = True
            for c, s in pary:
                w = np.arange(len(c))[:, None] * baza ** (-np.arange(0, d, 2) / d)
                tol = 2e-3 if f16 else 3e-5 + 5e-7 * w
                if (np.abs(np.cos(w) - c) > tol).any() or (np.abs(np.sin(w) - s) > tol).any(): ok = False; break
            if ok:
                if f16: self.dodaj_uwage("Kąty rotary z tablicy 16-bitowej są zastąpione dokładnymi.")
                return baza
        raise Nie("rotary z kątami, których nie opisuje jedna podstawa")

    def op_Add(self, n, a): return self.dwa(n, "+")
    def op_Sub(self, n, a): return self.dwa(n, "-")
    def op_Mul(self, n, a): return self.dwa(n, "*")
    def op_Div(self, n, a): return self.dwa(n, "/")

    def op_Sum(self, n, a):
        if len(n.input) != 2: raise Nie("suma więcej niż dwóch tablic")
        return self.dwa(n, "+")

    def op_Pow(self, n, a):
        t, y = self.daj(n.input[0]), self.daj(n.input[1]).e
        if y.op != "num": raise Nie("potęga, która nie jest liczbą")
        e, y, b = self.dokoncz(t.e), y.k[0], self.b
        if y in (2, 3):
            r = b.dwa("*", e, e)
            if y == 3: r = b.dwa("*", r, e)
        elif y == .5: r = b.jeden_op("sqrt", e)
        elif y == 1: r = e
        elif y == -1: r = b.dwa("/", b.num(1), e)
        elif y == -.5: r = b.dwa("/", b.num(1), b.jeden_op("sqrt", e))
        else: raise Nie(f"potęga o wykładniku {y:g}")
        return self.dop(T(r, t.g), n.output[0])

    def op_MatMul(self, n, a):
        x, y = self.daj(n.input[0]), self.daj(n.input[1])
        ex, ey = self.zw(x), self.zw(y)
        for i, e in ((0, ex), (1, ey)):
            if len((x, y)[i].g) == 1 and len(self.ks[n.output[0]]) and i == 1: raise Nie("mnożenie przez wektor")
            if e.op == "num": raise Nie("mnożenie macierzy przez liczbę")
        if len(ex.ks) < len([1 for g in x.g if g]) or len(ey.ks) < 2:
            raise Nie("mnożenie macierzy o jednym wierszu")
        return self.wynik(self.b.macierz(ex, ey), n)

    def op_FusedMatMul(self, n, a):
        if a.get("transBatchA", 0) or a.get("transBatchB", 0): raise Nie("nietypowe mnożenie macierzy")
        x, y = (self.zw(self.daj(i)) for i in n.input)
        if len(x.ks) < 2 or len(y.ks) < 2: raise Nie("mnożenie przez wektor")
        if a.get("transA", 0): x = self.b.jeden_op("transpose", x)
        if a.get("transB", 0): y = self.b.jeden_op("transpose", y)
        return self.wynik(self.b.dwa("*", self.b.macierz(x, y), self.b.num(a.get("alpha", 1.0))), n)

    def op_BiasGelu(self, n, a):
        x = self.b.dwa("+", self.zw(self.daj(n.input[0])), self.zw(self.daj(n.input[1])))
        return self.wynik(self.b.surowe("gelu", (x,), (), x.ks), n)

    def op_Scaler(self, n, a):
        """Normalizacja wejścia z scikit-learn: (x - przesunięcie) * skala."""
        b, x = self.b, self.zw(self.daj(n.input[0]))
        for nazwa, op in (("offset", "-"), ("scale", "*")):
            w = np.array(a.get(nazwa, ()), np.float32)
            if w.size == 1: x = b.dwa(op, x, b.num(float(w[0])))
            elif w.size: x = b.dwa(op, x, b.stala(("scaler", nazwa, w.tobytes()), [w.size], lambda w=w: w, nazwa))
        return self.wynik(x, n)

    def op_Gemm(self, n, a):
        b = self.b
        x, y = self.zw(self.daj(n.input[0])), self.zw(self.daj(n.input[1]))
        if a.get("transA", 0): x = b.jeden_op("transpose", x)
        if a.get("transB", 0): y = b.jeden_op("transpose", y)
        r = b.dwa("*", b.macierz(x, y), b.num(a.get("alpha", 1.0)))
        if len(n.input) > 2 and n.input[2]: r = b.dwa("+", r, b.dwa("*", self.zw(self.daj(n.input[2])), b.num(a.get("beta", 1.0))) if a.get("beta", 1.0) != 1 else self.zw(self.daj(n.input[2])))
        return self.wynik(r, n)

    def op_Where(self, n, a):
        if self.zal[n.input[0]] == 2:
            w = self.spec.get(n.input[0])
            if w and w[0] == "nan":
                z = self.gr.skad.get(w[1])
                if n.input[2] != w[1] or z is None or z.op_type != "Softmax": raise Nie("zastępowanie wartości NaN")
                self.dodaj_uwage("Oryginał zastępuje nieokreślone wyniki softmax. Powstają tylko z miejsc całkiem zakrytych, a tu takich nie ma, więc tego kroku brak.")
                return self.dop(self.daj(n.input[2]), n.output[0])
            raise Nie("wybór zależny od danych")
        A = self.wszystkie(self.skroty[n.input[0]]) if self.zal[n.input[0]] == 1 else [np.asarray(self.tab(n.input[0]))]
        if all(x.all() for x in A): return self.calosc(self.daj(n.input[1]), n)
        if not any(x.any() for x in A): return self.calosc(self.daj(n.input[2]), n)
        if self.zal[n.input[0]] == 1:
            z = self.znana(n.input[0])
            for i, odwr in ((1, False), (2, True)):
                if z.op == "znana" and self.trojkat(z, odwr):
                    x, m = self.daj(n.input[i]), self.daj(n.input[3 - i]).e
                    if m.op == "num" and m.k[0] <= MASKA: return self.wynik(self.zakryj(self.zw(x), abs(m.k[0])), n)
        raise Nie("maska inna niż zakrycie przyszłych słów")

    def calosc(self, t, n):
        if self.u.ks(t) == self.ks[n.output[0]]: return t
        return self.u.rozciagnij(t, self.ks[n.output[0]])

    def op_IsNaN(self, n, a):
        self.spec[n.output[0]] = ("nan", n.input[0])
        self.t[n.output[0]] = None
        return None

    # ------------------------------------------------------------ jeden argument
    def jeden(self, n, f):
        t = self.daj(n.input[0])
        if t.q: raise Nie("działanie na liczbach całkowitych")
        return self.dop(T(f(self.dokoncz(t.e)), t.g), n.output[0])

    def op_Neg(self, n, a):
        t = self.daj(n.input[0])
        if t.e.op == "kolumny": return T(self.b.surowe("neg", (t.e,), (), t.e.ks), t.g)
        return self.jeden(n, lambda x: self.b.jeden_op("neg", x))

    def op_Sqrt(self, n, a): return self.jeden(n, lambda x: self.b.jeden_op("sqrt", x))
    def op_Exp(self, n, a): return self.jeden(n, lambda x: self.b.jeden_op("exp", x))
    def op_Tanh(self, n, a): return self.jeden(n, lambda x: self.b.jeden_op("tanh", x))
    def op_Sigmoid(self, n, a): return self.jeden(n, lambda x: self.b.jeden_op("sigmoid", x))
    def op_Relu(self, n, a): return self.jeden(n, lambda x: self.b.jeden_op("relu", x))
    def op_Erf(self, n, a): return self.jeden(n, lambda x: self.b.surowe("erf", (x,), (), x.ks))
    def op_Reciprocal(self, n, a): return self.jeden(n, lambda x: self.b.dwa("/", self.b.num(1), x))

    def op_Gelu(self, n, a):
        if a.get("approximate", b"none") == b"tanh": return self.jeden(n, self.gelu_tanh)
        return self.jeden(n, lambda x: self.b.surowe("gelu", (x,), (), x.ks))

    def op_FastGelu(self, n, a):
        t = self.jeden(n, self.gelu_tanh) if len(n.input) < 2 or not n.input[1] else None
        if t is None: raise Nie("FastGelu z dodawaniem")
        return t

    def gelu_tanh(self, x):
        b = self.b
        s = b.dwa("+", x, b.dwa("*", b.dwa("*", b.dwa("*", x, x), x), b.num(0.044715)))
        return b.dwa("*", b.dwa("*", x, b.dwa("+", b.jeden_op("tanh", b.dwa("*", s, b.num(math.sqrt(2 / math.pi)))), b.num(1))), b.num(.5))

    def op_QuickGelu(self, n, a):
        b, c = self.b, float(np.float32(a.get("alpha", 1.702)))
        return self.jeden(n, lambda x: b.dwa("*", x, b.jeden_op("sigmoid", b.dwa("*", x, b.num(c)))))

    def op_LeakyRelu(self, n, a):
        b, c = self.b, a.get("alpha", .01)
        return self.jeden(n, lambda x: b.dwa("-", b.jeden_op("relu", x), b.dwa("*", b.jeden_op("relu", b.jeden_op("neg", x)), b.num(c))))

    def op_Abs(self, n, a):
        b = self.b
        return self.jeden(n, lambda x: b.dwa("+", b.jeden_op("relu", x), b.jeden_op("relu", b.jeden_op("neg", x))))

    def ograniczenie(self, n, a, i, nazwa):
        if nazwa in a: return a[nazwa]
        if len(n.input) > i and n.input[i]:
            e = self.daj(n.input[i]).e
            if e.op != "num": raise Nie("ograniczenie, które nie jest liczbą")
            return e.k[0]
        return None

    def przytnij(self, x, dol, gora):
        b = self.b
        if dol is not None and gora is not None and dol > gora: raise Nie("ograniczenie z zamienionymi końcami")
        if gora is not None and gora < 3e38:            # przy szerokich granicach nie wolno odejmować x od dużej liczby, bo gubi cyfry
            if abs(gora) > 16: x = b.dwa("-", x, b.jeden_op("relu", b.dwa("-", x, b.num(gora))))
            else: x = b.dwa("-", b.num(gora), b.jeden_op("relu", b.dwa("-", b.num(gora), x)))
        if dol is not None and dol > -3e38:
            if dol == 0: x = b.jeden_op("relu", x)
            elif abs(dol) > 16: x = b.dwa("+", x, b.jeden_op("relu", b.dwa("-", b.num(dol), x)))
            else: x = b.dwa("+", b.jeden_op("relu", b.dwa("-", x, b.num(dol))), b.num(dol))
        return x

    def op_Clip(self, n, a):
        dol, gora = self.ograniczenie(n, a, 1, "min"), self.ograniczenie(n, a, 2, "max")
        return self.jeden(n, lambda x: self.przytnij(x, dol, gora))

    def para_z_liczba(self, n):
        if len(n.input) != 2: raise Nie("największa z kilku tablic")
        for i in (0, 1):
            e = self.daj(n.input[i]).e
            if e.op == "num" and self.zal[n.input[1 - i]] == 2: return n.input[1 - i], e.k[0]
        raise Nie("największa z dwóch tablic")

    def op_Max(self, n, a):
        w, c = self.para_z_liczba(n)
        t = self.daj(w)
        if t.q: raise Nie("działanie na liczbach całkowitych")
        return self.dop(T(self.przytnij(self.dokoncz(t.e), c, None), t.g), n.output[0])

    def op_Min(self, n, a):
        w, c = self.para_z_liczba(n)
        t = self.daj(w)
        if t.q: raise Nie("działanie na liczbach całkowitych")
        return self.dop(T(self.przytnij(self.dokoncz(t.e), None, c), t.g), n.output[0])

    def twardy(self, x, a, c): return self.przytnij(self.b.dwa("+", self.b.dwa("*", x, self.b.num(a)), self.b.num(c)), 0.0, 1.0)
    def op_HardSigmoid(self, n, a): return self.jeden(n, lambda x: self.twardy(x, a.get("alpha", .2), a.get("beta", .5)))
    def op_HardSwish(self, n, a): return self.jeden(n, lambda x: self.b.dwa("*", x, self.twardy(x, 1 / 6, .5)))

    def op_BatchNormalization(self, n, a):
        """Po uczeniu to tylko mnożenie i dodawanie, osobne dla każdej kolumny."""
        if a.get("training_mode", 0): raise Nie("BatchNormalization w trybie uczenia")
        if len(self.ks[n.input[0]]) != 2 or any(self.zal[i] for i in n.input[1:]): raise Nie("BatchNormalization na tablicy innej niż [przykład, cechy]")
        s, d, sr, war = (np.asarray(self.tab(i), np.float64) for i in n.input[1:])
        k = s / np.sqrt(war + a.get("epsilon", float(np.float32(1e-5))))
        p = d - sr * k
        b, x = self.b, self.zw(self.daj(n.input[0]))
        w = [b.stala((c, n.output[0]), [len(k)], lambda v=v: v.astype(np.float32), n.input[1 + i]) for i, (c, v) in enumerate((("bn_skala", k), ("bn_dodaj", p)))]
        return self.reszta_wyjsc(n, self.wynik(b.dwa("+", b.dwa("*", x, w[0]), w[1]), n))

    # ------------------------------------------------------------ po jednej osi
    def na_osi(self, n, osie, f, ile_po):
        """Działanie szkicu biegnie po ostatniej osi, więc żądaną oś przestawiamy na koniec i z powrotem."""
        t = self.daj(n.input[0])
        ks, r = self.u.ks(t), len(t.g)
        zy = [o % r for o in osie if ks[o % r] != self.b.jeden]
        if not zy:
            if ile_po == "tyle samo": return None
            return self.dop(t, n.output[0])
        if len(zy) > 1: raise Nie("działanie po kilku osiach naraz")
        o = zy[0]
        powod = None
        for por in self.kolejnosci(r, o):               # inne osie mogą stać w dowolnej kolejności
            try: e = self.zw(T(t.e, [t.g[i] for i in por])); break
            except Nie as x: powod = powod or x
        else: raise powod
        w = f(e)
        k2 = [ks[i] for i in por]
        if ile_po == "jeden": k2[-1] = self.b.jeden
        # wynik mean ma na końcu jedynkę, której nie wolno pomylić z wierszem
        d = self.u.z(w, tuple(k2)) if ile_po != "jeden" else T(w, self.z_jedynka(w, k2))
        g = [None] * r
        for i, p in enumerate(por): g[p] = d.g[i]
        return self.dop(T(d.e, g), n.output[0])

    def z_jedynka(self, w, k2):
        c, l = self.b.czynniki(w)
        g = [[(i, self.b.jeden, k)] if k != self.b.jeden else [] for i, k in enumerate(w.ks)]
        return [[] for _ in range(len(k2) - len(g))] + g

    def osie(self, n, a, r):
        if "axes" in a: return list(a["axes"])
        if len(n.input) > 1 and n.input[1]: return [int(x) for x in self.liczby(n.input[1])]
        if a.get("noop_with_empty_axes", 0): return []
        return list(range(r))

    def op_ReduceMean(self, n, a):
        return self.na_osi(n, self.osie(n, a, len(self.ks[n.input[0]])), lambda e: self.b.jeden_op("mean", e), "jeden")

    def op_ReduceSum(self, n, a):
        return self.na_osi(n, self.osie(n, a, len(self.ks[n.input[0]])), self.suma, "jeden")

    def suma(self, e):
        k = e.ks[-1]
        if len(set(k)) == 1: return self.b.dwa("*", self.b.jeden_op("mean", e), self.b.num(k[0]))
        return self.b.jeden_op("suma", e)

    def op_ReduceL2(self, n, a):
        osie, ks = self.osie(n, a, len(self.ks[n.input[0]])), self.ks[n.input[0]]
        if osie and all(ks[o] == self.b.jeden for o in osie): return self.op_Abs(n, a)
        def f(e):
            if len(set(e.ks[-1])) != 1: raise Nie("długość wektora po zmiennej osi")
            return self.b.jeden_op("sqrt", self.suma(self.b.dwa("*", e, e)))
        return self.na_osi(n, self.osie(n, a, len(self.ks[n.input[0]])), f, "jeden")

    def op_LpNormalization(self, n, a):
        if a.get("p", 2) != 2: raise Nie("normalizacja inna niż kwadratowa")
        def f(e):                                       # 1e-30 zmienia tylko wiersz samych zer: jak oryginał daje wtedy zera
            return self.b.dwa("/", e, self.b.jeden_op("sqrt", self.b.dwa("+", self.suma(self.b.dwa("*", e, e)), self.b.num(1e-30))))
        return self.na_osi(n, [a.get("axis", -1)], f, "tyle samo")

    def op_Softmax(self, n, a):
        r = len(self.ks[n.input[0]])
        os = a.get("axis", -1 if self.gr.opset >= 13 else 1) % r
        if self.gr.opset < 13 and any(k != self.b.jeden for k in self.ks[n.input[0]][os + 1:]): raise Nie("softmax po kilku osiach naraz")
        w = self.na_osi(n, [os], lambda e: self.b.surowe("softmax", (e,), (), e.ks), "tyle samo")
        if w is None: raise Nie("softmax z jednej liczby")
        return w

    # ------------------------------------------------------------ gotowe normalizacje
    def ln(self, x, s, d, eps):
        b = self.b
        r = b.dwa("-", x, b.jeden_op("mean", x))
        w = b.dwa("/", r, b.jeden_op("sqrt", b.dwa("+", b.jeden_op("mean", b.dwa("*", r, r)), b.num(eps))))
        if s is not None: w = b.dwa("*", w, s)
        return w if d is None else b.dwa("+", w, d)

    def rms(self, x, s, eps):
        b = self.b
        return b.dwa("*", b.dwa("/", x, b.jeden_op("sqrt", b.dwa("+", b.jeden_op("mean", b.dwa("*", x, x)), b.num(eps)))), s)

    def reszta_wyjsc(self, n, w):
        d = {n.output[0]: w}
        for o in n.output[1:]:
            if o: d[o] = Zle({f"{n.op_type}: dodatkowe wyjście węzła"})
        return d

    def op_LayerNormalization(self, n, a):
        t = self.daj(n.input[0])
        if a.get("axis", -1) % len(t.g) != len(t.g) - 1: raise Nie("normalizacja po kilku osiach")
        s, d = ((self.zw(self.daj(n.input[i])) if len(n.input) > i and n.input[i] else None) for i in (1, 2))
        return self.reszta_wyjsc(n, self.wynik(self.ln(self.zw(t), s, d, a.get("epsilon", float(np.float32(1e-5)))), n))

    def op_SimplifiedLayerNormalization(self, n, a):
        t = self.daj(n.input[0])
        if a.get("axis", -1) % len(t.g) != len(t.g) - 1: raise Nie("normalizacja po kilku osiach")
        return self.reszta_wyjsc(n, self.wynik(self.rms(self.zw(t), self.zw(self.daj(n.input[1])), a.get("epsilon", float(np.float32(1e-5)))), n))

    op_RMSNormalization = op_SimplifiedLayerNormalization

    def skip(self, n, a, prosta):
        x = self.b.dwa("+", self.zw(self.daj(n.input[0])), self.zw(self.daj(n.input[1])))
        s = self.zw(self.daj(n.input[2]))
        eps = a.get("epsilon", float(np.float32(1e-12)))         # inna wartość domyślna niż w zwykłej LayerNormalization
        d = self.zw(self.daj(n.input[3])) if len(n.input) > 3 and n.input[3] else None
        if prosta and d is not None: raise Nie("nietypowa normalizacja")
        w = self.reszta_wyjsc(n, self.wynik(self.rms(x, s, eps) if prosta else self.ln(x, s, d, eps), n))
        if len(n.output) > 3 and n.output[3]: w[n.output[3]] = self.u.z(x, self.ks[n.output[3]])
        return w

    def op_SkipSimplifiedLayerNormalization(self, n, a): return self.skip(n, a, True)
    def op_SkipLayerNormalization(self, n, a): return self.skip(n, a, False)

    # ------------------------------------------------------------ kwantyzacja
    def op_DynamicQuantizeLinear(self, n, a):
        t = self.daj(n.input[0])
        self.dodaj_uwage("Oryginał zaokrągla liczby do 8 bitów także w trakcie liczenia. Kod liczy bez tego zaokrąglania.")
        for o, r in zip(n.output, ("akt", "skala", "zero")):
            self.spec[o] = (r, t); self.t[o] = None
        return {o: None for o in n.output}

    def op_MatMulInteger(self, n, a):
        x, y = self.spec.get(n.input[0]), self.spec.get(n.input[1])
        if not x or x[0] != "akt" or len(n.input) < 3 or not n.input[2] or self.spec.get(n.input[2]) != ("zero", x[1]): raise Nie("mnożenie liczb całkowitych w nietypowym układzie")
        if y:
            if y[0] != "akt" or len(n.input) < 4 or not n.input[3] or self.spec.get(n.input[3]) != ("zero", y[1]): raise Nie("mnożenie liczb całkowitych w nietypowym układzie")
            w = ("calk2", x[1], y[1])
        else:
            if self.zal[n.input[1]] != 0: raise Nie("mnożenie liczb całkowitych w nietypowym układzie")
            w = ("calk", x[1], self.stala(n.input[1]), n.input[3] if len(n.input) > 3 else "")
        self.spec[n.output[0]] = w
        return {n.output[0]: None}

    def skale(self, n, op, x, y):
        """Składa z powrotem mnożenie macierzy rozbite na liczby całkowite i skale."""
        if op != "*": raise Nie("nietypowe działanie na liczbach skwantowanych")
        for p, q, inny in ((x, y, n.input[1]), (y, x, n.input[0])):
            if p and p[0] == "skala":
                if q and q[0] == "skala": self.spec[n.output[0]] = ("ss2", p[1], q[1]) if p is x else ("ss2", q[1], p[1])
                elif not q and self.zal[inny] == 0: self.spec[n.output[0]] = ("ss", p[1], inny)
                else: continue
                return {n.output[0]: None}
            if p and q and p[0] == "calk" and q[0] == "ss" and p[1] is q[1]:
                return self.wynik(self.b.macierz(self.zw(p[1]), self.waga_calk(p[2], q[2], p[3])), n)
            if p and q and p[0] == "calk2" and q[0] == "ss2" and {id(p[1]), id(p[2])} == {id(q[1]), id(q[2])}:
                return self.wynik(self.b.macierz(self.zw(p[1]), self.zw(p[2])), n)
        raise Nie("nietypowe działanie na liczbach skwantowanych")

    def waga_calk(self, w, skala, zero):
        s = np.asarray(self.tab(skala), np.float32)
        z = np.asarray(self.tab(zero), np.float32) if zero else np.zeros(1, np.float32)
        if w.op != "stala" or len(w.ks) != 2: raise Nie("wagi całkowite w nietypowym układzie")
        kol = w.ks[1][0]
        if s.size not in (1, kol) or z.size not in (1, kol): raise Nie("wagi z nietypową skalą")
        s, z = s.reshape(-1), z.reshape(-1)
        self.dodaj_uwage("Wagi zapisane na 8 bitach są rozwinięte do zwykłych liczb.")
        return self.b.pochodna(w, ("skala", s.tobytes(), z.tobytes()), [k[0] for k in w.ks], lambda t: (t - z) * s)

    def op_QuantizeLinear(self, n, a):
        t = self.daj(n.input[0])
        if t.q or len(n.input) < 2 or any(self.zal[i] for i in n.input[1:]): raise Nie("nietypowa kwantyzacja")
        s = np.asarray(self.tab(n.input[1]), np.float64)
        z = np.asarray(self.tab(n.input[2])) if len(n.input) > 2 and n.input[2] else np.zeros(1, np.uint8)
        if s.size != 1 or z.size != 1 or z.dtype not in (np.int8, np.uint8, np.int16, np.uint16) or a.get("output_dtype", 0): raise Nie("nietypowa kwantyzacja")
        s, i, z = float(s.reshape(-1)[0]), np.iinfo(z.dtype), float(z.reshape(-1)[0])
        self.dodaj_uwage(f"Oryginał zaokrągla liczby do {i.bits} bitów także w trakcie liczenia. Kod liczy bez tego zaokrąglania, ale tak samo przycina je do zakresu.")
        self.spec[n.output[0]] = ("akt", T(self.przytnij(self.dokoncz(t.e), (i.min - z) * s, (i.max - z) * s), t.g))
        return {n.output[0]: None}

    def op_DequantizeLinear(self, n, a):
        s = self.spec.get(n.input[0])
        if s:
            q = self.gr.skad[n.input[0]]
            if s[0] != "akt" or list(q.input[1:]) != list(n.input[1:]): raise Nie("nietypowe odkodowanie liczb skwantowanych")
            return s[1]
        t = self.daj(n.input[0])
        if t.q != "tabela" or t.e.op != "wez" or np.asarray(self.tab(n.input[1])).size != 1: raise Nie("nietypowe odkodowanie liczb skwantowanych")
        w, i = t.e.a
        w = self.odkwantuj(w, n)
        self.tablice_slow.append((w, i.k[0]))
        return T(self.b.surowe("wez", (w, i), (), t.e.ks), t.g)

    def op_MatMulNBits(self, n, a):
        if n.domain != MIKRO: raise Nie("nieznane działanie")
        K, N, B, R = a["K"], a["N"], a["block_size"], a.get("bits", 4)
        if R not in (4, 8) or len(n.input) > 4 and n.input[4]: raise Nie("wagi w nietypowym układzie bitów")
        q, sk, ze = n.input[1], n.input[2], n.input[3] if len(n.input) > 3 else ""
        blokow = -(-K // B)

        def daj():
            x = np.asarray(self.tab(q)).reshape(N, blokow, -1)
            x = (np.stack([x & 15, x >> 4], -1) if R == 4 else x).reshape(N, blokow, B).astype(np.float32)
            if ze:
                z = np.asarray(self.tab(ze)).reshape(N, -1)
                if z.dtype.kind == "f": z = z.astype(np.float32)[..., None]
                else: z = (np.stack([z & 15, z >> 4], -1).reshape(N, -1)[:, :blokow] if R == 4 else z).astype(np.float32)[..., None]
            else: z = np.float32(1 << R - 1)
            s = np.asarray(self.tab(sk), np.float32).reshape(N, blokow, 1)
            return ((x - z) * s).reshape(N, -1)[:, :K].T
        self.dodaj_uwage(f"Wagi zapisane na {R} bitach są rozwinięte do zwykłych liczb.")
        if a.get("accuracy_level", 0) == 4: self.dodaj_uwage("Oryginał zaokrągla liczby do 8 bitów także w trakcie liczenia. Kod liczy bez tego zaokrąglania.")
        w = self.b.stala(("bity", q, sk, ze), [K, N], daj, q)
        r = self.b.macierz(self.zw(self.daj(n.input[0])), w)
        if len(n.input) > 5 and n.input[5]: r = self.b.dwa("+", r, self.zw(self.daj(n.input[5])))
        return self.wynik(r, n)

    # ------------------------------------------------------------ gotowa uwaga z ONNX Runtime
    def tablice_katow(self, c, s):
        if self.zal[c] or self.zal[s]: raise Nie("kąty rotary nie są stałe")
        C, S = np.asarray(self.tab(c)), np.asarray(self.tab(s))
        if C.ndim != 2 or C.shape != S.shape: raise Nie("nietypowa tablica kątów")
        klucz = ("katy", c, s)
        if klucz not in self.pam_stale:
            self.pam_stale[klucz] = self.kat([(C[:4096], S[:4096])], 2 * C.shape[1])
            self.katy.append((c, s, self.pam_stale[klucz], C.shape[1] * 2))
        return self.pam_stale[klucz], C.shape[1] * 2

    def na_glowice(self, t, g=None, d=None):
        """[1, N, G*d] albo [1, G, N, d] -> tensor [1, G, N, d]."""
        ks = self.u.ks(t)
        st = lambda x: (x,) * self.b.prob
        if len(ks) == 4: return t
        g = st(g) if g else dziel(ks[2], st(d))
        t = self.u.przeloz(t, (ks[0], ks[1], g, dziel(ks[2], g)))
        return T(t.e, [t.g[i] for i in (0, 2, 1, 3)])

    def z_glowic(self, t):
        ks = self.u.ks(t)
        return self.u.przeloz(T(t.e, [t.g[i] for i in (0, 2, 1, 3)]), (ks[0], ks[2], razy(ks[1], ks[3])))

    def op_RotaryEmbedding(self, n, a):
        if n.domain != MIKRO: raise Nie("RotaryEmbedding w wersji standardowej jeszcze nieobsługiwane")
        if a.get("interleaved", 0) or a.get("is_packed_batching", 0) or a.get("scale", 1.0) != 1: raise Nie("nietypowe rotary")
        for w, d in zip(self.wszystkie(self.skroty[n.input[1]]) if self.zal[n.input[1]] == 1 else self.wart(n.input[1]), self.dlw):
            if w.size > 1 and (w.reshape(-1) != np.arange(w.size)).any() or w.size == 1 and w.reshape(-1)[0] != 0: raise Nie("rotary z przesuniętymi numerami miejsc")
        baza, d = self.tablice_katow(n.input[2], n.input[3])
        t = self.daj(n.input[0])
        cztery = len(t.g) == 4
        t = self.na_glowice(t, d=d)
        if a.get("rotary_embedding_dim", 0) not in (0, self.u.ks(t)[3][0]) or self.u.ks(t)[3][0] != d: raise Nie("rotary na części głowicy")
        e = self.zw(t)
        if len(e.ks) == 2: raise Nie("rotary z jedną głowicą")
        r = self.u.z(self.b.surowe("rotary", (e,), (baza,), e.ks), self.u.ks(t))
        return r if cztery else self.z_glowic(r)

    def op_GroupQueryAttention(self, n, a):
        b = self.b
        if a.get("local_window_size", -1) != -1 or a.get("softcap", 0.0) or a.get("smooth_softmax", 0) or a.get("scale", 0.0) < 0 or a.get("qk_output", 0): raise Nie("nietypowa GroupQueryAttention")
        for i in (3, 4):
            if len(n.input) > i and n.input[i] and (self.zal[n.input[i]] == 2 or any(x.size for x in self.wart(n.input[i]))): raise Nie("uwaga z pamięcią poprzednich słów")
        if len(n.input) > 9 and any(n.input[9:]): raise Nie("GroupQueryAttention z dodatkowymi wejściami")
        if not n.input[1] or not n.input[2]: raise Nie("GroupQueryAttention z jednym wejściem")
        if self.zal[n.input[5]] == 2: raise Nie("długość zależy od danych")
        G, K = a["num_heads"], a["kv_num_heads"]
        q, k, v = (self.na_glowice(self.daj(n.input[i]), g) for i, g in ((0, G), (1, K), (2, K)))
        for w, d in zip(self.wszystkie(self.skroty[n.input[5]]) if self.zal[n.input[5]] == 1 else self.wart(n.input[5]), self.dlw):
            if (np.asarray(w) != self.dla(self.u.ks(q)[2], d) - 1).any(): raise Nie("część słów jest wyłączona z uwagi")
        q, k, v = self.zw(q), self.zw(k), self.zw(v)
        if any(len(x.ks) != 3 for x in (q, k, v)): raise Nie("GroupQueryAttention z jedną głowicą")
        if a.get("do_rotary", 0):
            if a.get("rotary_interleaved", 0): raise Nie("nietypowe rotary")
            baza, d = self.tablice_katow(n.input[7], n.input[8])
            if q.ks[2][0] != d: raise Nie("rotary na części głowicy")
            q, k = (b.surowe("rotary", (x,), (baza,), x.ks) for x in (q, k))
        if G != K:
            ile = (G // K,) * b.prob
            k, v = b.jeden_op("repeat_heads", k, ile), b.jeden_op("repeat_heads", v, ile)
        m = b.macierz(q, b.jeden_op("transpose", k))
        m = b.dwa("*", m, b.num(a["scale"])) if a.get("scale", 0.0) else b.dwa("/", m, b.num(math.sqrt(q.ks[2][0])))
        s = b.surowe("softmax", (self.zakryj(m),), (), m.ks)
        return self.reszta_wyjsc(n, self.wynik(b.jeden_op("join_heads", b.macierz(s, v)), n))
