"""Trzecia część zamiany ONNX na kod: z działań układa czytelny program.

Rozpoznaje normalizacje, powtarzające się warstwy (pętla for), bloki uwagi i myślenia (funkcje) i nadaje nazwy wagom.
Układ kodu nie decyduje o poprawności: gotowy program jest potem porównywany z oryginałem liczba po liczbie.
"""
import math
import re

import numpy as np

from graf_onnx import Nie

LISCIE = ("num", "stala", "pole", "wejscie", "zm")
KRZYWE = ("relu", "gelu", "silu", "sigmoid", "tanh", "exp")
WAGI = ("stala", "pole")
SZER = 88                                               # dłuższe wyrażenie dzielimy przez let


def wezly(e, stop=()):
    """Wszystkie działania pod e, od najgłębszych."""
    w, stos = {}, [e]
    while stos:
        x = stos.pop()
        if x.nr in w: continue
        w[x.nr] = x
        if x not in stop: stos += x.a
    return [w[k] for k in sorted(w)]


def liczba(x):
    """Najkrótszy zapis, który daje tę samą liczbę 32-bitową."""
    f = np.float32(x)
    if not np.isfinite(f): raise Nie("liczba w sieci jest poza zakresem 32 bitów")
    if f == int(f) and abs(f) < 1e7: return str(int(f))
    t = np.format_float_positional(f, unique=True, trim="-") if 1e-3 <= abs(f) < 1e7 else np.format_float_scientific(f, unique=True, trim="-", exp_digits=1)
    return t.replace("e+", "e")


class Rek:
    """Rekord wag: pola to pojedyncze wagi, inne rekordy albo lista warstw."""
    def __init__(self, typ): self.typ, self.pola = typ, {}

    def dodaj(self, nazwa, x):
        baza, kon = (nazwa[:-2], "_b") if nazwa.endswith("_b") else (nazwa, "")
        n, i = nazwa, 2
        while n in self.pola: n, i = f"{baza}{i}{kon}", i + 1
        self.pola[n] = x
        return n


class Kod:
    def __init__(self, tl, korzen):
        self.tl, self.b = tl, tl.b
        while len(korzen.ks) > 1 and korzen.ks[0] == self.b.jeden:
            korzen = self.b.jeden_op("wiersz", korzen, (0,) * self.b.prob)
        self.korzen = self.normy(self.bez_transpozycji(korzen))
        self.wazne = [e for e in tl.wejscia.values() if e in wezly(self.korzen)]
        self.fun, self.petle = {}, []
        self.plan()
        self.stale_nazwy()
        self.uzycia()
        self.zloz_tekst()

    def bez_transpozycji(self, korzen):
        """Waga używana tylko po transpozycji jest od razu zapisana jako transponowana."""
        w, inne, co = wezly(korzen), set(), {}
        for e in w:
            if e.op != "transpose": inne |= {x.nr for x in e.a}
        for e in w:
            if e.op == "transpose" and e.a[0].op == "stala" and e.a[0].nr not in inne and len(e.ks) == 2:
                co[e] = self.b.pochodna(e.a[0], "transpose", [k[0] for k in e.ks], lambda t: t.T)
        return self.zamien(korzen, co) if co else korzen

    # ------------------------------------------------------------ normalizacje
    def normy(self, korzen):
        b, nowe = self.b, {}
        for e in wezly(korzen):
            a = tuple(nowe[x.nr] for x in e.a)
            r = b.surowe(e.op, a, e.k, e.ks) if a != e.a else e
            if r.op == "/" and r.a[1].op == "sqrt":
                x, s, eps = r.a[0], r.a[1].a[0], ()
                if s.op == "+" and s.a[1].op == "num": s, eps = s.a[0], (s.a[1],)
                if s.op == "mean" and s.a[0].op == "*" and s.a[0].a[0] is x and s.a[0].a[1] is x:
                    ln = x.op == "-" and x.a[1].op == "mean" and x.a[1].a[0] is x.a[0]
                    r = b.surowe("norma", (x.a[0] if ln else x,) + eps, ("ln" if ln else "rms", len(eps), 0, 0), r.ks)
            elif r.op in ("*", "+") and r.a[0].op == "norma" and r.a[1].op == "stala" and r.a[1].ks == r.ks[-1:]:
                n = r.a[0]
                k = n.k[:2] + ((1, 0) if r.op == "*" else (n.k[2], 1))
                if not n.k[3] and not (r.op == "*" and n.k[2]): r = b.surowe("norma", n.a + (r.a[1],), k, r.ks)
            nowe[e.nr] = r
        return nowe[korzen.nr]

    # ------------------------------------------------------------ podział na kolejne kroki
    @staticmethod
    def przejscia(lisc, cel):
        """Miejsca, przez które przechodzi każda droga od liścia do celu."""
        w = wezly(cel, (lisc,))
        do, od = {lisc.nr: 1}, {cel.nr: 1}
        for e in w:
            if e is not lisc: do[e.nr] = sum(do.get(x.nr, 0) for x in e.a)
        for e in reversed(w):
            if e is not lisc:
                for x in e.a: od[x.nr] = od.get(x.nr, 0) + od.get(e.nr, 0)
        ile = do.get(cel.nr, 0)
        return [e for e in w if ile and do.get(e.nr, 0) * od.get(e.nr, 0) == ile]

    def podpis(self, e, lisc, pam):
        for x in wezly(e, (lisc,)):
            if x.nr in pam: continue
            z = ("X", x.ks) if x is lisc else ("w", x.ks) if x.op == "stala" else ("n",) if x.op == "num" else ("we", x.k) if x.op == "wejscie" else \
                (x.op, x.k, x.ks, tuple(pam[y.nr] for y in x.a))
            pam[x.nr] = self.spis_podpisow.setdefault(z, len(self.spis_podpisow))
        return pam[e.nr]

    def plan(self):
        """Lista kroków. Krok to działanie od jednego miejsca przejścia do następnego. Powtórzenia tworzą pętlę."""
        if not self.wazne: raise Nie("wynik nie zależy od wejścia")
        self.spis_podpisow, self.kroki, self.odcinki, self.osobno = {}, [], {}, []      # krok: (pętla albo None, liść, wyrażenie)
        self.rozplanuj(self.korzen, None)

    def podzial(self, cel):
        """Od którego wejścia prowadzić kod i co policzyć przedtem: wynik innego wejścia, z którego korzysta wiele miejsc."""
        w = wezly(cel)
        we = sorted((e for e in w if e.op == "wejscie"), key=lambda e: (e.k[0] in self.osobno, self.tl.gr.role.get(e.k[0]) != "tokens", self.wazne.index(e) if e in self.wazne else 0))
        naj = None
        for m in we:
            if m.k[0] in self.osobno: continue
            zal, przed = {m.nr}, []
            for e in w:
                if any(x.nr in zal for x in e.a): zal.add(e.nr)
            for z in we:
                if z is m or z.k[0] in self.osobno: continue
                c = [e for e in self.przejscia(z, cel) if e.nr not in zal]
                if c and c[-1] is not z and c[-1] not in przed and sum(c[-1] in e.a for e in w) > 1 and any(e.op in WAGI for e in wezly(c[-1])): przed.append(c[-1])
            przed = [e for e in przed if not any(e is not f and e in wezly(f) for f in przed)]
            ile = len(self.przejscia(m, self.zamien(cel, {e: self.b.surowe("wejscie", (), ("@próba", e.nr), e.ks) for e in przed}))) + sum(len(self.przejscia(z, e)) for e in przed for z in we if z in wezly(e))
            if naj is None or przed and ile > naj[0] + 2: naj = ile, m, przed
        return naj[1:]

    def rozplanuj(self, cel, nazwa):
        """Plan jednego odcinka kodu. nazwa: jak nazywa się jego wynik w dalszych odcinkach, None dla wyniku sieci."""
        glowne, przed = self.podzial(cel)
        co = {}
        for e in przed:
            n = f"@{len(self.osobno) + 1}"
            self.osobno.append(n)
            self.rozplanuj(e, n)
            co[e] = self.b.surowe("wejscie", (), (n,), e.ks)
        if co: cel = self.zamien(cel, co)
        self.odcinki[len(self.kroki)] = glowne
        self.plan_drogi(glowne, cel)
        if nazwa: self.odcinki[len(self.kroki) - 1, "koniec"] = nazwa

    def plan_drogi(self, glowne, cel):
        c = self.przejscia(glowne, cel)
        if len(c) == 1: raise Nie("sieć niczego nie liczy")
        s = [self.podpis(y, x, {}) for x, y in zip(c, c[1:])]

        def dziel(a, b):
            """Najdłuższe powtórzenie w s[a:b], potem to samo po obu stronach."""
            naj = (0,)
            for p in range(1, (b - a) // 2 + 1):
                for od in range(a, b - 2 * p + 1):
                    r = 1
                    while od + (r + 1) * p <= b and s[od + r * p:od + (r + 1) * p] == s[od:od + p]: r += 1
                    if r > 1 and self.warta_petli(c[od], c[od + p]): naj = max(naj, (r * p, -p, od, r))
            if naj[0] == 0: return self.zwykle(c[a:b + 1])
            _, p, od, r = naj
            p = -p
            if od > a: dziel(a, od)
            nr = len(self.petle)
            self.petle.append(r)
            grupy = self.grupuj(c[od:od + p + 1])
            for x, y in zip(grupy, grupy[1:]):
                xs, ys = ([c[od + g + i * p] for i in range(r)] for g in (x, y))
                self.kroki.append((nr,) + self.zloz(ys, xs, nr))
            if od + r * p < b: dziel(od + r * p, b)
        dziel(0, len(s))

    def warta_petli(self, x, y):
        w = wezly(y, (x,))
        return sum(e.op in WAGI for e in w) >= 1 and sum(e.op not in LISCIE for e in w) >= 3

    def zwykle(self, c):
        g = self.grupuj(c)
        for x, y in zip(g, g[1:]): self.kroki.append((None,) + self.zloz([c[y]], [c[x]], None))

    @staticmethod
    def grupuj(c):
        """Drobne kroki łączymy w jeden wiersz kodu. Zwraca numery miejsc, które zostają."""
        w, ile = [0], 0
        for i in range(1, len(c)):
            tu = [e for e in wezly(c[i], (c[i - 1],)) if e.op not in LISCIE and e is not c[i - 1]]
            rozgalezienie = len(tu) > 1 and sum(x is c[i - 1] for e in tu for x in e.a) > 1
            if w[-1] != i - 1 and (rozgalezienie or ile + len(tu) > 7 or c[i - 1].op in KRZYWE): w.append(i - 1); ile = 0
            ile += len(tu)
        return w + [len(c) - 1]

    def zloz(self, ys, xs, nr):
        """Łączy ten sam krok z kolejnych warstw w jeden wzór. Różne wagi stają się polami rekordu warstwy."""
        b, pam = self.b, {}
        lisc = xs[0] if xs[0].op == "wejscie" and nr is None else b.surowe("zm", (), ("x@",), xs[0].ks)

        def jako_waga(e):
            return e.k[0] if e.op == "stala" else b.stala(("liczba", e.k[0]), [1], lambda: np.array([e.k[0]], np.float32)).k[0]

        def f(t):
            if all(x is y for x, y in zip(t, xs)): return lisc
            k = tuple(e.nr for e in t)
            if k in pam: return pam[k]
            e = t[0]
            if len(set(k)) == 1 and (len(t) > 1 or e.op in LISCIE): r = e
            elif e.op in ("stala", "num"):
                r = b.surowe("pole", (), (nr, tuple(jako_waga(x) for x in t)), e.ks or b.st(1))
            else: r = b.surowe(e.op, tuple(f(p) for p in zip(*(x.a for x in t))), e.k, e.ks)
            pam[k] = r
            return r
        w = f(tuple(ys))
        return lisc, self.funkcje(w, lisc)

    # ------------------------------------------------------------ wydzielanie funkcji
    def zamien(self, e, co):
        nowe = {}
        for x in wezly(e, tuple(co)):
            if x in co: nowe[x.nr] = co[x]; continue
            a = tuple(nowe[y.nr] for y in x.a)
            nowe[x.nr] = self.b.surowe(x.op, a, x.k, x.ks) if a != x.a else x
        return nowe[e.nr]

    def poczatek(self, lisc, cel):
        """Skąd funkcja bierze dane: ostatnie miejsce przed pierwszym mnożeniem przez wagi."""
        c, l = lisc, self.przejscia(lisc, cel)
        for i, e in enumerate(l[:-1]):                  # wcześniejsze warstwy zostają poza funkcją
            if e.op == "+" and not any(x.op in WAGI + ("num",) for x in e.a) and sum({"softmax": 2, "wolaj": 2, "@": 1}.get(x.op, 0) for x in wezly(e, (c,)) if x is not c) > 1: c = e
        for e in l[l.index(c):]:
            if e is cel or any(x.op in ("@", "softmax", "split_heads") for x in wezly(e, (c,)) if x is not c): break
            c = e
        return c

    def uwagi_w(self, e):
        """Pary (softmax, mnożenie przez treść)."""
        w = wezly(e)
        return [(s, m) for m in w if m.op == "@" and m.a[0].op == "softmax" for s in (m.a[0],) if sum(s in x.a for x in w) == 1]

    def funkcje(self, e, lisc):
        b, byly = self.b, set()
        while True:                                     # po kolei od najwcześniejszej, bo następna stoi na poprzedniej
            s, m = next((x for x in self.uwagi_w(e) if x[0].nr not in byly), (None, None))
            if s is None: break
            byly.add(s.nr)
            if lisc not in wezly(s) and lisc not in wezly(m): continue
            w, a = wezly(e), m
            while True:
                rodz = [x for x in w if a in x.a]
                if len(rodz) != 1: break
                r = rodz[0]
                if r.op == "join_heads" or r.op in "@+" and r.a[0] is a and r.a[1].op in WAGI or r.op == "@" and r.a[0] is a and r.a[1].op == "transpose" and r.a[1].a[0].op in WAGI: a = r
                else: break
            z = self.wydziel(a, self.poczatek(lisc, a), "uwaga")
            if z is not None: e = self.zamien(e, {a: z})
        def myslenie(x):
            l, stos = [], [x]
            while stos:
                y = stos.pop()
                if y.op == "+" and len(l) < 200 and (y.a[1].op not in WAGI or y.a[0].op == "+"): stos += y.a[::-1]
                else: l.append(y)
            if lisc not in l: return None
            for t in l:
                while t.op == "transpose" and t.a[0].op not in WAGI: t = t.a[0]
                if t is lisc or t.op == "wolaj" or t.nr in byly or lisc not in wezly(t, (lisc,)): continue
                byly.add(t.nr)
                p = self.poczatek(lisc, t)
                w = [y for y in wezly(t, (p,)) if y is not p]
                if any(y.op == "wolaj" for y in w) or sum(y.op == "@" for y in w) < 2: continue
                z = self.wydziel(t, p, "mysl")
                if z is not None: return {t: z}
        while True:
            co = next((c for x in wezly(e) if x.op == "+" for c in (myslenie(x),) if c), None)
            if co is None: break
            e = self.zamien(e, co)
        for x in wezly(e):                              # czytelniej: x + uwaga(x), a nie uwaga(x) + x
            if x.op == "+" and x.a[1] is lisc and x.a[0] is not lisc:
                return self.zamien(e, {x: b.surowe("+", (lisc, x.a[0]), (), x.ks)})
        return e

    def wydziel(self, cel, pocz, rodzaj):
        """Nowa funkcja licząca cel z pocz. None, gdy rozmiary nie pozwalają zapisać jej nagłówka."""
        b = self.b
        if pocz is cel: return None
        x = b.surowe("zm", (), ("x@",), pocz.ks)
        cialo = self.zamien(cel, {pocz: x})
        w = wezly(cialo)
        inne = [e for e in w if e.op == "wejscie"]
        if any(self.tl.gr.role.get(e.k[0]) == "tokens" for e in inne) or any(e.op == "zm" and e is not x for e in w): return None
        znane = set()
        try:
            for e in [x] + inne:
                for k in e.ks:
                    b0, a = self.tl.liniowo(k)
                    if a:
                        if b0 or len(a) != 1 or list(a.values()) != [1]: return None
                        znane |= set(a)
            for e in w:
                for k in (e.k if e.op in ("wycinek", "wiersz") else ()) + e.ks:
                    if not set(self.tl.liniowo(k)[1]) <= znane: return None
        except Nie:
            return None
        if rodzaj == "uwaga" and inne: rodzaj = "uwaga_krzyzowa"
        wagi = tuple(e for e in w if e.op in WAGI)
        k = (rodzaj, cialo.nr, 1 + len(inne))
        self.fun[k] = cialo
        return b.surowe("wolaj", (pocz, *inne, *wagi), k, cel.ks)

    # ------------------------------------------------------------ stałe z nazwami
    def stale_nazwy(self):
        """Które liczby dostaną nazwę: D, G, K, H, S, SLOW, MIEJSC. Wagi mają nazwy według miejsca użycia,
        a sama wartość wystarcza tylko wtedy, gdy nie pasują do niej dwie nazwy."""
        self.wart, self.rozm, self.glow, self.osie, self.pomin = {}, {}, {}, {}, 0
        wsz = [e for _, l, c in self.kroki for e in wezly(c)] + [e for c in self.fun.values() for e in wezly(c)]
        for nr, l, c in self.kroki:
            if (nr is not None or any(e.op == "wolaj" for e in wezly(c))) and l.ks and len(set(l.ks[-1])) == 1 and l.ks[-1][0] > 1: self.wart["D"] = l.ks[-1][0]; break
        d = self.wart.get("D", 0)
        if not d: return self.nazwy_petli()
        self.rozm[d] = "D"
        g = [e.k[0][0] for e in wsz if e.op == "split_heads" and len(set(e.k[0])) == 1]
        p = [e.a[0].ks[0][0] for e in wsz if e.op == "repeat_heads" and e.a[0].ks[0][0] > 1]
        if g and max(g) > 1:
            self.wart["G"] = max(g); self.glow[max(g)] = "G"
            if p and max(p) != max(g): self.wart["K"] = max(p); self.glow[max(p)] = "K"
            h = {e.ks[2][0] for e in wsz if e.op == "split_heads"}
            if len(h) == 1 and (p or d != max(g) * min(h)): self.wart["H"] = min(h)
        zajete = {x * h: None for x in g for h in ({self.wart.get("H", 0)} | {d // max(g)})} if g else {}

        def daj(n, v, wagi):
            if v < 2: return
            self.wart[n] = v
            self.osie.update(wagi)
            if v in self.rozm and self.rozm[v] != n: self.rozm[v] = "D" if v == d else None      # dwie nazwy na tę samą liczbę
            elif v not in zajete: self.rozm[v] = n
        slowa = [e.a[0] for e in wsz if e.op == "wez" and e.a[0].op in WAGI]
        if slowa:
            v = max(e.ks[0][0] for e in slowa)
            self.ile_slow = v
            daj("SLOW", v, {(e.nr, 0): "SLOW" for e in slowa if e.ks[0][0] == v})
        miejsca = [e for e in wsz if e.op == "wycinek" and e.a[0].op in WAGI and len(e.ks) == 2 and len(set(e.k[1])) > 1]
        if miejsca:
            v = max(e.a[0].ks[0][0] for e in miejsca)
            self.pomin = min(e.k[0][0] for e in miejsca if e.a[0].ks[0][0] == v)
            daj("MIEJSC", v, {(e.a[0].nr, 0): "MIEJSC" for e in miejsca if e.a[0].ks[0][0] == v})
        kand = {}                                       # szerokość środka: tam, gdzie funkcja mysl zaczyna i kończy na D
        for (rodzaj, *_), c in self.fun.items():
            if rodzaj != "mysl": continue
            for e in wezly(c):
                if e.op == "@" and e.a[1].op in WAGI:
                    a, b = (k[0] for k in e.a[1].ks)
                    if a == d: kand.setdefault(b, {})[e.a[1].nr, 1] = "S"
                    if b == d: kand.setdefault(a, {})[e.a[1].nr, 0] = "S"
                if e.op == "+" and e.a[1].op in WAGI and e.a[0].op == "@" and e.a[0].a[1].op in WAGI and e.a[0].a[1].ks[0][0] == d: kand.setdefault(e.a[1].ks[-1][0], {})[e.a[1].nr, len(e.a[1].ks) - 1] = "S"
        kand.pop(d, None)
        if kand:
            v = max(kand, key=lambda v: (len(kand[v]), v))
            daj("S", v, kand[v])
        self.nazwy_petli()

    def nazwy_petli(self):
        for i, r in enumerate(self.petle): self.wart["WARSTW" + (str(i + 1) if i else "")] = r

    def roz(self, k, dl, glowic=False, waga=None):
        """Rozmiar jako tekst. dl: nazwy długości w tym miejscu kodu. waga: (numer wagi, wymiar)."""
        b, a = self.tl.liniowo(k)
        if a:
            t = " + ".join((f"{c} * " if c != 1 else "") + dl[n] for n, c in a.items())
            if any(c < 0 for c in a.values()): raise Nie("rozmiar maleje z długością wejścia")
            return t + (f" + {b}" if b > 0 else f" - {-b}" if b < 0 else "")
        if glowic and b in self.glow: return self.glow[b]
        if waga in self.osie: return self.osie[waga]
        n = self.rozm.get(b)
        if n and not (waga and n in ("S", "MIEJSC")): return n
        for g in ("K", "G"):
            if g in self.wart and "H" in self.wart and b == self.wart[g] * self.wart["H"]: return f"{g} * H"
        return str(b)

    def typ(self, ks, dl, rodzaj="f32", waga=None):
        """waga: numer wagi, której to rozmiar, albo -1 dla wyniku sieci."""
        if not ks: raise Nie("wynik kroku to jedna liczba")
        return f"[{rodzaj}; " + ", ".join(self.roz(k, dl, len(ks) == 3 and i == 0, waga and (waga, i)) for i, k in enumerate(ks)) + "]"

    # ------------------------------------------------------------ do kogo należy waga
    def uzycia(self):
        self.gdzie = {}

        def f(e, miejsce):
            for x in wezly(e):
                if x.op in WAGI: self.gdzie.setdefault(x.nr, set())
                for y in x.a:
                    if y.op in WAGI: self.gdzie.setdefault(y.nr, set()).add((miejsce, x.nr) if x.op in ("wolaj", "norma") else (miejsce, "zwykłe", x.nr))
        for i, (_, _, e) in enumerate(self.kroki): f(e, i)

    def wlasna(self, w): return len(self.gdzie[w.nr]) == 1

    # ------------------------------------------------------------ nazwy wag
    def role_wag(self, e, w_funkcji, ostatni=False):
        """Podpowiada nazwę dla każdej wagi użytej wprost w wyrażeniu e."""
        w = wezly(e)
        rola, nazwa = {}, {}
        for s, m in self.uwagi_w(e):
            x = s.a[0]
            while x.op in ("hide_future", "*", "/", "+", "-"): x = x.a[0]
            if x.op != "@": continue
            for y, n in ((x.a[0], "pytanie"), (x.a[1], "klucz"), (m.a[1], "tresc")):
                for z in wezly(y): rola.setdefault(z.nr, set()).add(n)
            for z in w:
                if m in wezly(z): rola[z.nr] = {"wynik"}
        jedyna = lambda x: next(iter(rola[x.nr])) if len(rola.get(x.nr, ())) == 1 else None
        mno = [x for x in w if x.op == "@" and (x.a[1].op in WAGI or x.a[1].op == "transpose" and x.a[1].a[0].op in WAGI)]
        bez = [x for x in mno if not jedyna(x)]
        bramki = set()                                  # iloczyn dwóch mnożeń, z których jedno przeszło przez krzywą
        for z in w:
            if z.op != "*" or any(y.op in WAGI + ("num",) for y in z.a): continue
            a, b = ([x for x in bez if x in wezly(y)] for y in z.a)
            if len(a) == len(b) == 1 and a != b:
                krzywe = [x for (x,), y in ((a, z.a[0]), (b, z.a[1])) if any(k.op in KRZYWE for k in wezly(y, (x,)))]
                if len(krzywe) == 1: bramki.add(krzywe[0])
        for x in mno:
            waga = x.a[1] if x.a[1].op in WAGI else x.a[1].a[0]
            n = jedyna(x)
            if not n:
                n = "ocena" if ostatni and x is bez[-1] else "waga"
                if len(bez) > 1 and w_funkcji:
                    a, b = (k[0] for k in x.a[1].ks)
                    n = "w_gore" if b > a else "w_dol" if b < a else "waga"
                    if x in bramki: n = "bramka"
            nazwa.setdefault(waga.nr, n)
        for x in w:
            for i, y in enumerate(x.a):
                if y.op not in WAGI or y.nr in nazwa or x.op in ("norma", "wolaj"): continue
                z = x.a[0]
                if x.op == "+" and i == 1 and z.op == "@":
                    u = z.a[1] if z.a[1].op in WAGI else z.a[1].a[0] if z.a[1].a else None
                    n = nazwa.get(u.nr, "dodaj") + ("_b" if u is not None and u.nr in nazwa else "") if u is not None else "dodaj"
                else:
                    n = {"wez": "slowa", "wycinek": "miejsca", "+": "dodaj", "-": "srodek", "*": "skala", "/": "dzielnik"}.get(x.op, "waga")
                    if y.op == "pole" and y.k[1][0][0] == "liczba": n = "liczba"
                    if x.op == "wez" and y.ks[0][0] != getattr(self, "ile_slow", y.ks[0][0]): n = "rodzaje"
                nazwa[y.nr] = n
            if x.op == "norma": rola.setdefault(("n", x.nr), jedyna(x))
        self.rola_normy = {k[1]: v for k, v in rola.items() if isinstance(k, tuple)}
        return nazwa

    # ------------------------------------------------------------ tekst
    def zloz_tekst(self):
        self.rekordy, self.def_fun, self.def_norm = {}, {}, {}
        self.wagi = Rek("Wagi")
        self.warstwy = []
        for i, r in enumerate(self.petle):
            self.warstwy.append(Rek("Warstwa"))
        self.sciezka = {}                               # numer wagi -> zapis w kodzie sieci
        self.pliki = {}                                 # nazwa w pliku -> klucz stałej
        dl = dict(zip(self.tl.dl, ("N", "M", "L")))
        zajete = {"w", "p", "x"}
        par, self.nazwy_wejsc = {}, {}
        for e in self.wazne:
            n = e.k[0]
            r = self.tl.gr.role[n]
            x = "numery" if r == "tokens" else "kodowanie" if "encoder" in n.lower() else "dane"
            while x in par: x += "2"
            par[x] = self.typ(e.ks, dl, "token" if r == "tokens" else "f32")
            self.nazwy_wejsc[n] = x
        zajete |= set(par)
        self.wejscia_net = list(self.nazwy_wejsc)
        L, zm, ks_zm, w_petli, wymienne = [], None, None, None, ["x", "y", "z"] + [f"x{i}" for i in range(4, 200)]
        for i, (nr, lisc, e) in enumerate(self.kroki):
            if i in self.odcinki:
                glowne = self.odcinki[i]
                if i: L.append(f"    # {zm} jest gotowe. Teraz {self.nazwy_wejsc[glowne.k[0]]}."); zm = ks_zm = None
            nast = self.kroki[i + 1][0] if i + 1 < len(self.kroki) else None
            if nr is not None and w_petli != nr:
                if zm is None:
                    zm, ks_zm = wymienne.pop(0), lisc.ks
                    L.append(f"    let {zm} = {self.nazwy_wejsc[glowne.k[0]]}")
                gdzie, licznik = len(L), ("warstwy" if nr == 0 else f"warstwy{nr + 1}")
                L.append(None)
                w_petli, zm_petli = nr, zm
            wc = "        " if nr is not None else "    "
            if zm: zajete.add(zm)
            em = Pisanie(self, dl, zajete, {**{k: v for k, v in self.nazwy_wejsc.items()}, "x@": zm})
            self.przydziel(e, i, nr)
            em.sciezka = self.sciezka
            t = em.calosc(e)
            L += [wc + x for x in em.lets]
            koniec_petli = nr is not None and nast != nr
            if nr is None and i + 1 == len(self.kroki): L.append(f"    return {t}")
            elif koniec_petli: L.append(f"{wc}{zm_petli} = {t}"); zm, ks_zm = zm_petli, e.ks
            elif zm and ks_zm == e.ks: L.append(f"{wc}{zm} = {t}")
            else:
                zm, ks_zm = wymienne.pop(0), e.ks
                L.append(f"{wc}let {zm} = {t}")
            if koniec_petli:
                if self.warstwy[nr].pola:
                    self.wagi.dodaj(licznik, (nr, self.warstwy[nr]))
                    L[gdzie] = f"    for p in w.{licznik} {{"
                else: L[gdzie] = f"    for i in 0..WARSTW{nr + 1 if nr else ''} {{"
                L.append("    }")
                w_petli = None
                if i + 1 == len(self.kroki): L.append(f"    return {zm}")
            if (i, "koniec") in self.odcinki: self.nazwy_wejsc[self.odcinki[i, "koniec"]] = zm
        typ_wag = self.rekord(self.wagi, dl) if self.wagi.pola else None
        self.spisz(self.wagi, "", None)
        self.nazwa_sieci = "siec"
        cz = []
        cz.append("\n".join(self.rekordy[t] for t in self.rekordy))
        if typ_wag: cz.append(f'model w: {typ_wag} from "@PLIK@"')
        cz += [x[1] for x in list(self.def_norm.values()) + list(self.def_fun.values())]
        cz.append(f"net siec({', '.join(f'{n}: {t}' for n, t in par.items())}) -> {self.typ(self.korzen.ks, dl, waga=-1)} {{\n" + "\n".join(L) + "\n}")
        tekst = "\n\n".join(x for x in cz if x)
        opis = dict(D="tyle liczb opisuje jedno miejsce", G="głowice", K="głowice kluczy i treści, każda służy kilku głowicom pytań", H="rozmiar głowicy",
                    S="rozmiar środka warstwy", SLOW="tyle słów zna sieć", MIEJSC="najdłuższe wejście, jakie opisują wagi miejsc")
        if self.pomin: opis["MIEJSC"] = f"wiersze wag miejsc. Pierwsze {self.pomin} są pomijane, więc wejście ma najwyżej {self.wart['MIEJSC'] - self.pomin}"
        uz = [(f"const {n} = {v}", opis.get(n)) for n, v in self.wart.items() if re.search(rf"\b{n}\b", tekst)]
        szer = max((len(a) for a, o in uz if o), default=0)
        uz = [f"{a:<{szer}}   # {o}" if o else a for a, o in uz]
        self.tekst = ("\n".join(uz) + "\n\n" if uz else "") + tekst + "\n"

    def przydziel(self, e, krok, nr):
        """Każda waga dostaje miejsce w rekordzie warstwy albo na górze."""
        nazwy = self.role_wag(e, False, krok + 1 == len(self.kroki))
        for x in wezly(e):
            if x.op in ("norma", "wolaj"):
                wagi = [y for y in x.a if y.op in WAGI]
                if x.op == "norma": wagi = [y for y in wagi if y in x.a[1 + x.k[1]:]]
                baza = "norma" if x.op == "norma" else x.k[0]
                for rodzaj in WAGI:
                    gr = [y for y in wagi if y.op == rodzaj and self.wlasna(y)]
                    if len(gr) < 2 or x.op == "norma" and len(gr) != 2: continue
                    if x.op == "norma": r = self.rek_normy(gr)
                    else:
                        r = self.rek_funkcji(x, gr)
                    cel = self.warstwy[y_nr] if (y_nr := gr[0].k[0] if rodzaj == "pole" else None) is not None else self.wagi
                    pole = cel.dodaj(self.wolne(cel, baza), r)
                    self.sciezka[("rek", x.nr, rodzaj)] = (("p." if rodzaj == "pole" else "w.") + pole, r)
                if x.op == "norma" and x.k[1] and x.a[1].op in WAGI: nazwy[x.a[1].nr] = "dodatek"
                for y in wagi: nazwy.setdefault(y.nr, baza if x.op == "norma" and y is wagi[0] else baza + "_b" if x.op == "norma" else "waga")
            w_rek = {k for r in (self.sciezka.get(("rek", x.nr, q)) for q in WAGI) if r for k in self.numery(r[1])}
            for y in x.a:
                if y.op in WAGI and y.nr not in self.sciezka and y.nr not in w_rek:
                    cel = self.warstwy[y.k[0]] if y.op == "pole" else self.wagi
                    self.sciezka[y.nr] = ("p." if y.op == "pole" else "w.") + cel.dodaj(self.wolne(cel, nazwy.get(y.nr, "waga")), y)

    def numery(self, r):
        """Numery wszystkich wag w rekordzie."""
        return {k for x in r.pola.values() for k in (self.numery(x) if isinstance(x, Rek) else {x.nr})}

    def wolne(self, cel, n):
        """W rekordzie z kilkoma normami lepiej wyglądają nazwy norma1, norma2."""
        if n == "norma" and cel is not self.wagi:
            return f"norma{1 + sum(k.startswith('norma') and not k.endswith('_b') for k in cel.pola)}"
        return n

    def rek_normy(self, gr):
        r = Rek("Norma")
        r.dodaj("skala", gr[0]); r.dodaj("dodaj", gr[1])
        return r

    def rek_funkcji(self, x, gr):
        r = Rek({"uwaga": "Uwaga", "uwaga_krzyzowa": "UwagaKrzyzowa", "mysl": "Myslenie"}[x.k[0]])
        cialo = self.fun[x.k]
        nazwy = self.role_wag(cialo, True)
        rola_normy = dict(self.rola_normy)
        r.wewnatrz = {}
        for y in wezly(cialo):
            if y.op == "norma":
                w = [z for z in y.a[1 + y.k[1]:]]
                n = "norma" + ("_" + rola_normy[y.nr] if rola_normy.get(y.nr) else "")
                if len(w) == 2 and all(z in gr for z in w) and all(sum(z in u.a for u in wezly(cialo)) == 1 for z in w):
                    q = self.rek_normy(w)
                    r.wewnatrz[("rek", y.nr)] = (r.dodaj(n, q), q)
                    continue
                for z in w: nazwy[z.nr] = n if z is w[0] else n + "_b"
            for z in y.a:
                if z in gr and z.nr not in r.wewnatrz: r.wewnatrz[z.nr] = r.dodaj(nazwy.get(z.nr, "waga"), z)
        return r

    def rekord(self, r, dl):
        """Definicja rekordu. Takie same pola to ten sam rekord."""
        pola = []
        for n, x in r.pola.items():
            if isinstance(x, tuple): t = f"[{self.rekord(x[1], dl)}; WARSTW{x[0] + 1 if x[0] else ''}]"
            elif isinstance(x, Rek): t = self.rekord(x, dl)
            else: t = self.typ(x.ks, dl, waga=x.nr)
            pola.append(f"{n}: {t}")
        for t, d in self.rekordy.items():
            if d.split(" ", 2)[2].split() == self.klamry(pola).split() and re.sub(r"\d+$", "", t) == r.typ: return t
        t, i = r.typ, 2
        while t in self.rekordy: t, i = f"{r.typ}{i}", i + 1
        self.rekordy[t] = f"record {t} {self.klamry(pola)}"
        return t

    @staticmethod
    def klamry(pola):
        t = "{ " + ", ".join(pola) + " }"
        return t if len(t) < 130 else "{\n    " + ",\n    ".join(pola) + "\n}"

    def spisz(self, r, przed, i):
        """Która stała trafia pod jaką nazwę w pliku wag."""
        for n, x in r.pola.items():
            if isinstance(x, tuple):
                for j in range(self.petle[x[0]]): self.spisz(x[1], f"{przed}{n}.{j}.", j)
            elif isinstance(x, Rek): self.spisz(x, f"{przed}{n}.", i)
            else: self.pliki[przed + n] = x.k[0] if x.op == "stala" else x.k[1][i]

    # --- funkcje
    def nowa(self, spis, baza, tekst):
        """Ta sama treść to ta sama funkcja."""
        if tekst not in spis:
            zajete = {n for s in (self.def_norm, self.def_fun) for n, _ in s.values()}
            n, i = baza, 2
            while n in zajete: n, i = f"{baza}{i}", i + 1
            spis[tekst] = (n, tekst.replace("@NAZWA@", n))
        return spis[tekst][0]

    def fn_normy(self, x, rek, argumenty):
        """Funkcja normalizująca. Zwraca jej nazwę."""
        rodzaj, eps, s, d = x.k
        dl = {}
        ost = self.roz(x.ks[-1], {n: v for n, v in zip(self.tl.dl, ("N", "M", "L"))})
        przed = {1: [], 2: ["N"], 3: ["GLOWIC", "N"]}[len(x.ks)]
        if ost in przed: przed = ["ILE" if q == ost else q for q in przed]
        t = f"x: [f32; {', '.join(przed + [ost])}]"
        par, wart = [t], []
        e = ""
        i = 1
        if eps:
            if x.a[1].op == "num": e = " + " + liczba(x.a[1].k[0])
            else: par.append("dodatek: [f32; 1]"); e = " + dodatek"
        if rek: par.append(f"n: {self.rekord(rek, dl)}"); ns, nd = "n.skala", "n.dodaj"
        else:
            ns, nd = "skala", "dodaj"
            if s: par.append(f"skala: [f32; {ost}]")
            if d: par.append(f"dodaj: [f32; {ost}]")
        kon = (f" * {ns}" if s else "") + (f" + {nd}" if d else "")
        if rodzaj == "ln": cialo = f"    let r = x - mean(x)\n    return r / sqrt(mean(r * r){e}){kon}"
        else: cialo = f"    return x / sqrt(mean(x * x){e}){kon}"
        return self.nowa(self.def_norm, "normuj", f"fn @NAZWA@({', '.join(par)}) -> {t[3:]} {{\n{cialo}\n}}")

    def fn_blok(self, x, reki, reszta):
        """Funkcja uwaga, uwaga_krzyzowa albo mysl. reki: rekordy wag, reszta: wagi podane osobno."""
        rodzaj, _, ile = x.k
        cialo = self.fun[x.k]
        wej = [e for e in wezly(cialo) if e.op == "wejscie"]
        px = next((e for e in wezly(cialo) if e.op == "zm"), None)
        dl, wolne = {}, ["N", "M", "L"]
        for e in ([px] if px else []) + wej:
            for k in e.ks:
                for n in self.tl.liniowo(k)[1]:
                    if n not in dl: dl[n] = wolne.pop(0)
        if px is None: raise Nie("funkcja bez wejścia")
        par, sc, zaj = [f"x: {self.typ(px.ks, dl)}"], {}, {"x", "p", "p2"}
        naz = {"x@": "x"}
        for i, e in enumerate(wej):
            naz[e.k[0]] = "z" + (str(i + 1) if i else "")
            par.append(f"{naz[e.k[0]]}: {self.typ(e.ks, dl)}"); zaj.add(naz[e.k[0]])
        for i, r in enumerate(reki):
            n = "p" + (str(i + 1) if i else "")
            par.append(f"{n}: {self.rekord(r, dl)}")
            for k, v in r.wewnatrz.items():
                if isinstance(k, tuple): sc[("rek", k[1], "w")] = (f"{n}.{v[0]}", v[1])
                else: sc[k] = f"{n}.{v}"
        nazwy = self.role_wag(cialo, True)
        for y in reszta:
            n0 = n = nazwy.get(y.nr, "waga")
            i = 2
            while n in zaj: n, i = f"{n0}{i}", i + 1
            zaj.add(n); sc[y.nr] = n
            par.append(f"{n}: {self.typ(y.ks, dl, waga=y.nr)}")
        em = Pisanie(self, dl, zaj, naz)
        em.sciezka = sc
        t = em.calosc(cialo)
        w = wezly(cialo)
        op = self.opis_funkcji(rodzaj, cialo, px, w)
        tekst = f"{op}\nfn @NAZWA@({', '.join(par)}) -> {self.typ(cialo.ks, dl)} {{\n" + "".join(f"    {y}\n" for y in em.lets) + f"    return {t}\n}}"
        return self.nowa(self.def_fun, rodzaj, tekst)


    def opis_funkcji(self, rodzaj, cialo, px, w):
        """Zdanie nad funkcją mówi tylko to, co widać w jej treści."""
        wagowe = lambda e: e.op in WAGI or e.op == "transpose" and e.a[0].op in WAGI
        if rodzaj == "mysl":
            miesza = any(e.op == "@" and not wagowe(e.a[1]) or e.op in ("softmax", "wycinek", "wiersz", "split_heads") or e.op == "transpose" and not wagowe(e) for e in w)
            return "# Przelicza dane." if miesza else "# Przelicza każdy wiersz osobno."
        ogolnie = "# Porównuje pytania z kluczami i według wyniku zbiera treść."
        l = self.uwagi_w(cialo)
        if len(l) != 1 or cialo.ks[:-1] != px.ks[:-1]: return ogolnie
        s, m = l[0]
        x = s.a[0]
        while x.op in ("hide_future", "*", "/", "+", "-"): x = x.a[0]
        if x.op != "@": return ogolnie
        q, k, v = ({"x" if e is px else "z" for e in wezly(y) if e.op in ("zm", "wejscie")} for y in (x.a[0], x.a[1], m.a[1]))
        if q == {"x"} and k == v == {"z"}: return "# Każde miejsce zbiera treść z drugiego wejścia."
        if not q == k == v == {"x"}: return ogolnie
        if any(e.op == "hide_future" for e in w): return "# Każde słowo zbiera treść z siebie i ze słów wcześniejszych. Przyszłych nie widzi."
        return "# Każde miejsce zbiera treść ze wszystkich miejsc."


class Pisanie:
    """Zamienia wyrażenia na tekst w jednym miejscu kodu (w sieci albo w jednej funkcji)."""
    def __init__(self, kod, dl, zajete, nazwy):
        self.kod, self.dl, self.zajete, self.nazwy = kod, dl, zajete, nazwy
        self.lets, self.gotowe, self.hint, self.sciezka = [], {}, {}, {}

    def calosc(self, e):
        w = wezly(e)
        ile = {}
        for x in w:
            for y in x.a: ile[y.nr] = ile.get(y.nr, 0) + 1
        self.wiele = {x.nr for x in w if ile.get(x.nr, 0) > 1 and x.op not in LISCIE}
        for s, m in self.kod.uwagi_w(e):
            x = s.a[0]
            while x.op in ("hide_future", "*", "/", "+", "-"): x = x.a[0]
            if x.op != "@": continue
            obierz = lambda y: obierz(y.a[0]) if y.op in ("transpose", "repeat_heads") else y
            for y, n in ((x.a[0], "q"), (obierz(x.a[1]), "k"), (obierz(m.a[1]), "v"), (s, "udzial")):
                if y.op not in LISCIE: self.hint.setdefault(y.nr, n)
        self.korzen = e
        return self.tekst(e)[0]

    def wolna(self, n):
        k, i = n, 2
        while k in self.zajete: k, i = f"{n}{i}", i + 1
        self.zajete.add(k)
        return k

    def tekst(self, e):
        if e.nr in self.gotowe: return self.gotowe[e.nr], 9
        t, p = self.zapis(e)
        if e is not self.korzen and e.op not in LISCIE and (e.nr in self.wiele or e.nr in self.hint or len(t) > SZER):
            n = self.wolna(self.hint.get(e.nr, "r"))
            self.lets.append(f"let {n} = {t}")
            self.gotowe[e.nr] = n
            return n, 9
        return t, p

    def pod(self, e, ile):
        t, p = self.tekst(e)
        return f"({t})" if p < ile else t

    def zapis(self, e):
        o, a, f = e.op, e.a, self.tekst
        if o == "num":
            t = liczba(e.k[0])
            return t, 9 if t[0] != "-" else 2
        if o in WAGI: return self.sciezka[e.nr], 9
        if o in ("wejscie", "zm"): return self.nazwy[e.k[0]], 9
        if o in ("+", "-"): return f"{self.pod(a[0], 1)} {o} {self.pod(a[1], 2)}", 1
        if o in ("*", "/", "@"):
            s = self.dzielnik(e) if o != "@" else None
            if s: return s, 2
            l = self.pod(a[0], 2)
            if a[0].op in ("*", "/", "@", "neg") and a[0].nr not in self.gotowe and ("@" in (o, a[0].op)) and o != a[0].op: l = f"({l})"
            return f"{l} {o} {self.pod(a[1], 3)}", 2
        if o == "neg": return f"-{self.pod(a[0], 3)}", 2
        if o == "wez": return f"{self.pod(a[0], 9)}[{f(a[1])[0]}]", 9
        if o == "wycinek": return f"{self.pod(a[0], 9)}[{self.r0(e.k[0])}:{self.r0(e.k[1])}]", 9
        if o == "wiersz": return f"{self.pod(a[0], 9)}[{self.r0(e.k[0])}]", 9
        if o == "split_heads": return f"split_heads({f(a[0])[0]}, {self.kod.roz(e.k[0], self.dl, True)})", 9
        if o == "repeat_heads":
            c, w = e.k[0][0], self.kod.wart
            return f"repeat_heads({f(a[0])[0]}, {'G / K' if w.get('G', 0) == c * w.get('K', 1) and 'K' in w else c})", 9
        if o == "rotary": return f"rotary({f(a[0])[0]}, {liczba(e.k[0])})", 9
        if o == "norma":
            wagi = a[1 + e.k[1]:]
            rek = next((self.sciezka[k] for k in (("rek", e.nr, "pole"), ("rek", e.nr, "stala"), ("rek", e.nr, "w")) if k in self.sciezka), None)
            arg = [f(a[0])[0]] + ([f(a[1])[0]] if e.k[1] and a[1].op != "num" else []) + ([rek[0]] if rek else [f(y)[0] for y in wagi])
            return f"{self.kod.fn_normy(e, rek and rek[1], arg)}({', '.join(arg)})", 9
        if o == "wolaj":
            reki = [self.sciezka[k] for k in (("rek", e.nr, "pole"), ("rek", e.nr, "stala")) if k in self.sciezka]
            w_rek = {k for _, r in reki for k in self.kod.numery(r)}
            reszta = [y for y in a[e.k[2]:] if y.nr not in w_rek]
            arg = [f(y)[0] for y in a[:e.k[2]]] + [t for t, _ in reki] + [f(y)[0] for y in reszta]
            return f"{self.kod.fn_blok(e, [r for _, r in reki], reszta)}({', '.join(arg)})", 9
        if o in KRZYWE + ("sqrt", "mean", "softmax", "transpose", "join_heads", "hide_future"): return f"{o}({f(a[0])[0]})", 9
        raise Nie(f"nie umiem zapisać działania {o}")

    def r0(self, k): return "0" if set(k) == {0} else self.miejsce(k)

    def miejsce(self, k):
        b, a = self.kod.tl.liniowo(k)
        return self.kod.roz(k, self.dl) if a else str(b)

    def dzielnik(self, e):
        """Liczba, która jest pierwiastkiem z rozmiaru głowicy, wygląda czytelniej jako sqrt."""
        x, y = e.a
        if y.op != "num" or not y.k[0] > 0 or x.op != "@" or len(x.ks) < 2 or x.a[0].op in LISCIE: return None
        c = y.k[0] if e.op == "/" else 1 / y.k[0]
        d = x.a[0].ks[-1]
        if len(set(d)) != 1 or d[0] < 2 or abs(c * c / d[0] - 1) > 1e-6: return None
        w = self.kod.wart
        t = "H" if w.get("H") == d[0] else "D / G" if "D" in w and "G" in w and w["D"] == d[0] * w["G"] else str(d[0])
        return f"{self.pod(x, 3) if self.pod(x, 9) != self.tekst(x)[0] else self.tekst(x)[0]} / sqrt({t})"
