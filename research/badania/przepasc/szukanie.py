"""Ceny, kandydaci, wyjmowanie i zestawy kontrolne z PLAN.md. Nic tu nie uruchamia modelu.

Zestaw to frozenset numerów kawałków zapisanych w INT4*. Parzysty numer to uwaga, nieparzysty to MLP.
"""
from itertools import combinations
from math import comb

import numpy as np

from reguly import CEL_ROB, KONTROLI, TOL

BUDZETY = (5, 10, 15, 25, 50)
MALA = 25
OKNO = 9


def cena(S, wag):
    return sum(wag[i] for i in S)


def miesci(S, wag, procent):
    return 100 * cena(S, wag) <= procent * sum(wag)


def napelnij(kolejnosc, wag, procent):
    out = set()
    for i in kolejnosc:
        if miesci(out | {i}, wag, procent):
            out.add(i)
    return frozenset(out)


def kolejnosc(wartosc, wag):
    """Od największej wartości na wagę; przy remisie mniejszy numer."""
    return sorted(range(len(wag)), key=lambda i: (-wartosc[i] / wag[i], i))


def kandydaci(a, b, wag):
    out = []
    for w in (a, b, np.add(a, b)):
        out += [napelnij(kolejnosc(w, wag), wag, p) for p in BUDZETY]
    n = len(wag) // 2
    out += [frozenset(range(2 * l, 2 * (l + OKNO), 2)) for l in range(n - OKNO + 1)]
    return [s for s in dict.fromkeys(out) if s]


def wybierz(R, wag):
    """R: {zestaw: R najsłabsze}. (zestaw osiągający próg albo None, najlepszy zestaw do 25%)."""
    klucz = lambda s: sorted(s)
    dobre = [s for s in R if R[s] >= CEL_ROB - TOL]
    tani = min(dobre, key=lambda s: (cena(s, wag), -R[s], klucz(s))) if dobre else None
    male = [s for s in R if miesci(s, wag, MALA)]
    return tani, min(male, key=lambda s: (-R[s], cena(s, wag), klucz(s))) if male else None


def wyjmuj(S, wartosc, wag, r):
    """Usuwaj pojedyncze kawałki, dopóki r(zestaw) sięga progu. Powtarzaj, aż przejście nic nie zmieni."""
    kol = kolejnosc(wartosc, wag)[::-1]
    while True:
        przed = S
        for i in kol:
            if i in S and len(S) > 1 and r(S - {i}) >= CEL_ROB - TOL:
                S = S - {i}
        if S == przed:
            return S


def _sklady(k, n):
    """Pary (ile uwag, ile MLP) o cenie k, gdy MLP kosztuje 3 uwagi, i liczba takich zestawów."""
    return [(k - 3 * m, m, comb(n, k - 3 * m) * comb(n, m)) for m in range(n + 1) if 0 <= k - 3 * m <= n]


def _losuj(sklady, S, n, g):
    """Do 20 różnych zestawów innych niż S, każdy możliwy zestaw z tą samą szansą."""
    zloz = lambda a, m: frozenset([2 * int(i) for i in a] + [2 * int(i) + 1 for i in m])
    ile = sum(c for *_, c in sklady)
    if ile - 1 <= KONTROLI:
        wsz = [zloz(a, m) for u, v, _ in sklady for a in combinations(range(n), u) for m in combinations(range(n), v)]
        return [s for s in wsz if s != S]
    out = []
    while len(out) < KONTROLI:
        t = int(g.integers(ile))
        for u, v, c in sklady:
            if t < c:
                break
            t -= c
        s = zloz(g.choice(n, u, replace=False), g.choice(n, v, replace=False))
        if s != S and s not in out:
            out.append(s)
    return out


def kontrole(S, wag, ziarno=42):
    """(ta sama cena, ten sam skład). Osobne ziarna, żeby listy nie zależały od siebie."""
    n, u = len(wag) // 2, wag[0]
    if any(w != (3 * u if i % 2 else u) for i, w in enumerate(wag)):
        raise ValueError("MLP nie kosztuje trzech uwag")
    a, m = sum(i % 2 == 0 for i in S), sum(i % 2 for i in S)
    return (_losuj(_sklady(a + 3 * m, n), S, n, np.random.default_rng(ziarno)),
            _losuj([(a, m, comb(n, a) * comb(n, m))], S, n, np.random.default_rng(ziarno + 1)))


def wedlug_bledu_wag(zysk, S, wag):
    """Kawałki o największym spadku kwadratu błędu wag na bajt, do ceny S. Bez uruchamiania modelu."""
    out, cel = set(), cena(S, wag)
    for i in kolejnosc(zysk, wag):
        if cena(out, wag) + wag[i] <= cel:
            out.add(i)
    return frozenset(out)


def udzial_szesciu(b):
    b = np.asarray(b, float)
    return float(np.sort(b)[-6:].sum() / b.sum()) if b.sum() > 0 else None


def przewidywane(krzywa, blad3, blad4):
    """Oczekiwane a i b, gdyby wszystkie wagi były równie wrażliwe.

    krzywa: pary (błąd wag, błąd modelu); blad3, blad4: kwadrat błędu wag każdego kawałka w INT3* i INT4*.
    """
    x, y = map(np.array, zip(*sorted(krzywa)))
    f, d3, d4 = (lambda v: np.interp(v, x, y)), np.asarray(blad3), np.asarray(blad4)
    if d3.sum() > x[-1] * (1 + 1e-9):
        raise ValueError("błąd wag poza krzywą")
    return f(d3.sum()) - f(d3.sum() - d3 + d4), f(d4.sum() + d3 - d4) - f(d4.sum())
