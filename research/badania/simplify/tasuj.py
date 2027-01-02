"""Czy wyuczone wagi upraszczają się lepiej niż te same wagi po przetasowaniu? Użycie: tasuj.py PROGRAM.aim ILE

Wynik zależy trochę od kolejności liczb, więc prawdziwe wagi też liczymy ILE razy, za każdym razem w innej kolejności.
Druga kontrola zachowuje zestaw wag w każdym wierszu i w każdej kolumnie, zmienia tylko ich miejsca.
"""
import sys
from pathlib import Path

import numpy as np

import simplify as s

SPOSOBY = "prawdziwe", "przetasowane w warstwie", "przetasowane, te same wiersze i kolumny"


def macierze(sumy):
    """Warstwa 1 czyta bajty x.p[…], warstwa 2 wyniki progów."""
    for wejscie in (True, False):
        grupa = [x for x in sumy if next(iter(x.wagi)).startswith("x.p[") == wejscie]
        nazwy = sorted({n for x in grupa for n in x.wagi})
        yield grupa, nazwy, np.array([[x.wagi.get(n, 0) for n in nazwy] for x in grupa])


def zamiany(W, g, prob=60000):
    """Zamień [[a, b], [b, a]] na [[b, a], [a, b]]: wiersze i kolumny zachowują swoje wagi."""
    W = W.copy()
    for r, q, k, l in zip(*g.integers(0, W.shape[0], (2, prob)), *g.integers(0, W.shape[1], (2, prob))):
        a, b = W[r, k], W[r, l]
        if a != b and W[q, l] == a and W[q, k] == b:
            W[r, k], W[r, l], W[q, k], W[q, l] = b, a, a, b
    return W


def dzialan(sumy, g, sposob):
    nowe = []
    for grupa, nazwy, W in macierze(sumy):
        if sposob == SPOSOBY[1]:
            W = g.permutation(W.ravel()).reshape(W.shape)
        elif sposob == SPOSOBY[2]:
            W = zamiany(W, g)
        kolejnosc = g.permutation(len(nazwy))
        nowe += [s.Suma(x.nazwa, {nazwy[k]: int(w[k]) for k in kolejnosc if w[k]}, x.stala, x.owoc) for x, w in zip(grupa, W)]
    zr = s.zrodla(nowe)
    return [min(sum(s.policz("\nframe x\n" + s.zapisz(nowe, s.uprosc(nowe, osz, odejmuj, z_roznicami=kol), zr)))
                for osz in (True, False) for odejmuj in (True, False)) for kol in (False, True)]


if __name__ == "__main__":
    sumy = [c for c in s.czytaj(Path(sys.argv[1]).read_text(encoding="utf-8")) if isinstance(c, s.Suma)]
    print(Path(sys.argv[1]).name, "| działań wprost i z poprawkami kolumn: średnia (najmniej, najwięcej)")
    for sposob in SPOSOBY:
        d = np.array([dzialan(sumy, np.random.default_rng(z), sposob) for z in range(int(sys.argv[2]))])
        print(f"  {sposob}: " + "; ".join(f"{k.mean():.0f} ({k.min()}, {k.max()})" for k in d.T))
