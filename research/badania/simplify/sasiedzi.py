"""Czy pary podobnych kolumn to sąsiednie piksele obrazka 8×8? simplify nie zna układu pikseli. Użycie: sasiedzi.py PROGRAM.aim …"""
import re
import sys
from pathlib import Path

import numpy as np

import simplify as s
import tasuj


def pary(W, nazwy):
    r = s.roznice({n: [int(v) for v in k] for n, k in zip(nazwy, W.T)}, True)
    nr = lambda n: divmod(int(re.search(r"\[(\d+)\]", n)[1]), 8)
    return [(nr(a), nr(b), z) for a, (b, z) in r.items()]


def sasiednie(p):
    return sum(max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1 for a, b, _ in p)


if __name__ == "__main__":
    piks = [divmod(i, 8) for i in range(64)]
    los = sasiednie([(a, b, 1) for i, a in enumerate(piks) for b in piks[:i]]) / (64 * 63 / 2)
    print(f"losowa para pikseli sąsiaduje (także po skosie) w {los:.1%} przypadków")
    for plik in sys.argv[1:]:
        sumy = [c for c in s.czytaj(Path(plik).read_text(encoding="utf-8")) if isinstance(c, s.Suma)]
        _, nazwy, W = next(tasuj.macierze(sumy))
        p = pary(W, nazwy)
        g = np.random.default_rng(0)
        t = [sasiednie(pary(W[:, g.permutation(W.shape[1])], nazwy)) for _ in range(300)]  # te same kolumny pod losowymi pikselami
        q = [len(pary(tasuj.zamiany(W, g), nazwy)) for _ in range(10)]
        print(f"{Path(plik).name}: {len(p)} par, sąsiednich {sasiednie(p)}, znak minus {sum(z < 0 for *_, z in p)}; "
              f"przy losowym układzie pikseli średnio {np.mean(t):.1f}, najwięcej {max(t)} na 300 prób; "
              f"po przetasowaniu wag par jest średnio {np.mean(q):.0f}")
