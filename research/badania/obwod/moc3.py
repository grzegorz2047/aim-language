"""Cztery wersje warunku „TAK” na tych samych danych co moc2.py (bez zmian w moc2.py). Dane wymyślone.

v2: iloczyn_S > 0, D−E > 0. A (Antigravity, #2869): iloczyn_S/D i (D−E)/D ≥ 0,15.
Z: część zgodna z d ma sama nieść 15% energii: iloczyn_S/D i iloczyn_N/D ≥ √0,15, gdzie iloczyn_N = (D+N−E)/2, oraz D−E > 0.
F (Codex, #2870): (2·iloczyn_S − S)/D ≥ 0,15 i (D−E)/D ≥ 0,15, czyli o ile maleje odległość od B i od A.
"""
import sys
import numpy as np
from moc2 import TYPY, SAB, PROG, PRZYPADKI, los
C = .15 ** .5
DODATKOWE = {"#2869: ślad i szum w bok": (.10, .05, .20, .30, .20), "a=b=0,20 i szum w bok": (.10, .20, .20, .30, .15),
             "a=b=0,30 i szum w bok": (.10, .30, .30, .30, .20), "część zgodna na progu": (.10, C, C, .05, .05),
             "#2870: samo M oddala od B": (.10, .16, .50, 1, .10), "F na progu": (.10, .5, .5, .75 - SAB ** 2 - .15, .05)}


def decyzje(g, x, B):
    u, v, D, S, N, iS, DE = x
    W = np.concatenate([g.multinomial(n, np.full(n, 1 / n), B) for n in TYPY], 1) / sum(TYPY)
    m = lambda y: W @ y
    q = lambda y: np.quantile(y, (.025, .975))
    d = m(D); s, n, i, e, j = (q(m(y) / d) for y in (S, N, iS, DE, (N + DE) / 2)); f = q(m(2 * iS - S) / d); V = q(d / (m(v) - (m(u) ** 2).sum(1)))
    wspolne = V[0] >= .05 and min(s[0], n[0]) >= .15
    return wspolne and i[0] > 0 and e[0] > 0, wspolne and min(i[0], e[0]) >= .15, wspolne and min(i[0], j[0]) >= C and e[0] > 0, wspolne and min(f[0], e[0]) >= .15


if __name__ == "__main__":
    cv = float(sys.argv[1]); R, B = 400, 1000
    print(f"Rozrzut dokumentów CV {cv}, {R} prób po {B} losowań. Ile razy TAK:   v2    A     Z     F")
    for nazwa, (dv, a, b, p, r) in {**PRZYPADKI, **DODATKOWE}.items():
        g = np.random.default_rng(2859)
        t = np.array([decyzje(g, los(g, dv, a, b, p, r, cv, SAB), B) for _ in range(R)]).sum(0)
        print(f"  {nazwa:27} zgodna część S {a * a:.3f} N {b * b:.3f}   {t[0]:4} {t[1]:5} {t[2]:5} {t[3]:5}", flush=True)
