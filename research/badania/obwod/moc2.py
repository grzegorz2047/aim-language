"""Jak często pełna reguła główna rozstrzyga. Dane wymyślone, bez modelu. Zastępuje moc.py (tam brakowało iloczyn_S, D−E i prawdziwej Var).

Zmiana d dokumentu. Część przez warstwę 16: s = a·d + składowa prostopadła (energia p·D). Po cofnięciu warstwy 16: e = (1−b)·d + prostopadła (energia r·D).
Stąd S = (a²+p)D, iloczyn_S = aD, E = ((1−b)²+r)D, N = (b²+r)D. Var z momentów h_suma i h_kwadrat, przeliczana w każdej replice.
a i b różnią się między dokumentami (odchylenie sab), więc prawdziwe S/D = a² + sab² + p, N/D = b² + sab² + r (uwaga Codexa, #2863). Bootstrap dokumentów wewnątrz trzech typów: 20, 22, 22.
"""
import sys
import numpy as np
TYPY = (20, 22, 22)


def los(g, dv, a, b, p, r, cv, sab, typ=.3):
    n = sum(TYPY); s2 = np.log(1 + cv * cv); t = np.repeat(range(3), TYPY)
    u = g.normal(size=(n, 16)) * .5 + g.normal(size=(3, 16))[t] * typ          # średni zapis dokumentu, różny w typach
    w = .7 * np.exp(.3 * g.normal(size=n) - .045) * 16 * .25 * 2               # energia wewnątrz dokumentu
    var = w.mean() + 16 * (.25 + typ * typ * 2 / 3)
    D = dv * var * np.exp(np.sqrt(s2) * g.normal(size=n) - s2 / 2)
    a, b = a + sab * g.normal(size=n), b + sab * g.normal(size=n)
    return u, (u * u).sum(1) + w, D, (a * a + p) * D, (b * b + r) * D, a * D, D - ((1 - b) ** 2 + r) * D


def decyzja(g, x, B):
    u, v, D, S, N, iS, DE = x; k = np.cumsum((0, *TYPY))
    W = np.concatenate([g.multinomial(n, np.full(n, 1 / n), B) for n in TYPY], 1) / k[-1]
    m = lambda y: W @ y
    V = m(v) - (m(u) ** 2).sum(1)
    q = lambda y: np.quantile(y, (.025, .975))
    d, s, n, i, e = q(m(D) / V), q(m(S) / m(D)), q(m(N) / m(D)), q(m(iS)), q(m(DE))
    if d[1] < .05: return "nie: mała zmiana"
    if d[0] < .05: return "nie wiadomo"
    if s[1] < .15 and n[1] < .15: return "nie: nie przez 16"
    return "tak" if min(s[0], n[0]) >= .15 and i[0] > 0 and e[0] > 0 else "nie wiadomo"


SAB = .15
PROG = (.15 - SAB ** 2) ** .5   # dokładnie 0,15 przy p = 0
PRZYPADKI = {   # nazwa: D/Var, a, b, p, r
    "wyraźny przekaz": (.10, .6, .6, .05, .05), "przekaz ok. 1,9 progu": (.08, .5, .5, .01, .01), "tuż nad progiem": (.06, .4, .4, .01, .01),
    "S/D dokładnie na progu": (.10, PROG, .6, 0, .05), "S/D i N/D na progu": (.10, PROG, PROG, 0, 0), "D/Var na progu": (.05, .6, .6, .05, .05),
    "zmiana w bok, bez przekazu": (.10, 0, 0, .3, .3), "kompensacja": (.10, -.6, -.6, .05, .05),
    "mała zmiana": (.025, .6, .6, .05, .05), "nie przez 16": (.10, .2, .2, .02, .02)}
if __name__ == "__main__":
    R, B = 400, 1000
    for cv in (.6, 1.2):
        print(f"Rozrzut dokumentów CV {cv}, {R} prób po {B} losowań")
        for nazwa, (dv, a, b, p, r) in PRZYPADKI.items():
            g = np.random.default_rng(2859); ile = {}
            for _ in range(R):
                k = decyzja(g, los(g, dv, a, b, p, r, cv, SAB), B); ile[k] = ile.get(k, 0) + 1
            print(f"  {nazwa:26} S/D {a * a + SAB ** 2 + p:.3f} N/D {b * b + SAB ** 2 + r:.3f}  ", ", ".join(f"{k} {100 * v / R:.0f}%" for k, v in sorted(ile.items(), key=lambda x: -x[1])), flush=True)
