"""Mały sztuczny model i teksty, w których z góry wiadomo, co powinno wyjść."""
from pathlib import Path
import sys
import types

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import model as M


def model(slownik, sila=0.3, d=24):
    g = np.random.default_rng(9)
    m = types.SimpleNamespace(E=(g.standard_normal((slownik, d)) * sila).astype("f"), norm=np.ones(d, "f"), W=None, A=g.standard_normal((d, d)).astype("f"))
    return m


def przebieg(m, W, ids):
    """Zamiast prawdziwego modelu: zależy tylko od bieżącego i poprzedniego tokenu."""
    x = m.E[ids]
    return np.tanh(x @ m.A + np.concatenate([x[:, :1] * 0, x[:, :-1]], 1)).astype("f") + 0.01


M.run = przebieg


class Tok:
    """Tekst to liczby rozdzielone spacjami."""
    def encode(self, s, add_special_tokens=False):
        return types.SimpleNamespace(ids=[int(w) for w in s.split()])


def tekst(g, rodzaj, slownik, n):
    y = list(g.integers(1, slownik, 20))
    while len(y) < n:
        if rodzaj == "kopie" and g.random() < 0.5:
            a = g.integers(0, len(y) - 8)
            y += y[a:a + 8]
        elif rodzaj == "worek" and g.random() < 0.7:
            y.append(y[-int(g.integers(1, 40)) if len(y) > 40 else 0])
        else:
            y.append(int(g.integers(1, slownik)))
    return " ".join(map(str, y[:n]))


def wiersze(rodzaj, slownik, n, ile, role=("lambda",), zrodla=("a", "b"), ziarno=0):
    g = np.random.default_rng(ziarno)
    return [{"id": f"{r}-{z}-{i}", "zrodlo": z, "rola": r, "tekst": tekst(g, rodzaj, slownik, n)} for r in role for z in zrodla for i in range(ile)]
