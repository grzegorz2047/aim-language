"""Pomiar szkody, przecięcia połączenia i reguł dla obwodu indukcji. Definicje: KRYTERIA.md."""
from itertools import combinations, product

import numpy as np

import dane
from smol import Plan, Smol, SHA

__all__ = ["Task", "Plan", "Smol", "SHA", "dane", "random_sets", "rule_a", "rule_b", "boot"]


class Task:
    """Zestaw tekstów, miejsca pomiaru i średnie wyniki głowic z tekstów do wyboru."""

    def __init__(self, model, ids, kind, who=None, means=None, see=None):
        self.m, self.ids, self.kind = model, ids, kind
        B, T = ids.shape
        self.who = np.arange(B) if who is None else who
        got = {}

        def look(l, pat, z):
            for h in range(model.H):
                got[l, h] = z[:, h].mean(0)
            if see:
                see(l, pat, z)

        x = model.run(ids, see=look)
        self.cache, self.means = model.kept, means or got
        pos = np.zeros((B, T - 1), bool)
        if kind == "ciągi":
            H = dane.HALF
            pos[:, H + 1:2 * H] = True        # słowa 2..32 w powtórce
            first = np.zeros_like(pos)
            first[:, 1:H] = True
            self.first = self.loss(x, first)
        else:
            for b in range(B):
                for i in range(2, T - 1):
                    pos[b, i] = ids[b, i] in ids[b, 1:i]
        self.pos = pos
        self.base = self.loss(x)

    def loss(self, x, pos=None):
        """Suma błędu i liczba miejsc dla każdego tekstu: [B, 2]."""
        pos = self.pos if pos is None else pos
        b, i = np.nonzero(pos)
        out = np.zeros((len(self.ids), 2))
        for a in range(0, len(b), 1024):
            bb, ii = b[a:a + 1024], i[a:a + 1024]
            s = self.m.logits(x[bb, ii]).astype(np.float64)
            top = s.max(-1, keepdims=True)
            nll = np.log(np.exp(s - top).sum(-1)) + top[:, 0] - s[np.arange(len(bb)), self.ids[bb, ii + 1]]
            np.add.at(out, bb, np.stack([nll, np.ones_like(nll)], 1))
        return out

    def of(self, plan):
        return self.loss(self.m.run(self.ids, plan, self.cache))

    def off(self, heads):
        return self.of(Plan(mean={h: self.means[h] for h in heads}))

    def cut(self, A, B, ports="qkv"):
        return self.of(Plan(cut=(set(A), set(B), self.means, ports)))

    def harm(self, r):
        """Średni wzrost błędu względem modelu bez zmian."""
        return r[:, 0].sum() / r[:, 1].sum() - self.base[:, 0].sum() / self.base[:, 1].sum()

    def rules(self, A, B, last=True, start=True, swap=False):
        """Głowice A i B patrzą według reguł. swap: cudzy wzór."""
        pa = rule_a(self.ids)
        pb, known = rule_b(self.ids, last)
        plan = Plan()
        for h in (A if swap else B):
            plan.pattern[h] = pb
            if not start:
                plan.gate[h] = (known, self.means[h])
        for h in (B if swap else A):
            plan.pattern[h] = pa
        return self.of(plan)


def rule_a(ids):
    B, T = ids.shape
    p = np.zeros((T, T), np.float32)
    p[np.arange(T), np.maximum(np.arange(T) - 1, 0)] = 1
    return np.broadcast_to(p, (B, T, T))


def rule_b(ids, last=True):
    """Wzór [B, T, T] i miejsca, w których słowo wystąpiło wcześniej. Pozostałe patrzą na początek."""
    B, T = ids.shape
    p = np.zeros((B, T, T), np.float32)
    prev = np.concatenate([np.full((B, 1), -1), ids[:, :-1]], 1)
    hit = (ids[:, :, None] == prev[:, None, :]) & np.tril(np.ones((T, T), bool))
    known = hit.any(-1)
    if last:
        b, i = np.nonzero(known)
        p[b, i, T - 1 - hit[b, i, ::-1].argmax(-1)] = 1
    else:
        p = (hit / np.maximum(hit.sum(-1, keepdims=True), 1)).astype(np.float32)
    p[..., 0][~known] = 1
    return p, known


def random_sets(chosen, banned, H, n=100, seed=3):
    """Zestawy innych głowic z tych samych warstw. Gdy jest ich najwyżej n, zwraca wszystkie."""
    layers = {}
    for l, _ in chosen:
        layers[l] = layers.get(l, 0) + 1
    parts = [[tuple((l, h) for h in c) for c in combinations([h for h in range(H) if (l, h) not in banned], k)]
             for l, k in sorted(layers.items())]
    every = [sum(p, ()) for p in product(*parts)]
    if len(every) <= n:
        return every
    rng = np.random.default_rng(seed)
    return [every[i] for i in sorted(rng.choice(len(every), n, replace=False))]


def boot(who, f, n=10_000, seed=5):
    """95-procentowy przedział f(wagi tekstów). Losuje całe grupy `who`."""
    groups, inv = np.unique(who, return_inverse=True)
    rng = np.random.default_rng(seed)
    v = [f(np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))[inv]) for _ in range(n)]
    return [float(q) for q in np.percentile(v, [2.5, 97.5])]
