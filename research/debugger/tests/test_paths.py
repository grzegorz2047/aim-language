"""Drogi sygnału: porównanie z osobnym, wolnym rachunkiem słowo po słowie, celowe błędy, dopełnienie, braki pomiaru i polecenie."""

from contextlib import redirect_stderr, redirect_stdout
import io
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tracemalloc
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netdbg import paths, runner, synthetic
from netdbg.ab import Side, compare
from netdbg.model import Config, Model, Piece
from netdbg.paths import Paths
from netdbg.runner import Runner, parse_edit

MAIN = Path(__file__).resolve().parents[1] / "__main__.py"
CFG = Config(layers=5, heads=6, groups=3, head=6, width=24, neurons=20, vocab=40, eps=1e-5, theta=1e4)


def network(seed=0):
    """Losowa sieć z normami innymi niż 1, z liczbą głowic inną niż grup K i V, bez tokenizera."""
    c, rng = CFG, np.random.default_rng(seed)
    w = {"model.embed_tokens.weight": rng.standard_normal((c.vocab, c.width)), "model.norm.weight": np.ones(c.width)}
    for l in range(c.layers):
        for name, shape in (("self_attn.q_proj", (36, 24)), ("self_attn.k_proj", (18, 24)), ("self_attn.v_proj", (18, 24)), ("self_attn.o_proj", (24, 36)),
                            ("mlp.gate_proj", (20, 24)), ("mlp.up_proj", (20, 24)), ("mlp.down_proj", (24, 20))):
            w[f"model.layers.{l}.{name}.weight"] = 0.3 * rng.standard_normal(shape)
        for name in ("input_layernorm", "post_attention_layernorm"):
            w[f"model.layers.{l}.{name}.weight"] = rng.uniform(0.5, 1.5, c.width)
    return Model(c, {k: np.ascontiguousarray(v, np.float32) for k, v in w.items()}, None, "losowa")


M = network()
RNG = np.random.default_rng(5)
ROWS = [RNG.integers(0, CFG.vocab, n).tolist() for n in (7, 4, 2, 3, 9, 7)]   # Trzeci jest za krótki.
DONORS = [RNG.integers(0, CFG.vocab, len(r)).tolist() for r in ROWS]
FIT = [RNG.integers(0, CFG.vocab, n).tolist() for n in (1, 2, 5, 8, 5)]
SOURCES, READER = ("L1.H1", "L1.H4"), "L3.H3"
CONSTANTS = {p: RNG.standard_normal(CFG.head).tolist() for p in SOURCES[::-1]}
GROUPS = {"źródła": ["L1.uwaga"], "mlp": ["L1.MLP", "L2.MLP"], "dwie": ["L2.H0", "L2.H5"], "reszta": ["L2.H1+L2.H2", "L2.H3", "L2.H4"]}
CHANNELS = ("L2.H5", "L2.H0+L2.H3", "L2.uwaga", "L2.V1", "L2.V0+L2.V1")
EXTRA = {"zero": {}, "srednia": {"fit_rows": FIT}, "dawca": {"donors": DONORS}, "stala": {"constants": CONSTANTS}}


class Slow:
    """Ten sam rachunek innym zapisem: jeden tekst, jedna głowica i jedno słowo naraz, RoPE z tablic FP32 jako mnożenie liczb zespolonych."""

    def __init__(self, model):
        self.m, self.c = model, model.cfg

    def w(self, l, name):
        return np.array(getattr(self.m.layers[l], name), float)

    def norm(self, x, n):
        return np.array([row / np.sqrt(sum(v * v for v in row) / len(row) + self.c.eps) for row in x]) * n

    def part(self, l, kind, h, x):
        n, h = self.c.head, h if kind == "q" else h // (self.c.heads // self.c.groups)
        return self.norm(x, self.w(l, "n1")) @ self.w(l, kind)[h * n:(h + 1) * n].T

    def rope(self, x):
        half = self.c.head // 2
        angle = np.float32(range(len(x)))[:, None] * np.float32([np.float32(1) / np.float32(self.c.theta) ** np.float32(2 * i / self.c.head) for i in range(half)])
        y = (x[:, :half] + 1j * x[:, half:]) * (np.cos(angle).astype(float) + 1j * np.sin(angle).astype(float))
        return np.concatenate([y.real, y.imag], 1)

    def head(self, l, h, xq, xk, xv):
        q0, k, v = self.part(l, "q", h, xq), self.rope(self.part(l, "k", h, xk)), self.part(l, "v", h, xv)
        q, T = self.rope(q0), len(xq)
        scores, a = np.full((T, T), -np.inf), np.zeros((T, T))
        for i in range(T):
            for j in range(i + 1):
                scores[i, j] = np.dot(q[i], k[j]) / self.c.head ** 0.5
            e = np.exp(scores[i, :i + 1] - scores[i, :i + 1].max())
            a[i, :i + 1] = e / e.sum()
        z = np.array([sum(a[i, j] * v[j] for j in range(i + 1)) for i in range(T)])
        return {"q0": q0, "q": q, "scores": scores, "attention": a, "z": z, "h": self.out(l, h, z)}

    def out(self, l, h, z):
        return z @ self.w(l, "o")[:, h * self.c.head:(h + 1) * self.c.head].T

    def mlp(self, l, x):
        y = self.norm(x, self.w(l, "n2"))
        g = y @ self.w(l, "gate").T
        return (g / (1 + np.exp(-g)) * (y @ self.w(l, "up").T)) @ self.w(l, "down").T

    def sources(self, row, names=SOURCES):
        x = Runner(self.m).run(row).resid[1].astype(float)
        return x, {p: self.head(1, int(p[-1]), x, x, x)["z"] for p in names}

    def replacement(self, method, n):
        row = ROWS[n]
        if method == "zero":
            return {p: np.zeros((len(row), self.c.head)) for p in SOURCES}
        if method == "stala":
            return {p: np.array([CONSTANTS[p]] * len(row)) for p in SOURCES}
        if method == "dawca":
            return self.sources(DONORS[n])[1]
        outs = [self.sources(r)[1] for r in FIT]
        means = {p: [np.mean([np.mean(z[p][i:None if i == 2 else i + 1], 0) for z in outs if len(z[p]) > i], 0) for i in range(3)] for p in SOURCES}
        return {p: np.array([means[p][min(i, 2)] for i in range(len(row))]) for p in SOURCES}

    def masks(self, x, new, names):
        """Osobny przebieg dla każdego podzbioru źródeł i różnice mieszane wypisane wprost ze wzoru."""
        seen = []
        for m in range(2 ** len(names)):
            y = x
            for l in (1, 2):
                z = y.copy()
                for h in range(self.c.heads):
                    name = f"L{l}.H{h}"
                    z = z + (self.out(l, h, new[name]) if l == 1 and name in names and m & 2 ** names.index(name) else self.head(l, h, y, y, y)["h"])
                y = z + self.mlp(l, z)
            seen.append(y)
        seen = [(self.head(3, 3, y, seen[0], seen[0]), self.head(3, 3, y, y, y)) for y in seen]   # Maska 0 to A.
        arrays = {k: np.array([[way[k] for way in pair] for pair in seen]) for k in ("h", "q")}

        def square(y):
            return float(np.mean([np.dot(v, v) for v in y[2:]]))

        def terms(heads):
            """Maski wchodzące do różnicy mieszanej i ich znaki."""
            return [(sum(2 ** i for i in some), (-1) ** (len(heads) - k)) for k in range(len(heads) + 1) for some in combinations(heads, k)]

        def both(f):
            return {"Q": f(0), "pelna": f(1)}
        several = [c for k in (2, 3) for c in combinations(range(len(names)), k)]
        return arrays, {
            "masks": [{"mask": m, "sources": [p for i, p in enumerate(names) if m & 2 ** i],
                       **{k: {"D": both(lambda w: square(y[m, w] - y[0, w]))} for k, y in arrays.items()}} for m in range(len(seen))],
            "interactions": [{"sources": [names[i] for i in c], **{k: {
                "wektory": both(lambda w: square(sum(sign * y[m, w] for m, sign in terms(c)))),
                "energia": both(lambda w: sum(sign * square(y[m, w]) for m, sign in terms(c)))} for k, y in arrays.items()}} for c in several]}

    def text(self, method, n):
        """Wszystkie widoki i miary jednego tekstu."""
        x, _ = self.sources(ROWS[n])
        new, a, b, parts, channels = self.replacement(method, n), x, x, {}, {}
        for l in (1, 2):
            za, zb, A, B = [], [], a.copy(), b.copy()
            for h in range(self.c.heads):
                name = f"L{l}.H{h}"
                za.append(self.head(l, h, a, a, a)["z"])
                zb.append(new.get(name, za[-1]) if l == 1 else self.head(l, h, b, b, b)["z"])
                if l == 2 or name in new:
                    parts[name] = self.out(l, h, zb[-1]) - self.out(l, h, za[-1])
                if l == 2:
                    channels[name] = [self.head(l, h, *xs)["h"] - self.out(l, h, za[-1]) for xs in ((a, a, b), (b, b, a), (b, b, b))]
                A, B = A + self.out(l, h, za[-1]), B + self.out(l, h, zb[-1])
            parts[f"L{l}.MLP"] = self.mlp(l, B) - self.mlp(l, A)
            a, b = A + self.mlp(l, A), B + self.mlp(l, B)
        groups = {"źródła": SOURCES, "mlp": ("L1.MLP", "L2.MLP"), "dwie": ("L2.H0", "L2.H5"), "reszta": ("L2.H1", "L2.H2", "L2.H3", "L2.H4")}
        change = {g: sum(parts[p] for p in group) for g, group in groups.items()}
        views = {U: self.head(3, 3, a + sum((change[g] for g in U), 0 * a), a, a) for k in range(5) for U in combinations(groups, k)}
        full, none, every = self.head(3, 3, b, b, b), views[()], views[tuple(groups)]
        words = range(2, len(x))

        def mean(y):
            return float(np.mean([np.dot(y[i], y[i]) for i in words]))

        def product(y, z):
            return float(np.mean([np.dot(y[i], z[i]) for i in words]))

        def cos(y, z):
            return float(sum(np.dot(y[i], z[i]) for i in words) / (sum(np.dot(y[i], y[i]) for i in words) * sum(np.dot(z[i], z[i]) for i in words)) ** 0.5)
        out = {key: {"D": mean(every[key] - none[key]), "S": {g: mean(views[g,][key] - none[key]) for g in groups},
                     "N": {g: mean(every[key] - views[tuple(x for x in groups if x != g)][key]) for g in groups},
                     "E": {g: mean(views[tuple(x for x in groups if x != g)][key] - none[key]) for g in groups},
                     "iloczyn_S": {g: product(views[g,][key] - none[key], every[key] - none[key]) for g in groups},
                     "iloczyn_ME": {g: product(views[g,][key] - none[key], views[tuple(x for x in groups if x != g)][key] - none[key]) for g in groups}} for key in ("h", "q")}
        out["h"] |= {"pelna": mean(full["h"] - none["h"]), "cos": {g: cos(views[g,]["h"] - none["h"], every["h"] - none["h"]) for g in groups}}
        out["n"] = out["words"] = len(words)
        out["h_suma"], out["h_kwadrat"] = [float(v) for v in sum(none["h"][i] for i in words)], float(sum(np.dot(none["h"][i], none["h"][i]) for i in words))
        masks, out["maski"] = self.masks(x, new, SOURCES)
        out["channels"], own = {}, {}
        for name, heads in (("L2.H5", (5,)), ("L2.H0+L2.H3", (0, 3)), ("L2.uwaga", range(6)), ("L2.V1", (2, 3)), ("L2.V0+L2.V1", range(4))):
            v, qk, whole = (sum(channels[f"L2.H{h}"][k] for h in heads) for k in range(3))
            ways = {"v": v, "qk": qk, "whole": whole}
            look = {k: self.head(3, 3, a + y, a, a) for k, y in ways.items()}
            own[name] = {**ways, "views": look}
            out["channels"][name] = {"size": {**{k: mean(y) for k, y in ways.items()}, "rest": mean(whole - v - qk)},
                                     "S": {k: mean(y["h"] - none["h"]) for k, y in look.items()}, "q_S": {k: mean(y["q"] - none["q"]) for k, y in look.items()},
                                     "cos": {k: cos(y["h"] - none["h"], every["h"] - none["h"]) for k, y in look.items()}}
        return {"start": x, "before": a, "after": b, "parts": parts, "changes": change, "views": views, "full": full, "channels": own, "masks": masks, "measures": out}


SLOW = {method: {n: Slow(M).text(method, n) for n in (0, 1, 3, 4, 5)} for method in EXTRA}


def flat(x, name=""):
    x = dict(enumerate(x)) if isinstance(x, (list, tuple)) else x
    return {k: v for key, value in x.items() for k, v in flat(value, f"{name}/{key}").items()} if isinstance(x, dict) else {name: x}


def far(got, want):
    """Największa względna różnica. Inny zestaw liczb albo brak liczby to nieskończoność."""
    got, want = flat(got), flat(want)
    if got.keys() != want.keys() or None in got.values():
        return np.inf
    return max(float(got[k] != want[k]) if isinstance(want[k], str) or want[k] == 0 else abs(got[k] - want[k]) / abs(want[k]) for k in want)


def broken(module, *changes):
    """Ten sam moduł z celowym błędem: pary dobry zapis, zepsuty zapis."""
    source = Path(module.__file__).read_text("utf-8")
    for good, bad in changes:
        assert source.count(good) == 1, (source.count(good), good)
        source = source.replace(good, bad)
    result = types.ModuleType("netdbg.zepsuty")
    result.__file__, result.__package__ = module.__file__, "netdbg"
    sys.modules[result.__name__] = result   # dataclass szuka tu modułu.
    exec(compile(source, "zepsuty " + Path(module.__file__).name, "exec"), result.__dict__)
    return result


def measured(module, method):
    """Największa różnica między wynikiem run a wolnym rachunkiem i odpowiedź kontroli."""
    r = module.Paths(M).run(ROWS, SOURCES, READER, method, GROUPS, channels=CHANNELS, **EXTRA[method])
    return max(far({k: r["texts"][n][k] for k in SLOW[method][n]["measures"]}, SLOW[method][n]["measures"]) for n in SLOW[method]), r["checks"]["ok"]


MISTAKES = [   # Opis, sposób zastąpienia, dobry zapis, zepsuty zapis.
    ("K z B", "zero", "self._look(job, states, ka, va)", "self._look(job, states, keys(b)[0], va)"),
    ("V z B", "zero", "self._look(job, states, ka, va)", "self._look(job, states, ka, keys(b)[1])"),
    ("skala normy z A w widoku", "zero", 'e.project(l, "q", x[:, u], [r])', 'e.project(l, "q", x[:, u], [r], scale(x[:, 0], self.cfg.eps))'),
    ("średnia dla słowa 0 wszędzie", "srednia", "np.minimum(np.arange(length), 2)", "np.zeros(length, int)"),
    ("słowo 1 bez osobnej średniej", "srednia", "np.minimum(np.arange(length), 2)", "np.arange(length).clip(0, 1) * 2"),
    ("średnia ważona słowami, a nie tekstami", "srednia", "total[k] += part.mean(1)\n                    count[k] += 1\n", "total[k] += part.sum(1)\n                    count[k] += part.shape[1]\n"),
    ("zamieniony dawca", "dawca", "self._sources(job, job.donors[n])", "self._sources(job, job.donors[{0: 5, 5: 0}.get(n, n)])"),
    ("dawca to ten sam tekst w innej kolejności", "dawca", "self._sources(job, job.donors[n])", "self._sources(job, job.donors[n][::-1])"),
    ("słowa 0 i 1 w mierze", "zero", "measured[:, :FIRST] = False", "pass"),
    ("dopełnienie w mierze", "zero", 'measured = r["real"].copy()', 'measured = np.ones_like(r["real"])'),
    ("dopełnienie w średniej", "srednia", "z = self._sources(job, r)[1]", "z = self._sources(job, r + [0] * (8 - len(r)))[1]"),
    ("zmiana MLP warstwy źródeł pominięta", "zero", 'parts[str(Piece("MLP", l))] = fb - fa', 'parts[str(Piece("MLP", l))] = (fb - fa) * (l > s)'),
    ("zła grupa K i V", "zero", "[self.m.group(h) for h in heads]", "[h % self.cfg.groups for h in heads]"),
    ("N policzone jak S", "zero", "size(whole - x[:, without])", "size(alone)"),
    ("RoPE pominięte", "zero", "return rotate(x, *(table", "return x\n        return rotate(x, *(table"),
    ("RoPE przesunięte tylko w Q", "zero", "q = e.turn(q0)", "q = e.turn(np.concatenate([q0[..., :1, :], q0], -2))[..., 1:, :]"),
    ("zastąpiona zła głowica", "stala", "zb[:, job.heads] = new", "zb[:, job.heads[::-1]] = new"),
    ("stałe w złej kolejności", "stala", "constants = [given[p] for p in sources]", "constants = list(given.values())"),
    ("kanał V i kanał Q z K zamienione", "zero", '"v": by_v, "qk": by_qk', '"v": by_qk, "qk": by_v'),
    ("dalsze słowa widoczne", "zero", "scores[..., ~np.tri(scores.shape[-1], dtype=bool)] = -np.inf", "pass"),
    ("RoPE z tablic FP64", "zero", "rotate(x, *(table.astype(np.float64) for table in rope(self.cfg, x.shape[-2])))",
     "rotate(x, *(f(np.tile(np.arange(x.shape[-2])[:, None] * self.cfg.theta ** (-np.arange(0, self.cfg.head, 2) / self.cfg.head), 2)) for f in (np.cos, np.sin)))"),
    ("kanał razem z inną częścią grupy", "zero", "self._look(job, a[:, None] + np.stack([c", "self._look(job, states[:, [2]] + np.stack([c"),
    ("grupy V0 i V1 zamienione", "zero", "self.m.group(p.index)) ==", "[1, 0, 2][self.m.group(p.index)]) =="),
    ("zła oś wag Q", "zero", ".reshape(-1, self.cfg.head, self.cfg.width)", ".reshape(self.cfg.head, -1, self.cfg.width).swapaxes(0, 1)"),
    ("zła oś wag O", "zero", "reshape(self.cfg.width, self.cfg.heads, -1).transpose(1, 2, 0)", "reshape(self.cfg.width, -1, self.cfg.heads).transpose(2, 1, 0)"),
    ("stan po MLP zamiast wejścia uwagi", "zero", "x = self._start(row, s)", "x = self._start(row, s + 1)"),
    ("przeciwny znak składnika", "zero", "states[:, has[:, g]] += parts", "states[:, has[:, g]] -= parts"),
    ("E policzone jak N", "zero", '"E": size(rest)', '"E": size(whole - x[:, without])'),
    ("iloczyn_ME policzony jak iloczyn_S", "zero", '"iloczyn_ME": mean(alone, rest)', '"iloczyn_ME": mean(alone, whole - none)'),
    ("zamienione bity masek", "zero", "if m >> i & 1:\n                        z[", "if m >> (S - 1 - i) & 1:\n                        z["),
    ("energia podana jako interakcja wektorów", "zero", '"wektory": size(mixed(y))', '"wektory": mixed(size(y))'),
    ("interakcja wektorów podana jako energia", "zero", '"energia": mixed(size(y))', '"energia": size(mixed(y))'),
    ("warianty masek zamienione", "zero", "((ka, va), kv)", "(kv, (ka, va))"),
    ("h_suma razem ze słowami 0 i 1", "zero", "np.where(measured[..., None], base, 0)", 'np.where(r["real"][..., None], base, 0)'),
]
CONTROLLED = {"skala normy z A w widoku", "zmiana MLP warstwy źródeł pominięta", "N policzone jak S", "zła oś wag O", "przeciwny znak składnika", "iloczyn_ME policzony jak iloczyn_S"}   # Te łapie też sama kontrola.


class ReferenceTest(unittest.TestCase):
    def test_measures_match_the_slow_program(self):
        for method in EXTRA:
            gap, ok = measured(paths, method)
            self.assertLess(gap, 1e-9, method)
            self.assertTrue(ok)

    def test_raw_arrays_match_the_slow_program(self):
        for method in EXTRA:
            r = Paths(M).raw(ROWS, SOURCES, READER, method, GROUPS, channels=CHANNELS, **EXTRA[method])
            self.assertEqual(r["index"].tolist(), [0, 1, 3, 4, 5])
            self.assertEqual((r["groups"], r["views"]["h"].shape, r["real"].sum(1).tolist()), (list(GROUPS), (5, 16, 9, 24), [7, 4, 3, 9, 7]))
            for i, n in enumerate(r["index"]):
                slow, T = SLOW[method][n], len(ROWS[n])

                def same(got, want):
                    self.assertTrue(np.isnan(got[T:]).all())   # Dopełnienie nie udaje pomiaru.
                    got = got[:T, :T] if got.shape[-1] == 9 else got[:T]
                    want = np.asarray(want)
                    np.testing.assert_array_equal(np.isfinite(got), np.isfinite(want))
                    np.testing.assert_allclose(np.where(np.isfinite(want), got, 0), np.where(np.isfinite(want), want, 0), atol=1e-11, rtol=1e-10)
                np.testing.assert_array_equal(r["start"][i, :T], slow["start"])
                for name in ("before", "after"):
                    same(r[name][i], slow[name])
                self.assertEqual(r["parts"].keys(), slow["parts"].keys())
                for name, want in slow["parts"].items():
                    same(r["parts"][name][i], want)
                for g, name in enumerate(GROUPS):
                    same(r["changes"][i, g], slow["changes"][name])
                for U, want in slow["views"].items():
                    for key in want:
                        same(r["views"][key][i, sum(1 << list(GROUPS).index(g) for g in U)], want[key])
                for key, want in slow["full"].items():
                    same(r["full"][key][i], want)
                for key, want in slow["masks"].items():
                    self.assertEqual(r["masks"][key].shape[1:3], (4, 2))
                    for m in range(4):
                        for way in range(2):
                            same(r["masks"][key][i, m, way], want[m, way])
                for name, c in slow["channels"].items():
                    for k, way in enumerate(("v", "qk", "whole")):
                        same(r["channels"][name][way][i], c[way])
                        for key, want in c["views"][way].items():
                            same(r["channels"][name]["views"][key][i, k], want)

    def test_comparison_catches_mistakes(self):
        for name, method, good, bad in MISTAKES:
            gap, ok = measured(broken(paths, (good, bad)), method)
            self.assertGreater(gap, 1e-8 if name == "RoPE z tablic FP64" else 1e-4, name)
            self.assertEqual(ok, name not in CONTROLLED, name)

    def test_three_sources(self):
        """Osiem masek i cztery interakcje. Dwa źródła z tej samej grupy K i V, podane nie po kolei."""
        names, slow = ("L1.H4", "L1.H0", "L1.H5"), Slow(M)

        def gap(module):
            r, worst = module.Paths(M).run(ROWS, names, READER, "zero"), 0
            for n in (0, 3):
                x, z = slow.sources(ROWS[n], names)
                worst = max(worst, far(r["texts"][n]["maski"], slow.masks(x, {p: 0 * v for p, v in z.items()}, names)[1]))
            self.assertEqual([len(x["sources"]) for x in r["texts"][0]["maski"]["interactions"]], [2, 2, 2, 3])
            return worst
        self.assertLess(gap(paths), 1e-9)
        for change in (("if m >> i & 1:\n                        z[", "if m >> (S - 1 - i) & 1:\n                        z["),
                       ("x[:, with_i] -= x[:, [m - (1 << i) for m in with_i]]", "x[:, with_i] -= x[:, [m - (1 << i) for m in with_i]] * (i < 2)")):
            self.assertGreater(gap(broken(paths, change)), 1e-3)


class PathsTest(unittest.TestCase):
    def test_padding_and_other_texts_change_nothing(self):
        for method, extra in EXTRA.items():
            both = Paths(M).run(ROWS, SOURCES, READER, method, GROUPS, channels=CHANNELS, **extra)
            old, paths.SIZE = paths.SIZE, 1   # Każdy tekst osobno, bez dopełnienia.
            try:
                alone = Paths(M).run(ROWS, SOURCES, READER, method, GROUPS, channels=CHANNELS, **extra)
            finally:
                paths.SIZE = old
            for n in SLOW[method]:
                self.assertLess(far(*({k: r["texts"][n][k] for k in ("h", "q", "channels")} for r in (both, alone))), 1e-10)

    def test_default_groups_and_neighbouring_layers(self):
        r = Paths(M).run(ROWS, SOURCES, "L4.H0", "zero")
        self.assertEqual([g["name"] for g in r["groups"]], ["L1.uwaga", "L1.MLP", "L2.uwaga", "L2.MLP", "L3.uwaga", "L3.MLP"])
        self.assertEqual((r["groups"][0]["parts"], r["checks"]["ok"]), (list(SOURCES), True))
        r = Paths(M).run(ROWS, ["L0.H2"], "L1.H0", "zero", {"wszystko": ["L0.uwaga", "L0.MLP"]})
        for x in r["texts"]:
            if x["h"]:   # Jedna grupa: tylko ona, wszystkie i bez niej to te same dwa widoki.
                self.assertEqual((x["h"]["S"]["wszystko"], x["h"]["N"]["wszystko"]), (x["h"]["D"], x["h"]["D"]))
                self.assertAlmostEqual(x["h"]["cos"]["wszystko"], 1, places=12)

    def test_no_change_gives_zero_and_no_direction(self):
        r = Paths(M).run(ROWS, SOURCES, READER, "dawca", GROUPS, donors=ROWS, channels=CHANNELS)
        for n in SLOW["zero"]:
            x = r["texts"][n]
            self.assertEqual((x["h"]["D"], x["q"]["D"], x["h"]["cos"]), (0, 0, dict.fromkeys(GROUPS)))
            self.assertEqual(x["h"]["pelna"], 0)
            self.assertEqual(x["channels"]["L2.H5"]["cos"], {"v": None, "qk": None, "whole": None})
        self.assertEqual((r["checks"]["identity"], r["checks"]["ok"]), (None, True))
        self.assertEqual(sum("dawca jest tym samym tekstem" in x for x in r["notes"]), 5)
        self.assertFalse(any("dawca jest" in x for x in Paths(M).run(ROWS, SOURCES, READER, "dawca", donors=DONORS)["notes"]))

    def test_part_without_effect_gives_zero_and_no_direction(self):
        """Głowica, która nic nie zapisuje: dokładne zero i brak kierunku, chociaż reszta się zmienia. Także w ostatnim tekście."""
        m = network(1)
        m.layers[2].o[:, :CFG.head] = 0
        rows = [RNG.integers(0, CFG.vocab, n).tolist() for n in (13, 5, 3, 19, 19)]   # Ostatnie wiersze nie wypełniają całego bloku BLAS.
        r = Paths(m).run(rows, SOURCES, READER, "zero", {"martwa": ["L2.H0"], "reszta": ["L1.uwaga", "L1.MLP", "L2.MLP"] + [f"L2.H{h}" for h in range(1, 6)]}, channels=["L2.H0", "L2.uwaga"])
        for x in r["texts"]:
            self.assertGreater(x["h"]["D"], 0)
            self.assertEqual([x[k][name]["martwa"] for k in ("h", "q") for name in ("S", "N")] + [x["h"]["cos"]["martwa"]], [0, 0, 0, 0, None])
            self.assertEqual([x["channels"]["L2.H0"][k] for k in ("S", "q_S", "cos")], [dict.fromkeys(("v", "qk", "whole"), v) for v in (0, 0, None)])

    def test_short_and_unmeasured_texts_are_null(self):
        r = Paths(M).run(ROWS, SOURCES, READER, "zero", GROUPS)
        x = r["texts"][2]
        self.assertEqual([x[k] for k in ("h", "q", "channels", "words", "n", "h_suma", "h_kwadrat", "maski", "rodzina")], [None] * 9)
        self.assertIn("potrzeba co najmniej 3", x["reason"])
        self.assertIn("Tekst 3 odrzucony", r["notes"][0])
        old, paths.SIZE, calls = paths.SIZE, 1, []
        try:
            r = Paths(M).run(ROWS, SOURCES, READER, "zero", GROUPS, stopped=lambda: calls.append(1) or len(calls) > 2)
            none = Paths(M).run(ROWS, SOURCES, READER, "zero", GROUPS, stopped=lambda: True)
        finally:
            paths.SIZE = old
        self.assertEqual([x["reason"] for x in r["texts"]].count("nie zmierzono"), 3)
        self.assertTrue(r["stopped"] and "Zmierzone teksty: 2 z 5" in r["notes"][-1])
        self.assertEqual({none["checks"][k] for k in (*paths.CHECKS, "ok")}, {None})
        json.dumps([r, none], allow_nan=False)

    def caught(self, check, *mistakes, module=paths):
        """Test przechodzi na dobrym module i nie przechodzi na żadnym zepsutym."""
        check(module)
        for change in mistakes:
            with self.assertRaises(AssertionError, msg=change):
                check(broken(module, change))

    def test_view_without_a_group_is_not_a_subtraction(self):
        """Ogromna zmiana źródeł. Odjęcie jej od stanu B zgubiłoby cyfry reszty."""
        slow = Slow(M)

        def check(module):
            r = module.Paths(M).raw([ROWS[0]], SOURCES, READER, "stala", GROUPS, constants=[[1e9] * 6, [-3e9] * 6])
            x = r["before"][0]
            for p in ("L1.MLP", *(f"L2.H{h}" for h in range(6)), "L2.MLP"):
                x = x + r["parts"][p][0]
            np.testing.assert_allclose(r["views"]["q0"][0, 14], slow.part(3, "q", 3, x), rtol=1e-11)
        self.caught(check, ("views = self._look(job, states, ka, va)",
                            "states[:, [14]] = (b - changes[:, 0])[:, None]\n        views = self._look(job, states, ka, va)"))

    def test_mean_skips_texts_without_later_words(self):
        """Tekst z dwoma słowami zmienia średnie słów 0 i 1, ale nie średnią dalszych słów."""
        def means(module, rows):
            return module.Paths(M)._prepare(ROWS, SOURCES, READER, "srednia", None, rows, None, None, ()).means

        def check(module):
            one, two = means(module, FIT[2:]), means(module, [*FIT[2:], FIT[1]])
            np.testing.assert_array_equal(one[2], two[2])
            self.assertFalse(np.array_equal(one[1], two[1]))
            for rows in ([[1, 2]], [[1]], []):   # Brak danych to błąd, a nie zero.
                with self.assertRaises(ValueError):
                    means(module, rows)
        self.caught(check, ("count[k] += 1\n                    words[k] += part.shape[1]", "pass\n                count[k] += 1\n                words[k] += part.shape[1]"))

    def test_controls_and_zero_query(self):
        """Zerowe Q: kontrola nie dotyczy. NaN w danych: błąd. Inne Q w pełnej zmianie: kontrola to widzi."""
        zero, wrong = network(2), network(2)
        zero.layers[3].q[3 * CFG.head:4 * CFG.head] = 0
        wrong.layers[2].up[0, 0] = np.nan

        def check(module):
            r = module.Paths(zero).run(ROWS, SOURCES, READER, "zero")
            self.assertEqual([r["checks"][k] for k in ("linear", "full", "ok")], [None, None, True])
            self.assertIn("Kontrola nie dotyczy", r["notes"][-1])
            self.assertEqual(module.Paths(zero).raw(ROWS, SOURCES, READER, "zero")["checks"]["full"], None)
            for call in (module.Paths(wrong).run, module.Paths(wrong).raw):
                with self.assertRaisesRegex(ValueError, "Tekst \\d: .*NaN"):
                    call(ROWS, SOURCES, READER, "zero")
            big = {name: [1e300] * CFG.head for name in SOURCES}   # Kwadrat daje nieskończoność, a skala normy zero.
            for call in (module.Paths(M).run, module.Paths(M).raw):
                with self.assertRaisesRegex(ValueError, "za duże"):
                    call(ROWS, SOURCES, READER, "stala", constants=big)
            self.assertLess(module.Paths(M).run(ROWS, SOURCES, READER, "zero")["checks"]["full"], 1e-9)
        self.caught(check, ('np.errstate(over="raise")', 'np.errstate(over="ignore")'), ("if size else None\n        # Druga", "if size else 0.0\n        # Druga"), ("if bad.any():", "if False:"),
                    ("self._look(job, b[:, None], *keys(b))", "self._look(job, b[:, None] * np.linspace(1, 2, self.cfg.width), *keys(b))"))

        def identity(module):
            self.assertLess(module.Paths(M).run(ROWS, SOURCES, READER, "zero")["checks"]["identity"], 1e-9)
        self.caught(identity, *((f'"{k}": {good}', f'"{k}": 1.001 * {good}') for k, good in (
            ("S", "size(alone)"), ("N", "size(whole - x[:, without])"), ("iloczyn_S", "mean(alone, whole - none)"), ("iloczyn_ME", "mean(alone, rest)"))))

    def test_raw_refuses_before_counting(self):
        def check(module):
            p = module.Paths(M)
            with mock.patch.object(p, "_block", side_effect=AssertionError("już liczy")), mock.patch.object(p, "_sources", side_effect=AssertionError("już liczy")):
                with self.assertRaisesRegex(ValueError, "około .* GB, a granica to 1 GB"):
                    p.raw([[1, 2] * 1500], SOURCES, READER, "srednia", fit_rows=FIT)
        self.caught(check, ("constants, channels, RAW)", "constants, channels)"))

        def close(module):
            """Oszacowanie jest bliskie prawdy."""
            for rows, names in (([[1, 2] * 100] * 3, SOURCES), ([[1, 2] * 5] * 100, (*SOURCES, "L1.H0"))):
                p = module.Paths(M)
                need = 8 * p._numbers(p._prepare(rows, names, READER, "zero", None, None, None, None, CHANNELS), len(rows), len(rows[0]))
                tracemalloc.start()
                try:
                    p.raw(rows, names, READER, "zero", channels=CHANNELS)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                self.assertTrue(0.6 * need < peak < 1.05 * need, (need, peak))
        self.caught(close, ("+ 2 * length + c.width", "+ c.width"))

    def test_dead_source_has_no_interactions(self):
        m = network(3)
        m.layers[1].o[:, 2 * CFG.head:3 * CFG.head] = 0

        def check(module):
            x = module.Paths(m).run([ROWS[0]], ("L1.H2", *SOURCES), READER, "zero")["texts"][0]["maski"]
            got = {"+".join(i["sources"]): [i[k][name][way] for k in ("h", "q") for name in ("wektory", "energia") for way in ("Q", "pelna")] for i in x["interactions"]}
            self.assertEqual([got.pop(name, None) for name in ("L1.H2+L1.H1", "L1.H2+L1.H4", "L1.H2+L1.H1+L1.H4")], [[0] * 8] * 3)
            self.assertTrue(all(got["L1.H1+L1.H4"]))
            self.assertEqual([x["masks"][k]["h"]["D"] for k in (0, 1)], [{"Q": 0, "pelna": 0}] * 2)
        self.caught(check, ("for i, p in enumerate(names) if m >> i & 1]", "for i, p in enumerate(names[::-1]) if m >> i & 1]"))

    def test_more_than_three_sources(self):
        r = Paths(M).run(ROWS, [f"L1.H{h}" for h in range(4)], READER, "zero")
        self.assertEqual((r["texts"][0]["maski"], r["checks"]["ok"]), (None, True))
        self.assertIn("masek nie ma", r["notes"][1])
        self.assertEqual(Paths(M).raw(ROWS, [f"L1.H{h}" for h in range(4)], READER, "zero")["masks"], {})

    def test_flat_rows(self):
        families = ["bajki", None, "bajki", "listy", "listy", None]

        def check(module):
            r = json.loads(json.dumps(module.Paths(M).run(ROWS, SOURCES, READER, "srednia", GROUPS, FIT, rodziny=families), allow_nan=False))
            self.assertEqual([(x["document_id"], x["rodzina"]) for x in r["wiersze"]], [(str(n), f) for n, f in enumerate(families) for _ in GROUPS])
            self.assertEqual([x["components"] for x in r["wiersze"][:4]], [["attn1"], ["ffn1", "ffn2"], ["L2.H0", "L2.H5"], ["L2.H1", "L2.H2", "L2.H3", "L2.H4"]])
            slow = SLOW["srednia"]
            for i, x in enumerate(r["wiersze"]):
                n, group = i // 4, list(GROUPS)[i % 4]
                self.assertEqual([x[k] for k in ("source_layer", "source_heads", "mask", "intervention", "target", "view", "normalization")], [1, [1, 4], 3, "mean", READER, "Q_only", "recomputed"])
                numbers = {k: x[k] for k in ("n", "h_suma", "h_kwadrat", "D", "pelna", "S", "N", "E", "iloczyn_S", "iloczyn_ME", "cos", "D_q", "S_q", "N_q", "E_q", "iloczyn_S_q", "iloczyn_ME_q")}
                self.assertEqual(len(x), 27)
                if n == 2:   # Za krótki tekst.
                    self.assertEqual(set(numbers.values()), {None})
                    continue
                m = slow[n]["measures"]
                want = {k: m[k] for k in ("n", "h_suma", "h_kwadrat")} | {k: m["h"][k] for k in ("D", "pelna")} | {"D_q": m["q"]["D"]}
                want |= {k: m["h"][k][group] for k in ("S", "N", "E", "iloczyn_S", "iloczyn_ME", "cos")} | {f"{k}_q": m["q"][k][group] for k in ("S", "N", "E", "iloczyn_S", "iloczyn_ME")}
                self.assertLess(far(numbers, want), 1e-9)
            whole = module.Paths(M).run(ROWS, SOURCES, READER, "zero")["wiersze"]
            self.assertEqual([x["components"] for x in whole[:4]], [["attn1"], ["ffn1"], ["attn2"], ["ffn2"]])
        self.caught(check, ('f"{k}_q": value(x["q"], k, group)', 'f"{k}_q": value(x["h"], k, group)'), ('"rodzina": rodziny[n] if rodziny', '"rodzina": rodziny[-1 - n] if rodziny'),
                    ("if len(mine) == len(every) else", "if mine else"), ('"mask": 2 ** len(job.heads) - 1', '"mask": len(job.heads)'))

    def test_names_pieces_and_lengths(self):
        good = dict(rows=ROWS, sources=SOURCES, reader=READER, method="zero")
        rest = ["L1.MLP", "L2.uwaga", "L2.MLP"]
        bad = [dict(groups={"a": [name, *rest]}) for name in ("L1.H1.uwaga", "L1.MLP.uwaga", "L1.K0.uwaga", "L1.uwaga.uwaga", "emb.uwaga", "L1.V0")]
        bad += [dict(channels=[x]) for x in ("L2.H1.uwaga", "L2.V3", "L1.V0", "L2.V0+L2.H1", "L2.K0", Piece("H", 2, 6), Piece("V", 2, 3))]
        bad += [dict(reader=Piece("H", 3, 6)), dict(reader=Piece("H", 9, 0)), dict(reader=Piece("H", 3)), dict(sources=[Piece("H", 1, -1)]), dict(sources=[Piece("H", 1, 1), Piece("H", 1, 99)]),
                dict(groups={"a": ["L1.uwaga", Piece("MLP", 1, 5), *rest[1:]]}), dict(sources=[5]), dict(texts=["a"] * 5), dict(texts=[]), dict(rodziny=["a"] * 7), dict(rodziny=[1] * 6)]

        def check(module):
            p = module.Paths(M)
            with mock.patch.object(p, "_block", side_effect=AssertionError("już liczy")):
                for x in bad:
                    with self.assertRaises(ValueError, msg=str(x)):
                        p.run(**{**good, **x})
            by_name, by_piece = (module.Paths(M).run(ROWS, s, r, "zero", channels=c)["texts"] for s, r, c in (
                (SOURCES, READER, ["L2.V1"]), ([Piece("H", 1, 1), Piece("H", 1, 4)], Piece("H", 3, 3), [Piece("V", 2, 1)])))
            self.assertEqual(by_name, by_piece)
        self.caught(check, (r're.fullmatch(r"L\d+\.uwaga", name)', 'name.endswith(".uwaga")'), ("if isinstance(p, Piece) and known != p:", "if False:"),
                    ("known = parse_piece(str(p) if isinstance(p, Piece) else p, self.cfg)", "known = p if isinstance(p, Piece) else parse_piece(p, self.cfg)"),
                    ("if given is not None and len(given) != len(rows):", "if False:"))

    def test_record(self):
        r = json.loads(json.dumps(Paths(M).run(ROWS, SOURCES, READER, "srednia", GROUPS, FIT, channels=CHANNELS), allow_nan=False))
        self.assertEqual((r["sources"], r["reader"], r["method"]), (list(SOURCES), READER, "srednia"))
        self.assertEqual(r["groups"][1], {"name": "mlp", "parts": ["L1.MLP", "L2.MLP"]})
        self.assertEqual(r["channels"]["L2.H0+L2.H3"], ["L2.H0", "L2.H3"])
        self.assertEqual((r["mean"]["texts"], r["mean"]["words"]), (5, [5, 4, 12]))
        self.assertEqual((len(r["tokens_sha256"]), len(r["code"]["sha256"]), r["donors_sha256"]), (64, 64, None))
        self.assertNotEqual(r["tokens_sha256"], Paths(M).run(ROWS[::-1], SOURCES, READER, "zero")["tokens_sha256"])

    def test_refusals(self):
        good = dict(rows=ROWS, sources=SOURCES, reader=READER, method="zero")
        for bad in (dict(sources=[]), dict(sources=["L1.H1", "L1.H1"]), dict(sources=["L1.H1", "L2.H1"]), dict(sources=["L1.MLP"]), dict(reader="L1.H0"), dict(reader="L3.K0"),
                    dict(method="x"), dict(method="srednia"), dict(fit_rows=FIT), dict(method="srednia", fit_rows=[*FIT, ROWS[0]]), dict(method="srednia", fit_rows=[[1, 2]]),
                    dict(method="dawca", donors=DONORS[1:]), dict(method="dawca", donors=DONORS[::-1]), dict(method="stala", constants={SOURCES[0]: [0] * 6}),
                    dict(method="stala", constants=[[0] * 5] * 2), dict(method="stala", constants=[[np.nan] * 6] * 2), dict(method="stala", constants=[[0] * 6, [0] * 5]), dict(method="stala", constants=[["1"] * 6] * 2),
                    dict(method="stala", constants=7), dict(method="stala", constants={SOURCES[0]: [0] * 6, SOURCES[1]: [None] * 6}), dict(rows=[[1, 2]]), dict(rows=[[1, 2, 99]]),
                    dict(groups={"a": ["L1.uwaga"]}), dict(groups={"a": ["L1.uwaga", "L1.MLP", "L2.uwaga", "L2.MLP"], "b": ["L2.H0"]}), dict(groups={"a": ["L1.H0"]}),
                    dict(groups={}), dict(sources=["L0.H0"], reader="L4.H0"), dict(channels=["L1.H1"]), dict(channels=["L2.MLP"]), dict(channels=["L3.H0"]), dict(channels=["L2.H1", "L2.H1"])):
            with self.assertRaises(ValueError, msg=str(bad)):
                Paths(M).run(**{**good, **bad})


class EdgeTest(unittest.TestCase):
    """Połączenie z wynikiem z innego zdania i zapisane Q."""

    @classmethod
    def setUpClass(cls):
        cls.m = synthetic.control(3)
        cls.r, cls.text, cls.other = Runner(cls.m), "sad lis dom las lis", "ser rower most kot ryba"
        cls.ids, cls.donor = (cls.m.encode(t) for t in (cls.text, cls.other))
        cls.t = cls.r.run(cls.ids)

    def test_trace_keeps_q(self):
        t = self.t
        k = self.r._attend(1, t.resid[1])
        np.testing.assert_array_equal(t.q[1], k[0])
        self.assertEqual((len(t.q), t.q[0].shape), (3, (4, 5, 64)))
        self.assertEqual(len(self.r.run(self.ids, ["L2.H0=off"], base=t).q), 3)
        cut = self.r.run(self.ids, ["L0.H0->L1.Q2=off"])
        self.assertEqual([h for h in range(4) if not np.array_equal(cut.q[1][h], t.q[1][h])], [2])   # Zapisane jest Q, którego głowica użyła.

    def test_trace_keeps_the_used_v(self):
        """Po przecięciu połączenia do V głowica bierze inne V niż zapisane w v."""
        def check(module):
            r = module.Runner(self.m)
            t = r.run(self.ids, ["L0.H0->L1.V1=off", "L0.H1->L2.H0<-" + self.other, "L0.H1->L2.Q1=off"])
            self.assertEqual(list(t.v_used), [(1, 2), (1, 3), (2, 0), (2, 1)])
            for (l, h), v in t.v_used.items():
                np.testing.assert_array_equal(t.attn[l][h] @ v, t.z[l][h])
                np.testing.assert_array_equal(r._attend(l, t.resid[l])[2], t.v[l])   # v zostaje bez przecięcia.
                self.assertEqual(np.array_equal(v, t.v[l][self.m.group(h)]), (l, h) == (2, 1))
            self.assertEqual(r.run(self.ids, ["L1.H0=off"]).v_used, {})
        PathsTest.caught(self, check, ("t.v_used[l, h] = vh[h]", "t.v_used[l, h] = v[g]"), module=runner)

    def test_edge_equals_the_view_from_paths(self):
        """Samo połączenie źródło -> Q czytającej to widok „tylko źródła”. Runner liczy w FP32, Paths w FP64."""
        raw = Paths(self.m).raw([self.ids], ["L0.H1"], "L2.H3", "dawca", {"źródła": ["L0.H1"], "reszta": ["L0.MLP", "L1.uwaga", "L1.MLP"]}, donors=[self.donor])
        t = self.r.run(self.ids, ["L0.H1->L2.Q3<-" + self.other])
        move = np.abs(t.q[2][3] - self.t.q[2][3]).max()
        self.assertLess(np.abs(t.q[2][3] - raw["views"]["q"][0, 1]).max(), 1e-4 * move)
        self.assertLess(np.abs(t.attn[2][3] - raw["views"]["attention"][0, 1]).max(), 1e-5)
        np.testing.assert_array_equal(t.attn[2][:3], self.t.attn[2][:3])   # Inne głowice nic nie zauważają.

    def test_edge_from_the_same_sentence_changes_no_bit(self):
        for edit in ("L0.H1->L2.Q3<-", "L0.MLP->L1.H2 <- ", "emb->L1.MLP<-", "L0.H0[2]->L0.N3<-", "L1.H0->out<-"):
            np.testing.assert_array_equal(self.r.run(self.ids, [edit + self.text]).logits, self.t.logits, edit)
            t = self.r.run(self.ids, [edit + self.other])
            self.assertFalse(np.array_equal(t.logits, self.t.logits), edit)
            np.testing.assert_array_equal(t.logits, self.r.run(self.ids, [edit + self.other], base=self.t).logits)

    def test_all_edges_together_give_the_other_query(self):
        edits = [f"{p}->L1.Q0<-{self.other}" for p in ("emb", "L0.H0", "L0.H1", "L0.H2", "L0.H3", "L0.MLP")]
        np.testing.assert_allclose(self.r.run(self.ids, edits).q[1][0], self.r.run(self.donor).q[1][0], atol=1e-5)

    def test_only_one_word(self):
        t = self.r.run(self.ids, ["L0.H1[2]->L2.Q3<-" + self.other])
        self.assertEqual([i for i in range(5) if not np.array_equal(t.q[2][3, i], self.t.q[2][3, i])], [2])

    def test_wrong_edges(self):
        self.assertEqual(parse_edit("L0.H0->L1.Q0=off", self.m.cfg).donor, None)
        self.assertEqual(parse_edit("L0.H0[1] -> L1.Q0 <- ryba  kot", self.m.cfg).donor, "ryba  kot")
        for text in ("L0.H0->L1.Q0<-", "L0.H0->L1.Q0<- ", "L1.H0->L0.Q0<-kot", "L0.H0->L1.Q0=kot", "L0.H0->L1.O0<-kot"):
            with self.assertRaises(ValueError, msg=text):
                parse_edit(text, self.m.cfg)
        with self.assertRaisesRegex(ValueError, "tej samej liczby"):
            self.r.run(self.ids, ["L0.H0->L1.Q0<-sad lis"])

    def test_ab_restores_such_edges_exactly(self):
        edits = ["L0.H1->L2.Q3<-" + self.other, "L1.H0->out<-" + self.other, "L0.MLP->L1.MLP<-" + self.other]
        for a, b in (([], edits), (edits, ["L0.H1=off"]), (edits[:1], edits[1:])):
            r = compare(*(Side(self.m, [self.ids], [self.text], e) for e in (a, b)), where="wszystkie")
            self.assertGreater(r["distance"]["effect"], 0)
            self.assertTrue(r["exact"])
        with self.assertRaisesRegex(ValueError, "tej samej liczby"):
            compare(Side(self.m, [self.ids]), Side(self.m, [self.ids], edits=["L0.H1->L2.Q3<-sad lis"]))


class CommandTest(unittest.TestCase):
    def call(self, *args):
        r = subprocess.run([sys.executable, "-B", str(MAIN), "--siec", "losowa", "drogi", *args], capture_output=True, encoding="utf-8", stdin=subprocess.DEVNULL,
                           env={**os.environ, "PYTHONIOENCODING": "cp1250"})
        self.assertNotIn("Traceback", r.stderr)
        return r.stdout, r.stderr

    def test_every_method_saves_a_record(self):
        text, way = "sad lis dom las lis", ("--zrodla", "L0.H0,L0.H3", "--czytajaca", "L2.H1")
        with tempfile.TemporaryDirectory() as folder:
            out, mean, constants = (Path(folder) / name for name in ("drogi.json", "srednia.txt", "stala.json"))
            mean.write_text("kot ryba ser\n\nlas dom las kot\n", "utf-8")
            constants.write_text(json.dumps({"L0.H0": [0.5] * 64, "L0.H3": [0] * 64}), "utf-8")
            for extra in ((), ("--wylaczanie", "srednia", "--srednia-plik", str(mean)), ("--wylaczanie", "dawca", "--dawca", "ser rower most kot ryba", "--dawca", "las kot"),
                          ("--wylaczanie", "stala", "--stala-plik", str(constants))):
                shown, err = self.call(text, "ryba kot", *way, "--grupa", "wprost=L0.uwaga", "--grupa", "dalej=L0.MLP+L1.uwaga+L1.MLP", "--kanal", "L1.H2", "--zapisz", str(out), *extra)
                self.assertIn("Zapisano drogi.json", shown, err)
                self.assertIn("Tekst 2 odrzucony", shown)
                r = json.loads(out.read_text("utf-8"))
                self.assertEqual((r["format"], r["method"], [g["name"] for g in r["groups"]], r["chat"]), (paths.FORMAT, extra[1] if extra else "zero", ["wprost", "dalej"], False))
                self.assertEqual((r["texts"][0]["text"], r["texts"][1]["h"], r["checks"]["ok"]), (text, None, True))
                self.assertGreater(r["texts"][0]["h"]["D"], 0)
        self.assertIn("nazwa=części", self.call(text, *way, "--grupa", "x")[1])

    def test_messages(self):
        """Każdy komunikat sprawdzamy na dobrym poleceniu i na poleceniu z celowym błędem."""
        text, way = "sad lis dom las lis", ("--zrodla", "L0.H0,L0.H3", "--czytajaca", "L2.H1")
        source = MAIN.read_text("utf-8")

        def call(change, *args):
            """Polecenie w tym samym procesie. change to celowy błąd w __main__.py."""
            if change:
                self.assertEqual(source.count(change[0]), 1, change)
            module = types.ModuleType("polecenie")
            module.__file__ = str(MAIN)
            exec(compile(source.replace(*change) if change else source, str(MAIN), "exec"), module.__dict__)
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err), mock.patch.object(sys, "argv", ["debugger", "--siec", "losowa", "drogi", *args]):
                try:
                    module.main()
                except SystemExit as end:
                    print(end.code, file=err)
            return out.getvalue() + err.getvalue()
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            files = {"rowne.json": {"L0.H0": [0] * 64, "L0.H3": [[1], [2, 3]]}, "slowa.json": {"L0.H0": ["x"] * 64, "L0.H3": [0] * 64}, "lista.json": [1, 2], "nic.json": None}
            for name, value in files.items():
                (folder / name).write_text(json.dumps(value), "utf-8")
            (folder / "zepsuty.json").write_text("{", "utf-8")
            (folder / "gleboki.json").write_text("[" * 200000, "utf-8")
            (folder / "dlugi.json").write_text("1" * 5000, "utf-8")
            (folder / "duze.json").write_text(json.dumps({"L0.H0": [0] * 64, "L0.H3": [1e300] * 64}), "utf-8")
            constant = ("--wylaczanie", "stala", "--stala-plik")
            for name, want in (("rowne.json", "64 skończonych liczb"), ("slowa.json", "64 skończonych liczb"), ("lista.json", "opcji --stala-plik"), ("nic.json", "opcji --stala-plik"),
                               ("zepsuty.json", "nie jest poprawnym zapisem JSON"), ("gleboki.json", "nie jest poprawnym zapisem JSON"),
                               ("dlugi.json", "nie jest poprawnym zapisem JSON"), ("duze.json", "Liczby w obliczeniach są za duże"), ("brak.json", "Nie można odczytać pliku brak.json")):
                shown = call(None, text, *way, *constant, str(folder / name))
                self.assertIn(want, shown)
                for english in ("Traceback", "array", "could not", "No such", "Errno", "inhomogeneous", "Warning"):
                    self.assertNotIn(english, shown)
            out = str(folder / "drogi.json")
            same, channel = ("--wylaczanie", "dawca", "--dawca", text), ("--kanal", "L1.V1")
            for args, want, unwanted, change in (
                    ((), "N to kwadrat odległości dwóch zapisów", "znika", ("N to kwadrat odległości dwóch zapisów", "N mówi, ile znika")),
                    ((), "nie oznacza interakcji wektorów", "Traceback", ('{r[\'method_text\']}.", *r["notes"]]', '{r[\'method_text\']}."]')),
                    (("--dawca", text), "Opcja --dawca albo --dawca-plik działa tylko razem z --wylaczanie dawca", "donors", ("if given and a.wylaczanie != method:", "if False:")),
                    (("--srednia-plik", "x"), "Opcja --srednia-plik działa", "fit_rows", ("if given and a.wylaczanie != method:", "if False:")),
                    (("--wylaczanie", "srednia"), "wymaga opcji --srednia-plik", "fit_rows", ("if a.wylaczanie == method and not given:", "if False:")),
                    (("--wylaczanie", "dawca", "--dawca", "kot ryba"), "Tekst 1 ma tokenów: 5, a jego dawca: 2", "Traceback", ('encode([*a.dawca, ', 'encode([*a.zdania, ')),
                    (channel, "L1.V1, zmiana w warstwie pośredniej: tylko V", "Traceback", ("zmiana w warstwie pośredniej", "zmiana")),
                    (channel, "L1.V1, skutek w L2.H1: tylko V", "Traceback", ("skutek w {r[", "skutek {r[")),
                    (channel, "Nie sumują się", "Traceback", ("Nie sumują się", "")),
                    (same, "brak zmiany", "nie zmierzono", ("'brak zmiany'", "'nie zmierzono'")),
                    (("--ile", "0"), "od 1 w górę", "Tekst 1", ("type=at_least_one", "type=int")),
                    (("--ile", "²"), "od 1 w górę", "invalid", ("not text.isdecimal() or int(text) < 1", "not text.isdigit() or int(text) < 1")),
                    ((), "więc może być ujemna", "Traceback", ("więc może być ujemna", "")),
                    (("--ile", "-3"), "od 1 w górę", "Tekst 1", ("type=at_least_one", "type=int")),
                    (("sad las", "sad las dom", "--ile", "1"), "Więcej pokaże --ile", "JSON", ("if target else \"Więcej", "if True else \"Więcej")),
                    (("sad las", "sad las dom", "--ile", "1", "--zapisz", out), "Wszystkie są w zapisie JSON", "Więcej", ("if target else \"Więcej", "if False else \"Więcej")),
                    (("--rozmowa",), "obejmuje też słowa szablonu", "Traceback", ("    if a.rozmowa:\n", "    if False:\n")),
                    ((), "D", "szablonu", ("    if a.rozmowa:\n", "    if True:\n")),
                    (("--rodzina", "a", "--rodzina", "b"), "Rodzin jest 2, a tekstów 1", "Traceback", ("[*a.rodzina, ", "[")),
                    (("--rodzina", "bajki", "--json"), '"rodzina": "bajki"', "Traceback", ("[*a.rodzina, ", "["))):
                good, bad = (call(x, text, *args, *way) for x in (None, change))
                self.assertTrue(want in good and unwanted not in good, (args, good))
                self.assertFalse(want in bad and unwanted not in bad, (args, bad))
        # Grupy znoszą się dokładnie: nie ma kierunku, ale każda z nich coś zmienia.
        run = paths.Paths.run

        def opposite(self, *args, **more):
            r = run(self, *args, **more)
            r["texts"][0]["h"]["cos"] = dict.fromkeys(r["texts"][0]["h"]["cos"])
            return r
        with mock.patch.object(paths.Paths, "run", opposite):
            good, bad = (call(x, text, *way) for x in (None, ("'całość: 0' if x['h']['S'][g] else 'brak zmiany'", "'brak zmiany'")))
        self.assertTrue("całość: 0" in good and "brak zmiany" not in good, good)
        self.assertNotIn("całość: 0", bad)
        readme = (MAIN.parent / "README.md").read_text("utf-8")
        self.assertIn("**N nie mówi, czy zmiana maleje.**", readme)
        self.assertNotIn("ile z tej zmiany znika", readme)


if __name__ == "__main__":
    unittest.main()
