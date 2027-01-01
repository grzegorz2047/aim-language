"""Drogi sygnału: porównanie z osobnym, wolnym rachunkiem słowo po słowie, celowe błędy, dopełnienie, braki pomiaru i polecenie."""

from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netdbg import paths, synthetic
from netdbg.ab import Side, compare
from netdbg.model import Config, Model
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
CHANNELS = ("L2.H5", "L2.H0+L2.H3", "L2.uwaga")
EXTRA = {"zero": {}, "srednia": {"fit_rows": FIT}, "dawca": {"donors": DONORS}, "stala": {"constants": CONSTANTS}}


class Slow:
    """Ten sam rachunek innym zapisem: jeden tekst, jedna głowica i jedno słowo naraz, RoPE jako mnożenie liczb zespolonych."""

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
        y = (x[:, :half] + 1j * x[:, half:]) * np.exp(1j * np.outer(np.arange(len(x)), [self.c.theta ** (-2 * i / self.c.head) for i in range(half)]))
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

    def sources(self, row):
        x = Runner(self.m).run(row).resid[1].astype(float)
        return x, {p: self.head(1, int(p[-1]), x, x, x)["z"] for p in SOURCES}

    def replacement(self, method, n):
        row = ROWS[n]
        if method == "zero":
            return {p: np.zeros((len(row), self.c.head)) for p in SOURCES}
        if method == "stala":
            return {p: np.array([CONSTANTS[p]] * len(row)) for p in SOURCES}
        if method == "dawca":
            return self.sources(DONORS[n])[1]
        outs = [self.sources(r)[1] for r in FIT]
        means = {p: [np.mean([z[p][i] for z in outs for i in range(len(z[p])) if min(i, 2) == k], 0) for k in range(3)] for p in SOURCES}
        return {p: np.array([means[p][min(i, 2)] for i in range(len(row))]) for p in SOURCES}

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

        def cos(y, z):
            return float(sum(np.dot(y[i], z[i]) for i in words) / (sum(np.dot(y[i], y[i]) for i in words) * sum(np.dot(z[i], z[i]) for i in words)) ** 0.5)
        out = {key: {"D": mean(every[key] - none[key]), "S": {g: mean(views[g,][key] - none[key]) for g in groups},
                     "N": {g: mean(every[key] - views[tuple(x for x in groups if x != g)][key]) for g in groups}} for key in ("h", "q")}
        out["h"] |= {"pelna": mean(full["h"] - none["h"]), "cos": {g: cos(views[g,]["h"] - none["h"], every["h"] - none["h"]) for g in groups}}
        out["words"], out["channels"], own = len(words), {}, {}
        for name, heads in (("L2.H5", (5,)), ("L2.H0+L2.H3", (0, 3)), ("L2.uwaga", range(6))):
            v, qk, whole = (sum(channels[f"L2.H{h}"][k] for h in heads) for k in range(3))
            ways = {"v": v, "qk": qk, "whole": whole}
            look = {k: self.head(3, 3, a + y, a, a) for k, y in ways.items()}
            own[name] = {**ways, "views": look}
            out["channels"][name] = {"size": {**{k: mean(y) for k, y in ways.items()}, "rest": mean(whole - v - qk)},
                                     "S": {k: mean(y["h"] - none["h"]) for k, y in look.items()}, "q_S": {k: mean(y["q"] - none["q"]) for k, y in look.items()},
                                     "cos": {k: cos(y["h"] - none["h"], every["h"] - none["h"]) for k, y in look.items()}}
        return {"start": x, "before": a, "after": b, "parts": parts, "changes": change, "views": views, "full": full, "channels": own, "measures": out}


SLOW = {method: {n: Slow(M).text(method, n) for n in (0, 1, 3, 4, 5)} for method in EXTRA}


def flat(x, name=""):
    return {k: v for key, value in x.items() for k, v in flat(value, f"{name}/{key}").items()} if isinstance(x, dict) else {name: x}


def far(got, want):
    """Największa względna różnica. Inny zestaw liczb albo brak liczby to nieskończoność."""
    got, want = flat(got), flat(want)
    if got.keys() != want.keys() or None in got.values():
        return np.inf
    return max(abs(got[k] - want[k]) / abs(want[k]) for k in want)


def measured(module, method):
    """Największa różnica między wynikiem run a wolnym rachunkiem i odpowiedź kontroli."""
    r = module.Paths(M).run(ROWS, SOURCES, READER, method, GROUPS, channels=CHANNELS, **EXTRA[method])
    return max(far({k: r["texts"][n][k] for k in SLOW[method][n]["measures"]}, SLOW[method][n]["measures"]) for n in SLOW[method]), r["checks"]["ok"]


MISTAKES = [   # Opis, sposób zastąpienia, dobry zapis, zepsuty zapis.
    ("K z B", "zero", "masks, changes), ka, va)", "masks, changes), keys(b)[0], va)"),
    ("V z B", "zero", "masks, changes), ka, va)", "masks, changes), ka, keys(b)[1])"),
    ("skala normy z A w widoku", "zero", 'e.project(l, "q", x[:, u], [r])', 'e.project(l, "q", x[:, u], [r], scale(x[:, 0], self.cfg.eps))'),
    ("średnia dla słowa 0 wszędzie", "srednia", "np.minimum(np.arange(length), 2)", "np.zeros(length, int)"),
    ("słowo 1 bez osobnej średniej", "srednia", "np.minimum(np.arange(length), 2)", "np.arange(length).clip(0, 1) * 2"),
    ("średnia średnich z tekstów", "srednia", "count[k] += part.shape[1]", "count[k] += 1"),
    ("zamieniony dawca", "dawca", "self._sources(job, job.donors[n])", "self._sources(job, job.donors[{0: 5, 5: 0}.get(n, n)])"),
    ("dawca to ten sam tekst w innej kolejności", "dawca", "self._sources(job, job.donors[n])", "self._sources(job, job.donors[n][::-1])"),
    ("słowa 0 i 1 w mierze", "zero", "measured[:, :FIRST] = False", "pass"),
    ("dopełnienie w mierze", "zero", 'measured = r["real"].copy()', 'measured = np.ones_like(r["real"])'),
    ("dopełnienie w średniej", "srednia", "z = self._sources(job, r)[1]", "z = self._sources(job, r + [0] * (8 - len(r)))[1]"),
    ("zmiana MLP warstwy źródeł pominięta", "zero", 'parts[str(Piece("MLP", l))] = fb - fa', 'parts[str(Piece("MLP", l))] = (fb - fa) * (l > s)'),
    ("zła grupa K i V", "zero", "[self.m.group(h) for h in heads]", "[h % self.cfg.groups for h in heads]"),
    ("N policzone jak S", "zero", "size(whole - x[:, without])", "size(alone)"),
    ("RoPE pominięte", "zero", "return rotate(x, np.cos(angle), np.sin(angle))", "return x"),
    ("RoPE przesunięte tylko w Q", "zero", "q = e.turn(q0)", "q = e.turn(np.concatenate([q0[..., :1, :], q0], -2))[..., 1:, :]"),
    ("zastąpiona zła głowica", "stala", "zb[:, job.heads] = new", "zb[:, job.heads[::-1]] = new"),
    ("stałe w złej kolejności", "stala", "constants = [given[p] for p in sources]", "constants = list(given.values())"),
    ("kanał V i kanał Q z K zamienione", "zero", '"v": by_v, "qk": by_qk', '"v": by_qk, "qk": by_v'),
    ("dalsze słowa widoczne", "zero", "scores[..., ~np.tri(scores.shape[-1], dtype=bool)] = -np.inf", "pass"),
]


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
                for name, c in slow["channels"].items():
                    for k, way in enumerate(("v", "qk", "whole")):
                        same(r["channels"][name][way][i], c[way])
                        for key, want in c["views"][way].items():
                            same(r["channels"][name]["views"][key][i, k], want)

    def test_comparison_catches_mistakes(self):
        source = Path(paths.__file__).read_text("utf-8")
        for name, method, good, bad in MISTAKES:
            self.assertEqual(source.count(good), 1, name)
            broken = types.ModuleType("netdbg.paths_zepsute")
            broken.__file__ = paths.__file__
            broken.__package__ = "netdbg"
            exec(compile(source.replace(good, bad), name, "exec"), broken.__dict__)
            gap, ok = measured(broken, method)
            self.assertGreater(gap, 1e-4, name)
            self.assertEqual(ok, not name.startswith("zmiana MLP"), name)   # Brakujący składnik łapie też sama kontrola sumy.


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
        self.assertTrue(r["checks"]["ok"])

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
        self.assertEqual((x["h"], x["q"], x["channels"], x["words"]), (None,) * 4)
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
        self.assertEqual((none["checks"]["sum"], none["checks"]["ok"]), (None, None))
        json.dumps([r, none], allow_nan=False)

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
                    dict(method="stala", constants=[[0] * 5] * 2), dict(method="stala", constants=[[np.nan] * 6] * 2), dict(rows=[[1, 2]]), dict(rows=[[1, 2, 99]]),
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
        self.assertIn("donors podaje się", self.call(text, *way, "--dawca", text)[1])


if __name__ == "__main__":
    unittest.main()
