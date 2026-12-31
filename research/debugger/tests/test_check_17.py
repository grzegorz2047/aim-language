"""Test 17/4 i 17/5: pomiar zgodny z osobnym rachunkiem w FP64 i ocena na sztucznych liczbach o znanym werdykcie. Bez modelu SmolLM2."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "checks"))
import glowice_17 as g
from netdbg import synthetic

SMALL = {"A": ("L0.H0",), "B": ("L1.H0",), "FREE": ("L1.H1", "L1.H2", "L1.H3"), "MAIN": (("L1.H1",), ("L1.H2",), ("L1.H1", "L1.H2")), "LATE": 2}


def forward(m, ids, off):
    """Jeden ciąg wprost ze wzorów, w FP64. off: (warstwa, głowica) -> wynik do wstawienia. Zwraca logity, wyniki głowic i skalę na końcu."""
    c, T = m.cfg, len(ids)
    f = lambda w: np.asarray(w, np.float64)
    norm = lambda x, w: x / np.sqrt((x * x).mean(-1, keepdims=True) + c.eps) * f(w)
    half = c.head // 2
    angle = np.arange(T)[:, None] / c.theta ** (np.arange(half) * 2 / c.head)

    def turn(x):
        a, b = x[:, :half], x[:, half:]
        return np.concatenate([a * np.cos(angle) - b * np.sin(angle), b * np.cos(angle) + a * np.sin(angle)], 1)
    x, zs = f(m.emb)[ids], []
    for l, L in enumerate(m.layers):
        y, z = norm(x, L.n1), []
        for h in range(c.heads):
            k = h * c.groups // c.heads
            part = lambda w, i: y @ f(w)[i * c.head:(i + 1) * c.head].T
            s = turn(part(L.q, h)) @ turn(part(L.k, k)).T / np.sqrt(c.head)
            s[~np.tri(T, dtype=bool)] = -np.inf
            a = np.exp(s - s.max(-1, keepdims=True))
            z.append(f(off[l, h]) if (l, h) in off else a / a.sum(-1, keepdims=True) @ part(L.v, k))
        x = x + np.concatenate(z, 1) @ f(L.o).T
        y, silu = norm(x, L.n2), lambda t: t / (1 + np.exp(-t))
        x = x + (silu(y @ f(L.gate).T) * (y @ f(L.up).T)) @ f(L.down).T
        zs.append(z)
    return norm(x, m.norm) @ f(m.emb).T, zs, 1 / np.sqrt((x * x).mean(-1) + c.eps)


def error(z, target):
    return float(np.mean(np.log(np.exp(z).sum(-1)) - z[np.arange(len(z)), target]))


class MeasureTest(unittest.TestCase):
    def setUp(self):
        self.old = {k: getattr(g, k) for k in SMALL}
        for k, v in SMALL.items():
            setattr(g, k, v)

    def tearDown(self):
        for k, v in self.old.items():
            setattr(g, k, v)

    def test_every_number_against_separate_arithmetic(self):
        m, rng = synthetic.control(3), np.random.default_rng(1)
        V, n = m.cfg.vocab, 3
        half, other = rng.integers(1, V, (n, 32)), rng.integers(1, V, (n, 32))
        start = np.zeros((n, 1), int)
        texts = {"powtorka": np.concatenate([start, half, half], 1), "bez_powtorki": np.concatenate([start, other, half], 1)}
        donors = np.concatenate([start, rng.integers(1, V, (n, 64))], 1)
        heads = (*g.A, *g.B, *g.FREE)
        means = {k: {h: rng.normal(size=(65, m.cfg.head)).astype(np.float32) for h in heads} for k in g.KINDS}
        groups = (("L1.H1",), ("L1.H2",), ("L1.H1", "L1.H2"), ("L1.H3",))
        run = lambda **o: g.measure(m, texts, donors, means, groups=groups, log=lambda *a, **k: None, **o)
        raw = run(chunk=2)
        key = lambda h: tuple(int(x[1:]) for x in h.split("."))
        given = [forward(m, d, {})[1] for d in donors]
        i = np.arange(33, 64)
        checked = 0
        for kind in g.KINDS:
            for n_, ids in enumerate(texts[kind]):
                target = ids[i + 1]
                z0, late0, size = forward(m, ids, {})
                z0, size = z0[i], size[i]
                hide = z0.copy()
                hide[np.arange(31), target] = -np.inf
                rival = hide.argmax(1)
                near = lambda got, want: self.assertAlmostEqual(got[n_], want, delta=3e-5)
                near(raw[kind]["bez_zmian"]["blad"], error(z0, target))

                def write(zs, h):
                    out = np.asarray(zs[2][h], float) @ m.layers[2].o[:, h * m.cfg.head:(h + 1) * m.cfg.head].T.astype(float)
                    return float(np.mean((out[i] * (m.emb[target] - m.emb[rival]) * m.norm).sum(1) * size))
                near(raw[kind]["bez_zmian"]["pozne"]["L2.H1"], write(late0, 1))
                for method in (*g.METHODS, *((g.ZERO,) if kind == "powtorka" else ())):
                    value = {h: means[kind][h] if method == "srednia" else given[n_][key(h)[0]][key(h)[1]] if method == "dawca" else np.zeros((65, m.cfg.head)) for h in heads}
                    part, seen = raw[kind][method], {}

                    def logits(names):
                        if names not in seen:
                            seen[names] = forward(m, ids, {key(h): value[h] for h in names.split("+")})
                        return seen[names][0][i]
                    for names in part["blad"]:
                        z = logits(names)
                        near(part["blad"][names], error(z, target))
                        near(part["margines"][names], float(np.mean(z[np.arange(31), target] - z[np.arange(31), rival])))
                        checked += 2
                    for names in part["suma"]:
                        if names.startswith("L0.H0+L1.H0+"):   # A stale wyłączone.
                            z = logits("L0.H0+L1.H0") + logits("L0.H0+" + names[12:]) - logits("L0.H0")
                        else:
                            z = logits("L1.H0") + logits(names[6:]) - z0
                        near(part["suma"][names], error(z, target))
                    logits("L1.H0")
                    near(part["pozne"]["L2.H3"], write(seen["L1.H0"][1], 3))
        self.assertGreater(checked, 300)
        # Wznowienie po przerwaniu daje te same liczby.
        saved = []
        run(chunk=1, save=lambda r: saved.append(g.json.dumps(r)))
        again = run(chunk=1, raw=g.json.loads(saved[0]))
        self.assertEqual(g.json.dumps(again), saved[-1])


def raw(change=None, n=64, noise=0.02):
    """Sztuczne liczby. Szkoda: B 4, A i B razem 5,3, reszta nic. Margines spada o tyle samo razy 1,5. Suma logitów trafia idealnie."""
    rng, change = np.random.default_rng(0), change or {}
    out = {}
    for kind in g.KINDS:
        rep = kind == "powtorka"
        base = rng.normal(1, 0.1, n)
        out[kind] = {"bez_zmian": {"blad": base.tolist(), "margines": (10 - base).tolist(), "pozne": {f"L{l}.H{h}": [0.1] * n for l in range(19, 30) for h in range(9)}}}
        for method in (*g.METHODS, *((g.ZERO,) if rep else ())):
            sets, together = g.expected(kind, method)

            def harm(s, table):
                inside = set(s.split("+"))
                h = (5.3 if {*g.A, *g.B} <= inside else 4.0 if set(g.B) <= inside else 5.2 if set(g.A) <= inside else 0.0) if rep else 0.0
                for (k, m, t, names), v in change.items():
                    if k in (kind, None) and m in (method, None) and t == table and set(names) <= inside and (len(names) > 2 or not {*g.A, *g.B} & inside):
                        h += v
                return h
            jitter = lambda: rng.normal(0, noise, n)
            out[kind][method] = {"blad": {s: (base + harm(s, "blad") + jitter()).tolist() for s in sets},
                                 "margines": {s: (10 - base - 1.5 * harm(s, "margines") + jitter()).tolist() for s in sets},
                                 "suma": {s: (base + harm(s, "suma") + jitter()).tolist() for s in together},
                                 "pozne": {f"L{l}.H{h}": [0.1 + 0.2 * (l == 20 and h == 3)] * n for l in range(19, 30) for h in range(9)}}
    return out


H, OTHER = "L17.H4", "L17.H5"
BH, ABH = (*g.B, H), (*g.A, *g.B, H)


def both(names, v, kind="powtorka", method=None, tables=("blad", "margines")):
    return {(kind, method, t, names): v for t in tables}


class JudgeTest(unittest.TestCase):
    def verdict(self, change=None, h=H, **o):
        return g.judge(raw(change, **o), draws=1500)["zestawy"][h]["werdykt"]

    def test_lists(self):
        self.assertEqual((len(g.SINGLE), len(g.PAIRS), len(g.rivals(g.MAIN[2])[0]), len(g.rivals(g.MAIN[2])[1]), len(g.rivals(g.MAIN[0])[0])), (8, 28, 15, 12, 6))
        self.assertEqual(len(g.expected("powtorka", "srednia")[0]), 3 + 2 * 36 + 2 * 3)

    def test_nothing_there(self):
        v = self.verdict()
        self.assertEqual((v["P1a"], v["P1b"], v["P2"], v["bez_powtorki_blisko_zera"]), ("nie", "nie", "nie dotyczy", True))
        self.assertFalse(v["P1a_wyroznia_sie"])

    def test_additive_road_is_a_road_without_interaction(self):
        """Szkoda jest duża, ale suma logitów przewiduje ją w całości. P1a: tak. P1b: nie."""
        v = self.verdict({**both(BH, 0.6, tables=("blad", "margines", "suma")), **both(ABH, -0.6, tables=("blad", "margines", "suma"))})
        self.assertEqual((v["P1a"], v["P1a_wyroznia_sie"], v["P1b"], v["P2"], v["P2_znika"]), ("tak", True, "nie", "zależy", True))

    def test_interaction(self):
        v = self.verdict(both(BH, 0.6))
        self.assertEqual((v["P1a"], v["P1b"], v["P1b_wyroznia_sie"], v["P2"], v["P2_znika"]), ("tak", "tak", True, "nie zależy", False))

    def test_weak(self):
        self.assertEqual(self.verdict(both(BH, 0.22))["P1a"], "słabo")

    def test_both_methods_and_both_measures_are_needed(self):
        self.assertEqual(self.verdict(both(BH, 0.6, method="dawca"))["P1a"], "nierozstrzygnięte")
        self.assertEqual(self.verdict(both(BH, 0.6, tables=("blad",)))["P1a"], "nierozstrzygnięte")

    def test_the_same_harm_without_repetition_does_not_count(self):
        v = self.verdict(both(BH, 0.6, kind=None))
        self.assertEqual((v["P1a"], v["P1b"], v["bez_powtorki_blisko_zera"]), ("nie", "nie", False))

    def test_equal_neighbour(self):
        v = self.verdict({**both(BH, 0.6), **both((*g.B, "L17.H0"), 0.6)})
        self.assertEqual((v["P1a"], v["P1a_wyroznia_sie"], v["P1b_wyroznia_sie"]), ("tak", False, False))

    def test_pair(self):
        r = g.judge(raw(both(BH, 0.6)), draws=1500)["zestawy"][f"{H}+{OTHER}"]
        self.assertTrue(r["werdykt"]["P1a_wyroznia_sie"])
        self.assertLess(r["wobec_par_z_jedna_z_nich"]["v"]["L17.H0+L17.H4"]["srednia"]["przedzial"][0], 0)   # Para nic nie dodaje do samej 17/4.

    def test_noise_means_undecided(self):
        self.assertEqual(self.verdict(both(BH, 0.2), noise=1.0)["P1a"], "nierozstrzygnięte")

    def test_no_room(self):
        self.assertEqual(self.verdict(both((*g.A, *g.B), -1.2))["P1a"], "nierozstrzygnięte")

    def test_missing_numbers_stop_the_judge(self):
        for spoil in (lambda r: r["powtorka"]["dawca"]["blad"].pop(H), lambda r: r["bez_powtorki"]["srednia"]["suma"][f"{'+'.join(BH)}"].pop(),
                      lambda r: r["powtorka"].pop("zero"), lambda r: r["powtorka"]["zero"]["margines"].__setitem__(H, [float("nan")] * 64)):
            r = raw()
            spoil(r)
            with self.assertRaises(ValueError):
                g.judge(r, draws=10)

    def test_later_heads_and_power(self):
        r = raw()
        top = g.judge(r, draws=200)["P3_tylko_opis"]["powtorka"]["srednia"][0]
        self.assertEqual((top["glowica"], round(top["zmiana"]["wartosc"], 6)), ("L20.H3", 0.2))
        p = g.power(r)[H]["S"]
        self.assertAlmostEqual(p["szansa_tak_gdy_efekt_rowny_progowi"], g.LEVEL / 2, places=6)
        self.assertGreater(p["efekt_dajacy_tak_w_80_proc"], g.NATS)


if __name__ == "__main__":
    unittest.main()
