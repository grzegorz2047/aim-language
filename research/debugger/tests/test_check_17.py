"""Test 17/4 i 17/5: pomiar zgodny z osobnym rachunkiem w FP64 i ocena na sztucznych liczbach o znanym werdykcie. Bez modelu SmolLM2."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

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


def with_words(m, count=400):
    """Mała sieć z udawanym słownikiem: słowa z trzech liter i kilka tokenów, których nie wolno losować."""
    letters = "abcdefghij"
    vocab = {f"Ġ{a}{b}{c}": n + 5 for n, (a, b, c) in enumerate((a, b, c) for a in letters for b in letters for c in letters) if n < count}
    m.emb = np.random.default_rng(9).normal(0, 0.05, (count + 5, m.cfg.width)).astype(np.float32)
    m.tokenizer = SimpleNamespace(get_vocab=lambda: {**vocab, "abc": 1, "Ġab": 2, "ĠAbc": 3})
    return m


class TextTest(unittest.TestCase):
    def setUp(self):
        self.m = with_words(synthetic.control(3))

    def test_twins(self):
        t = g.twins(self.m, 1, 2, 6)
        same, other = t["powtorka"], t["bez_powtorki"]
        self.assertTrue(np.array_equal(same[:, 1:33], same[:, 33:]))
        self.assertTrue(np.array_equal(same[:, 33:], other[:, 33:]))
        for row in other:
            self.assertEqual(len(set(row[1:])), 64)   # 32 inne słowa, bez wspólnych z drugą połową.
        self.assertTrue((other[:, 0] == 0).all() and (other[:, 1:] >= 5).all())

    def test_donors(self):
        seeds = (1, 2, 3, 4, 5, 12)
        texts, donors = g.material(self.m, seeds)
        pool = g.twins(self.m, 3, 4, 12)["bez_powtorki"]
        self.assertTrue(np.array_equal(texts["powtorka"], g.twins(self.m, 1, 2, 12)["powtorka"]))
        self.assertFalse(np.array_equal(donors, pool))
        self.assertEqual(sorted(map(tuple, donors)), sorted(map(tuple, pool)))
        self.assertTrue(all(len(set(row[1:])) == 64 for row in donors))
        self.assertTrue(np.array_equal(donors, g.material(self.m, seeds)[1]))

    def test_means(self):
        with mock.patch.multiple(g, A=("L0.H0",), B=("L1.H0",), FREE=("L1.H1", "L2.H3"), FIT=(1, 2, 5)):
            means = g.fit_means(self.m)
            for kind, ids in g.twins(self.m, 1, 2, 5).items():
                for h, l, i in (("L0.H0", 0, 0), ("L2.H3", 2, 3)):
                    want = np.mean([forward(self.m, row, {})[1][l][i] for row in ids], 0)
                    self.assertLess(abs(means[kind][h] - want).max(), 1e-5)

    def test_settings(self):
        """Zasady podają te liczby wprost. Zmiana w kodzie musi być zmianą zasad."""
        self.assertEqual((g.FIT, g.KNOWN, g.FINAL), ((1, 35, 32), (31, 36, 37, 38, 39, 64), (41, 47, 43, 44, 45, 256)))
        self.assertEqual((g.STRONG, g.WEAK, g.NATS, g.ROOM, g.CLAIMS, g.DRAWS, g.BOOT, g.LATE), (0.25, 0.10, 0.10, 0.3, 22, 50_000, 46, 19))
        self.assertEqual(g.LEVEL, 0.05 / 22)
        self.assertEqual((g.A, g.B, g.MAIN), (("L16.H0",), ("L17.H3", "L18.H6", "L18.H7"), (("L17.H4",), ("L17.H5",), ("L17.H4", "L17.H5"))))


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
        for j in range(33, 65):   # Tutaj właściwe słowo jest najlepszą odpowiedzią, więc konkurentem musi być drugie.
            texts["bez_powtorki"][0, j] = forward(m, texts["bez_powtorki"][0, :j], {})[0][-1].argmax()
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
    """Sztuczne liczby. Szkoda: B 4, A i B razem 5,3, reszta nic. Margines spada o tyle samo razy 1,5. Suma logitów trafia idealnie.
    Bliźniak nie ma czego kopiować, więc jego margines jest niski."""
    rng, change = np.random.default_rng(0), change or {}
    out = {}
    for kind in g.KINDS:
        rep = kind == "powtorka"
        base = rng.normal(1, 0.1, n)
        out[kind] = {"bez_zmian": {"blad": base.tolist(), "margines": ((10 if rep else -6) - base).tolist(), "pozne": {f"L{l}.H{h}": [0.1] * n for l in range(19, 30) for h in range(9)}}}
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
            out[kind][method] = {"blad": {s: (base + harm(s, "blad") + jitter()).tolist() for s in sorted(sets)},
                                 "margines": {s: ((10 if rep else -6) - base - 1.5 * harm(s, "margines") + jitter()).tolist() for s in sorted(sets)},
                                 "suma": {s: (base + harm(s, "suma") + jitter()).tolist() for s in sorted(together)},
                                 "pozne": {f"L{l}.H{h}": [0.1 + 0.2 * (l == 20 and h == 3)] * n for l in range(19, 30) for h in range(9)}}
    return out


H, OTHER = "L17.H4", "L17.H5"
BH, ABH = (*g.B, H), (*g.A, *g.B, H)


def both(names, v, kind="powtorka", method=None, tables=("blad", "margines")):
    return {(kind, method, t, names): v for t in tables}


ALL = ("blad", "margines", "suma")   # Czysta suma: szkoda jest, ale przewidują ją dodane logity.


class JudgeTest(unittest.TestCase):
    def result(self, change=None, h=H, **o):
        return g.judge(raw(change, **o), draws=3000)["zestawy"][h]

    def verdict(self, *args, **o):
        return self.result(*args, **o)["werdykt"]

    def check(self, change, h=H, noise=0.02, **want):
        got = self.verdict(change, h, noise=noise)
        self.assertEqual({k: got[k] for k in want}, want)

    def test_lists(self):
        self.assertEqual((len(g.SINGLE), len(g.PAIRS), len(g.rivals(g.MAIN[2])[0]), len(g.rivals(g.MAIN[2])[1]), len(g.rivals(g.MAIN[0])[0])), (8, 28, 15, 12, 6))
        self.assertEqual(len(g.expected("powtorka", "srednia")[0]), 3 + 2 * 36 + 2 * 3)

    def test_nothing_there(self):
        self.check(None, P1a="nie", P1a_na_tle="nie dotyczy", P1b="nie", P1b_na_tle="nie dotyczy", P2="nie dotyczy", bez_A="nie dotyczy", bez_powtorki="blisko zera")

    def test_additive_road_is_a_road_without_interaction(self):
        self.check({**both(BH, 0.6, tables=ALL), **both(ABH, -0.6, tables=ALL)}, P1a="tak", P1a_na_tle="wyróżnia się", P1b="nie", P2="zależy", bez_A="znika")

    def test_interaction(self):
        self.check(both(BH, 0.6), P1a="tak", P1b="tak", P1b_na_tle="wyróżnia się", P2="nie zależy", bez_A="zostaje")

    def test_opposite_interaction(self):
        down = both(BH, 0.5, tables=("suma",))
        self.check(down, P1b="odwrotnie", P1b_na_tle="wyróżnia się")
        self.check({**down, **{k: 0.9 for x in g.SINGLE[:3] for k in both((*g.B, *x), 0, tables=("suma",))}}, P1b="odwrotnie", P1b_na_tle="nie wyróżnia się")

    def test_weak(self):
        self.check(both(BH, 0.22), P1a="co najmniej słabo")

    def test_both_methods_and_both_measures_are_needed(self):
        self.check(both(BH, 0.6, method="dawca"), P1a="nierozstrzygnięte", P1b="nierozstrzygnięte")
        self.check(both(BH, 0.6, tables=("blad",)), P1a="nierozstrzygnięte")
        self.check(both(BH, 0.6, tables=("margines",)), P1a="nierozstrzygnięte")

    def test_the_same_harm_without_repetition_does_not_count(self):
        self.check(both(BH, 0.6, kind=None), P1a="nierozstrzygnięte", P1b="nierozstrzygnięte", bez_powtorki="działa też poza kopiowaniem")

    def test_effect_only_without_repetition_gives_no_yes(self):
        """Sama różnica wobec bliźniaka nie wystarcza, gdy na powtórkach nic się nie dzieje."""
        self.check(both(BH, -0.6, kind="bez_powtorki"), P1a="nierozstrzygnięte", P1b="nierozstrzygnięte", P2="nie dotyczy")

    def test_what_is_left_without_a(self):
        for left, p2, fate in ((-0.6, "zależy", "znika"), (-0.47, "zależy", "nierozstrzygnięte"), (-1.0, "zależy", "znika, a brak H nawet pomaga"), (-0.3, "zależy", "zostaje"),
                               (0.0, "nie zależy", "zostaje"), (0.6, "odwrotnie", "zostaje")):
            self.check({**both(BH, 0.6), **both(ABH, left)}, P2=p2, bez_A=fate)

    def test_small_effect_that_vanishes_is_not_called_independent(self):
        self.check({**both(BH, 0.155), **both(ABH, -0.125)}, noise=0.005, P1a="co najmniej słabo", P2="nierozstrzygnięte")

    def test_twin_counts_in_every_measure(self):
        r = self.result({**both(BH, 0.6), **both(ABH, 0.3, kind="bez_powtorki", tables=("blad", "margines"))})["miary"]["srednia"]
        for key, want in (("V_bez_A", (0.6 - 0.3) / 1.3), ("dV", 0.3 / 1.3), ("S_bez_A", 0.3), ("dS", 0.3)):
            self.assertAlmostEqual(r["roznica"][key]["wartosc"], want, delta=0.03)
            self.assertAlmostEqual(r["roznica"][key]["wartosc"], r["powtorka"][key]["wartosc"] - r["blizniak"][key]["wartosc"], places=9)

    def test_nothing_left_to_lose(self):
        """Bez A i B kopiowanie znika całkiem. Brak skutku H niczego wtedy nie mówi."""
        change = {**both(BH, 0.6), **both(ABH, -0.6), **both((*g.A, *g.B), -7.5 / 1.5, kind="bez_powtorki", tables=("margines",))}
        self.check(change, P2="nierozstrzygnięte, bo nie wykazano, że bez A i B jest co tracić", bez_A="nierozstrzygnięte")

    def test_equal_neighbour(self):
        same = {**both(BH, 0.6), **both((*g.B, "L17.H0"), 0.6)}
        self.assertIn(self.verdict(same)["P1a_na_tle"], ("nie wykazano, że się wyróżnia", "nie wyróżnia się"))
        self.check({**both(BH, 0.6), **both((*g.B, "L17.H0"), 0.9)}, P1a="tak", P1a_na_tle="nie wyróżnia się")

    def test_neighbour_is_compared_after_subtracting_its_twin(self):
        only_twin = {**both(BH, 0.6), **both((*g.B, "L17.H0"), 0.9, kind=None)}
        self.check(only_twin, P1a="tak", P1a_na_tle="wyróżnia się")

    def test_pair(self):
        name = f"{H}+{OTHER}"
        r = self.result(both(BH, 0.6), name)
        self.assertEqual((r["werdykt"]["P1a_na_tle"], r["werdykt"]["para"]), ("wyróżnia się", "nie wykazano, że daje więcej niż jedna z głowic"))
        self.assertAlmostEqual(r["wobec_par_z_jedna_z_nich"]["L17.H0+L17.H4"]["srednia"]["wartosc"], 0, delta=0.03)
        self.check({**both(BH, 0.6), **both((*g.B, OTHER), 0.4)}, name, para="daje więcej niż każda z głowic osobno")

    def test_noise_means_undecided(self):
        self.check(both(BH, 0.2), noise=1.0, P1a="nierozstrzygnięte", bez_powtorki="nierozstrzygnięte")

    def test_no_room(self):
        self.check(both((*g.A, *g.B), -1.2), P1a="nierozstrzygnięte")
        self.check({**both(BH, 0.6), **both((*g.A, *g.B), -1.2, tables=("margines",))}, P1a="nierozstrzygnięte")

    def test_missing_numbers_stop_the_judge(self):
        for spoil in (lambda r: r["powtorka"]["dawca"]["blad"].pop(H), lambda r: r["bez_powtorki"]["srednia"]["suma"][f"{'+'.join(BH)}"].pop(),
                      lambda r: r["powtorka"].pop("zero"), lambda r: r["powtorka"]["zero"]["margines"].__setitem__(H, [float("nan")] * 64),
                      lambda r: r["powtorka"]["bez_zmian"]["pozne"].pop("L20.H3"), lambda r: r.pop("bez_powtorki"), lambda r: r["powtorka"]["srednia"]["pozne"].pop("L20.H3")):
            r = raw()
            spoil(r)
            with self.assertRaises(ValueError):
                g.judge(r, draws=10)
        g.complete(raw(), 64)
        with self.assertRaises(ValueError):   # Wszystkie listy równe, ale za krótkie.
            g.complete(raw(), 65)

    def test_later_heads(self):
        top = g.judge(raw(), draws=200)["tylko_opis"]["P3"]["powtorka"]["srednia"][0]
        self.assertEqual((top["glowica"], round(top["zmiana"]["wartosc"], 6)), ("L20.H3", 0.2))

    def test_interval_level(self):
        """Poziom przedziału na liczbach o znanym rozkładzie."""
        y = np.random.default_rng(3).normal(0, 1, 400)
        e = y.std(ddof=1) / 20
        for boot in (g.Boot(400, 20_000), g.Normal()):
            a, b = boot.show(y)["przedzial"]
            self.assertAlmostEqual((b - a) / 2 / e, 3.05, delta=0.12)
        d = np.random.default_rng(4).normal(5, 1, 400)
        a, b = g.Boot(400, 20_000).show(y + d, d)["przedzial"], g.Normal().show(y + d, d)["przedzial"]
        self.assertLess(abs(np.subtract(a, b)).max(), 0.01)

    def test_power(self):
        p = g.power(raw(), n=64, times=10)[H]
        self.assertEqual((p["P1a"]["0"], p["P1a"]["0.4"], p["P1b"]["0.4"], p["P2"]["0"], p["bez_A"]["0"]), ({"nie": 1}, {"tak": 1}, {"tak": 1}, {"nie zależy": 1}, {"znika": 1}))
        self.assertEqual((p["P1a_na_tle"]["0.1"], p["P1b_na_tle"]["0.1"]), ({"wyróżnia się": 1}, {"wyróżnia się": 1}))
        self.assertNotIn("tak", p["P1a"]["0.25"])


class VersionTest(unittest.TestCase):
    """Zmiana samego tekstu zasad albo samego kodu zatrzymuje wznowienie i ocenę."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        names = {k: Path(folder.name) / getattr(g, k).name for k in ("RULES", "RAW", "STARTS", "PART")}
        for k, v in {**names, "FINAL": (*g.FINAL[:-1], 64), "DRAWS": 50, "git": lambda *a: ""}.items():
            patch = mock.patch.object(g, k, v)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(g, "frozen", lambda checked: "commit")
        patch.start()
        self.addCleanup(patch.stop)
        g.RULES.write_bytes("Próg 0,25\n".encode())
        self.sums = {"kod": g.code_digest(), "zasady": g.rules_digest()}

    def test_only_the_rules_text_changes(self):
        g.opening(self.sums, "commit")
        g.write(g.PART, {**self.sums, "dane": raw()})
        starts, part = g.opening(self.sums, "commit")   # Ta sama wersja: wznowienie działa.
        self.assertEqual((len(starts), starts[1]["gotowe_ciagi"]), (2, 64))
        g.write(g.RAW, {"sumy": self.sums, "starty": starts, "dane": part})
        with mock.patch.object(g, "judge", lambda r: {"ok": True}):
            self.assertTrue(g.grade()["ok"])
            g.RULES.write_bytes("Próg 0,25\r\n".encode())   # Same końce wierszy to nie zmiana.
            self.assertTrue(g.grade()["ok"])
            g.RULES.write_bytes("Próg 0,20\n".encode())
            with self.assertRaisesRegex(SystemExit, "Zasady"):
                g.grade()
        new = {**self.sums, "zasady": g.rules_digest()}
        with self.assertRaisesRegex(SystemExit, "wcześniejszy start"):
            g.opening(new, "nowy commit")
        saved = g.STARTS.read_bytes()
        g.STARTS.unlink()
        with self.assertRaisesRegex(SystemExit, "brakuje zapisu startów"):   # Usunięty zapis startów nie otwiera drogi od nowa.
            g.opening(new, "nowy commit")
        g.PART.unlink()
        with mock.patch.object(g, "git", lambda *a: "commit z zapisem startów"), self.assertRaisesRegex(SystemExit, "brakuje zapisu startów"):
            g.opening(new, "nowy commit")
        g.STARTS.write_bytes(b"[]")
        g.write(g.PART, {**self.sums, "dane": raw()})
        with self.assertRaisesRegex(SystemExit, "zapis części"):
            g.opening(new, "nowy commit")
        g.STARTS.write_bytes(saved)

    def test_grade_checks_every_start(self):
        starts, _ = g.opening(self.sums, "commit")
        g.write(g.RAW, {"sumy": self.sums, "starty": [{**starts[0], "kod": "inny"}], "dane": raw()})
        with self.assertRaisesRegex(SystemExit, "start pomiaru"):
            g.grade()

    def test_only_the_code_changes(self):
        g.opening(self.sums, "commit")
        with self.assertRaisesRegex(SystemExit, "Kod"):
            g.opening({**self.sums, "kod": "inny"}, "commit")


class FreezeTest(unittest.TestCase):
    def test_frozen_only_when_committed_and_pushed(self):
        with tempfile.TemporaryDirectory() as folder:
            home, remote = Path(folder) / "praca", Path(folder) / "zdalne"

            def git(*args, cwd=home):
                subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@example.com", "-c", "commit.gpgsign=false", *args], cwd=cwd, check=True, capture_output=True)
            (home / "checks").mkdir(parents=True)
            (home / "netdbg").mkdir()
            for f in g.CODE:
                shutil.copy(g.ROOT / f, home / f)
            rules = home / "checks" / "KRYTERIA-17.md"
            rules.write_text("suma-a suma-b\n", "utf-8")
            subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
            git("init", "-q", "-b", "praca")
            git("remote", "add", "origin", str(remote))
            sums = {"nowe": "suma-a", "kod": "suma-b", "zasady": "tego nie ma w tekście"}
            with mock.patch.multiple(g, ROOT=home, RULES=rules):
                with self.assertRaisesRegex(SystemExit, "bez commita"):
                    g.frozen(sums)
                git("add", "."); git("commit", "-qm", "zasady")
                with self.assertRaisesRegex(SystemExit, "wypchnięte"):
                    g.frozen(sums)
                git("push", "-q", "origin", "praca")
                self.assertEqual(len(g.frozen(sums)), 40)
                with self.assertRaisesRegex(SystemExit, "różnią się"):
                    g.frozen({**sums, "kod": "inna"})
                rules.write_text("suma-a suma-b, stan: szkic\n", "utf-8")
                with self.assertRaisesRegex(SystemExit, "szkic"):
                    g.frozen(sums)
                rules.write_text("suma-a suma-b, zmiana\n", "utf-8")
                with self.assertRaisesRegex(SystemExit, "bez commita"):
                    g.frozen(sums)

    def test_second_measurement_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            done = Path(folder) / "wynik.json"
            done.write_text("{}", "utf-8")
            with mock.patch.multiple(g, RAW=done, fetch=lambda: Path(folder), _digest=lambda p: g.FILES[p.name], Model=SimpleNamespace(load=lambda f: None)), \
                    mock.patch.object(sys, "argv", ["x", "pomiar"]), self.assertRaisesRegex(SystemExit, "Pomiar już był"):
                g.main()


if __name__ == "__main__":
    unittest.main()
