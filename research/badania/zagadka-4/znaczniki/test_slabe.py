"""Made-up raw files with a known answer."""
import json, os, tempfile, unittest
import numpy as np
import slabe as s

def raw(kind, seed=0, n=64, half=32, strong=True):
    g = np.random.default_rng(seed); force = g.uniform(.3, 1, n); grow = np.abs(g.normal(0, .085, (n, 2 * half))) * force[:, None]
    if strong:
        for t in range(0, n, 3): grow[t, g.integers(2 * half)] = .35
    grow = np.where((grow > .19) & (grow < .3), .19, grow) if strong else np.minimum(grow, .19); base = g.uniform(0, .05, grow.shape); k = np.arange(half - 1); by = g.normal(0, 1, (n, half - 1)); able = g.normal(6, 1, n)
    if kind == "weak": by += 1.5 * grow.sum(1)[:, None]
    if kind == "constant": by += 3 + g.normal(0, 1, n)[:, None]
    if kind == "strong only": by += 2 + 5 * (grow > .25).sum(1)[:, None]
    if kind == "ability": able = able + 12 * (force - .65); by += (able - 3)[:, None]
    if kind == "copied": by += 3 + 20 * grow[:, 1 + k]
    if kind == "current": by += 3 + 20 * grow[:, half + k]
    if kind == "before": by += 3 + 20 * grow[:, k]
    if kind == "less": by += 9 - 1.5 * grow.sum(1)[:, None]
    zero = able[:, None] + np.zeros((n, half - 1)); c = lambda x: {"lead": x.mean(1).tolist(), "by word": x.tolist()}; m = {}
    for d in ("0.0", "0.5", "1.0", "1.5"): m[f"L2 at {d}"] = (base + grow * float(d)).tolist(); m[f"L11 at {d}"] = np.zeros(grow.shape).tolist()
    v = {"clean": c(zero - by), "note times 0.0": c(zero), "note times 0.5": c(zero - by / 9), "note times 1.5": c(zero - 2 * by), "L2.MLP held": c(zero), "marks": m, **{f"L2.MLP random {i}": c(zero - by - 4 + g.normal(0, 1, by.shape)) for i in range(4)}}
    return dict(values=v, texts_done=n, words=[[0]] * n, config=dict(asked=[2, 11]))

def write(p, d):
    with open(p, "w") as f: json.dump(d, f)

s.DRAWS = 2000

def run(*a, **k):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.json"); write(p, raw(*a, **k)); return s.analyse(s.load(p))

class T(unittest.TestCase):
    def test_spearman(self):
        x = np.array([1., 2, 2, 4, 9]); self.assertEqual(s.ranks(x)[0].tolist(), [1, 2.5, 2.5, 4, 5]); self.assertAlmostEqual(float(s.spearman(x, x ** 3)[0]), 1); self.assertAlmostEqual(float(s.spearman(x, -x)[0]), -1)
        self.assertAlmostEqual(float(s.spearman(np.array([1., 2, 3, 4]), np.array([1., 3, 2, 4]))[0]), .8)   # 1 - 6 * 2 / (4 * 15)
    def test_weak_marks_harm(self):
        r = run("weak"); self.assertEqual((s.verdict(r["main"]), s.verdict(r["main_calm"])), ("rośnie", "rośnie")); self.assertLess(abs(r["line"]["left"]), .15); self.assertAlmostEqual(r["line"]["slope"], 1.5, delta=.15); self.assertEqual(r["calm"], 42)
        self.assertTrue(all(abs(x["per_tenth"]) < .15 for x in r["local"].values()))
    def test_less(self): self.assertEqual(s.verdict(run("less")["main"]), "maleje")
    def test_no_relation_is_rarely_called_one(self):
        got = [run("constant", i) for i in range(12)]; self.assertLessEqual(sum(s.verdict(r["main"]) != "nie widać związku" for r in got), 3); self.assertLessEqual(sum(s.verdict(r["main_calm"]) != "nie widać związku" for r in got), 3); self.assertGreater(np.median([r["line"]["left"] for r in got]), .7)
    def test_only_strong_marks(self):
        r = run("strong only"); self.assertGreater(r["other"]["mocne znaczniki L2"]["lo"], .5); self.assertEqual(s.verdict(r["main_calm"]), "nie widać związku")
    def test_ability_makes_a_false_relation_and_is_removed(self):
        r = run("ability", 1); self.assertEqual(s.verdict(r["main"]), "rośnie"); self.assertLess(r["other"]["po odjęciu mocnych znaczników i jakości kopiowania"]["lo"], 0)
    def test_places(self):
        for kind, name in (("current", "słowo bieżące"), ("copied", "słowo do skopiowania"), ("before", "słowo przed nim")):
            r = run(kind)["local"]; self.assertAlmostEqual(r[name]["per_tenth"], 2, delta=.25); self.assertTrue(all(x["range"][0] < 0.1 for k, x in r.items() if k != name), r)
    def test_no_crossing_at_all(self): self.assertEqual(run("weak", strong=False)["calm"], 64)
    def test_damage(self):
        d = raw("weak"); d["texts_done"] = 40
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "r.json"); write(p, d); self.assertRaises(AssertionError, s.load, p)

if __name__ == "__main__": unittest.main()
