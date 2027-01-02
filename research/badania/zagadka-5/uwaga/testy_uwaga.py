"""Tests on made-up numbers. An own slow recount, planted answers, and raw files of the real program on synthetic networks (if given)."""
import contextlib, io, json, random, sys, tempfile, unittest
from pathlib import Path
import numpy as np
import uwaga as u

HEADS, N = 63, 64
def made(marks, first, seed=0, n=N, noise=.02):
    """A raw file in which controls move the attention by these parts of what the pair does."""
    g = np.random.default_rng(seed); base = {u.FIRST: .6 + .02 * g.standard_normal((n, HEADS)), u.MARKS: .05 + .01 * g.standard_normal((n, HEADS)), "L16.H0 margin": g.standard_normal(n), "L18.H7 margin": g.standard_normal(n), "lead": 1 + g.standard_normal(n)}
    size = g.gamma(4, .25, (n, 1)); head = g.uniform(.5, 1.5, (1, HEADS))
    def cond(a, b, harm, drop): return {u.FIRST: base[u.FIRST] - .2 * b * size * head + noise * g.standard_normal((n, HEADS)), u.MARKS: base[u.MARKS] + .13 * a * size * head + noise * g.standard_normal((n, HEADS)), "L16.H0 margin": base["L16.H0 margin"] - drop * size[:, 0], "L18.H7 margin": base["L18.H7 margin"] - 2 * drop * size[:, 0], "lead": base["lead"] - harm * size[:, 0]}
    v = {u.NONE: base, u.NOTE: cond(1, 1, 3, 1), "pair": cond(1, 1, 1.7, 1), "mark only": cond(1, 1, 2.1, 1), "pair times 1.5": cond(1.2, 1.2, 3.6, 1.5), "pair turned round": cond(-.5, .2, 1, .4)}
    for q, k in enumerate(u.KINDS):
        for d in range(8): v[f"{k} {d}"] = cond(marks[q], first[q], 4 + .1 * d, 1.2)
    return v

def raw(v, **more): return json.dumps(dict(format="zagadka 5 raw 1", texts_done=len(v["pair"]["lead"]), words=[[1]] * len(v["pair"]["lead"]), values={c: {k: np.asarray(x).tolist() for k, x in q.items()} for c, q in v.items()}) | more)

class Answers(unittest.TestCase):
    def test_planted(self):
        H, L, B, P = u.HALF, u.LITTLE, u.BACK, "od 15% do połowy"; more, same, none = "inne zmiany psują kopiowanie prawie bez", "średnia uwaga głowic", u.NO_ANSWER
        for marks, first, want, words in (((0, 0), (1, 1), more, (L, H)), ((-.5, -.5), (0, 0), more, (B, L)), ((0, -.5), (-1, .3), more, (L, B)), ((1, 1), (1, 1), same, (H, H)), ((2, .8), (.8, 2), same, (H, H)), ((.3, .3), (1, 1), none, (P, H)), ((1, 1), (.3, .3), none, (H, P)), ((0, 1), (1, 1), none, (L, H)), ((1, 0), (1, 1), none, (H, H)), ((1, 1), (1, 0), none, (H, H)), ((.5, .5), (1, 1), none, ("nierozstrzygnięte", H))):
            r = u.analyse(made(marks, first)); self.assertTrue(r["conclusion"].startswith(want), (marks, first)); self.assertEqual(tuple(r["questions"][u.KINDS[0]][k]["verdict"] for k in (u.MARKS, u.FIRST)), words, (marks, first))
        self.assertTrue(u.analyse(made((0, 0), (1, .3)))["conclusion"].endswith(f"other neurons {H}, random direction {P}"))
    def test_few_heads(self):
        v = made((0, 0), (1, 1)); top = (v["pair"][u.MARKS] - v[u.NONE][u.MARKS]).mean(0).max(); v["random direction 6"][u.MARKS][:, 7] = v[u.NONE][u.MARKS][:, 7] + .6 * top; r = u.analyse(v); self.assertEqual(r["questions"]["random direction"][u.MARKS]["verdict"], u.LITTLE); self.assertEqual(r["conclusion"], u.NO_ANSWER); x = r["draws"]["random direction"]["random direction 6"]; self.assertAlmostEqual(x["top"], .6 * top, 9); self.assertAlmostEqual(r["questions"]["random direction"]["strongest head"], .6, 9); self.assertEqual(r["lines"]["pair"]["heads_up"], 63); self.assertLess(x["heads_up"], 12)
    def test_single_directions_and_weak_controls(self):
        v = made((0, 0), (1, 1)); self.assertTrue(u.analyse(v)["conclusion"].startswith("inne zmiany psują kopiowanie prawie bez")); base = v[u.NONE][u.MARKS]
        for d, sign in enumerate((1, -1) * 4): v[f"random direction {d}"][u.MARKS] = base + sign * (v["pair"][u.MARKS] - base)
        r = u.analyse(v); self.assertEqual(r["questions"]["random direction"][u.MARKS]["verdict"], u.LITTLE); self.assertEqual(r["conclusion"], "brak prostego wniosku")   # they cancel in the mean
        v = made((0, 0), (1, 1)); v["random direction 1"][u.MARKS] = v[u.NONE][u.MARKS] + .6 * (v["pair"][u.MARKS] - v[u.NONE][u.MARKS]).mean(1, keepdims=True); r = u.analyse(v); self.assertLess(r["questions"]["random direction"]["strongest head"], .5); self.assertEqual(r["questions"]["random direction"][u.MARKS]["verdict"], u.LITTLE); self.assertEqual(r["conclusion"], u.NO_ANSWER)   # one direction, evenly over heads
        v = made((1, 1), (1, 1)); v["other neurons 2"][u.FIRST] = v[u.NONE][u.FIRST].copy(); r = u.analyse(v); self.assertEqual(r["questions"]["other neurons"][u.FIRST]["verdict"], u.HALF); self.assertEqual(r["conclusion"], "brak prostego wniosku")
        for a in ((0, 0), (1, 1)):
            v = made(a, (1, 1))
            for d in range(8): v[f"other neurons {d}"]["lead"] = v[u.NONE]["lead"] - .4 * (v[u.NONE]["lead"] - v[u.NOTE]["lead"])
            self.assertEqual(u.analyse(v)["conclusion"], "brak prostego wniosku")
    def test_borders(self):
        for rng, want in (([.5, .9], u.HALF), ([.499, .9], "nierozstrzygnięte"), ([.15, .5], "od 15% do połowy"), ([.149, .5], "nierozstrzygnięte"), ([.15, .501], "nierozstrzygnięte"), ([-.15, .15], u.LITTLE), ([-.151, .15], "nierozstrzygnięte"), ([-.1, .151], "nierozstrzygnięte"), ([-.9, -.15], u.BACK), ([-.9, -.149], "nierozstrzygnięte"), ([float("nan")] * 2, "nierozstrzygnięte")): self.assertEqual(u.verdict(dict(range=rng)), want, rng)
    def test_no_interval_over_zero(self):
        ix = np.random.default_rng(0).integers(6, size=(500, 6)); self.assertTrue(np.isnan(u.ratio(np.ones(6), np.array([1., -1, 1, -1, 1, .5]), ix)["range"]).all()); self.assertEqual(u.ratio(np.ones(6), -2 * np.ones(6), ix), dict(share=-.5, range=[-.5, -.5]))
    def test_no_shift_with_the_pair(self):
        v = made((1, 1), (1, 1)); v["pair"][u.MARKS] = v[u.NONE][u.MARKS] + np.random.default_rng(1).standard_normal((N, HEADS)); r = u.analyse(v); self.assertEqual(r["questions"][u.KINDS[0]][u.MARKS]["verdict"], "nierozstrzygnięte"); self.assertEqual(r["conclusion"], "brak prostego wniosku")

class Recount(unittest.TestCase):
    def test_by_plain_loops(self):
        v = made((.4, .9), (1.3, .2), 3, 9); r = u.analyse(v); mean = lambda x: sum(x) / len(x); v2 = {c: {k: np.asarray(x).tolist() for k, x in q.items()} for c, q in v.items()}
        shift = lambda c, k: mean([mean([v2[c][k][t][h] - v2[u.NONE][k][t][h] for h in range(HEADS)]) for t in range(9)]); harm = lambda c: mean([v2[u.NONE]["lead"][t] - v2[c]["lead"][t] for t in range(9)])
        def corr(a, b): ma, mb = mean(a), mean(b); return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** .5
        prof = lambda cs, k: [mean([mean([v2[c][k][t][h] - v2[u.NONE][k][t][h] for t in range(9)]) for c in cs]) for h in range(HEADS)]
        for q in u.KINDS:
            cs = [f"{q} {d}" for d in range(8)]
            for k, short in ((u.MARKS, "marks"), (u.FIRST, "first")):
                self.assertAlmostEqual(r["questions"][q][k]["share"], mean([shift(c, k) for c in cs]) / shift("pair", k), 9); self.assertAlmostEqual(r["lines"][q][short], mean([shift(c, k) for c in cs]), 12); self.assertAlmostEqual(r["lines"][q]["heads_" + short], corr(prof(cs, k), prof([u.NOTE], k)), 9)
                for c in cs: self.assertAlmostEqual(r["draws"][q][c][short], shift(c, k), 12)
            self.assertAlmostEqual(r["lines"][q]["harm"], mean([harm(c) for c in cs]) / harm(u.NOTE), 9); self.assertAlmostEqual(r["lines"][q]["margins"]["L18.H7"], mean([mean([v2[c]["L18.H7 margin"][t] - v2[u.NONE]["L18.H7 margin"][t] for t in range(9)]) for c in cs]), 9); self.assertAlmostEqual(r["questions"][q]["harm"], r["lines"][q]["harm"], 12)
        for c in (*u.KNOWN, "pair times 1.5", "pair turned round"): self.assertAlmostEqual(r["lines"][c]["harm"], harm(c) / harm(u.NOTE), 9); self.assertAlmostEqual(r["lines"][c]["marks"], shift(c, u.MARKS), 12)
        g = random.Random(2); tx = {k: [[mean([mean([v2[c][k][t][h] - v2[u.NONE][k][t][h] for h in range(HEADS)]) for c in cs]) for t in range(9)] for cs in ([f"{u.KINDS[0]} {d}" for d in range(8)], ["pair"])] for k in (u.MARKS, u.FIRST)}   # the interval, by another random generator
        for k in tx:
            got = []
            for _ in range(20000): i = [g.randrange(9) for _ in range(9)]; got.append(sum(tx[k][0][t] for t in i) / sum(tx[k][1][t] for t in i))
            got.sort(); want = r["questions"][u.KINDS[0]][k]["range"]; self.assertAlmostEqual(got[500], want[0], delta=(got[19500] - got[500]) * .03); self.assertAlmostEqual(got[19500], want[1], delta=(got[19500] - got[500]) * .03)

class Files(unittest.TestCase):
    def run_main(self, text, *a):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "raw.json"; p.write_text(text, "utf-8"); f = io.StringIO(); f.reconfigure = lambda **_: None
            with contextlib.redirect_stdout(f): u.main([str(p), *a])
            return f.getvalue()
    def test_print(self):
        v = made((0, 0), (1, 1)); t = self.run_main(raw(v)); self.assertIn("WNIOSEK: inne zmiany psują kopiowanie prawie bez", t); self.assertEqual(t.count("random direction"), 11); self.assertEqual(t.count(": harm "), 23)
        t = self.run_main(raw(v), "table").split("\n"); self.assertEqual(len(t[2:-2]), N); r = u.analyse(v); a = np.array([x.split() for x in t[2:-2]], float).mean(0) / 1e4
        for i, (c, k) in enumerate([(c, k) for k in ("marks", "first") for c in ("pair", *u.KINDS)]): self.assertAlmostEqual(a[i], r["lines"][c][k], 5)
    def test_refusals(self):
        v = made((0, 0), (1, 1), n=5)
        for more in (dict(texts_done=4), dict(format="zagadka 5")): self.assertRaises(AssertionError, self.run_main, raw(v, **more))
        v["random direction 3"][u.MARKS][2, 5] = np.nan; self.assertRaises(AssertionError, u.analyse, v); v = made((0, 0), (1, 1), n=5); del v["random direction 3"]; self.assertRaises(AssertionError, u.analyse, v); self.assertRaises(SystemExit, u.main, []); self.assertRaises(SystemExit, u.main, ["x", "y"])

if __name__ == "__main__": unittest.main()
