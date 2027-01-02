"""Known answers on synthetic networks. Run in the debugger tree next to zagadka.py: python testy.py"""
import copy, sys, unittest
import numpy as np
sys.path.insert(0, "research/debugger")
from netdbg import causes, synthetic
class Tok:
    def get_vocab(self): return {w: i for i, w in enumerate(synthetic.WORDS)}
synthetic._tokenizer = Tok
import zagadka as z
from netdbg.model import Piece, parse_piece as P
H = min(32, len(synthetic.WORDS) // 4)   # The same length as causes.repeated, so that the position means fit.

def net(seed, g=9., both=False):
    """L0.H0 previous word, L1.H0 copies. L0.H2 makes the first place attractive (sink). L0.H3 writes the same 'done' at every ordinary word,
    which also pulls L1.H0 to the first place. Built by an independent reviewer, 'both' added here."""
    c, rng = synthetic.CFG, np.random.default_rng([seed, 5]); w = synthetic._random(rng, .004); n = c.vocab
    b = np.linalg.qr(rng.standard_normal((c.width, c.width)))[0]; word, before = b[:n], b[n:2 * n]; always, isstart, sink, done = b[2 * n:2 * n + 4]
    emb = 2. * word + always; emb[0] += isstart; w["model.embed_tokens.weight"] = emb
    R = lambda l, k, i: w[f"model.layers.{l}.self_attn.{k}.weight"][i * 64:(i + 1) * 64]; O = lambda l, i: w[f"model.layers.{l}.self_attn.o_proj.weight"][:, i * 64:(i + 1) * 64]
    half = 32; fast, slow = np.arange(12), np.arange(12, half); turn = c.theta ** (-fast / half); pair = np.concatenate([slow, slow + half])[:n]
    R(0, "q_proj", 0)[fast] = 6 * always; R(0, "k_proj", 0)[fast] = 6 * np.cos(turn)[:, None] * always; R(0, "k_proj", 0)[fast + half] = 6 * np.sin(turn)[:, None] * always
    R(0, "v_proj", 0)[:n] = word; O(0, 0)[:, :n] = .4 * before.T
    for h in (2, 3): R(0, "q_proj", h)[fast] = 6 * always
    R(0, "k_proj", 1)[fast] = 6 * always; R(0, "v_proj", 1)[0] = isstart; R(0, "v_proj", 1)[1] = always - isstart
    O(0, 2)[:, 0] = .4 * sink; O(0, 3)[:, 1] = .4 * done
    if both: O(0, 2)[:, 1] = .4 * done; O(0, 3)[:, 1] = 0
    R(1, "q_proj", 0)[pair[1:]] = 4 * word[1:]; R(1, "k_proj", 0)[pair[1:]] = 4 * before[1:]
    R(1, "q_proj", 0)[pair[0]] = g * (3 * always + done); R(1, "k_proj", 0)[pair[0]] = .7 * sink + 2 * isstart
    R(1, "v_proj", 0)[1:n] = word[1:]; O(1, 0)[:, 1:n] = 1.5 * word[1:].T
    return synthetic._model(w, "two brakes")

CFG = dict(early=1, block=24, norms=(1,), extra="L0.MLP", control="L2.H1", brakes=["L0.H2", "L0.H3"], copy=("L1.H0",), watch=dict(previous=("L2.H0",), after=("L1.H0",)))

def study(m, seed, cfg=CFG, n=64):
    rng = np.random.default_rng(seed); s = np.stack([rng.permutation(np.arange(2, 40))[:H + 1] for _ in range(n)])
    return z.measure(m, s[:, :H], s[:, H], [list(map(int, x[:7])) for x in s[:5]], cfg)

class Riddle(unittest.TestCase):
    def test_known_places_and_reasons(self):
        for seed in range(3):
            out, plain, chk, geo, parts = study(net(seed), 50 + seed); r = z.judge(out, plain, geo, parts, CFG); B = r["brakes"]
            self.assertLess(max(chk.values()), z.EXACT); self.assertEqual(B["L0.H2"]["name"], "przez początek"); self.assertEqual(B["L0.H3"]["name"], "przez dalsze słowa")
            self.assertLess(abs(r["parts"]["L0.H3"]["mean"]["mean"]), .05); self.assertEqual(len(B["L0.H2"]["random_each"]), 8); self.assertEqual(r["place"]["verdict"], "mieszany")
            self.assertEqual(r["attention"]["verdict"], "przez uwagę tych głowic"); self.assertEqual(r["attention"]["brakes"], ["L0.H2"])
            self.assertGreater(r["blind"]["copy heads"]["mean"], 1); self.assertLess(abs(r["blind"]["control"]["mean"]), .2); self.assertEqual(r["D"]["verdict"], "winny token 0")
            self.assertGreater(out["L0.H2 first"]["L1.H0 on after"].mean(), out["start 0 | clean"]["L1.H0 on after"].mean() + .1)
            z.report(r, out, chk, parts, CFG) if seed == 0 and "-v" in sys.argv else None

    def test_wrong_heads_held_do_not_get_the_credit(self):
        cfg = dict(CFG, copy=("L2.H2",)); out, plain, chk, geo, parts = study(net(0), 9, cfg)
        self.assertEqual(z.judge(out, plain, geo, parts, cfg)["attention"]["verdict"], "nie przez nią")

    def test_runs_equal_batch_and_a_plain_loop(self):
        m = synthetic.control(3); n = z.Net(m); rows = np.random.default_rng(1).integers(0, 40, (3, 9)); clean = n.b.clean(rows); rng = np.random.default_rng(2)
        for p in causes.Causes(m).pieces:
            w = z.own(clean, p).copy(); w[:, 0] = rng.standard_normal(w[:, 0].shape); self.assertTrue(np.array_equal(n.run(clean, {p: w}), n.b.run(clean, {p: w})))
        h, seen = P("L1.H2"), {}; got = n.run(clean, hide=[h], see=lambda l, x, a: seen.__setitem__(l, a.copy()))
        self.assertTrue(np.isfinite(got).all()); self.assertEqual(seen[1][:, 2, 1:, 0].max(), 0); self.assertTrue((seen[1][:, 2, 0, 0] == 1).all()); self.assertTrue((seen[1][:, 1, 1:, 0] > 0).all())
        a, _ = n.b.attention(1, clean.resid[1]); hand = a[:, 2].astype(float); hand[:, 1:, 0] = 0; hand /= hand.sum(-1, keepdims=True); self.assertLess(abs(seen[1][:, 2] - hand).max(), 1e-6)
        one = n.run(clean, hold={h: hand.astype(np.float32)}); self.assertLess(abs(one - got).max(), 1e-5)

    def test_same_words_are_scored_for_every_start(self):
        words = np.random.default_rng(4).permutation(np.arange(1, 40))[:24].reshape(2, 12)
        for head in (np.zeros((2, 1), int), np.zeros((2, 0), int)):
            rows = z.build(words, head); at, target = z.places(rows, 12); self.assertTrue(np.array_equal(target, words[:, 1:]))
            for r, t, a in zip(rows, target, at): self.assertTrue(all(r[i] in r[:i] and r[i + 1] == x and list(r).index(r[i]) == i - 12 for i, x in zip(a, t)))

    def test_score_is_log_odds(self):
        m = synthetic.control(1); n = z.Net(m); rows = np.random.default_rng(1).integers(0, 40, (2, 6)); x = n.b.clean(rows).last; at = np.tile(np.arange(5), (2, 1)); lead, hit = n.score(x, at, rows[:, 1:])
        for t in range(2):
            for i in range(5):
                y = x[t, i].astype(float); y = y / np.sqrt((y ** 2).mean() + m.cfg.eps) * m.norm; l = m.emb.astype(float) @ y; p = np.exp(l - l.max()); p /= p.sum(); q = p[rows[t, i + 1]]
                self.assertAlmostEqual(lead[t, i], np.log(q / (1 - q)), 3); self.assertEqual(hit[t, i], p.argmax() == rows[t, i + 1])

    def test_random_change_has_the_length_of_the_removal(self):
        m = synthetic.control(0); clean = z.Net(m).b.clean(np.zeros((1, 3), int))
        for p in causes.Causes(m).pieces:
            w = z.own(clean, p)[0, 0]; d = z.shake(m, p, w, 1); self.assertAlmostEqual(np.linalg.norm(d) / z.size(m, p, w), 1, 3); self.assertFalse(np.allclose(z.shake(m, p, w, 2), d))
            o = z.own(clean, p).copy(); o[:, 0] = 0; part = m.layers[p.layer].o[:, p.index * 64:p.index * 64 + 64] @ w if p.kind == "H" else w   # pushing minus the write = zeroing it
            n = z.Net(m); self.assertLess(abs(n.run(clean, push={p: -part}) - n.run(clean, {p: o})).max(), 1e-4)
            o = m.layers[p.layer].o; self.assertAlmostEqual(z.size(m, p, w), float(np.linalg.norm(w if p.kind == "MLP" else o[:, p.index * 64:p.index * 64 + 64] @ w)), 4)

    def test_names(self):
        e = np.random.default_rng(0).standard_normal(64) * .05; t = 2 + e
        for a, b, want in ((1, 0, "przez początek"), (0, 1, "przez dalsze słowa"), (1.5, -.5, "przez początek, reszta przeciwnie"), (-.5, 1.5, "przez dalsze słowa, początek przeciwnie"), (1, 1, "wystarcza każda z dwóch grup"),
                           (.1, .1, "tylko razem"), (-.5, .2, "przeciwne skutki"), (.5, .5, "po części tu i tu"), (.75, .5, "po części tu i tu")): self.assertEqual(z.name(t, a * t, b * t)[0], want)
        self.assertEqual(z.name(t / 4, t / 4, 0 * t)[0], "nie powtórzył się"); self.assertEqual(z.name(-t, t, t)[0], "nie powtórzył się")
        noisy = 1.2 + 4.4 * np.linspace(-1, 1, 64); self.assertEqual(z.name(noisy, 0 * t + 1, 0 * t)[0], "niepewne")

    def fake(self, plain=None, **change):
        """Twelve brakes with chosen mean effects, small paired noise."""
        cfg = dict(z.SMOL); e = np.random.default_rng(1).standard_normal(64) * .05; base = {k: -3 + e for k in ("lead", "lead_from_3")}; parts = [f"L{l}.{x}" for l in range(3) for x in (*(f"H{h}" for h in range(9)), "MLP")]
        v = dict(zero=2., first=2., rest=0., mean=0., rnd=0., double=-1., held=0., word=0., none=0., one=0.); out = {"start 0 | clean": base}
        for n, p in enumerate(parts):
            w = {k: (x(n, p) if callable(x) else x) for k, x in {**v, **change}.items()}
            for k, label in (("zero", "zero"), ("first", "first"), ("rest", "rest"), ("mean", "mean"), *(("rnd", f"random {d}") for d in z.SHAKES), ("double", "double"), ("held", "first, patterns held")): out[f"{p} {label}"] = {q: x + w[k] * (1 + e) for q, x in base.items()}
            for s in ("word", "none", "1"): out[f"start {s} | {p} zero"] = base
        for s, k in (("word", "word"), ("none", "none"), ("1", "one")): out[f"start {s} | clean"] = {q: x + {**v, **change}[k] * (1 + e) for q, x in base.items()}
        out["copy heads blind to start"] = out["control blind to start"] = base
        return z.judge(out, plain or {}, {"start 0 | clean": np.ones(4), **{f"{p} first": np.arange(4.) for p in parts}}, parts, cfg)

    def test_group_verdicts(self):
        B = z.SMOL["brakes"]; some = lambda k, yes, no: lambda n, p: yes if p in B[:k] else no
        for want, change in (("A: przez początek", {}), ("B: stały dopisek", dict(first=0, rest=2)), ("mieszany", dict(first=0, rest=2, mean=1)), ("za mało powtórzonych", dict(zero=some(7, 2, .5))), ("A: przez początek", dict(zero=some(8, 2, .5))),
                             ("mieszany", dict(first=some(9, 2, 0), rest=some(9, 0, 2))), ("A: przez początek", dict(first=some(10, 2, 0), rest=some(10, 0, 2)))): self.assertEqual(self.fake(**change)["place"]["verdict"], want, change)
        for want, change in (("swoiście", dict(rnd=.9)), ("nieswoiście", dict(rnd=1.1)), ("nierozstrzygnięte", dict(rnd=some(7, 2, 0))), ("nieswoiście", dict(rnd=some(8, 2, 0))), ("nierozstrzygnięte", dict(first=-.1, rnd=.1))): self.assertEqual(self.fake(**change)["C"]["verdict"], want, change)
        for want, change in (("przez uwagę tych głowic", dict(held=.5)), ("nie przez nią", dict(held=1.8)), ("częściowo albo niepewne", dict(held=1.2)), ("nie ma czego sprawdzać", dict(first=.5))): self.assertEqual(self.fake(**change)["attention"]["verdict"], want, change)
        for want, change in (("winny token 0", dict(word=2, none=2)), ("nierozstrzygnięte", dict(word=2, none=0)), ("niewinny", {}), ("token 0 pomaga", dict(word=-2, none=-2)), ("nierozstrzygnięte", dict(word=-.7, none=0))): self.assertEqual(self.fake(**change)["D"]["verdict"], want, change)

    def test_sentences_ask_who_is_harmed(self):
        e = np.random.default_rng(2).standard_normal(32) * .01; B = [p for p in z.SMOL["brakes"] if "H" in p]; names = [f"L{l}.{x}" for l in range(3) for x in (*(f"H{h}" for h in range(9)), "MLP")]
        for harm, others, want, sign in ((.3, .1, "poparte wstępnie", 1), (.1, .3, "otwarte", -1)):
            plain = dict(clean=3 + e, **{p: 3 + e + (harm if p in B else 9. if p == "L1.H1" or "MLP" in p else others) * (1 + e) for p in names}); E = self.fake(plain)["E"]
            self.assertEqual(E["verdict"], want); self.assertAlmostEqual(E["brakes_minus_others"]["mean"], .2 * sign, places=3)

    def test_nothing_is_lost_when_a_number_is_not_finite(self):
        x = {"a": [1., float("nan"), float("-inf")], "b": (True, "x", None, 2)}; self.assertEqual(z.safe(x), {"a": [1., None, None], "b": [True, "x", None, 2]})
        self.assertEqual(z.broken({"a": 0., "b": float("nan"), "c": 1e-3}), ["b", "c"])

if __name__ == "__main__": unittest.main()
