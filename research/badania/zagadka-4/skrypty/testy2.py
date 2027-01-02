"""Known answers on synthetic networks. Run in the debugger tree next to zagadka.py and zagadka2.py: python testy2.py"""
import contextlib, copy, io, json, os, sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, "research/debugger")
from netdbg import synthetic
class Tok:
    def get_vocab(self): return {w: i for i, w in enumerate(synthetic.WORDS)}
synthetic._tokenizer = Tok
import zagadka as z, zagadka2 as s
from netdbg.model import Piece, parse_piece as P
STARTS, HALF = np.arange(1, 5), 16   # tokens that only open a text in place of token 0; words in a text
CFG = dict(block=24, donors=8, layer=1, readers=(2, 3), others=2, shaken=("L0.H2",), sources=["L0.H2", "L0.H3"], watch=dict(previous=("L0.H0",), after=("L2.H0",)))

def net(seed, kind="true", g=None, note=None, a=.5, d=2.):
    """L0.H0 previous word. L0.H2, H3 mark the first place when it is token 0. L1.H2, H3 read the mark and add the note to every word. The note pulls the copying head L2.H0 to the first place.
    kind, what is false: 'true' nothing; 'direct' the mark pulls L2.H0 by itself and the readers add the note without reading anything from the start; 'others' the mark is read by L1.H0, H1, the readers read token 0 itself;
    'repelled' the mark keeps the readers away from the harmless start, so they bring the note from the words; 'anystart' every opening token is marked;
    'generic' every opening token gets the same mark, which only shows the readers the place, and the note comes from token 0 itself; 'either' the pull needs the note and the mark in the first place, so removing either one helps."""
    g, note = g or (3. if kind in ("direct", "others", "either") else 2.), note or (.8 if kind in ("direct", "generic") else .1 if kind == "either" else .4)
    c, rng = synthetic.CFG, np.random.default_rng([seed, 5]); w = synthetic._random(rng, .004); n = c.vocab
    b = np.linalg.qr(rng.standard_normal((c.width, c.width)))[0]; word, before = b[:n], b[n:2 * n]; always, isstart, mark, done, opening = b[2 * n:2 * n + 5]
    emb = 2. * word + always; emb[0] += isstart
    if kind == "anystart": emb[STARTS] += isstart
    if kind == "generic": emb[0] += opening; emb[STARTS] += opening
    w["model.embed_tokens.weight"] = emb
    R = lambda l, k, i: w[f"model.layers.{l}.self_attn.{k}.weight"][i * 64:(i + 1) * 64]; O = lambda l, i: w[f"model.layers.{l}.self_attn.o_proj.weight"][:, i * 64:(i + 1) * 64]
    half = 32; fast, slow = np.arange(12), np.arange(12, half); turn = c.theta ** (-fast / half); pair = np.concatenate([slow, slow + half])[:n]
    R(0, "q_proj", 0)[fast] = 6 * always; R(0, "k_proj", 0)[fast] = 6 * np.cos(turn)[:, None] * always; R(0, "k_proj", 0)[fast + half] = 6 * np.sin(turn)[:, None] * always
    R(0, "v_proj", 0)[:n] = word; O(0, 0)[:, :n] = .4 * before.T
    for h in (2, 3): R(0, "q_proj", h)[fast] = 6 * always; O(0, h)[:, 0] = .4 * mark   # each place reads itself, so only the first place gets the mark
    R(0, "k_proj", 1)[fast] = 6 * always; R(0, "v_proj", 1)[0] = opening if kind == "generic" else isstart
    p = pair[0]
    def reader(heads, group, key, value, strength=note):
        for h in heads: R(1, "q_proj", h)[p] = 4 * always; O(1, h)[:, 0] = strength * done
        R(1, "k_proj", group)[p] = key; R(1, "v_proj", group)[0] = value
    if kind in ("true", "anystart", "either"): reader((2, 3), 1, 6 * mark, 2 * mark)
    if kind == "generic": reader((2, 3), 1, .5 * mark, 2 * isstart)
    if kind == "direct": reader((2, 3), 1, 0 * mark, .5 * always)
    if kind == "others": reader((0, 1), 0, 6 * mark, 2 * mark, .3); reader((2, 3), 1, 6 * isstart, 1.5 * isstart, .6)
    if kind == "repelled": reader((2, 3), 1, 7 * isstart - 3 * mark, 1.6 * (always - isstart))
    R(2, "q_proj", 0)[pair[1:]] = 4 * word[1:]; R(2, "k_proj", 0)[pair[1:]] = 4 * before[1:]
    R(2, "q_proj", 0)[p] = g * (a * always + d * done); R(2, "k_proj", 0)[p] = 2 * isstart + (4 * mark if kind == "direct" else 0)
    if kind == "either": R(2, "q_proj", 0)[p] = 6 * done; R(2, "k_proj", 0)[p] = 3 * mark
    R(2, "v_proj", 0)[1:n] = word[1:]; O(2, 0)[:, 1:n] = 1.5 * word[1:].T
    return synthetic._model(w, "readers " + kind)

def texts(seed, n, half=HALF):
    rng = np.random.default_rng(seed); draw = lambda: np.stack([rng.permutation(np.arange(5, synthetic.CFG.vocab))[:half] for _ in range(n)])
    return draw(), rng.choice(STARTS, n), draw()[:16]

def study(m, seed, cfg=CFG, n=48):
    out, chk = s.measure(m, *texts(seed, n), cfg); return out, chk, s.judge(out, cfg)

if __name__ == "__main__" and sys.argv[1:2] == ["look"]:
    for kind in ("true", "direct", "others", "repelled", "anystart", "generic", "either"):
        out, chk, r = study(net(0, kind), 7); print("\n" + "#" * 20, kind); s.report(r, out, chk, CFG)

class Nets(unittest.TestCase):
    """verdicts: 1, 2, 3 for both readers, 4, 5, all."""
    def check(self, kind, *want):
        for seed in range(2):
            out, chk, r = study(net(seed, kind), 7 + seed); self.assertEqual(s.broken(chk), [], chk); self.assertTrue(r["back"]["ok"], (kind, r["back"]))
            self.assertEqual((r["1"]["verdict"], r["2"]["verdict"], r["3"]["L1.H2"]["verdict"], r["3"]["L1.H3"]["verdict"], r["4"]["verdict"], r["5"]["verdict"], r["verdict"]), want, kind)
        return out, r
    def test_true(self):
        out, r = self.check("true", "TAK", "TAK", "TAK", "TAK", "TAK", "TAK", "hipoteza potwierdzona"); self.assertLess(max(r["dose"]["error_parts"], r["dose"]["error_random"]), .3); self.assertGreater(r["dose"]["correlation"], .99)
        self.assertGreater(r["described"]["readers blind to start"]["mean"], 5); self.assertLess(abs(r["described"]["readers constant"]["mean"]), .1); self.assertGreater(r["2"]["lost"]["L1.H2"]["share"], .4); self.assertLess(r["2"]["lost"]["L1.H0"]["share"], .05)
    def test_the_first_place_acts_by_itself(self): self.check("direct", "NIE", "NIE", "NIE", "NIE", "NIE", "bez werdyktu, sam dopisek nie daje ulgi", "hipoteza odrzucona")
    def test_other_heads_carry_it(self): self.check("others", "TAK", "NIE", "TAK", "TAK", "TAK", "TAK", "hipoteza odrzucona")
    def test_readers_bring_it_from_the_words(self): self.check("repelled", "TAK", "TAK", "NIE", "NIE", "NIE", "bez werdyktu, sam dopisek nie daje ulgi", "hipoteza odrzucona")
    def test_any_opening_word_does_it(self): self.check("anystart", "TAK", "TAK", "TAK", "TAK", "NIE", "bez werdyktu, sam dopisek nie daje ulgi", "hipoteza odrzucona")
    def test_the_early_parts_only_show_the_place(self): self.check("generic", "TAK", "TAK", "TAK", "TAK", "TAK", "NIE", "hipoteza odrzucona")
    def test_either_removal_is_enough(self):
        out, r = self.check("either", "mieszane", "wystarczają, ale nie są konieczne", "TAK", "TAK", "TAK", "TAK", "częściowo")
    def test_a_network_without_any_of_it(self):
        out, chk, r = study(synthetic.control(0), 3); self.assertEqual(s.broken(chk), []); self.assertEqual(r["verdict"], "nie powtórzyło się"); s.report(r, out, chk, CFG) if "-v" in sys.argv else None

class Arithmetic(unittest.TestCase):
    def setUp(self):
        self.m = synthetic.control(3); self.n = z.Net(self.m); self.rows = np.random.default_rng(1).integers(0, 40, (3, 9)); self.c = self.n.b.clean(self.rows)
    def test_same_as_the_first_program(self):
        for name in ("L0.H1", "L1.H3", "L0.MLP", "L2.MLP", "L2.H0"):
            p = P(name); off = z.own(self.c, p).copy(); off[:, 0] = 0
            how = dict(blocks={p.layer: lambda y: y[:, 0].fill(0)}) if p.kind == "MLP" else dict(heads={p.layer: lambda w, a, v: w[:, p.index, 0].fill(0)})
            self.assertTrue(np.array_equal(s.run(self.n, self.c, **how), self.n.run(self.c, {p: off})), name)
        self.assertTrue(np.array_equal(s.run(self.n, self.c, hide=[(1, 2)]), self.n.run(self.c, hide=[P("L1.H2")])))
    def test_start_share_by_a_plain_loop(self):
        m, c = self.m, self.c; got = {}
        s.run(self.n, c, start=0, see=lambda l, x, a, w: got.__setitem__(l, (a[..., :1] * self.n.attention(l, x)[1][:, :, :1], a, self.n.attention(l, x)[1])))
        part, a, v = got[1]
        for t in range(9):
            for h in range(4): self.assertLess(abs(part[1, h, t] - a[1, h, t, 0] * v[1, h, 0]).max(), 1e-7); self.assertLess(abs(sum(a[1, h, t, j] * v[1, h, j] for j in range(9)) - c.z[1][1, h, t]).max(), 1e-5)
    def test_random_changes_equal_the_first_program(self):
        """The same push as in the first trial: a vector added with the write of the head, before the MLP of that layer."""
        m, n, c = self.m, self.n, self.c; c = n.b.clean(np.concatenate([np.zeros((3, 1), int), self.rows[:, 1:]], 1)); p = P("L0.H2"); d = z.shake(m, p, z.own(c, p)[0, 0], 1)
        x = c.resid[1].copy(); x[:, 0] = c.mid[0][:, 0] + d; x[:, 0] += n.b.mlp(0, c.mid[0][:, :1] + d)[:, 0]
        self.assertLess(abs(s.run(n, c, start=1, x=x) - n.run(c, push={p: d})).max(), 1e-4)
    def test_clean_arrays_stay_the_same(self):
        kept, real = [], z.Batch.clean
        def clean(b, ids, see=None):
            c = real(b, ids); kept.append((c, [[a.copy() for a in g] for g in (c.resid, c.mid, c.z, c.mlp)], c.last.copy())); return c
        z.Batch.clean = clean
        try: study(net(0), 1, dict(CFG, sources=["L0.H2", "L0.MLP"]), 24)
        finally: z.Batch.clean = real
        for c, groups, last in kept: self.assertTrue(np.array_equal(c.last, last)); self.assertTrue(all(np.array_equal(a, b) for g, k in zip((c.resid, c.mid, c.z, c.mlp), groups) for a, b in zip(g, k)))
    def test_number_of_runs_in_the_forecast(self):
        count, real = [0], s.run
        def run(*a, **k): count[0] += 1; return real(*a, **k)
        s.run = run
        try: study(net(0), 1, n=24)
        finally: s.run = real
        self.assertLessEqual(count[0], s.conditions(CFG, 4)); self.assertGreater(count[0], .7 * s.conditions(CFG, 4))

def fake(**change):
    """Eleven parts and two readers with chosen mean effects and small noise shared by the conditions of a text."""
    cfg = dict(s.SMOL, others=7); noise = change.pop("noise", {}); e = np.random.default_rng(1).standard_normal(64) * .05; base = -3 + e
    v = dict(gain=2., later=2., first=0., held=.2, others=2., zero=2., cut=1.8, only=.1, relief=1.8, harm=-2., same=0., moved=2., early=1.8) | change; out = {}
    val = lambda k, n, p: v[k](n, p) if callable(v[k]) else v[k]; put = lambda c, x, b=base: out.__setitem__(c, dict(lead=b + x * (1 + e), loss=-b, hit=b * 0, dose=b * 0 + 1))
    put("clean", 0); put("word | clean", 1)
    for n, p in enumerate(cfg["sources"]):
        put(p, val("gain", n, p)); put(f"{p} | later only", val("later", n, p)); put(f"{p} | first only", val("first", n, p))
        put(f"{p} | readers moved", val("moved", n, p))
        for q in ("readers", "other heads", "all heads", *(f"L2.H{h}" for h in range(9))): put(f"{p} | {q} held", val("held" if q == "readers" else "others", n, p))
    for n, h in enumerate(("L2.H3", "L2.H8", "readers")):
        for q, k in (("zero", "zero"), ("without start", "cut"), ("start only", "only")): put(f"{h} {q}", val(k, n, h))
    for d in s.DOSES: put(f"readers times {d}", 1 - d); out[f"readers times {d}"]["dose"] = np.full(64, d)
    for p in cfg["shaken"]:
        for d in s.SHAKES: put(f"{p} random {d}", 0); put(f"{p} random {d} | later only", 0)
    put("note from word", v["relief"]); [put(f"note from other text {d}", v["same"]) for d in range(1, 9)]; put("early parts from word", v["early"]); out["word | note from token 0"] = dict(lead=out["word | clean"]["lead"] + v["harm"] * (1 + e)); out["word | readers zero"] = out["word | early parts from token 0"] = out["word | clean"]
    n = np.random.default_rng(0).standard_normal(64); n = (n - n.mean()) / n.std()   # noise: {condition: (mean, spread of the texts, compared with)}
    for c, (mean, spread, b) in noise.items(): out[c]["lead"] = out[b]["lead"] + mean + spread * n
    return s.judge(out, cfg)

class Verdicts(unittest.TestCase):
    def test_every_rule_of_the_plan(self):
        few = lambda k, yes, no: lambda n, p: yes if n < k else no; yes, no = "hipoteza potwierdzona", "hipoteza odrzucona"
        for change, place, part, whole in (
            ({}, None, None, yes), (dict(gain=few(8, 2, .9), later=few(8, 2, 0)), None, None, yes), (dict(gain=few(7, 2, .9)), None, None, "nie powtórzyło się"),
            (dict(zero=few(1, .9, 2)), None, None, "nie powtórzyło się"), (dict(zero=few(1, -2, 2)), None, None, "nie powtórzyło się"),
            (dict(later=few(9, 2, 1), first=few(9, 0, 1)), "1", "TAK", yes), (dict(later=few(8, 2, 1), first=few(8, 0, 1)), "1", "mieszane", "częściowo"), (dict(later=0, first=2), "1", "NIE", no), (dict(later=1.3), "1", "mieszane", "częściowo"), (dict(first=.7), "1", "mieszane", "częściowo"),
            (dict(held=.9), "2", "TAK", yes), (dict(held=1.1), "2", "częściowo", "częściowo"), (dict(held=1.6, moved=.4), "2", "NIE", no), (dict(held=1.6), "2", "wystarczają, ale nie są konieczne", "częściowo"), (dict(held=1.6, moved=.7), "2", "częściowo", "częściowo"), (dict(held=1.6, moved=1.2), "2", "wystarczają, ale nie są konieczne", "częściowo"), (dict(held=.9, others=.8), "2", "częściowo", "częściowo"),
            (dict(relief=0, harm=0), "4", "NIE", no), (dict(harm=-.9), "4", "w jedną stronę", "częściowo"), (dict(relief=1.3), "4", "w jedną stronę", "częściowo"), (dict(relief=1.38, harm=-.99), "4", "niepewne", "częściowo"), (dict(relief=.5, harm=-.45), "4", "NIE", no), (dict(relief=.7, harm=-.45), "4", "niepewne", "częściowo"), (dict(relief=.5, harm=-.55), "4", "niepewne", "częściowo"),
            (dict(same=.45), "4", "bez werdyktu, kontrola nie przeszła", "częściowo"), (dict(same=-.45), "4", "bez werdyktu, kontrola nie przeszła", "częściowo"), (dict(same=.35), "4", "TAK", yes),
            (dict(early=.5), "5", "NIE", no), (dict(early=.7), "5", "częściowo", "częściowo"), (dict(early=1.2), "5", "częściowo", "częściowo"), (dict(early=1.3), "5", "TAK", yes), (dict(held=1.45), "2", "częściowo", "częściowo")):
            r = fake(**change); self.assertEqual(r["verdict"], whole, change)
            if place: self.assertEqual(r[place]["verdict"], part, change)
        for change, want, whole in ((dict(cut=.5), "NIE", no), (dict(cut=1), "częściowo albo niepewne", "częściowo"), (dict(only=.7), "częściowo albo niepewne", "częściowo")):
            r = fake(**change); self.assertEqual(r["3"]["L2.H8"]["verdict"], want); self.assertEqual(r["verdict"], whole)
        r = fake(cut=few(1, .5, 1.8)); self.assertEqual((r["3"]["L2.H3"]["verdict"], r["3"]["L2.H8"]["verdict"], r["verdict"]), ("NIE", "TAK", "częściowo"))
    def test_wide_intervals_are_uncertain(self):
        t = 1.2 + 4.4 * np.linspace(-1, 1, 64); self.assertFalse(s.share(np.ones(64), t)["sure"]); self.assertTrue(s.share(t + 4, 2 * t + 8)["sure"])
    def test_borders(self):
        few = lambda k, yes, no: lambda n, p: yes if n < k else no
        for c in (dict(cut=.65), dict(cut=.75), dict(cut=1.3)): self.assertEqual(fake(**c)["3"]["L2.H3"]["verdict"], "częściowo albo niepewne")
        self.assertEqual(fake(gain=few(7, 2, .98))["back"]["sources"], 7); self.assertEqual(fake(gain=few(7, 2, .9))["1"]["verdict"], "mieszane"); self.assertFalse(fake(zero=few(2, 2, .9))["back"]["ok"])
        self.assertEqual(fake(gain=few(8, 2, .5), later=few(6, 2, 1), first=few(6, 0, 1))["1"]["verdict"], "mieszane"); self.assertEqual(fake(later=few(5, 2, 0), first=few(5, 0, 2))["1"]["verdict"], "mieszane")
        d = fake(gain=2, later=1)["dose"]; self.assertAlmostEqual(d["points"]["L0.H1"][1], 1, 1); self.assertEqual(d["outside"], 0); self.assertGreater(d["error_parts"], .2); self.assertLess(d["error_random"], .05)
    def test_spread_makes_every_rule_uncertain(self):
        go = lambda c, *n: fake(noise={c: n})
        self.assertEqual(go("L0.H1 | later only", 2, 1.9, "clean")["sources"]["L0.H1"]["way"], "niepewne"); self.assertEqual(go("L2.H3 without start", 1.9, 2, "clean")["3"]["L2.H3"]["verdict"], "częściowo albo niepewne")
        self.assertFalse(go("L0.H1", 1.1, 6, "clean")["sources"]["L0.H1"]["again"]); self.assertEqual(go("early parts from word", 1.5, 5, "clean")["5"]["verdict"], "częściowo")
        r = fake(noise={"note from word": (1.9, 5, "clean"), "word | note from token 0": (-1.5, 5, "word | clean")}); self.assertEqual((r["4"]["eased"], r["4"]["hurt"], r["4"]["verdict"], r["verdict"]), (False, False, "niepewne", "częściowo"))
        self.assertEqual(fake(noise={f"{p} | readers held": (.9, 1.5, "clean") for p in s.SMOL["sources"]})["2"]["verdict"], "częściowo")
        self.assertEqual(fake(noise={f"note from other text {d}": (0, 3, "clean") for d in range(1, 9)})["4"]["verdict"], "bez werdyktu, kontrola nie przeszła")
        n = np.linspace(-1, 1, 64); self.assertFalse(np.isfinite(s.share(np.ones(64), .1 + 4 * n)["range"]).all())
    def test_checks(self):
        self.assertEqual(s.broken({"a": 2e-4, "b": float("nan"), "c": 5e-5, "d": None, "parts of the write do not add up": 5e-4}), ["a", "b", "d"]); self.assertTrue(s.broken({"parts of the write do not add up": 2e-3}))
        m = net(0); m.layers[2].down[:] = np.nan
        with np.errstate(all="ignore"): out, chk = s.measure(m, *texts(1, 24), CFG, lambda *_: 0)
        self.assertIn("values that are not finite", s.broken(chk)); self.assertRaises(ValueError, s.judge, out, CFG)
        self.assertEqual(set(chk), {"own pass differs from Batch", "first place differs between texts", "keeping the clean write changes something", "parts of the write do not add up", "both halves do not give the whole", "size of the random change", "values that are not finite"})
    def test_an_error_at_the_words_is_seen_next_to_a_huge_first_place(self):
        m = synthetic.control(0); data = texts(3, 24); m.emb[0] += 1000; m.emb[data[1]] += 1000; real = z.Net.attention
        def wrong(n, l, x, hide=()):
            a, v = real(n, l, x, hide); v = v.copy()
            if l == 2: v[:, :, 1:] *= 1.03
            return a, v
        z.Net.attention = wrong
        try: chk = s.measure(m, *data, CFG, lambda *_: 0)[1]
        finally: z.Net.attention = real
        self.assertIn("own pass differs from Batch", s.broken(chk))

class Oracle(unittest.TestCase):
    """Every condition against a separate plain forward pass on a random network with strong weights."""
    def test_conditions(self):
        m = synthetic._model(synthetic._random(np.random.default_rng(3), .12), "r"); words, other, spare = texts(5, 6); cfg = dict(CFG, block=3, donors=2, sources=["L0.H1", "L0.MLP"], shaken=("L0.H2",)); out, chk = s.measure(m, words, other, spare, cfg, lambda *_: 0); self.assertEqual(s.broken(chk), [])
        n, R_ = z.Net(m), [2, 3]; A = np.concatenate([np.zeros((6, 1), int), words, words], 1); B = A.copy(); B[:, 0] = other; cA, cB = n.b.clean(A), n.b.clean(B); zA, zB = cA.z[1], cB.z[1]; at, tg = z.places(A, 16); seen = set()
        mean = n.b.clean(np.concatenate([np.zeros((len(spare), 1), int), spare, spare], 1)).z[1][:, :, 1:].mean((0, 2))
        def slow(ids, edit=None, mlp=None, before2=None):
            x = m.emb[ids]
            for l in range(3):
                if l == 2 and before2: x = before2(x)
                a, v = n.attention(l, x); w = a @ v; w = edit(l, a, v, w.copy()) if edit else w; x = x + n.b.join(l, w); y = n.b.mlp(l, x).copy()
                if mlp: mlp(l, y)
                x = x + y
            return x
        def near(name, x): seen.add(name); self.assertLess(abs(out[name]["lead"] - n.score(x, at, tg)[0].mean(1)).max(), 2e-5, name)
        def at1(hs, f, then=lambda l, a, v, w: w):
            def e(l, a, v, w):
                w = then(l, a, v, w)
                if l == 1: w[:, hs, 1:] = f(a, v, w)[:, hs, 1:]
                return w
            return e
        def head(l, a, v, w):
            if l == 0: w[:, 1, 0] = 0
            return w
        near("clean", slow(A)); near("word | clean", slow(B))
        for name, e, f in (("L0.H1", head, None), ("L0.MLP", lambda l, a, v, w: w, lambda l, y: y[:, 0].fill(0) if l == 0 else None)):
            kept = {}
            def keep(x, k=kept): k["x"] = x.copy(); return x
            near(name, slow(A, lambda l, a, v, w: kept.__setitem__(l, e(l, a, v, w)) or kept[l], f, keep))
            def half(first, k=kept): return lambda x: np.concatenate([(k["x"] if first else x)[:, :1], (x if first else k["x"])[:, 1:]], 1)
            near(f"{name} | later only", slow(A, before2=half(False))); near(f"{name} | first only", slow(A, before2=half(True))); near(f"{name} | readers moved", slow(A, at1(R_, lambda a, v, w: kept[1])))
            for lab, hs in (("readers", R_), ("other heads", [0, 1]), ("all heads", [0, 1, 2, 3]), *((f"L1.H{h}", [h]) for h in range(4))): near(f"{name} | {lab} held", slow(A, at1(hs, lambda a, v, w: zA, e), f))
        for lab, hs in (("L1.H2", [2]), ("L1.H3", [3]), ("readers", R_)):
            near(lab + " zero", slow(A, at1(hs, lambda a, v, w: 0 * w))); near(lab + " start only", slow(A, at1(hs, lambda a, v, w: a[..., :1] * v[:, :, :1]))); near(lab + " without start", slow(A, at1(hs, lambda a, v, w: a[..., 1:] @ v[:, :, 1:])))
        for h in (0, 1): near(f"L1.H{h} without start", slow(A, at1([h], lambda a, v, w: a[..., 1:] @ v[:, :, 1:])))
        for d in s.DOSES: near(f"readers times {d}", slow(A, at1(R_, lambda a, v, w: w * d)))
        near("readers constant", slow(A, at1(R_, lambda a, v, w: np.broadcast_to(mean[None, :, None], w.shape)))); near("note from word", slow(A, at1(R_, lambda a, v, w: zB)))
        for d in (1, 2): near(f"note from other text {d}", slow(A, at1(R_, lambda a, v, w: np.concatenate([zA[:3][[(i - d) % 3 for i in range(3)]], zA[3:][[(i - d) % 3 for i in range(3)]]]))))
        near("word | note from token 0", slow(B, at1(R_, lambda a, v, w: zA))); near("word | readers zero", slow(B, at1(R_, lambda a, v, w: 0 * w))); near("readers blind to start", n.run(cA, hide=[P("L1.H2"), P("L1.H3")]))
        for name, ids, c in (("early parts from word", A, cB), ("word | early parts from token 0", B, cA)):
            def swap(l, a, v, w):
                if l == 0: w[:, 1, 0] = c.z[0][:, 1, 0]
                return w
            near(name, slow(ids, swap, lambda l, y: y.__setitem__((slice(None), 0), c.mlp[0][:, 0]) if l == 0 else None))
        p = P("L0.H2")
        for d in s.SHAKES:
            push = z.shake(m, p, cA.z[0][0, 2, 0], d); near(f"L0.H2 random {d}", n.run(cA, push={p: push})); got = {}
            n.run(cA, push={p: push}, see=lambda l, x, a: got.__setitem__(l, x.copy())); near(f"L0.H2 random {d} | later only", slow(A, before2=lambda x: np.concatenate([x[:, :1], got[2][:, 1:]], 1)))
        self.assertEqual(seen, set(out)); q = np.arange(17, 32)
        for l, h, kind, k in ((2, "L2.H0", "start", 0 * q), (2, "L2.H0", "after", q - 15), (0, "L0.H0", "previous", q - 1)): self.assertLess(abs(out["clean"][f"{h} on {kind}"] - n.attention(l, cA.resid[l])[0][:, 0, q, k].mean(1)).max(), 1e-6)
        O = m.layers[1].o[:, 128:].T; note = (zA[:, 2:, 1:].transpose(0, 2, 1, 3).reshape(6, 32, 128) @ O); u = (mean[2:].reshape(-1) @ O).astype(float); note = note @ u / (u @ u)
        self.assertLess(abs(out["clean"]["dose"] - note.mean(1)).max(), 1e-5); self.assertLess(abs(out["clean"]["note in part 2 of the text"] - note[:, 8:16].mean(1)).max(), 1e-5)

class Runs(unittest.TestCase):
    """The whole program on the trial network in an empty folder, with a clock that can be moved."""
    def go(self, late=None, judge=None):
        back, clock, count, real, judged = os.getcwd(), s.time, [0], s.run, s.judge; path = [os.path.abspath(x) for x in sys.path]; log = io.StringIO()
        class Clock:
            time = staticmethod(lambda: clock.time() + (80 * 60 if late and count[0] > late else 0))
        def run(*a, **k): count[0] += 1; return real(*a, **k)
        log.reconfigure = lambda **_: None
        with tempfile.TemporaryDirectory() as d:
            s.time, s.run, sys.path[:] = Clock, run, path; s.judge = judge or judged; os.chdir(d); stopped = None
            try:
                with contextlib.redirect_stdout(log): s.main(True)
            except SystemExit as e: stopped = str(e)
            finally: s.time, s.run, s.judge = clock, real, judged
            try:
                files = {n: json.loads(Path(n).read_bytes()) for n in os.listdir(".")}
                with contextlib.redirect_stdout(io.StringIO()): r = s.again("raw-trial2.json") if files["raw-trial2.json"]["texts_done"] else None
            finally: os.chdir(back)
        return files, stopped, r, log.getvalue()
    def test_whole(self):
        files, stopped, r, log = self.go(); self.assertIsNone(stopped); self.assertEqual(set(files), {"raw-trial2.json", "trial2.json"}); self.assertEqual(files["trial2.json"]["result"]["verdict"], "hipoteza potwierdzona"); self.assertEqual(r["verdict"], "hipoteza potwierdzona"); self.assertIn("CHECKS OK", log)
    def test_stopped_in_the_second_block(self):
        files, stopped, r, _ = self.go(late=100); self.assertIn("time limit", stopped); self.assertEqual(files["raw-trial2.json"]["texts_done"], 24); self.assertEqual(r["verdict"], "hipoteza potwierdzona"); self.assertNotIn("trial2.json", files)
    def test_stopped_in_the_first_block(self):
        files, stopped, r, _ = self.go(late=30); self.assertIn("time limit", stopped); self.assertEqual(files["raw-trial2.json"]["texts_done"], 0); self.assertIn("L0.H2 | later only", files["raw-trial2.json"]["values"])
    def test_a_judge_that_fails_keeps_the_numbers(self):
        def no(*_): raise ValueError("x")
        files, stopped, _, log = self.go(judge=no); self.assertEqual(files["trial2.json"]["result"]["verdict"], "nieważne, kontrola nie przeszła"); self.assertFalse(files["trial2.json"]["checks_ok"]); self.assertIn("NOT VALID", log)
    def test_forecast_counts_every_layer_block_and_score(self):
        """Clock: one second per layer passed and one per score. The first trial's forecast missed the layers."""
        now, clock, run, score = [0.], s.time, s.run, z.Net.score
        class Clock: time = staticmethod(lambda: now[0])
        def slow_run(*a, **k): now[0] += 3; return run(*a, **k)
        def slow_score(*a): now[0] += 1; return score(*a)
        s.time, s.run, z.Net.score = Clock, slow_run, slow_score
        try: need = s.forecast(net(0), texts(1, 48)[0], CFG)
        finally: s.time, s.run, z.Net.score = clock, run, score
        self.assertEqual(need, 4 * s.conditions(CFG, 4) * 2)

if __name__ == "__main__" and sys.argv[1:2] != ["look"]: unittest.main()
