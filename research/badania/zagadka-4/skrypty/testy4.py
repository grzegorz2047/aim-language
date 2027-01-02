"""Known answers for the fourth trial on synthetic networks. Run in the debugger tree, this folder on PYTHONPATH: python testy4.py"""
import contextlib, io, json, os, sys, tempfile, unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
import testy2
from testy2 import synthetic
import zagadka as z, zagadka4 as s
from netdbg.model import Model
LAYERS = 6
CFG = dict(block=24, layer=1, pair=(2, 3), asked=(1, 3), beside=(2, 4), neurons=(0, 1), together=(1, 4), copying=(5, 5), watch=dict(previous=("L0.H0",), after=("L5.H0",)), curve=s.SMOL["curve"])
KINDS = ("marker", "early", "graded", "tiny", "small", "harmless", "shared", "other neurons")

def texts(seed, n): return testy2.texts(seed, n)[0]

def weights(rng, size, c):
    """Small random weights for every layer. The random parts of synthetic._random, for any number of layers."""
    w = {"model.norm.weight": np.ones(c.width), "model.embed_tokens.weight": rng.standard_normal((c.vocab, c.width)) / 4}
    for l in range(c.layers):
        for name, shape in {"self_attn.q_proj": (c.heads * c.head, c.width), "self_attn.k_proj": (c.groups * c.head, c.width), "self_attn.v_proj": (c.groups * c.head, c.width), "self_attn.o_proj": (c.width, c.heads * c.head),
                            "mlp.gate_proj": (c.neurons, c.width), "mlp.up_proj": (c.neurons, c.width), "mlp.down_proj": (c.width, c.neurons)}.items(): w[f"model.layers.{l}.{name}.weight"] = rng.standard_normal(shape) * size
        for name in ("input_layernorm", "post_attention_layernorm"): w[f"model.layers.{l}.{name}.weight"] = np.ones(c.width)
    return w

def model(w, name, c): return Model(c, {k: np.ascontiguousarray(v, np.float32) for k, v in w.items()}, testy2.Tok(), name)

def net(seed, kind="marker"):
    """Six layers. L0.H0 previous word; L0.H2, H3 mark the first place; L1.H2, H3 read that and add the note to every word; L5.H0 copies. What harms copying differs:
    'marker' two neurons of L1.MLP write a mark at the first place, and with the note also at a few chosen words; L5.H0 looks at marked places; 'other neurons' the same, done by neurons 2 and 3;
    'early' the same, but only the words of the first copy right after the first place can get the mark; 'graded' the marks stand also without the note and only grow with it;
    'tiny' the two neurons of L1 write a small push at every word and no mark, and that turns L5.H0 to the first place;
    'small' L3.MLP answers to the full note with a small write, unlike its large write at the first place, that turns L5.H0 to the first place;
    'harmless' the marks of 'marker' appear but nobody reads them, and the note itself turns L5.H0 to the first place;
    'shared' the MLPs of layers 1 to 4 each give a quarter of what turns L5.H0 to the first place."""
    c = replace(synthetic.CFG, layers=LAYERS); rng = np.random.default_rng([seed, 7]); w = weights(rng, .002, c); n = c.vocab
    b = np.linalg.qr(rng.standard_normal((c.width, c.width)))[0]; word, before = b[:n], b[n:2 * n]; always, isstart, mark, done, sign, pull, other = b[2 * n:2 * n + 7]
    emb = 2. * word + always; emb[0] += isstart; w["model.embed_tokens.weight"] = emb
    R = lambda l, k, i: w[f"model.layers.{l}.self_attn.{k}.weight"][i * 64:(i + 1) * 64]; O = lambda l, i: w[f"model.layers.{l}.self_attn.o_proj.weight"][:, i * 64:(i + 1) * 64]
    half = 32; fast, slow = np.arange(12), np.arange(12, half); turn = c.theta ** (-fast / half); pair = np.concatenate([slow, slow + half])[:n]; p, p2 = pair[:2]
    R(0, "q_proj", 0)[fast] = 6 * always; R(0, "k_proj", 0)[fast] = 6 * np.cos(turn)[:, None] * always; R(0, "k_proj", 0)[fast + half] = 6 * np.sin(turn)[:, None] * always
    R(0, "v_proj", 0)[:n] = word; O(0, 0)[:, :n] = .4 * before.T
    for h in (2, 3): R(0, "q_proj", h)[fast] = 6 * always; O(0, h)[:, 0] = .4 * mark
    R(0, "k_proj", 1)[fast] = 6 * always; R(0, "v_proj", 1)[0] = isstart
    for h in (2, 3): R(1, "q_proj", h)[p] = 4 * always; O(1, h)[:, 0] = .035 * done
    R(1, "k_proj", 1)[p] = 6 * mark; R(1, "v_proj", 1)[0] = 2 * mark
    def neuron(l, i, gate, up, down):
        w[f"model.layers.{l}.mlp.gate_proj.weight"][i], w[f"model.layers.{l}.mlp.up_proj.weight"][i], w[f"model.layers.{l}.mlp.down_proj.weight"][:, i] = gate, up, down
    chosen = word[rng.permutation(np.arange(5, n))[:12]].sum(0)   # words that get a mark when the note is there
    level = lambda x: 20 * (done - x * always)   # above zero when the note is larger than this part of its usual size
    if kind in ("marker", "harmless", "other neurons"):
        for i in ((2, 3) if kind == "other neurons" else (0, 1)): neuron(1, i, level(1.6) + 40 * isstart + 10 * chosen, always, .01 * sign)   # the mark is small next to the state, so it harms only through a head that reads it
    if kind == "early": emb[0] += .5 * always; w["model.embed_tokens.weight"] = emb; [neuron(1, i, level(1.6) + 10 * isstart + 7 * before[0], always, .01 * sign) for i in (0, 1)]
    if kind == "graded": [neuron(1, i, 28 * isstart + 12 * chosen + 7 * (done - 3 * always), always, .01 * sign) for i in (0, 1)]
    if kind == "tiny": neuron(1, 0, level(.8), always, .002 * pull); neuron(1, 1, level(.8), always, .002 * pull); neuron(1, 4, 12 * isstart, always, .05 * other)
    if kind == "small": neuron(3, 5, 12 * isstart, always, .05 * other); neuron(3, 6, level(.8), always, .004 * pull)
    if kind == "shared":
        for l in range(1, 5): neuron(l, 4, 12 * isstart, always, .02 * other); neuron(l, 5, level(.8), always, .001 * pull)
    R(5, "q_proj", 0)[pair[2:]] = 2 * word[2:]; R(5, "k_proj", 0)[pair[2:]] = 2 * before[2:]; R(5, "v_proj", 0)[1:n] = word[1:]; O(5, 0)[:, 1:n] = 1.5 * word[1:].T
    if kind in ("marker", "other neurons", "early", "graded"): R(5, "q_proj", 0)[p] = 3 * always; R(5, "k_proj", 0)[p] = (9 if kind == "graded" else 30) * sign - 80 * isstart   # marked words, but not the first place
    else: R(5, "q_proj", 0)[p] = 10 * done if kind == "harmless" else 80 * pull; R(5, "k_proj", 0)[p] = 12 * isstart
    return model(w, "fourth " + kind, c)

def study(m, seed, cfg=CFG, n=48):
    out, chk = s.measure(m, texts(seed, n), cfg, lambda *_: None); return out, chk, s.judge(out, cfg)

if __name__ == "__main__" and sys.argv[1:2] == ["look"]:
    sys.stdout.reconfigure(encoding="utf-8")
    for kind in sys.argv[2:] or KINDS:
        out, chk, r = study(net(0, kind), 7); print("\n" + "#" * 20, kind); s.report(r, chk, CFG)

class Nets(unittest.TestCase):
    def check(self, kind, **want):
        for seed in range(2):
            out, chk, r = study(net(seed, kind), 7 + seed); self.assertEqual(s.broken(chk), [], chk); self.assertTrue(r["back"]); self.assertEqual(r["verdicts"], want, (kind, seed))
            with contextlib.redirect_stdout(io.StringIO()) as f: s.report(r, chk, CFG)
            self.said = f.getvalue()
        return out, r
    def test_marks_only_at_early_words(self):
        r = self.check("early", L1="potrzebna", L3="niepotrzebna")[1]; x = r["A"]["L1"]; self.assertGreater(x["added"][0], 40); self.assertEqual(x["added"][1], 0); self.assertGreater(x["count"]["1.0"]["0.25"][0], 40); self.assertEqual(x["count"]["1.0"]["0.25"][1], 0); self.assertIn("more than random 0.9", self.said)
    def test_marks_that_only_grow(self):
        r = self.check("graded", L1="potrzebna", L3="niepotrzebna")[1]; x = r["A"]["L1"]; self.assertLess(sum(x["added"]), 6); self.assertGreater(x["no_mark_changes"]["texts"], 40); self.assertGreater(x["no_mark_changes"]["harm"], 1); self.assertGreater(x["no_mark_changes"]["largest_change_there"], .5); self.assertEqual(x["every_change_below_01"]["texts"], 0)   # a few marks just under the line may cross it
    def test_two_neurons_without_marks(self):
        r = self.check("tiny", L1="potrzebna", L3="niepotrzebna")[1]; x = r["A"]["L1"]; self.assertGreater(r["two"]["share"], .9); self.assertEqual(x["texts_with_any"]["1.0"], 0); self.assertEqual(x["every_change_below_01"]["texts"], 48); self.assertGreater(x["every_change_below_01"]["harm"], 1)
    def test_marker(self):
        out, r = self.check("marker", L1="potrzebna", L3="niepotrzebna"); x = r["A"]["L1"]; self.assertEqual(x["texts_with_any"]["0.0"], 0); self.assertEqual(x["texts_with_any"]["1.0"], 48); self.assertEqual(x["added"][0], x["added"][1]); self.assertEqual(x["removed"], [0, 0])
        self.assertGreater(r["two"]["share"], .9); self.assertGreater(min(r["A"]["two neurons"].values()), .99); self.assertIn("a random change does not help", self.said); self.assertLess(r["B"]["L1"]["random"]["range"][1], .15)
        # the marked words are the twelve chosen ones, and no others
        rng = np.random.default_rng([1, 7]); weights(rng, .002, replace(synthetic.CFG, layers=LAYERS)); rng.standard_normal((128, 128)); chosen = set(rng.permutation(np.arange(5, synthetic.CFG.vocab))[:12].tolist())
        w = texts(8, 48); on = out["marks"]["L1 at 1.0"] >= s.MARK; self.assertTrue(all((t in chosen) == m for row, mm in zip(np.concatenate([w, w], 1), on) for t, m in zip(row.tolist(), mm.tolist())))
    def test_the_same_by_other_neurons(self):
        r = self.check("other neurons", L1="potrzebna", L3="niepotrzebna")[1]; self.assertLess(abs(r["two"]["share"]), .01); self.assertLess(max(r["A"]["two neurons"].values()), .01)
    def test_small_change_without_a_mark(self):
        r = self.check("small", L1="niepotrzebna", L3="potrzebna")[1]; x = r["A"]["L3"]; self.assertEqual(x["every_change_below_01"]["texts"], 48); self.assertGreater(x["every_change_below_01"]["harm"], 1); self.assertEqual(r["differs"], "większa niż obie"); self.assertIsNone(r["two"]["of_the_whole_part"]); self.assertGreater(r["map"]["L3.MLP held"]["margins"]["L5.H0 margin"], 5)
    def test_marks_nobody_reads(self):
        r = self.check("harmless", L1="niepotrzebna", L3="niepotrzebna")[1]; self.assertGreater(r["A"]["L1"]["added"][0], 100); self.assertLess(abs(r["together"]["share"]), .05); self.assertEqual(r["differs"], "nie pytamy")
    def test_several_layers_together(self):
        r = self.check("shared", L1="niepotrzebna", L3="niepotrzebna")[1]; self.assertGreater(r["together"]["range"][0], .9); self.assertEqual(r["differs"], "nie pytamy"); m = r["margins"]["L5.H0 margin"]; self.assertGreater(m["0.0"], 2 * r["map"]["L1.MLP held"]["margins"]["L5.H0 margin"]); self.assertIn("L5.H0 clean", self.said)
    def test_a_network_without_any_of_it(self):
        c = replace(synthetic.CFG, layers=LAYERS); out, chk, r = study(model(weights(np.random.default_rng(1), .05, c), "random", c), 3); self.assertEqual(s.broken(chk), [], chk); self.assertEqual(r["verdicts"], s.BACK)
        with contextlib.redirect_stdout(io.StringIO()) as f: s.report(r, chk, CFG)
        self.assertIn("(nie liczy się)", f.getvalue())

class Oracle(unittest.TestCase):
    """Every condition and every described number against a separate plain forward pass on a random network with strong weights."""
    def test_conditions(self):
        c = replace(synthetic.CFG, layers=LAYERS); m = model(weights(np.random.default_rng(3), .1, c), "r", c); w = texts(5, 5); cfg = dict(CFG, block=3, neurons=(4, 9), watch=dict(previous=("L2.H1",), after=("L4.H3", "L5.H0")))
        out, chk = s.measure(m, w, cfg, lambda *_: None); self.assertEqual(s.broken(chk), [], chk); n, half = len(w), w.shape[1]; ids = np.concatenate([np.zeros((n, 1), int), w, w], 1); T, hd, W = ids.shape[1], c.head, {k: np.asarray(v, float) for k, v in m.w.items()} if hasattr(m, "w") else None
        L = [{k: np.asarray(getattr(x, k), float) for k in ("q", "k", "v", "o", "gate", "up", "down", "n1", "n2")} for x in m.layers]; emb = np.asarray(m.emb, float); rms = lambda x: np.sqrt((x ** 2).mean(-1, keepdims=True) + c.eps)
        f = 1 / c.theta ** (np.arange(0, hd, 2) / hd); ang = np.arange(T)[:, None] * f; C, S_ = np.cos(ang), np.sin(ang)
        def turn(x): a, b = x[..., :hd // 2], x[..., hd // 2:]; return np.concatenate([a * C - b * S_, a * S_ + b * C], -1)
        def slow(edit=None, mlp=None):
            """Word by word formulas in double precision, one head at a time."""
            x = emb[ids]; log = dict(att={}, y={}, mid={})
            for l in range(LAYERS):
                y = x / rms(x) * L[l]["n1"]; add = np.zeros_like(x)
                for h in range(c.heads):
                    g = h * c.groups // c.heads; q, k, v = turn(y @ L[l]["q"][h * hd:(h + 1) * hd].T), turn(y @ L[l]["k"][g * hd:(g + 1) * hd].T), y @ L[l]["v"][g * hd:(g + 1) * hd].T
                    e = q @ k.transpose(0, 2, 1) / np.sqrt(hd); e[:, np.triu_indices(T, 1)[0], np.triu_indices(T, 1)[1]] = -np.inf; a = np.exp(e - e.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True); log["att"][l, h] = a; o = a @ v
                    if edit: o = edit(l, h, o)
                    add += o @ L[l]["o"][:, h * hd:(h + 1) * hd].T
                x = x + add; log["mid"][l] = x; z_ = x / rms(x) * L[l]["n2"]; g = z_ @ L[l]["gate"].T; a = g / (1 + np.exp(-g)) * (z_ @ L[l]["up"].T); y = a @ L[l]["down"].T; log["y"][l] = y; log["a", l] = a
                if mlp: y = mlp(l, y)
                x = x + y; log["y"][l] = y
            return x, log
        t = np.arange(half + 1, 2 * half)   # from the first word of the repeat to the one before the last
        def score(x):
            y = x[:, t]; e = (y / rms(y) * np.asarray(m.norm, float)) @ emb.T; e -= e.max(-1, keepdims=True); p = np.exp(e); p /= p.sum(-1, keepdims=True); r = np.take_along_axis(p, w[:, 1:, None], 2)[..., 0]; return np.log(r) - np.log(1 - r), (e.argmax(-1) == w[:, 1:])
        seen = {"marks"}
        def near(name, got):
            x, g = got; seen.add(name); q = out[name]; lead, hit = score(x); self.assertLess(abs(q["lead"] - lead.mean(1)).max(), 3e-4, name); self.assertLess(abs(q["hit"] - hit.mean(1)).max(), 1e-9, name)
            if "by word" in q: self.assertLess(abs(q["by word"] - lead).max(), 1e-3, name)
            for (l, h), back in (((2, 1), 1), ((4, 3), half - 1), ((5, 0), half - 1)):
                a = g["att"][l, h]; self.assertLess(abs(q[f"L{l}.H{h} margin"] - np.log(a[:, t, t - back] / a[:, t, 0]).mean(1)).max(), 3e-4, name)
            return got
        def note(size): return lambda l, h, o: np.concatenate([o[:, :1], o[:, 1:] * size], 1) if l == 1 and h in (2, 3) else o
        runs = {q: near(s.dose(q), slow(note(q))) for q in s.DOSES}; one, zero = runs[1.][1], runs[0.][1]
        def hold(which): return lambda l, y: np.concatenate([y[:, :1], zero["y"][l][:, 1:]], 1) if l in which else y
        for l in range(1, LAYERS): near(f"L{l}.MLP held", slow(mlp=hold([l])))
        near("together held", slow(mlp=hold(range(1, 5)))); two = lambda log: log["a", 1][..., [4, 9]] @ L[1]["down"][:, [4, 9]].T
        near("two neurons held", slow(mlp=lambda l, y: np.concatenate([y[:, :1], (y - two(one) + two(zero))[:, 1:]], 1) if l == 1 else y))
        for l in (1, 3):
            r = one["y"][l][:, 0]
            for q in s.DOSES:
                y = runs[q][1]["y"][l][:, 1:]; self.assertLess(abs(out["marks"][f"L{l} at {q}"] - np.einsum("ntd,nd->nt", y, r) / (r * r).sum(1)[:, None]).max(), 1e-4); self.assertLess(abs(out["marks"][f"L{l} length at {q}"] - np.linalg.norm(y, axis=-1) / np.linalg.norm(r, axis=1)[:, None]).max(), 1e-4)
            size = np.linalg.norm(zero["y"][l] - one["y"][l], axis=-1, keepdims=True)
            for d in range(s.DRAWN):
                g = np.stack([np.random.default_rng([s.SEED, l, d, i]).standard_normal((T, c.width)) for i in range(n)]); g *= size / np.linalg.norm(g, axis=-1, keepdims=True); near(f"L{l}.MLP random {d}", slow(mlp=lambda k, y: y + g if k == l else y))
        self.assertLess(abs(out["marks"]["L1 two neurons at 1.0"] - np.einsum("ntd,nd->nt", two(one)[:, 1:], one["y"][1][:, 0]) / (one["y"][1][:, 0] ** 2).sum(1)[:, None]).max(), 1e-4)
        self.assertEqual(set(out), seen)
    def test_blocks_do_not_matter(self):
        m, w = net(0), texts(4, 7); a = s.measure(m, w, CFG, lambda *_: None)[0]; b = s.measure(m, w, dict(CFG, block=3), lambda *_: None)[0]
        for c in a:
            for k in a[c]: self.assertLess(abs(a[c][k] - b[c][k]).max(), 2e-3, (c, k))

class Verdicts(unittest.TestCase):
    def test_borders(self):
        x = lambda lo, hi: s.need(dict(range=[lo, hi]))
        for lo, hi, want in ((.5, .9, "potrzebna"), (.49, .9, s.UNKNOWN), (-.1, .15, "niepotrzebna"), (-.1, .16, s.UNKNOWN), (.15, .5, "po części"), (.14, .5, s.UNKNOWN), (.15, .51, s.UNKNOWN), (.1, .6, s.UNKNOWN), (float("nan"), float("nan"), s.UNKNOWN)): self.assertEqual(x(lo, hi), want, (lo, hi))
    def test_weaker_note(self):
        c = s.SMOL["curve"]; self.assertEqual(len(c), 9); self.assertTrue(all(a > b for a, b in zip(c, c[1:]))); self.assertAlmostEqual(s.weaker(1.099 / 2.934, c), 1 / 8); self.assertAlmostEqual(s.weaker(2.714 / 2.934, c), .5); self.assertEqual(s.weaker(-.1, c), 0); self.assertEqual(s.weaker(0, c), 0); self.assertEqual(s.weaker(1.2, c), 1)
    def test_next_to_the_neighbours(self):
        x = lambda *q: s.differs(*(dict(range=list(a)) for a in q)); self.assertEqual(x((.15, .3), (.2, .4)), "większa niż obie"); self.assertEqual(x((.14, .3), (.2, .4)), s.UNKNOWN); self.assertEqual(x((-.15, .1), (0, .15)), "jak sąsiednie"); self.assertEqual(x((-.16, .1), (0, .1)), s.UNKNOWN); self.assertEqual(x((0, .16), (0, .1)), s.UNKNOWN)
        out = self.made(3, .6); out["L2.MLP held"]["lead"] = out["L4.MLP held"]["lead"] = out["L1.MLP held"]["lead"]; out["L3.MLP held"]["lead"] = out["L1.MLP held"]["lead"] + .03; self.assertEqual(s.judge(out, CFG)["differs"], "jak sąsiednie")
    def test_holding_that_makes_it_worse(self):
        out = self.made(3, .8); out["L3.MLP held"]["lead"] = -2. + out["note times 0.0"]["lead"] * 0; r = s.judge(out, CFG); self.assertEqual(r["verdicts"], dict(L1="potrzebna", L3="niepotrzebna")); self.assertTrue(r["B"]["L3"]["holding makes it worse"])
        with contextlib.redirect_stdout(io.StringIO()) as f: s.report(r, {"x": 0.}, CFG)
        self.assertIn("L3: zatrzymanie pogarsza", f.getvalue()); self.assertNotIn("L1: zatrzymanie pogarsza", f.getvalue()); r = s.judge(self.made(3, .05), CFG); self.assertFalse(r["B"]["L1"]["holding makes it worse"])
    def made(self, harm, left, n=40, spread=.05):
        rng = np.random.default_rng(0); m, w = net(0), texts(2, n); out, _ = s.measure(m, w[:4], CFG, lambda *_: None); out = {c: {k: np.resize(v, (n, *v.shape[1:])) for k, v in x.items()} for c, x in out.items()}
        for c in out:
            if "lead" in out[c]: out[c]["lead"] = np.zeros(n)
        out["note times 0.0"]["lead"] = harm + rng.normal(0, spread, n); out["L1.MLP held"]["lead"] = harm * left + rng.normal(0, spread, n); return out
    def test_from_numbers(self):
        for left, want in ((.8, "potrzebna"), (.3, "po części"), (.05, "niepotrzebna"), (.5, s.UNKNOWN), (.15, s.UNKNOWN)): self.assertEqual(s.judge(self.made(3, left), CFG)["verdicts"]["L1"], want, left)
        self.assertEqual(s.judge(self.made(.9, .8), CFG)["verdicts"], s.BACK); self.assertEqual(s.judge(self.made(-3, .8), CFG)["verdicts"], s.BACK); self.assertEqual(s.judge(self.made(1.2, .8, spread=9.), CFG)["verdicts"], s.BACK)
        bad = self.made(3, .8); bad["L1.MLP held"]["lead"][3] = np.nan; self.assertRaises(ValueError, s.judge, bad, CFG)
    def test_a_failed_check_hides_the_verdicts(self):
        out, chk, r = study(net(0), 7, n=6); self.assertEqual(s.broken(chk | {"x": None, "y": float("nan"), "z": 1.}), ["x", "y", "z"]); chk["x"] = 1.
        with contextlib.redirect_stdout(io.StringIO()) as f: s.report(r, chk, CFG)
        t = f.getvalue(); self.assertIn("NOT VALID", t); self.assertNotIn('"potrzebna"', t); self.assertEqual(t.count("(nie liczy się)"), 2)

class Described(unittest.TestCase):
    """Every described number once more with plain loops, from made-up measurements in which all of them differ."""
    def made(self):
        rng = np.random.default_rng(4); n, width = 12, 8; names = ["clean", *(f"note times {q}" for q in (0., .5, 1.5)), *(f"L{l}.MLP held" for l in range(1, 6)), "together held", "two neurons held", *(f"L{l}.MLP random {d}" for l in (1, 3) for d in range(4))]
        out = {c: {"lead": rng.normal(i / 7, .1, n), "hit": rng.random(n), "L0.H0 margin": rng.normal(i, 1, n), "L5.H0 margin": rng.normal(-i, 1, n)} for i, c in enumerate(names)}; out["note times 0.0"]["lead"] = rng.normal(4, .5, n); marks = out["marks"] = {}
        for l, calm in ((1, range(0, 5)), (3, range(3, 9))):
            for q in s.DOSES: marks[f"L{l} at {q}"] = rng.uniform(-.7, .9, (n, width)); marks[f"L{l} length at {q}"] = rng.uniform(.1, 3, (n, width))
            for i in calm: marks[f"L{l} at 1.0"][i] = marks[f"L{l} at 0.0"][i] + rng.choice([-.05, .05], width)
            base = marks[f"L{l} at 0.0"]; base[3] = [.4, .1, .6, .0, .3, .1, .05, .9]; marks[f"L{l} at 1.0"][3] = base[3] + .03; base[4] = .4; marks[f"L{l} at 1.0"][4] = .4 + .3 * (l == 1); base[11] = .4; marks[f"L{l} at 1.0"][11] = .55; base[10] = [.4, 0, .1, .1, .1, .1, .1, .1]; marks[f"L{l} at 1.0"][10] = [0, .4, .1, .1, .1, .1, .1, .1]; marks[f"L{l} first length"] = np.full(n, 3. * l)
        marks["L1 two neurons at 1.0"] = rng.uniform(0, .5, (n, width)); return out
    def same(self, a, b, what=""):
        if isinstance(b, dict): self.assertEqual(set(a), set(b), what); [self.same(a[k], b[k], f"{what} {k}") for k in b]
        elif isinstance(b, (list, tuple)): self.assertEqual(len(a), len(b), what); [self.same(x, y, what) for x, y in zip(a, b)]
        elif isinstance(b, float): self.assertAlmostEqual(a, b, 9, what)
        else: self.assertEqual(a, b, what)
    def test_numbers(self): self.numbers()
    def numbers(self):
        out = self.made(); r = s.judge(out, CFG); n, M = 12, out["marks"]; mean = lambda v: float(sum(v) / len(v)); lead = lambda c: out[c]["lead"]; harm = [lead("note times 0.0")[i] - lead("clean")[i] for i in range(n)]
        name = {0.: "note times 0.0", .5: "note times 0.5", 1.: "clean", 1.5: "note times 1.5"}; self.assertAlmostEqual(r["harm"]["mean"], mean(harm)); self.assertTrue(r["back"])
        for q, c in name.items(): self.assertAlmostEqual(r["sizes"][str(q)]["mean"], mean([lead(c)[i] - lead("clean")[i] for i in range(n)]))
        heads = ("L0.H0 margin", "L5.H0 margin"); diff = lambda c: {k: mean([out[c][k][i] - out["clean"][k][i] for i in range(n)]) for k in heads}
        self.same(r["margins"], {k: dict(clean=mean(out["clean"][k]), **{str(q): diff(name[q])[k] for q in (0., .5, 1.5)}) for k in heads})
        calm, quiet = {}, {}
        for l in (1, 3):
            at = lambda q, i, t: M[f"L{l} at {q}"][i][t]; where = lambda test: [sum(bool(test(i, t)) for i in range(n) for t in ts) for ts in (range(0, 4), range(4, 8))]
            calm[l] = [i for i in range(n) if all((at(0., i, t) >= .25) == (at(1., i, t) >= .25) for t in range(8))]; quiet[l] = [i for i in range(n) if all(abs(at(1., i, t) - at(0., i, t)) < .1 for t in range(8))]; self.assertTrue(0 < len(quiet[l]) and 0 < len(calm[l]) < n)
            self.same(r["A"][f"L{l}"], dict(first_length=3. * l, words=48, count={str(q): {str(c): where(lambda i, t: at(q, i, t) >= c) for c in (.1, .25, .5)} for q in s.DOSES}, texts_with_any={str(q): sum(any(at(q, i, t) >= .25 for t in range(8)) for i in range(n)) for q in s.DOSES},
                added=where(lambda i, t: at(1., i, t) >= .25 > at(0., i, t)), removed=where(lambda i, t: at(0., i, t) >= .25 > at(1., i, t)), longest={str(q): float(max(max(x) for x in M[f"L{l} length at {q}"])) for q in s.DOSES},
                no_mark_changes=dict(texts=len(calm[l]), harm=mean([harm[i] for i in calm[l]]), largest_change_there=float(max(abs(at(1., i, t) - at(0., i, t)) for i in calm[l] for t in range(8)))), every_change_below_01=dict(texts=len(quiet[l]), harm=mean([harm[i] for i in quiet[l]]))), f"L{l}")
        both = lambda d: [i for i in range(n) if i in d[1] and i in d[3]]; self.assertTrue(0 < len(both(quiet)) < min(map(len, quiet.values()))); self.assertNotEqual(calm, quiet)
        self.same(r["A"]["either"], {k: dict(texts=len(both(d)), harm=mean([harm[i] for i in both(d)])) for k, d in (("no_mark_changes", calm), ("every_change_below_01", quiet))})
        part = lambda new: mean([M["L1 two neurons at 1.0"][i][t] / M["L1 at 1.0"][i][t] for i in range(n) for t in range(8) if M["L1 at 1.0"][i][t] >= .25 and (not new or M["L1 at 0.0"][i][t] < .25)]); self.same(r["A"]["two neurons"], dict(all=part(False), added=part(True)))
        # B: every share is a quotient of two means, and its interval is where it should be
        gain = lambda c: mean(lead(c)) - mean(lead("clean")); whole = mean(harm)
        def share(got, want): self.assertAlmostEqual(got["share"], want, 9); self.assertLess(got["range"][0], want); self.assertGreater(got["range"][1], want)
        for c, got in [(c, r["map"][c]) for c in out if c.endswith("MLP held")] + [("together held", r["together"]), ("two neurons held", r["two"])]: share(got, gain(c) / whole); self.same(got["margins"], diff(c)); self.assertAlmostEqual(got["as_a_note_weaker_by"], s.weaker(gain(c) / whole, CFG["curve"]))
        self.assertEqual(len(r["map"]), 5); share(r["two"]["of_the_whole_part"], gain("two neurons held") / gain("L1.MLP held"))
        for l in (1, 3):
            drawn = mean([gain(f"L{l}.MLP random {d}") for d in range(4)]); x = r["B"][f"L{l}"]; self.assertEqual(x["share"], r["map"][f"L{l}.MLP held"]); share(x["random"], drawn / whole); share(x["more than random"], (gain(f"L{l}.MLP held") - drawn) / whole); self.assertEqual(x["verdict if valid"], s.need(x["share"])); self.assertEqual(r["verdicts"][f"L{l}"], s.need(x["share"]))
        self.assertEqual(list(r["beside"]), ["L3 minus L2", "L3 minus L4"]); [share(r["beside"][f"L3 minus L{q}"], (gain("L3.MLP held") - gain(f"L{q}.MLP held")) / whole) for q in (2, 4)]
        return out, r
    def test_what_is_printed(self):
        out, r = self.numbers()
        with contextlib.redirect_stdout(io.StringIO()) as f: s.report(r, {"x": 0.}, CFG)
        t = f.getvalue(); g = lambda x: f"{x['share']:.3f} [{x['range'][0]:.3f} {x['range'][1]:.3f}]"; part = {c[:2]: x for c, x in r["map"].items()}
        for l in ("L1", "L3"):
            a, b = r["A"][l], r["B"][l]; self.assertIn(f"the note adds {a['added']} removes {a['removed']} | no mark crosses the line: {a['no_mark_changes']['texts']} texts, harm {a['no_mark_changes']['harm']:.3f}, largest change there {a['no_mark_changes']['largest_change_there']:.3f} | every change below 0.1: {a['every_change_below_01']['texts']} texts, harm {a['every_change_below_01']['harm']:.3f}", t)
            self.assertIn(f"{l}.MLP {b['verdict if valid']} {g(b['share'])} = note weaker by", t); self.assertIn(f"random change {g(b['random'])} | ", t); self.assertEqual("more than random " + g(b["more than random"]) in t, b["share"]["share"] > .15 and b["random"]["range"][1] >= 0)
        two, either = r["A"]["two neurons"], r["A"]["either"]; self.assertIn(f"all {two['all']:.3f}, added by the note {two['added']:.3f}", t); self.assertIn(f"in both parts at once: no mark crosses the line: {either['no_mark_changes']['texts']} texts", t); self.assertIn(f"the two neurons alone {g(r['two'])}", t); self.assertIn(f"of the whole part {g(r['two']['of_the_whole_part'])}", t); self.assertIn(f"layers 1 4 together {g(r['together'])}", t); self.assertIn(f"L3 minus L2 {g(r['beside']['L3 minus L2'])}", t); self.assertIn(f"L3 next to them: {r['differs']}", t); self.assertIn(json.dumps(r["verdicts"], ensure_ascii=False), t)
    def test_harm_must_be_there(self):
        for value, want in ((.97, False), (1.0001, True)):
            out = self.made(); out["note times 0.0"]["lead"] = out["clean"]["lead"] + value; self.assertEqual(s.judge(out, CFG)["back"], want)
        out = self.made(); out["note times 0.0"]["lead"] = out["clean"]["lead"] + np.array([-40.] * 5 + [34.] * 7); r = s.judge(out, CFG); self.assertGreater(r["harm"]["mean"], 1); self.assertFalse(r["back"]); self.assertEqual(r["verdicts"], s.BACK)
    def test_settings_of_the_real_run(self):
        c = s.SMOL; self.assertEqual((s.SEED, s.TEXTS, s.EXACT, s.DRAWN, s.LEVELS, s.MARK, s.DOSES), (31009, 64, 1e-4, 4, (.1, .25, .5), .25, (0., .5, 1., 1.5))); self.assertEqual((c["layer"], c["pair"], c["asked"], c["beside"], c["neurons"], c["together"], c["copying"]), (2, (3, 8), (2, 11), (10, 12), (90, 430), (2, 15), (16, 18))); self.assertEqual(c["watch"], dict(previous=("L16.H0",), after=("L17.H3", "L18.H6", "L18.H7"))); self.assertTrue(all(0 < v <= 1e-3 for v in s.LIMITS.values()))

class Checks(unittest.TestCase):
    """A fault planted in one place must make the check meant for it fail."""
    def broken(self, run=None, silu=None):
        old = s.run, s.silu; real = s.run
        try:
            if run: s.run = lambda net_, clean, **k: run(real, net_, clean, k)
            if silu: s.silu = silu
            return s.broken(s.measure(net(0), texts(1, 6), CFG, lambda *_: None)[1])
        finally: s.run, s.silu = old
    def test_each(self):
        self.assertEqual(self.broken(), [])
        def off(when, by=lambda x: x * np.float32(1.01)):
            def f(real, net_, clean, k): x = real(net_, clean, **k); return by(x) if when(k) else x
            return f
        n = lambda k, q: len(k.get(q) or {})
        def words_only(x): x = x.copy(); x[:, 1:] += np.float32(.02) * abs(x[:, 1:]).max(); return x   # small next to the first place
        def lost(x): x = x.copy(); x[2, -3] = np.nan; return x
        for by in (lambda x: x * np.float32(1.01), words_only, lost):
            self.assertIn("own pass differs from Batch", self.broken(off(lambda k: "start" in k, by))); self.assertIn("the note at its usual size changes something", self.broken(off(lambda k: n(k, "heads") == 1 and not n(k, "blocks"), by)))
            self.assertIn("writing everything does not give the run without the note", self.broken(off(lambda k: n(k, "heads") == LAYERS - 1, by))); self.assertIn("writing the same again changes something", self.broken(off(lambda k: n(k, "blocks") == LAYERS - 1 and not n(k, "heads") and "start" not in k, by)))
        self.assertIn("values that are not finite", self.broken(off(lambda k: n(k, "blocks") == 1 and not n(k, "heads"), lost)))
        def first(real, net_, clean, k):   # the note also changes at the first place
            if n(k, "heads") == 1: f = k["heads"][1]; k = k | dict(heads={1: lambda w, a, v: (f(w, a, v), w[:, 2].__setitem__((slice(None), 0), 3 * w[:, 2, 0] + 1))})
            return real(net_, clean, **k)
        self.assertIn("the first place differs between texts or sizes", self.broken(first))
        for which in (1, 2):
            count, good = [0], s.silu
            def one_wrong(x): count[0] += 1; return good(x) + (.003 if count[0] == which else 0)   # small next to a marked word, large next to an ordinary one
            self.assertEqual(self.broken(silu=one_wrong), ["two neurons and the others do not add up"], which)

class Runs(unittest.TestCase):
    def setUp(self): self.old, self.dir = os.getcwd(), tempfile.TemporaryDirectory(); os.chdir(self.dir.name)
    def tearDown(self): os.chdir(self.old); self.dir.cleanup()
    def test_trial_raw_and_judge(self):
        with contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="utf-8", newline="")) as f: s.main(True)
        f.seek(0); said = f.read()
        a, raw = (json.loads(Path(p).read_text("utf-8")) for p in ("trial4.json", "raw-trial4.json")); self.assertTrue(a["checks_ok"]); self.assertEqual(a["result"]["verdicts"], dict(L1="potrzebna", L3="niepotrzebna")); self.assertEqual(raw["texts_done"], 48); self.assertFalse(list(Path(".").glob("*.new")))
        with contextlib.redirect_stdout(io.StringIO()) as g: r = s.again("raw-trial4.json")
        self.assertEqual(r["verdicts"], a["result"]["verdicts"]); self.assertEqual(g.getvalue().split("CHECKS", 1)[1], said.split("CHECKS", 1)[1])
        self.assertEqual(a["values"], raw["values"])
        raw["checks"]["own pass differs from Batch"] = 1; Path("x.json").write_text(json.dumps(raw), "utf-8")
        with contextlib.redirect_stdout(io.StringIO()): self.assertEqual(s.again("x.json")["verdicts"], "nieważne, kontrola nie przeszła")
        raw["values"]["L1.MLP held"]["lead"][3] = None; Path("y.json").write_text(json.dumps(raw), "utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as g: self.assertEqual(s.again("y.json")["verdicts"], "nieważne, kontrola nie przeszła")
        self.assertIn("NOT VALID", g.getvalue())
    def test_a_failed_check_is_saved_as_such(self):
        real = s.measure
        def spoiled(*q): out, chk = real(*q); return out, chk | {"own pass differs from Batch": 1.}
        s.measure = spoiled
        try:
            with contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="utf-8")) as f: s.main(True)
        finally: s.measure = real
        a = json.loads(Path("trial4.json").read_text("utf-8")); self.assertIs(a["checks_ok"], False); self.assertEqual(a["result"]["verdicts"], "nieważne, kontrola nie przeszła"); f.seek(0); self.assertIn("NOT VALID", f.read())
    def test_the_real_run_happens_once(self):
        fetch, z.fetch = z.fetch, lambda *_: self.fail("the model was asked for")
        try:
            for p in ("zagadka4.json", "raw-zagadka4.json"):
                Path(p).write_text("{}", "utf-8")
                with self.assertRaises(SystemExit) as e, contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="utf-8")): s.main(False)
                self.assertIn("once", str(e.exception)); os.remove(p)
        finally: z.fetch = fetch
    def test_a_stopped_run_can_be_described(self):
        m, w, kept = net(0), texts(1, 48), []
        def stop():
            if kept: raise SystemExit("STOPPED")
        def save(out, chk, done): kept.append(done); Path("raw.json").write_text(json.dumps(z.safe(dict(texts_done=done, checks=chk, config=CFG, words=w.tolist(), values={c: {k: v.tolist() for k, v in x.items()} for c, x in out.items()}))), "utf-8")
        with self.assertRaises(SystemExit): s.measure(m, w, CFG, lambda *_: None, stop, save)
        self.assertEqual(kept, [24])
        with contextlib.redirect_stdout(io.StringIO()): r = s.again("raw.json")
        self.assertEqual(r["verdicts"], "bieg przerwany, opis bez werdyktów"); self.assertGreater(r["map"]["L1.MLP held"]["share"], .9)
    def test_broken_methods_are_noticed(self):
        m, w, real = net(0), texts(1, 6), s.run
        def leak(net_, clean, **k):   # one of the methods returns something a little different
            x = real(net_, clean, **k); return x * np.float32(1.01) if k.get("blocks") and len(k["blocks"]) == LAYERS - 1 and "heads" not in k and "start" not in k else x
        s.run = leak
        try: chk = s.measure(m, w, CFG, lambda *_: None)[1]
        finally: s.run = real
        self.assertIn("writing the same again changes something", s.broken(chk))
    def test_a_wrong_size_of_the_note_is_noticed(self):
        m, w, real = net(0), texts(1, 6), s.run
        def wrong(net_, clean, heads=None, **k):   # 1.5 becomes 1.6
            f = (heads or {}).get(1)
            if f and len(heads) == 1:
                def g(w_, a, v):
                    old = w_[:, 2, 1:].copy(); f(w_, a, v)
                    if np.allclose(w_[:, 2, 1:], 1.5 * old): w_[:, 2, 1:] = 1.6 * old
                heads = {1: g}
            return real(net_, clean, heads=heads, **k)
        s.run = wrong
        try: chk = s.measure(m, w, CFG, lambda *_: None)[1]
        finally: s.run = real
        self.assertEqual(s.broken(chk), ["the note does not have the size asked for"])
    def test_forecast_counts_enough(self):
        m, w, real, count = net(0), texts(1, 6), s.run, [0]
        def counted(*a, **k): count[0] += 1; return real(*a, **k)
        s.run = counted
        try: s.measure(m, w, CFG, lambda *_: None)
        finally: s.run = real
        self.assertLessEqual(count[0] + 2, s.conditions(CFG, LAYERS) + 1); self.assertGreater(s.forecast(m, w, CFG), 0)

if __name__ == "__main__" and sys.argv[1:2] != ["look"]: unittest.main()
