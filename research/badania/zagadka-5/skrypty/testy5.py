"""Known answers for the fifth trial on synthetic networks. Run in the debugger tree, this folder on PYTHONPATH: python testy5.py"""
import contextlib, io, json, os, sys, tempfile, unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
import testy2
from testy2 import synthetic
import zagadka as z, zagadka5 as s
from netdbg.model import Model
LAYERS = 6
CFG = dict(block=24, layer=1, pair=(2, 3), neurons=(0, 1), readers=(2, 5), watch=dict(previous=("L0.H0",), after=("L5.H0",)))
KINDS = ("marker", "with the note only", "own words only", "another direction", "other neurons", "any change", "half each", "two ways")

def texts(seed, n): return testy2.texts(seed, n)[0]

def weights(rng, size, c):
    """Small random weights for every layer."""
    w = {"model.norm.weight": np.ones(c.width), "model.embed_tokens.weight": rng.standard_normal((c.vocab, c.width)) / 4}
    for l in range(c.layers):
        for name, shape in {"self_attn.q_proj": (c.heads * c.head, c.width), "self_attn.k_proj": (c.groups * c.head, c.width), "self_attn.v_proj": (c.groups * c.head, c.width), "self_attn.o_proj": (c.width, c.heads * c.head),
                            "mlp.gate_proj": (c.neurons, c.width), "mlp.up_proj": (c.neurons, c.width), "mlp.down_proj": (c.width, c.neurons)}.items(): w[f"model.layers.{l}.{name}.weight"] = rng.standard_normal(shape) * size
        for name in ("input_layernorm", "post_attention_layernorm"): w[f"model.layers.{l}.{name}.weight"] = np.ones(c.width)
    return w

def model(w, name, c): return Model(c, {k: np.ascontiguousarray(v, np.float32) for k, v in w.items()}, testy2.Tok(), name)

def net(seed, kind="marker"):
    """Six layers. L0.H0 previous word; L0.H2, H3 mark the first place; L1.H2, H3 read that and add the note to every word; L5.H0 copies. With the note two neurons of L1.MLP answer, and what harms copying differs:
    'marker' they write a mark at a few chosen words, and L5.H0 looks at marked places; 'other neurons' the same, done by neurons 2 and 3;
    'with the note only' L5.H0 looks at marked places only from words that carry the note; 'own words only' it looks there only when the marked word is one of the chosen ones;
    'another direction' they write a push at every word in a direction that the write at the first place does not have, and that turns L5.H0 to the first place;
    'half each' they write half of the mark and neurons 2 and 3 the other half, and only the whole mark harms; 'two ways' the first neuron writes the mark, the second one at the same words another direction, and L5.H0 looks at both;
    'any change' they write so much at the chosen words that the words themselves drown, in whatever direction."""
    c = replace(synthetic.CFG, layers=LAYERS, neurons=40); rng = np.random.default_rng([seed, 7]); w = weights(rng, .002, c); n = c.vocab
    b = np.linalg.qr(rng.standard_normal((c.width, c.width)))[0]; word, before = b[:n], b[n:2 * n]; always, isstart, mark, done, sign, pull, other = b[2 * n:2 * n + 7]
    emb = 2. * word + always; emb[0] += isstart; w["model.embed_tokens.weight"] = emb
    R = lambda l, k, i: w[f"model.layers.{l}.self_attn.{k}.weight"][i * 64:(i + 1) * 64]; O = lambda l, i: w[f"model.layers.{l}.self_attn.o_proj.weight"][:, i * 64:(i + 1) * 64]
    half = 32; fast, slow = np.arange(12), np.arange(12, half); turn = c.theta ** (-fast / half); pair = np.concatenate([slow, slow + half])[:n]; p = pair[0]
    R(0, "q_proj", 0)[fast] = 6 * always; R(0, "k_proj", 0)[fast] = 6 * np.cos(turn)[:, None] * always; R(0, "k_proj", 0)[fast + half] = 6 * np.sin(turn)[:, None] * always
    R(0, "v_proj", 0)[:n] = word; O(0, 0)[:, :n] = .4 * before.T
    for h in (2, 3): R(0, "q_proj", h)[fast] = 6 * always; O(0, h)[:, 0] = .4 * mark
    R(0, "k_proj", 1)[fast] = 6 * always; R(0, "v_proj", 1)[0] = isstart
    for h in (2, 3): R(1, "q_proj", h)[p] = 4 * always; O(1, h)[:, 0] = .035 * done
    R(1, "k_proj", 1)[p] = 6 * mark; R(1, "v_proj", 1)[0] = 2 * mark
    def neuron(l, i, gate, up, down):
        w[f"model.layers.{l}.mlp.gate_proj.weight"][i], w[f"model.layers.{l}.mlp.up_proj.weight"][i], w[f"model.layers.{l}.mlp.down_proj.weight"][:, i] = gate, up, down
    chosen = word[rng.permutation(np.arange(5, n))[:5 if kind == "own words only" else 12]].sum(0); level = lambda x: 20 * (done - x * always)   # above zero when the note is larger than this part of its usual size
    R(5, "q_proj", 0)[pair[2:]] = 2 * word[2:]; R(5, "k_proj", 0)[pair[2:]] = 2 * before[2:]; R(5, "v_proj", 0)[1:n] = word[1:]; O(5, 0)[:, 1:n] = 1.5 * word[1:].T
    for i in {"other neurons": (2, 3), "half each": (0, 1, 2, 3)}.get(kind, (0, 1)):
        if kind == "another direction": neuron(1, i, level(.8), always, .002 * pull)
        else: neuron(1, i, level(1.6) + 40 * isstart + 10 * chosen, always, {"any change": .3, "half each": .005, "two ways": .02}.get(kind, .01) * sign)
    if kind == "another direction": neuron(1, 4, 12 * isstart, always, .05 * other); R(5, "q_proj", 0)[p] = 80 * pull; R(5, "k_proj", 0)[p] = 12 * isstart
    elif kind != "any change":
        if kind == "own words only": neuron(3, 5, 60 * (sign + .5 * chosen - 1.5 * always) - 200 * isstart, always, .8 * other)   # answers only to a mark at a chosen word
        if kind == "half each": neuron(3, 5, 60 * (sign - .7 * always) - 200 * isstart, always, .8 * other)   # answers only to the whole mark
        if kind == "two ways": neuron(1, 1, level(1.6) + 10 * chosen - 40 * isstart, always, .02 * other)
        R(5, "q_proj", 0)[p] = 40 * done if kind == "with the note only" else 3 * always
        R(5, "k_proj", 0)[p] = 30 * (sign + other if kind == "two ways" else other if kind in ("own words only", "half each") else sign) - 80 * isstart
    return model(w, "fifth " + kind, c)

def study(m, seed, cfg=CFG, n=48):
    out, chk = s.measure(m, texts(seed, n), cfg, lambda *_: None); return out, chk, s.judge(out, cfg)

if __name__ == "__main__" and sys.argv[1:2] == ["look"]:
    sys.stdout.reconfigure(encoding="utf-8")
    for kind in sys.argv[2:] or KINDS:
        out, chk, r = study(net(0, kind), 7); print("\n" + "#" * 20, kind); s.report(r, chk, CFG)

ENOUGH, NOT, PART, SPECIAL, ANY, NONE = "wystarcza", "nie wystarcza", "po części", "swoiste", "nieswoiste", "nie pytamy"

class Nets(unittest.TestCase):
    def check(self, kind, want, special, *said):
        """want: for the pair, for the mark only, for other words. special: for the pair and for the mark only, None: not checked, because it hangs on the drawn directions. said: what the reading must say."""
        for seed in range(2):
            out, chk, r = study(net(seed, kind), 7 + seed); self.assertEqual(s.broken(chk), [], chk); self.assertTrue(r["back"]); v = r["verdicts"]; self.assertEqual([v[q] for q in s.QUESTIONS], want, (kind, seed))
            for q, x in zip(s.QUESTIONS, special):
                if x: self.assertEqual(v[q + ", this direction"], x, (kind, seed, q))
            [self.assertIn(x, r["reading if valid"], (kind, seed)) for x in said]
            with contextlib.redirect_stdout(io.StringIO()) as f: s.report(r, chk, CFG)
            self.assertIn(json.dumps(v, ensure_ascii=False), f.getvalue()); self.assertIn("READING " + "; ".join(r["reading if valid"]), f.getvalue())
        return out, r
    def test_marks_harm_alone(self):
        out, r = self.check("marker", [ENOUGH] * 3, [None, None], "reakcja pary bez dopisku: co najmniej połowa szkody", "zapis pary bez znacznika: najwyżej 15% szkody"); self.assertGreater(r["marks"]["pair_along_mark"], .999); self.assertAlmostEqual(r["marks"]["first_of_pair"], .5, 2); self.assertGreater(r["attention"]["pair"]["top"]["L5.H0"][1], .5); self.assertLess(r["beside"]["all but the pair"]["range"][1], .01); self.assertGreater(r["with the note"]["note, pair held"]["share"], .9); self.assertGreater(r["with the note"]["note, mark taken away"]["share"], .9)
        self.assertLess(r["follows"]["given marks"]["range"][1], 0); self.assertGreater(r["same words"]["pair"], .99); self.assertLess(r["same words"]["random direction"], .3)   # more marks also mark more of the places to copy, so this correlation can be negative although the marks do the harm
        # the marked words are the chosen ones and no others
        c = replace(synthetic.CFG, layers=LAYERS, neurons=40); rng = np.random.default_rng([1, 7]); weights(rng, .002, c); rng.standard_normal((c.width, c.width)); chosen = set(rng.permutation(np.arange(5, c.vocab))[:12].tolist()); w = texts(8, 48)
        self.assertTrue(all((t in chosen) == m for a, b in zip(np.concatenate([w, w], 1), out["marks"]["pair"] >= s.MARK) for t, m in zip(a.tolist(), b.tolist())))
    def test_marks_harm_only_next_to_the_note(self):
        r = self.check("with the note only", [NOT] * 3, [NONE] * 2, "reakcja pary bez dopisku: najwyżej 15% szkody", "cała reakcja L2.MLP: najwyżej 15% szkody, bez kontroli tej długości")[1]; self.assertEqual(r["reading if valid"][-1], "WNIOSEK: reakcja pary jest potrzebna, ale prawie cała szkoda wymaga też dopisku");   # in the first network the pair held takes away about half, so there it is left open
        self.assertGreater(r["with the note"]["note, pair held"]["range"][0], .5)
    def test_marks_harm_only_at_their_own_words(self):
        r = self.check("own words only", [ENOUGH, ENOUGH, PART], [None, None])[1]; self.assertGreater(r["follows"]["given marks"]["range"][0], 0); self.assertGreater(r["own words more"]["range"][0], .5)
    def test_the_pair_harms_in_another_direction(self):
        r = self.check("another direction", [ENOUGH, NOT, ENOUGH], [SPECIAL, NONE], "sam znacznik z zapisu pary: najwyżej 15% szkody", "zmiana pary z innego tekstu, w tych samych miejscach: co najmniej połowa szkody", "WNIOSEK: reakcja pary jest potrzebna i sama daje co najmniej połowę szkody")[1]; self.assertEqual(r["marks"]["marked"], 0); self.assertLess(r["marks"]["pair_along_mark"], .01); self.assertGreater(r["beside"][s.REST]["range"][0], .9)
    def test_other_neurons_write_the_mark(self):
        r = self.check("other neurons", [NOT] * 3, [NONE] * 2, "reakcja L2.MLP bez pary: co najmniej połowa szkody", "zatrzymanie pary przy dopisku zabiera mniej niż połowę szkody", "WNIOSEK: brak prostego wniosku")[1]; self.assertGreater(r["beside"]["all but the pair"]["range"][0], .9); self.assertGreater(r["beside"]["mark of the whole answer"]["range"][0], .9); self.assertLess(abs(r["with the note"]["note, pair held"]["share"]), .01)
    def test_the_pair_writes_half_of_the_mark(self):
        r = self.check("half each", [NOT] * 3, [NONE] * 2, "cała reakcja L2.MLP: co najmniej połowa szkody, bez kontroli tej długości", "reakcja L2.MLP bez pary: najwyżej 15% szkody", "zatrzymanie pary przy dopisku zabiera co najmniej połowę szkody", "WNIOSEK: brak prostego wniosku")[1]; self.assertAlmostEqual(r["marks"]["pair_of_whole"], .5, 2); self.assertGreater(r["with the note"]["note, pair held"]["range"][0], .9)
    def test_the_pair_harms_in_two_ways(self):
        r = self.check("two ways", [ENOUGH] * 3, [None, None], "zapis pary bez znacznika: co najmniej połowa szkody")[1]; self.assertFalse(any("robi to znacznik" in x for x in r["reading if valid"])); self.assertGreater(r["beside"][s.REST]["range"][0], .5); self.assertTrue(.2 < r["marks"]["pair_along_mark"] < .8)
    def test_any_change_as_long_harms(self):
        r = self.check("any change", [ENOUGH] * 3, [ANY, "swoistość nierozstrzygnięta"], "WNIOSEK: o znacznikach nic nie wynika")[1]; self.assertIn("inne kierunki tej długości szkodzą co najmniej podobnie", r["reading if valid"][1]); self.assertEqual(r["questions"]["pair"]["reached"], 16); self.assertGreater(min(r["follows"][k]["range"][0] for k in ("given marks", "harm of the controls, own marks")), .3); self.assertGreater(r["same words"]["random direction"], .8)
    def test_a_network_without_any_of_it(self):
        c = replace(synthetic.CFG, layers=LAYERS, neurons=40); out, chk, r = study(model(weights(np.random.default_rng(1), .05, c), "random", c), 3); self.assertEqual(s.broken(chk), [], chk); self.assertEqual(r["verdicts"], s.BACK)
        with contextlib.redirect_stdout(io.StringIO()) as f: s.report(r, chk, CFG)
        self.assertIn("(nie liczy się)", f.getvalue())

class Oracle(unittest.TestCase):
    """Every condition against a separate plain forward pass on a random network with strong weights."""
    def test_conditions(self):
        c = replace(synthetic.CFG, layers=LAYERS, neurons=40); m = model(weights(np.random.default_rng(3), .1, c), "r", c); w = texts(5, 7); cfg = dict(CFG, block=3, neurons=(4, 9), readers=(2, 4), watch=dict(previous=("L2.H1",), after=("L4.H3", "L5.H0")))
        out, chk = s.measure(m, w, cfg, lambda *_: None); self.assertEqual(s.broken(chk), [], chk); n, half = w.shape; ids = np.concatenate([np.zeros((n, 1), int), w, w], 1); T, hd = ids.shape[1], c.head
        L = [{k: np.asarray(getattr(x, k), float) for k in ("q", "k", "v", "o", "gate", "up", "down", "n1", "n2")} for x in m.layers]; emb = np.asarray(m.emb, float); rms = lambda x: np.sqrt((x ** 2).mean(-1, keepdims=True) + c.eps)
        f = 1 / c.theta ** (np.arange(0, hd, 2) / hd); ang = np.arange(T)[:, None] * f; C, S_ = np.cos(ang), np.sin(ang)
        def turn(x): a, b = x[..., :hd // 2], x[..., hd // 2:]; return np.concatenate([a * C - b * S_, a * S_ + b * C], -1)
        def slow(note, change=0):
            """Word by word formulas in double precision, one head at a time. note: does the pair of heads write. change: what is added to the MLP of layer 1."""
            x, att = emb[ids], {}
            for l in range(LAYERS):
                y = x / rms(x) * L[l]["n1"]; add = np.zeros_like(x)
                for h in range(c.heads):
                    g = h * c.groups // c.heads; q, k, v = turn(y @ L[l]["q"][h * hd:(h + 1) * hd].T), turn(y @ L[l]["k"][g * hd:(g + 1) * hd].T), y @ L[l]["v"][g * hd:(g + 1) * hd].T
                    e = q @ k.transpose(0, 2, 1) / np.sqrt(hd); e[:, np.triu_indices(T, 1)[0], np.triu_indices(T, 1)[1]] = -np.inf; a = np.exp(e - e.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True); att[l, h] = a; o = a @ v
                    if l == 1 and h in (2, 3) and not note: o = np.concatenate([o[:, :1], 0 * o[:, 1:]], 1)
                    if l == 1 and h in (2, 3): att["note"] = att.get("note", 0) + o @ L[l]["o"][:, h * hd:(h + 1) * hd].T
                    add += o @ L[l]["o"][:, h * hd:(h + 1) * hd].T
                x = x + add; z_ = x / rms(x) * L[l]["n2"]; g = z_ @ L[l]["gate"].T; a = g / (1 + np.exp(-g)) * (z_ @ L[l]["up"].T); y = a @ L[l]["down"].T
                if l == 1: att["a"], att["y"] = a, y; y = y + change
                x = x + y
            return x, att
        t = np.arange(half + 1, 2 * half); only = lambda x: np.concatenate([0 * x[:, :1], x[:, 1:]], 1); D = L[1]["down"]; D1, D2 = D[:, 4], D[:, 9]; norm = np.linalg.norm
        (x1, a1), (x0, a0) = slow(True), slow(False); da = only(a1["a"] - a0["a"]); whole = only(a1["y"] - a0["y"]); r = a1["y"][0, 0]; first, second = da[..., 4:5] * D1, da[..., 9:10] * D2; pair = first + second; along = lambda x: x @ r / (r @ r); size = norm(pair, axis=-1)
        want = {s.CLEAN: (True, 0), s.ZERO: (False, 0), "pair": (False, pair), "mark only": (False, along(pair)[..., None] * r), s.REST: (False, pair - along(pair)[..., None] * r), "mark of the whole answer": (False, along(whole)[..., None] * r), "pair times 0.5": (False, pair / 2), "pair times 1.5": (False, 1.5 * pair), "pair turned round": (False, -pair), "first neuron": (False, first), "second neuron": (False, second), "whole answer": (False, whole), "all but the pair": (False, whole - pair),
                "pair spread evenly": (False, only(np.repeat(pair.sum(1, keepdims=True) / (T - 1), T, 1))), "note, pair held": (True, -pair), "note, mark taken away": (True, -along(pair)[..., None] * r), **{s.donor(d): (False, pair[[(i + d) % n for i in range(n)]]) for d in range(1, 5)}}
        order = np.random.default_rng([s.SEED, 0]).permutation(np.array([i for i in range(40) if i not in (4, 9)])); one = lambda v: v / norm(v); mean = pair.sum((0, 1)); cos = lambda v: max(abs(v @ r) / norm(r), abs(v @ mean) / norm(mean)); W1, W2 = da[..., 4].sum() * norm(D1), da[..., 9].sum() * norm(D2); flip = np.where(along(pair) < 0, -1, 1)
        for kind, source in (("other neurons", (one(W1 * one(D[:, order[2 * i]]) + W2 * one(D[:, order[2 * i + 1]])) for i in range(19))), ("random direction", (one(np.random.default_rng([s.SEED, 1, i]).standard_normal(c.width)) for i in range(99)))):
            kept = [v for v in source if cos(v) < .2][:8]; self.assertEqual(len(kept), 8); np.testing.assert_allclose(out["likeness"][kind][3], [cos(v) for v in kept], atol=1e-4)
            for d, v in enumerate(kept): want[f"{kind} {d}"] = (False, v * (size * flip)[..., None])
        self.assertEqual(set(out), set(want) | {"marks", "likeness"}); marked = along(pair) >= s.MARK; self.assertTrue(0 < marked.sum() < marked.size)
        for k, x in dict(pair=along(pair), whole=along(whole), first=along(first), length=size / norm(r), note=norm(only(a1["note"]), axis=-1)).items(): self.assertLess(abs(out["marks"][k] - x[:, 1:]).max(), 2e-3 * abs(x).max(), k)
        for name, (note, change) in want.items():
            x, att = slow(note, change); q = out[name]; y = x[:, t]; e = (y / rms(y) * np.asarray(m.norm, float)) @ emb.T; e -= e.max(-1, keepdims=True); p = np.exp(e); p /= p.sum(-1, keepdims=True); p_ = np.take_along_axis(p, w[:, 1:, None], 2)[..., 0]; lead = np.log(p_) - np.log(1 - p_)
            self.assertLess(abs(q["by word"] - lead).max(), 3e-3, name); self.assertLess(abs(q["lead"] - lead.mean(1)).max(), 1e-3, name); self.assertLess(abs(q["hit"] - (e.argmax(-1) == w[:, 1:]).mean(1)).max(), 1e-9, name)
            for (l, h), back in (((2, 1), 1), ((4, 3), half - 1), ((5, 0), half - 1)): a = att[l, h]; self.assertLess(abs(q[f"L{l}.H{h} margin"] - np.log(a[:, t, t - back] / a[:, t, 0]).mean(1)).max(), 1e-3, name)
            shift = int(name[-1]) if "of text" in name else 0; sets = {"own": shift, **({str(d): d for d in range(1, 5)} if name == s.ZERO else {})}; self.assertEqual({k for k in q if k.startswith("to marks")}, {f"to marks {k}" for k in sets})
            heads = [att[l, h] for l in (2, 3, 4) for h in range(c.heads)]; self.assertLess(abs(q["to the first place"] - np.stack([a[:, t, 0].mean(1) for a in heads], 1)).max(), 1e-4)
            for k, d in sets.items(): on = np.roll(marked, -d, 0); self.assertLess(abs(q[f"to marks {k}"] - np.stack([[a[i][t][:, on[i]].sum(1).mean() for i in range(n)] for a in heads], 1)).max(), 1e-4, (name, k))
    def test_blocks_do_not_matter(self):
        m, w = net(0), texts(4, 7); a, b = (s.measure(m, w, dict(CFG, block=k), lambda *_: None)[0] for k in (24, 3))
        for c in a:
            for k in a[c]: self.assertLess(abs(a[c][k] - b[c][k]).max(), 3e-3, (c, k))

class Verdicts(unittest.TestCase):
    def test_borders(self):
        x = lambda lo, hi: s.enough(dict(range=[lo, hi]))
        for lo, hi, want in ((.5, .9, ENOUGH), (.49, .9, s.UNKNOWN), (-.1, .15, NOT), (-.1, .16, s.UNKNOWN), (.15, .5, PART), (.14, .5, s.UNKNOWN), (.15, .51, s.UNKNOWN), (float("nan"), float("nan"), s.UNKNOWN)): self.assertEqual(x(lo, hi), want, (lo, hi))
        d = lambda lo, hi: dict(range=[lo, hi]); y = lambda a, b, n, v=ENOUGH, c=(.1, .2), low=(.15, .15), **how: s.special(v, [d(*a), d(*b)], [d(low[0], c[0]), d(low[1], c[1])], n, **how); open_ = "swoistość nierozstrzygnięta"
        for a, b, n, want in (((.15, .4), (.3, .5), 0, SPECIAL), ((.14, .4), (.3, .5), 0, open_), ((.3, .5), (.14, .4), 0, open_), ((.15, .4), (.3, .5), 1, open_), ((-.1, .15), (-.1, .1), 0, ANY), ((-.1, .15), (.3, .5), 0, open_), ((.3, .5), (-.1, .15), 3, open_), ((.1, .16), (-.1, .1), 0, open_), ((float("nan"),) * 2, (.3, .5), 0, open_)): self.assertEqual(y(a, b, n), want, (a, b, n))
        self.assertEqual([y((.3, .5), (.3, .5), 0, v) for v in (NOT, s.UNKNOWN, PART)], [NONE, NONE, SPECIAL]); self.assertEqual([y((.3, .5), (.3, .5), 0, c=c) for c in ((.49, .49), (.5, .1), (.1, .5))], [SPECIAL, open_, open_])
        self.assertEqual([y((-.1, .15), (-.1, .1), 0, **how) for how in (dict(low=(.14, .3)), dict(low=(.3, .14)), dict(shorter=True))], [open_] * 3); self.assertEqual(y((.15, .4), (.3, .5), 0, shorter=True), SPECIAL)   # weak controls, or longer ones, cannot show that any change harms as much
    def test_reading(self):
        """Every sentence of the plan and its borders."""
        d = lambda lo, hi: dict(range=[lo, hi], share=(lo + hi) / 2); full, none, mid, open_ = d(.5, 1.1), d(-.1, .15), d(.15, .5), d(.14, .6); free = "swoistość nierozstrzygnięta"; names = {"full": "co najmniej połowa szkody", "none": "najwyżej 15% szkody", "mid": "od 15% do 50% szkody", "open": "nierozstrzygnięte"}; sizes = dict(full=full, none=none, mid=mid, open=open_)
        def say(pair="full", kind=SPECIAL, mark="full", mkind=SPECIAL, other="full", rest="none", whole="full", more="full", others="none", held=(.5, 1.), own=(0., .9)):
            x = {k: dict(sizes[v]) for k, v in dict(pair=pair, mark=mark, other=other).items()}; x["pair"]["special if valid"] = kind; x["mark"]["special if valid"] = mkind
            return s.reading({"questions": {"pair": x["pair"], "mark only": x["mark"], "other words": x["other"]}, "beside": {s.REST: sizes[rest], s.WHOLE: sizes[whole], "pair times 1.5": sizes[more], "all but the pair": sizes[others]}, "with the note": {"note, pair held": d(*held)}, "own words more": d(*own), "controls": {"a": dict(mean=d(.1, .3)), "b": dict(mean=d(.3, .5))}})
        both = "WNIOSEK: reakcja pary jest potrzebna i sama daje co najmniej połowę szkody"; nothing = "WNIOSEK: brak prostego wniosku"; quiet = dict(pair="none", kind=NONE, mark="none", mkind=NONE, other="none", whole="none", more="none")
        self.assertEqual(say(), ["reakcja pary bez dopisku: co najmniej połowa szkody", "liczy się jej kierunek, inne dają średnio 20% i 40%", "zatrzymanie pary przy dopisku zabiera co najmniej połowę szkody", "sam znacznik z zapisu pary: co najmniej połowa szkody, liczy się jego kierunek", "zapis pary bez znacznika: najwyżej 15% szkody", "zmiana pary z innego tekstu, w tych samych miejscach: co najmniej połowa szkody", both + ", a robi to znacznik"])
        self.assertEqual(say(**quiet), ["reakcja pary bez dopisku: najwyżej 15% szkody", "zatrzymanie pary przy dopisku zabiera co najmniej połowę szkody", "sam znacznik z zapisu pary: najwyżej 15% szkody", "zapis pary bez znacznika: najwyżej 15% szkody", "zmiana pary z innego tekstu, w tych samych miejscach: najwyżej 15% szkody", "zmiana pary razy 1,5: najwyżej 15% szkody", "cała reakcja L2.MLP: najwyżej 15% szkody, bez kontroli tej długości", "reakcja L2.MLP bez pary: najwyżej 15% szkody", "WNIOSEK: reakcja pary jest potrzebna, ale prawie cała szkoda wymaga też dopisku"])
        for k, name in names.items():   # every size of every answer is said
            for how, want in ((dict(pair=k), "reakcja pary bez dopisku: " + name), (dict(mark=k, mkind=NONE), "sam znacznik z zapisu pary: " + name), (dict(rest=k), "zapis pary bez znacznika: " + name), (dict(other=k), "zmiana pary z innego tekstu, w tych samych miejscach: " + name), (dict(pair="mid", more=k), "zmiana pary razy 1,5: " + name), (dict(pair="open", whole=k), "cała reakcja L2.MLP: " + name + ", bez kontroli tej długości"), (dict(pair="none", others=k), "reakcja L2.MLP bez pary: " + name)): self.assertIn(want, say(**how))
        for how, want in ((dict(kind=ANY), "inne kierunki tej długości szkodzą co najmniej podobnie, inne dają średnio 20% i 40%"), (dict(kind=free), "nie wiadomo, czy liczy się jej kierunek, inne dają średnio 20% i 40%"), (dict(mkind=free), "sam znacznik z zapisu pary: co najmniej połowa szkody, nie wiadomo, czy liczy się jego kierunek"), (dict(held=(.1, .49)), "zatrzymanie pary przy dopisku zabiera mniej niż połowę szkody"), (dict(held=(.1, .5)), "nie wiadomo, czy zatrzymanie pary przy dopisku zabiera połowę szkody"), (dict(held=(.49, 1.)), "nie wiadomo, czy zatrzymanie pary przy dopisku zabiera połowę szkody"), (dict(own=(.15, .9)), "zmiana z własnego tekstu szkodzi bardziej niż z cudzego, nie wiadomo, czy chodzi o słowa, czy o cały tekst")): self.assertIn(want, say(**how))
        self.assertFalse(any("własnego" in x for x in say(own=(.14, .9)))); self.assertFalse(any("razy 1,5" in x for x in say()))
        for how, want in ((dict(rest="mid"), both), (dict(rest="full"), both), (dict(mark="mid"), both), (dict(mkind=free), both), (dict(held=(.49, 1.)), nothing), (dict(kind=free), nothing), (dict(pair="mid"), nothing), (dict(pair="open", kind=NONE), nothing), (dict(kind=ANY, mkind=free), "WNIOSEK: o znacznikach nic nie wynika"), (dict(kind=ANY), nothing), *((quiet | {k: "mid"}, nothing) for k in ("mark", "other", "rest", "whole", "more", "others")), (quiet | dict(held=(.49, 1.)), nothing)): self.assertEqual(say(**how)[-1], want, how)
    def test_settings_of_the_real_run(self):
        self.assertEqual((s.SEED, s.TEXTS, s.EXACT, s.DRAWN, s.DONORS, s.MARK, s.QUIET, s.LIKE), (31011, 64, 1e-4, 8, 4, .1, .05, .2)); self.assertEqual(s.SMOL, dict(block=32, layer=2, pair=(3, 8), neurons=(90, 430), readers=(3, 9), watch=dict(previous=("L16.H0",), after=("L17.H3", "L18.H6", "L18.H7")))); self.assertEqual(sorted(s.LIMITS.values()), [1e-3] * 6 + [.02, .2])

class Described(unittest.TestCase):
    """Every described number once more with plain loops, from made-up measurements in which all of them differ."""
    def made(self, n=14, width=16):
        rng = np.random.default_rng(4); names = [s.CLEAN, s.ZERO, "pair", "mark only", *map(s.donor, range(1, 5)), "pair times 1.5", s.REST, s.WHOLE, "all but the pair", "note, pair held", "note, mark taken away", *(f(d) for f in s.KINDS.values() for d in range(8))]; out = {}
        for i, c in enumerate(names): word = rng.normal((6 if c == s.ZERO else 1 + (i if i < 14 else i % 8) / 9), .6, (n, width // 2 - 1)); out[c] = {"by word": word, "lead": word.mean(1), "hit": rng.random(n), "L0.H0 margin": rng.normal(i, 1, n), "L5.H0 margin": rng.normal(-i, 1, n), "to the first place": rng.random((n, 16)), "to marks own": rng.random((n, 16))}
        out[s.ZERO] |= {f"to marks {d}": rng.random((n, 16)) for d in range(1, 5)}; out["likeness"] = {k: np.tile(rng.random(8), (n, 1)) for k in s.KINDS}; out["marks"] = dict(pair=rng.uniform(-.1, .4, (n, width)) * rng.uniform(.2, 1, (n, 1)), whole=rng.uniform(0, .4, (n, width)), first=rng.uniform(0, .2, (n, width)), length=rng.uniform(.3, .6, (n, width)), note=rng.uniform(1, 2, (n, width)) * rng.uniform(.5, 1, (n, 1))); return out
    def test_numbers(self):
        out = self.made(); r = s.judge(out, CFG); n = 14; lead = lambda c: out[c]["lead"]; mean = lambda v: float(sum(v) / len(v)); base = mean(lead(s.ZERO)); whole = base - mean(lead(s.CLEAN)); M = out["marks"]; self.assertTrue(r["back"]); self.assertAlmostEqual(r["harm"]["mean"], whole)
        def share(got, want): self.assertAlmostEqual(got["share"], want, 9); self.assertLess(got["range"][0], want); self.assertGreater(got["range"][1], want)
        cost = lambda c: (base - mean(lead(c))) / whole; other = mean([cost(s.donor(d)) for d in range(1, 5)]); answers = {"pair": cost("pair"), "mark only": cost("mark only"), "other words": other}; drawn = {k: [cost(f(d)) for d in range(8)] for k, f in s.KINDS.items()}; self.assertEqual(set(r["questions"]), set(answers))
        for k, want in answers.items():
            q = r["questions"][k]; share(q, want); self.assertEqual(q["verdict if valid"], s.enough(q))
            if k == "other words": self.assertEqual(set(q), {"share", "range", "verdict if valid"}); continue
            [share(q["more"][x], want - mean(v)) for x, v in drawn.items()]; self.assertEqual(q["reached"], sum(x >= want for v in drawn.values() for x in v)); self.assertEqual(q["special if valid"], s.special(s.enough(q), [q["more"][x] for x in drawn], [r["controls"][x]["mean"] for x in drawn], q["reached"], k == "mark only"))
        self.assertTrue(0 < r["questions"]["mark only"]["reached"] < 16); share(r["own words more"], cost("pair") - other); self.assertEqual(r["reading if valid"], s.reading(r))
        for x, v in drawn.items(): share(r["controls"][x]["mean"], mean(v)); np.testing.assert_allclose(r["controls"][x]["draws"], v); np.testing.assert_allclose(r["controls"][x]["likeness"], out["likeness"][x][3])
        self.assertEqual(set(r["beside"]), {"pair times 1.5", s.REST, s.WHOLE, "all but the pair", *map(s.donor, range(1, 5))}); [share(x, cost(c)) for c, x in r["beside"].items()]; self.assertEqual(set(r["with the note"]), {"note, pair held", "note, mark taken away"}); [share(x, (mean(lead(c)) - mean(lead(s.CLEAN))) / whole) for c, x in r["with the note"].items()]
        for c, x in r["margins"].items(): [self.assertAlmostEqual(v, mean(out[c][k] - out[s.ZERO][k])) for k, v in x.items()]
        # rank correlations with ranks by counting
        rank = lambda v: [sum(a < b for a in v) + (sum(a == b for a in v) + 1) / 2 for b in v]; rho = lambda a, b: float(np.corrcoef(rank(a), rank(b))[0, 1]); own = [sum(x) for x in M["pair"]]; harm = {d: [lead(s.ZERO)[i] - lead(s.donor(d))[i] for i in range(n)] for d in range(1, 5)}; note = [lead(s.ZERO)[i] - lead(s.CLEAN)[i] for i in range(n)]; long = [mean(x) for x in M["note"]]; ctl = [lead(s.ZERO)[i] - mean([lead(f(d))[i] for f in s.KINDS.values() for d in range(8)]) for i in range(n)]
        want = {"given marks": mean([rho([own[(i + d) % n] for i in range(n)], harm[d]) for d in harm]), "own marks": mean([rho(own, harm[d]) for d in harm]), "harm of the controls, own marks": rho(own, ctl), "harm of the note, own marks": rho(own, note), "harm of the note, length of the note": rho(long, note), "length of the note, own marks": rho(own, long)}; self.assertEqual(set(want), set(r["follows"]))
        for k, v in want.items(): x = r["follows"][k]; self.assertAlmostEqual(x["r"], v, 9, k); self.assertTrue(x["range"][0] < v < x["range"][1], k)
        # the local slopes by one regression with a column for every text and every place of every shift
        rows, y, near, hurt = [], [], [], []
        for d in range(1, 5):
            for i in range(n):
                for k in range(7):
                    g = M["pair"][(i + d) % n]; col = np.zeros(4 * (n + 7)); col[(d - 1) * (n + 7) + i] = col[(d - 1) * (n + 7) + n + k] = 1; rows.append([(g[8 + k] + g[k]) / 2, g[1 + k], *col]); y.append(out[s.ZERO]["by word"][i, k] - out[s.donor(d)]["by word"][i, k]); near.append(max(g[8 + k], g[k], g[1 + k])); hurt.append(y[-1])
        X, y = np.array(rows), np.array(y); b = np.linalg.lstsq(X, y, rcond=None)[0]; x = r["nearby"]; self.assertAlmostEqual(x["slopes"]["asked from"]["mean"], b[0] / 10, 8); self.assertAlmostEqual(x["slopes"]["to copy"]["mean"], b[1] / 10, 8); flat = y - X[:, 2:] @ np.linalg.lstsq(X[:, 2:], y, rcond=None)[0]; self.assertAlmostEqual(x["explained"], 1 - ((y - X @ b) ** 2).sum() / (flat ** 2).sum(), 8)
        for k, f in (("marked", lambda v: v >= .1), ("quiet", lambda v: v < .05)): on = [h for v, h in zip(near, hurt) if f(v)]; self.assertEqual(x[k]["words"], len(on)); self.assertAlmostEqual(x[k]["harm"], mean(on))
        def left(c):   # harm of every word without the means of text and place, by a regression on both
            v = (out[s.ZERO]["by word"] - out[c]["by word"]).ravel(); D = np.array([[*(i == a for a in range(n)), *(k == b for b in range(7))] for i in range(n) for k in range(7)], float); return v - D @ np.linalg.lstsq(D, v, rcond=None)[0]
        like = lambda c: float(np.corrcoef(left(c), left(s.CLEAN))[0, 1]); self.assertEqual(list(r["same words"]), ["pair", "mark only", *s.KINDS])
        for k, v in {"pair": like("pair"), "mark only": like("mark only"), **{k: mean([like(f(d)) for d in range(8)]) for k, f in s.KINDS.items()}}.items(): self.assertAlmostEqual(r["same words"][k], v, 8)
        on = [[v >= .1 for v in q] for q in M["pair"]]; x = r["marks"]; self.assertEqual((x["words"], x["marked"], x["texts"], x["fewest"], x["most"]), (224, sum(map(sum, on)), sum(map(any, on)), min(map(sum, on)), max(map(sum, on)))); total = lambda k, f=float: sum(f(v) for q in M[k] for v in q)
        for k, v in dict(pair_of_whole=total("pair") / total("whole"), first_of_pair=total("first") / total("pair"), pair_along_mark=total("pair", lambda v: v * v) / total("length", lambda v: v * v)).items(): self.assertAlmostEqual(x[k], v, 9, k)
        for c, x in r["attention"].items():
            pairs = [(s.donor(d), str(d)) for d in range(1, 5)] if c == "other words" else [(c, "own")]; names = [f"L{l}.H{h}" for l in range(2, 6) for h in range(4)]; Z = out[s.ZERO]
            first, marks, before = ({h: mean([mean([f(a, b)[i][j] for i in range(n)]) for a, b in pairs]) for j, h in enumerate(names)} for f in (lambda a, b: out[a]["to the first place"] - Z["to the first place"], lambda a, b: out[a]["to marks own"] - Z[f"to marks {b}"], lambda a, b: Z[f"to marks {b}"]))
            self.assertAlmostEqual(x["first"], mean(list(first.values()))); self.assertAlmostEqual(x["marks"], mean(list(marks.values()))); self.assertAlmostEqual(x["marks_before"], mean(list(before.values()))); self.assertEqual((x["heads_up"], x["heads"]), (sum(v > .01 for v in marks.values()), 16)); self.assertEqual(list(x["top"]), sorted(names, key=lambda h: -marks[h])[:5]); [np.testing.assert_allclose(v, [before[h], marks[h], first[h]]) for h, v in x["top"].items()]
        with contextlib.redirect_stdout(io.StringIO()) as f: s.report(r, {"x": 0.}, CFG)
        t = f.getvalue(); g = lambda x: f"{x['share']:.3f} [{x['range'][0]:.3f} {x['range'][1]:.3f}]"
        self.assertIn(f"   other words: {r['questions']['other words']['verdict if valid']} {g(r['questions']['other words'])}\n   the pair at its own words minus the pair at other words {g(r['own words more'])}\n", t); self.assertIn("READING " + "; ".join(r["reading if valid"]), t)
        for k, q in list(r["questions"].items())[:2]: self.assertIn(f"   {k}: {q['verdict if valid']} {g(q)} | is it this direction: {q['special if valid']} | minus other neurons {g(q['more']['other neurons'])} | minus random direction {g(q['more']['random direction'])} | draws that harm as much: {q['reached']}", t)
        for k, q in r["beside"].items(): self.assertIn(f"   {k} {g(q)}", t)
        self.assertIn(f"pair held {g(r['with the note']['note, pair held'])}", t)
    def test_intervals_count_a_drawn_pair_of_texts_as_often_as_both_were_drawn(self):
        rng = np.random.default_rng(1); n = 9; x = [rng.permutation(n).astype(float) for _ in range(2)]; y = [rng.permutation(n).astype(float) for _ in range(2)]; w = s.weights(n, (1, 2)); ix = np.random.default_rng(5).integers(n, size=(s.DRAWS, n)); each = []
        for b in range(s.DRAWS):
            c = [list(ix[b]).count(i) for i in range(n)]; q = []
            for k, d in enumerate((1, 2)): rows = [i for i in range(n) for _ in range(c[i] * c[(i + d) % n])]; q.append(np.corrcoef(x[k][rows], y[k][rows])[0, 1] if len(set(rows)) > 1 else np.nan)
            each.append(np.mean(q))
            if b == 300: break
        with np.errstate(all="ignore"): got = s.follows(x, y, [v[:301] for v in w])
        h = rng.uniform(1, 2, n); c = [rng.normal(1, .3, n) for _ in range(2)]; each2 = []
        for i_ in ix: k_ = [list(i_).count(i) for i in range(n)]; rows = [[c[q][i] for i in range(n) for _ in range(k_[i] * k_[(i + d) % n])] for q, d in enumerate((1, 2))]; each2.append(sum(sum(v) / len(v) for v in rows) / 2 / h[i_].mean() if all(rows) else np.nan)
        big = s.share_given(c, h, w); self.assertAlmostEqual(big["share"], (c[0].mean() + c[1].mean()) / 2 / h.mean()); np.testing.assert_allclose(big["range"], np.percentile([v for v in each2 if v == v], [2.5, 97.5]), rtol=1e-9)
        v = np.array(each); v = v[np.isfinite(v)]; np.testing.assert_allclose(got["range"], np.percentile(v, [2.5, 97.5]), atol=.02)
    def test_equal_numbers_get_the_mean_rank(self): self.assertEqual(s.ranks(np.array([2., 1., 2., 5., 2., 1.])).tolist(), [4, 1.5, 4, 6, 4, 1.5])
    def test_harm_must_be_there(self):
        out = self.made(); n = len(out[s.CLEAN]["lead"]); out[s.ZERO]["lead"] = out[s.CLEAN]["lead"] + 1.5 + 9. * np.where(np.arange(n) % 2, 1, -1); r = s.judge(out, CFG); self.assertGreater(r["harm"]["mean"], 1); self.assertLess(r["harm"]["range"][0], 0); self.assertFalse(r["back"]); self.assertNotIsInstance(r["verdicts"], dict)   # large in the mean, but not apart from zero
        for value, want in ((.97, False), (1.0001, True)): out = self.made(); out[s.ZERO]["lead"] = out[s.CLEAN]["lead"] + value; r = s.judge(out, CFG); self.assertEqual(r["back"], want); self.assertEqual(isinstance(r["verdicts"], dict), want)
        out = self.made(); out["pair"]["lead"][3] = np.nan; self.assertRaises(ValueError, s.judge, out, CFG)
    def test_a_failed_check_hides_the_verdicts(self):
        r = s.judge(self.made(), CFG)
        with contextlib.redirect_stdout(io.StringIO()) as f: s.report(r, {"own pass differs from Batch": 1.}, CFG)
        self.assertIn("NOT VALID", f.getvalue()); self.assertEqual(f.getvalue().count("(nie liczy się)"), 6); self.assertIn("READING (nie liczy się)", f.getvalue()); self.assertNotIn("VERDICTS {", f.getvalue()); self.assertEqual(s.broken({"x": None, "y": float("nan"), "z": 1., "ok": 0.}), ["x", "y", "z"])

class Checks(unittest.TestCase):
    """A fault planted in one place must make the check meant for it fail."""
    def broken(self, run=None, silu=None):
        old = s.run, s.silu; real = s.run
        try:
            if run: s.run = lambda net_, clean, **k: run(real, net_, clean, k)
            if silu: s.silu = silu
            return s.broken(s.measure(net(0), texts(1, 6), CFG, lambda *_: None)[1])
        finally: s.run, s.silu = old
    def nth(self, which, by):
        """Spoil the result of one run of the block: 0 usual run, 1 without the note, 2 the same again, 3 answer and note together, 4... the conditions."""
        count = [-1]
        def f(real, net_, clean, k): count[0] += 1; x = real(net_, clean, **k); return by(x) if count[0] == which else x
        return f
    def test_each(self):
        self.assertEqual(self.broken(), [])
        def words_only(x): x = x.copy(); x[:, 1:] += np.float32(.02) * abs(x[:, 1:]).max(); return x
        def lost(x): x = x.copy(); x[2, -3] = np.nan; return x
        for by in (lambda x: x * np.float32(1.01), words_only, lost):
            for i, name in ((0, "own pass differs from Batch"), (2, "writing the same again changes something")): self.assertIn(name, self.broken(self.nth(i, by)), i)
            if by in (words_only, lost): self.assertEqual({"the answer and the note together give other log odds than the usual run", "the same for one word"} - set(self.broken(self.nth(3, by))), set())   # the length of the last state does not matter for the odds
        self.assertEqual(self.broken(self.nth(9, lost)), ["values that are not finite"])
    def test_the_change_is_the_one_asked_for(self):
        for place, name in ((slice(1, None), "the state did not change as asked"), (slice(0, 1), "the first place changed")):
            def wrong(real, net_, clean, k):
                f = k["blocks"][1]
                def g(y): f(y); y[:, place] *= np.float32(1.002) if count[0] == 7 else 1
                count[0] += 1; return real(net_, clean, **(k | dict(blocks={1: g})))
            count = [-1]; self.assertEqual(self.broken(wrong), [name])
    def test_the_note_is_really_gone(self):
        def half(real, net_, clean, k):
            if "heads" in k: k = k | dict(heads={1: lambda w, a, v: [w[:, h, 1:].__imul__(np.float32(.5)) for h in (2, 3)]})
            return real(net_, clean, **k)
        self.assertIn("the state without the note is not as computed", self.broken(half))
    def test_neurons_add_up(self):
        good, count = s.silu, [0]
        def wrong(x): count[0] += 1; return good(x) + (.003 if count[0] == 1 else 0)
        self.assertEqual(self.broken(silu=wrong), ["two neurons and the others do not add up"])

class Runs(unittest.TestCase):
    def setUp(self): self.old, self.dir = os.getcwd(), tempfile.TemporaryDirectory(); os.chdir(self.dir.name)
    def tearDown(self): os.chdir(self.old); self.dir.cleanup()
    def quiet(self): return contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="utf-8", newline=""))
    def test_trial_raw_judge_and_table(self):
        with self.quiet() as f: s.main(True)
        f.seek(0); said = f.read(); a, raw = (json.loads(Path(p).read_text("utf-8")) for p in ("trial5.json", "raw-trial5.json")); self.assertTrue(a["checks_ok"]); self.assertEqual([a["result"]["verdicts"][q] for q in s.QUESTIONS], [ENOUGH] * 3); self.assertEqual(raw["texts_done"], 48); self.assertFalse(list(Path(".").glob("*.new")))
        with contextlib.redirect_stdout(io.StringIO()) as g: r = s.again("raw-trial5.json")
        self.assertEqual(r["verdicts"], a["result"]["verdicts"]); self.assertEqual(g.getvalue().split("CHECKS", 1)[1], said.split("CHECKS", 1)[1])
        with contextlib.redirect_stdout(io.StringIO()) as g: s.table(s.load("raw-trial5.json")[2])
        t = g.getvalue().split("\n"); v = raw["values"]; self.assertEqual(len(t), 51); self.assertEqual(len(t[0].split(" | ")), 12); row = list(map(float, t[6].split())); lead = lambda c: v[c]["lead"][5]; z_ = lead(s.ZERO); want = [z_, z_ - lead(s.CLEAN), z_ - lead("pair"), z_ - lead("mark only"), *(z_ - lead(s.donor(d)) for d in range(1, 5)), *(z_ - sum(lead(f(d)) for d in range(8)) / 8 for f in s.KINDS.values()), sum(v["marks"]["pair"][5]), sum(v["marks"]["note"][5]) / len(v["marks"]["note"][5])]; np.testing.assert_allclose(row, want, atol=6e-4)
        raw["checks"]["own pass differs from Batch"] = 1; Path("x.json").write_text(json.dumps(raw), "utf-8"); raw["values"]["pair"]["lead"][3] = None; Path("y.json").write_text(json.dumps(raw), "utf-8")
        for p in ("x.json", "y.json"):
            with contextlib.redirect_stdout(io.StringIO()) as g: self.assertEqual(s.again(p)["verdicts"], "nieważne, kontrola nie przeszła")
            self.assertIn("NOT VALID", g.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as g: s.table(*s.load("x.json")[::-2])
        self.assertTrue(g.getvalue().startswith("NOT VALID")); raw["checks"]["own pass differs from Batch"] = 0; raw["texts_done"] = 40; Path("x.json").write_text(json.dumps(raw), "utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as g: s.table(*s.load("x.json")[::-2])
        self.assertTrue(g.getvalue().startswith("STOPPED RUN, texts 40 of 48"))
    def test_a_failed_check_is_saved_as_such(self):
        real = s.measure
        def spoiled(*q): out, chk = real(*q); return out, chk | {"own pass differs from Batch": 1.}
        s.measure = spoiled
        try:
            with self.quiet() as f: s.main(True)
        finally: s.measure = real
        a = json.loads(Path("trial5.json").read_text("utf-8")); self.assertIs(a["checks_ok"], False); self.assertEqual(a["result"]["verdicts"], "nieważne, kontrola nie przeszła"); f.seek(0); self.assertIn("NOT VALID", f.read())
    def test_the_real_run_happens_once(self):
        fetch, z.fetch = z.fetch, lambda *_: self.fail("the model was asked for")
        try:
            for p in ("zagadka5.json", "raw-zagadka5.json"):
                Path(p).write_text("{}", "utf-8")
                with self.assertRaises(SystemExit) as e, self.quiet(): s.main(False)
                self.assertIn("once", str(e.exception)); os.remove(p)
        finally: z.fetch = fetch
    def test_a_stopped_run_gives_no_verdict(self):
        m, w, kept = net(0), texts(1, 48), []
        def stop():
            if kept: raise SystemExit("STOPPED")
        def save(out, chk, done): kept.append(done); Path("raw.json").write_text(json.dumps(z.safe(dict(texts_done=done, checks=chk, config=CFG, words=w.tolist(), values={c: {k: v.tolist() for k, v in x.items()} for c, x in out.items()}))), "utf-8")
        with self.assertRaises(SystemExit): s.measure(m, w, CFG, lambda *_: None, stop, save)
        self.assertEqual(kept, [24])
        with contextlib.redirect_stdout(io.StringIO()): self.assertEqual(s.again("raw.json"), dict(verdicts="bieg przerwany, bez werdyktów"))
    def test_forecast_counts_enough(self):
        m, w, real, count = net(0), texts(1, 6), s.run, [0]
        def counted(*a, **k): count[0] += 1; return real(*a, **k)
        s.run = counted
        try: s.measure(m, w, CFG, lambda *_: None)
        finally: s.run = real
        self.assertEqual(count[0] + 4, s.conditions()); self.assertGreater(s.forecast(m, w, CFG), 0)

if __name__ == "__main__" and sys.argv[1:2] != ["look"]: unittest.main()
