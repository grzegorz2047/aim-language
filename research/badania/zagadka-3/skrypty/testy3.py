"""Known answers for the third trial on synthetic networks. Run in the debugger tree, this folder on PYTHONPATH: python testy3.py"""
import contextlib, io, json, os, sys, tempfile, unittest
from pathlib import Path
import numpy as np
import testy2
from testy2 import synthetic, texts
import zagadka as z, zagadka3 as s
from netdbg.model import parse_piece as P
CFG = dict(block=24, layer=1, pair=(2, 3), hub=0, asked=3, sources=["L0.H2", "L0.H3"], watch=dict(previous=("L0.H0",), after=("L2.H0",)))

def net(seed, kind="true"):
    """'true' and 'direct' are the networks of the second trial. The others have the same base: L0.H0 previous word, L0.H2, H3 mark the first place, L1.H2, H3 read the mark and add the note, L2.H0 copies. What differs:
    'linear' the note is a direct vote for token 0, so the harm grows evenly; 'jump' the note pulls the copying head, sharply, past a different size for every word;
    'apart' two notes in two directions, each pulls its own copying head; 'brake' L1.H0 adds the same note as the pair; 'helper' L1.H0 takes the note away, and less so when the marks are there;
    'trace' L0.H1 carries a trace of token 0 to every word, and L1.H3 takes its note from the words."""
    if kind in ("true", "direct"): return testy2.net(seed, kind)
    c, rng = synthetic.CFG, np.random.default_rng([seed, 6]); w = synthetic._random(rng, .004); n = c.vocab
    b = np.linalg.qr(rng.standard_normal((c.width, c.width)))[0]; word, before = b[:n], b[n:2 * n]; always, isstart, mark, done, done2, trace = b[2 * n:2 * n + 6]
    emb = 2. * word + always; emb[0] += isstart; w["model.embed_tokens.weight"] = emb
    R = lambda l, k, i: w[f"model.layers.{l}.self_attn.{k}.weight"][i * 64:(i + 1) * 64]; O = lambda l, i: w[f"model.layers.{l}.self_attn.o_proj.weight"][:, i * 64:(i + 1) * 64]
    half = 32; fast, slow = np.arange(12), np.arange(12, half); turn = c.theta ** (-fast / half); pair = np.concatenate([slow, slow + half])[:n]; p, p2 = pair[:2]
    R(0, "q_proj", 0)[fast] = 6 * always; R(0, "k_proj", 0)[fast] = 6 * np.cos(turn)[:, None] * always; R(0, "k_proj", 0)[fast + half] = 6 * np.sin(turn)[:, None] * always
    R(0, "v_proj", 0)[:n] = word; O(0, 0)[:, :n] = .4 * before.T
    for h in (2, 3): R(0, "q_proj", h)[fast] = 6 * always; O(0, h)[:, 0] = .4 * mark
    R(0, "k_proj", 1)[fast] = 6 * always; R(0, "v_proj", 1)[0] = isstart
    def reader(h, q, key, value, to, out=0):
        R(1, "q_proj", h)[q] = 4 * always; R(1, "k_proj", h // 2)[q] = key; R(1, "v_proj", h // 2)[out] = value; O(1, h)[:, out] = to
    note = .4 * done
    for h in (2, 3): reader(h, p, 6 * mark, 2 * mark, {"linear": .2 * word[0], "jump": .05 * done, "apart": (.05 * done if h == 2 else .05 * done2)}.get(kind, note))
    if kind == "brake": reader(0, p, 6 * mark, 2 * mark, note)
    if kind == "helper": reader(0, p, 6 * isstart - 1.5 * mark, 2 * isstart, -1. * done)
    if kind == "trace":
        R(0, "q_proj", 1)[p] = 4 * always; R(0, "k_proj", 0)[p] = 6 * isstart; R(0, "v_proj", 0)[63] = isstart; O(0, 1)[:, 63] = .6 * trace
        O(1, 3)[:] = 0; R(1, "q_proj", 3)[:] = 0; reader(3, p2, -6 * isstart, 3 * trace, .4 * done, 1)
    def copier(h):
        R(2, "q_proj", h)[pair[2:]] = 4 * word[2:]; R(2, "k_proj", 0)[pair[2:]] = 4 * before[2:]; R(2, "v_proj", 0)[1:n] = word[1:]; O(2, h)[:, 1:n] = (.4 if kind == "apart" else 1.5) * word[1:].T
    copier(0); R(2, "k_proj", 0)[p] = 2 * isstart
    if kind in ("linear", "apart"): R(1, "q_proj", 1)[:] = 0; R(1, "v_proj", 0)[0] = always; O(1, 1)[:, 0] = 1. * word[0]   # token 0 leads the wrong words from the beginning
    if kind == "jump": R(2, "q_proj", 0)[p] = 60 * (done - .71 * np.linspace(-.5, .1, n)[rng.permutation(n)] @ word)
    elif kind == "apart": copier(1); R(2, "q_proj", 0)[p] = 120 * (done + .14 * always); R(2, "q_proj", 1)[p] = 120 * (done2 + .14 * always)
    elif kind != "linear": R(2, "q_proj", 0)[p] = 2 * (.5 * always + 2 * done)
    return synthetic._model(w, "third " + kind)

def study(m, seed, cfg=CFG, n=48):
    out, chk = s.measure(m, *texts(seed, n), cfg, lambda *_: None); r = s.judge(out, cfg); s.finish(r, chk); return out, chk, r

if __name__ == "__main__" and sys.argv[1:2] == ["look"]:
    for kind in sys.argv[2:] or ("true", "direct", "linear", "jump", "apart", "brake", "helper", "trace"):
        out, chk, r = study(net(0, kind), 7); print("\n" + "#" * 20, kind); s.report(r, chk, CFG)

class Nets(unittest.TestCase):
    def check(self, kind, **want):
        for seed in range(2):
            out, chk, r = study(net(seed, kind), 7 + seed); self.assertEqual(s.broken(chk), [], chk); self.assertTrue(r["back"]["ok"], (kind, r["back"])); self.assertEqual(r["back"]["sources"], 2)
            self.assertEqual({k: r["verdicts"][k] for k in want}, want, (kind, seed))
        return out, r
    def test_true(self):
        out, r = self.check("true", A2="bez skoku", A3="suma", B1="nie niesie", three="wystarczają", B2=s.UNKNOWN, C1="zależy", C2="przez początek"); self.assertGreater(r["C3"]["clean"]["start"], .99)
    def test_note_that_does_not_need_token_0(self): self.check("direct", B1="nie niesie", three="nie wystarczają", C1="tło", C2="nie dotyczy")
    def test_even_harm(self): self.check("linear", A2="bez skoku", A3="suma")
    def test_jump_at_a_different_place_for_every_word(self):
        out, r = self.check("jump", A2="skok"); steps = -np.diff([x["mean"] for x in r["A1"]["curve"].values()]); self.assertLess(steps.max() / steps.sum(), .35)   # the mean curve does not show it
    def test_two_separate_notes(self): self.check("apart", A3="każdy osobno")
    def test_brake(self): self.check("brake", B1="niesie", three="wystarczają", B2="hamulec")
    def test_helper(self): self.check("helper", B1="niesie", three="wystarczają", B2="pomocnik")
    def test_trace_read_from_the_words(self):
        out, r = self.check("trace", C1="zależy", C2="z drugiej ręki"); self.assertLess(r["C3"]["clean"]["start"], .1)
    def test_a_network_without_any_of_it(self):
        out, chk, r = study(synthetic.control(0), 3); self.assertEqual(s.broken(chk), []); self.assertEqual(r["verdicts"], "nie powtórzyło się")
        with contextlib.redirect_stdout(io.StringIO()): s.report(r, chk, CFG)

class Oracle(unittest.TestCase):
    """Every condition and every described number against a separate plain forward pass on a random network with strong weights."""
    def test_conditions(self):
        m = synthetic._model(synthetic._random(np.random.default_rng(3), .12), "r"); words, other, spare = texts(5, 6); cfg = dict(CFG, block=3, hub=0, sources=["L0.H1", "L0.MLP"], watch=dict(previous=("L2.H1",), after=("L2.H0",)))
        out, chk = s.measure(m, words, other, spare, cfg, lambda *_: 0); self.assertEqual(s.broken(chk), []); n = z.Net(m); hd = m.cfg.head
        A = np.concatenate([np.zeros((6, 1), int), words, words], 1); B = A.copy(); B[:, 0] = other; at, tg = z.places(A, 16); seen = set(); O = [m.layers[1].o[:, h * hd:(h + 1) * hd].astype(float) for h in range(4)]
        def slow(ids, edit=None, mlp=None):
            x = m.emb[ids]; log = dict(x=[], a=[], w=[], att=[], mlp=[])
            for l in range(3):
                log["x"].append(x); a, v = n.attention(l, x); w = a @ v; w = edit(l, a, v, w.copy()) if edit else w; j = n.b.join(l, w); x = x + j; y = n.b.mlp(l, x).copy()
                if mlp: mlp(l, y)
                for k, q in zip(("a", "w", "att", "mlp"), (a, w, j, y)): log[k].append(q)
                x = x + y
            return x, log
        spare_w = slow(np.concatenate([np.zeros((len(spare), 1), int), spare, spare], 1))[1]["w"][1]; mean = [spare_w[:, h, 1:].reshape(-1, hd).mean(0) @ O[h].T for h in range(4)]; both = mean[2] + mean[3]
        xA, LA = slow(A); xB, LB = slow(B); Z, W = LA["w"][1], LB["w"][1]; size = lambda w, h, u: ((w[:, h, 1:] @ O[h].T) @ u / (u @ u)).mean(1)
        def near(name, got):
            x, g = got; seen.add(name); q = out[name]; self.assertLess(abs(q["lead"] - n.score(x, at, tg)[0].mean(1)).max(), 3e-5, name); self.assertLess(abs(q["hit"] - n.score(x, at, tg)[1].mean(1)).max(), 1e-9); w = g["w"][1]
            for h in (0, 2, 3): self.assertLess(abs(q[f"size L1.H{h}"] - size(w, h, mean[h])).max(), 1e-4, name)
            self.assertLess(abs(q["size pair"] - size(w, 2, both) - size(w, 3, both)).max(), 1e-4); self.assertLess(abs(q["hub along pair"] - size(w, 0, both)).max(), 1e-4)
            for h, back in ((1, 1), (0, 15)):   # the word before; the place after the first use of the word
                t = np.arange(17, 32); a = g["a"][2][:, h]; self.assertLess(abs(q[f"L2.H{h} on start"] - a[:, t, 0].mean(1)).max() + abs(q[f"L2.H{h} on {'previous' if h else 'after'}"] - a[:, t, t - back].mean(1)).max(), 1e-5); self.assertLess(abs(q[f"L2.H{h} margin"] - np.log(a[:, t, t - back] / a[:, t, 0]).mean(1)).max(), 1e-4, name)
            return got
        def at1(change, first=None):
            def e(l, a, v, w):
                if first: w = first(l, w)
                if l == 1:
                    for h, f in change.items(): w[:, h, 1:] = f(w[:, h])[:, 1:] if callable(f) else f[:, h, 1:]
                return w
            return e
        times = lambda q: lambda w: w * np.float32(q); full = {}
        full[1.] = near("clean", (xA, LA)); near("word | clean", (xB, LB))
        for q in s.DOSES:
            if q != 1: full[q] = near(f"pair times {q}", slow(A, at1({2: times(q), 3: times(q)})))
            self.assertLess(abs(out["clean" if q == 1 else f"pair times {q}"]["by word"] - n.score(full[q][0], at, tg)[0]).max(), 1e-4)
        for a, b in s.CELLS: near(f"L1.H2 times {a}, L1.H3 times {b}", slow(A, at1({2: times(a), 3: times(b)})))
        for l in (1, 2):
            for k in ("att", "mlp"):
                v0, v5, v1 = (full[q][1][k][l][:, 17:32].astype(float) for q in (0., .5, 1.)); self.assertLess(abs(out["bend"][f"L{l}.{k} both"] / ((v5 - v0) * (v1 - v0)).sum((1, 2)) - 1).max(), 2e-3); self.assertLess(abs(out["bend"][f"L{l}.{k} whole"] / ((v1 - v0) ** 2).sum((1, 2)) - 1).max(), 2e-3)
        def head(l, w):
            if l == 0: w[:, 1, 0] = 0
            return w
        where = dict(pair=[2, 3], hub=[0], rest=[1])
        for name, e, f in (("L0.H1", head, None), ("L0.MLP", lambda l, w: w, lambda l, y: y[:, 0].fill(0) if l == 0 else None)):
            g = near(name, slow(A, at1({}, e), f))[1]; near(f"{name} | hub moved", slow(A, at1({0: g["w"][1]})))
            for group in ("pair", "hub", "rest", "pair+hub", "pair+rest", "hub+rest", "pair+hub+rest"): near(f"{name} | {group} held", slow(A, at1({h: Z for q in group.split("+") for h in where[q]}, e), f))
        near("L1.H0 zero", slow(A, at1({0: times(0)}))); near("L1.H0 and pair zero", slow(A, at1({h: times(0) for h in (0, 2, 3)})))
        for h in (2, 3): near(f"L1.H{h} from word", slow(A, at1({h: W})))
        for label, cut in (("start", lambda a, b: np.concatenate([b[:, :1], a[:, 1:]], 1)), ("words", lambda a, b: np.concatenate([a[:, :1], b[:, 1:]], 1))): a, v = n.attention(1, cut(LA["x"][1], LB["x"][1])); near(f"L1.H3 with {label} from word", slow(A, at1({3: a @ v})))
        self.assertEqual(seen | {"note", "bend"}, set(out)); self.assertEqual(len(seen), sum("lead" in x for x in out.values()))
        self.assertLess(abs(out["note"]["weight L1.H2"] - mean[2] @ both / (both @ both)).max(), 1e-6); self.assertLess(abs(out["note"]["weight L1.H2"] + out["note"]["weight L1.H3"] - 1).max(), 1e-9)
        for name, ids, g in (("clean", A, LA), ("word | clean", B, LB)):   # a plain loop over the places that are read
            a, v = n.attention(1, g["x"][1]); got = dict(start=0., own=0., previous=0., earlier=0.)
            for t in range(1, 33):
                for j in range(t + 1): got["start" if j == 0 else "own" if j == t else "previous" if j == t - 1 else "earlier"] += a[:, 3, t, j] * (v[:, 3, j] @ O[3].T @ mean[3] / (mean[3] @ mean[3])) / 32
            for k, q in got.items(): self.assertLess(abs(out[name][f"asked from {k}"] - q).max(), 1e-4, k)

def fake(raw=False, **change):
    """Eleven parts with chosen mean effects and small noise shared by the conditions of a text. Harm of the pair: f(the sum of both notes), or `cells` for another rule."""
    cfg = s.SMOL; rng = np.random.default_rng(1); e = rng.standard_normal(64) * .05; out = {}
    v = dict(f=lambda d: 6 * d, cells=None, by=None, gain=2., hub=0., pair=.8, rest=.1, zero=-1., alone=0., moved=0., grown=0., left=.1, start=1., words=0., weights=(.5, .5), spread={}) | change; f = v["f"]
    def put(c, x, **more): out[c] = dict(lead=-3 + e + x * (1 + e) + v["spread"].get(c, 0) * np.linspace(-1, 1, 64), **{f"size L2.H{h}": 1 + e for h in (0, 3, 8)}, **{"size pair": 1 + e, "hub along pair": 0 * e}) | more
    for d in s.DOSES: put("clean" if d == 1 else f"pair times {d}", f(1) - f(d), **{"by word": (v["by"] or (lambda q: np.full((64, 31), -2. * q * 5)))(d), "L17.H3 margin": e + d})
    for a, b in s.CELLS: put(f"L2.H3 times {a}, L2.H8 times {b}", f(1) - (v["cells"](a, b) if v["cells"] else f(a * v["weights"][0] + b * v["weights"][1])))
    put("word | clean", 3, **{"size L2.H3": .2 + e, "size L2.H8": (1 + e) * v["left"]})
    for c in ("clean", "word | clean"): out[c] |= {f"asked from {q}": e for q in ("start", "own", "previous", "earlier")}
    for n, p in enumerate(cfg["sources"]):
        g = v["gain"](n) if callable(v["gain"]) else v["gain"]; put(p, g); out[p]["size L2.H0"] = 1 + e + v["grown"]; put(f"{p} | hub moved", v["moved"])
        for q in s.SETS: put(f"{p} | {q} held", g * (1 - sum(v[k] for k in q.split("+"))))
    put("L2.H0 zero", v["zero"]); put("L2.H0 and pair zero", f(1) - f(0) + v["alone"])
    for h in (3, 8): put(f"L2.H{h} from word", 1)
    gone = 1 - v["left"]; put("L2.H8 with start from word", 1, **{"size L2.H8": (1 + e) * (1 - gone * v["start"])}); put("L2.H8 with words from word", 1, **{"size L2.H8": (1 + e) * (1 - gone * v["words"])})
    out["note"] = {"weight L2.H3": 0 * e + v["weights"][0], "weight L2.H8": 0 * e + v["weights"][1]}; out["bend"] = {"L2.att both": 0 * e + 1, "L2.att whole": 0 * e + 4}
    return out if raw else s.judge(out, cfg)

def second(out, cfg):
    """The rules written again from the plan, one text at a time where possible, to compare with judge()."""
    import itertools
    T = len(out["clean"]["lead"]); ix = np.random.default_rng(5).integers(T, size=(s.DRAWS, T)); L = lambda c: out[c]["lead"]; up = lambda c, b="clean": L(c) - L(b); H = lambda h: f"L2.H{h}"
    def ci(v): q = np.sort(v[ix].mean(1)); return float(v.mean()), *np.percentile(q, [2.5, 97.5])
    def part(a, b):
        x, y = a[ix].sum(1), b[ix].sum(1); return (a.sum() / b.sum(), *(np.percentile(x / y, [2.5, 97.5]) if y.min() > 0 else (np.nan, np.nan)))
    def better(c, b="clean"): m, lo, _ = ci(up(c, b)); return m >= 1 and lo > 0
    r, U = {}, s.UNKNOWN; cell = lambda a, b: f"L2.H3 times {a}, L2.H8 times {b}"; back = [p for p in cfg["sources"] if better(p)]; r["parts"] = len(back); r["ok"] = better("pair times 0.0") and better(cell(0., 1.)) and better(cell(1., 0.))
    dose = lambda d: "clean" if d == 1 else f"pair times {d}"; w3, w8 = (out["note"][f"weight L2.H{h}"][0] for h in (3, 8)); harm = {d: L(dose(0.)) - L(dose(d)) for d in s.DOSES}
    def at(x): lo = min(int(x * 8), 11); k = x * 8 - lo; return harm[lo / 8] * (1 - k) + harm[(lo + 1) / 8] * k
    say = {"suma": lambda a, b: at(w3 * a + w8 * b), "większy": lambda a, b: at(max(a, b)), "mniejszy": lambda a, b: at(min(a, b)), "tylko pierwsza": lambda a, b: at(a), "tylko druga": lambda a, b: at(b), "każdy osobno": lambda a, b: w3 * at(a) + w8 * at(b), "potrzebne oba": lambda a, b: at(a ** w3 * b ** w8)}
    miss = {k: np.array([g(a, b) - (L(dose(0.)) - L(cell(a, b))) for a, b in s.CELLS]) for k, g in say.items()}; err = {k: np.mean([abs(c.mean()) for c in v]) for k, v in miss.items()}; spread = {k: np.mean([abs(c[ix].mean(1)) for c in v], 0) for k, v in miss.items()}
    means = [h.mean() for h in harm.values()]; span = max(means) - min(means); win = min(err, key=err.get); beats = lambda a, b: np.percentile(spread[a] - spread[b], 97.5) < -1e-6
    r["A3"] = win if err[win] <= .05 * span and all(beats(win, k) for k in err if k != win) else U; r["errors"] = [err[k] / span for k in say]; r["better"] = [k for k in say if k != "suma" and beats(k, "suma")]
    names = ("pair", "hub", "rest"); lost = lambda p, g: up(p) - up(f"{p} | {'+'.join(x for x in names if x in g)} held") if g else 0 * up(p)
    worth = lambda p, g: sum(lost(p, {*o[:o.index(g) + 1]}) - lost(p, {*o[:o.index(g)]}) for o in itertools.permutations(names)) / 6; r["B1"] = r["three"] = r["B2"] = "bez werdyktu, za mało części"
    r["table"] = {p: [part(worth(p, g), up(p)) for g in names] for p in back}; change = lambda m, lo, hi: "up" if m >= .5 and lo > 0 else "down" if m <= -.5 and hi < 0 else ""
    if back: whole = sum(map(up, back)); r["shares"] = [part(sum(worth(p, g) for p in back), whole) for g in names]; h = r["shares"][1]; t = r["held"] = part(sum(lost(p, {"pair", "hub"}) for p in back), whole)
    if len(back) >= 8:
        r["B1"] = "niesie" if h[1] >= .15 else "nie niesie" if h[2] <= .1 else U; r["three"] = "wystarczają" if t[1] >= .7 else "nie wystarczają" if t[2] < .7 else U
        off, put, grown = ci(up("L2.H0 zero")), ci(sum(up(f"{p} | hub moved") for p in back) / len(back)), ci(sum(out[p]["size L2.H0"] - out["clean"]["size L2.H0"] for p in back) / len(back)); alone = ci(up("L2.H0 and pair zero", "pair times 0.0"))
        big = "larger" if grown[0] >= .05 and grown[1] > 0 else "smaller" if grown[0] <= -.05 and grown[2] < 0 else ""; role = U
        if change(*put) == "up": role = "hamulec" if change(*off) == "up" else {"larger": "pomocnik", "smaller": "mieszana"}.get(big, U) if change(*off) == "down" else U
        r["B2"] = role + (", działa tylko razem z dopiskiem pary" if role != U and alone[1] > -.5 and alone[2] < .5 else ""); r["roles"] = off, put, grown, alone
    note = lambda c: out[c]["size L2.H8"]; left = r["left"] = part(note("word | clean"), note("clean")); r["C1"] = "zależy" if left[2] <= .3 else "tło" if left[1] >= .7 and left[2] <= 1.3 else "po części" if left[1] >= .15 and left[2] <= .85 else U
    gone = note("clean") - note("word | clean"); r["C2"] = "nie dotyczy" if r["C1"] == "tło" else U
    if r["C1"] != "tło" and ci(gone)[1] > 0:
        first, later = (part(note("clean") - note(f"L2.H8 with {q} from word"), gone) for q in ("start", "words")); r["halves"] = first, later
        r["C2"] = "przez początek" if first[1] >= .7 and later[2] <= .3 else "z drugiej ręki" if later[1] >= .7 and first[2] <= .3 else "obiema drogami" if first[1] >= .15 and later[1] >= .15 else U
    r["moves"] = [ci(up(c)) for c in ("L2.H3 from word", "L2.H8 from word", "L2.H8 with start from word", "L2.H8 with words from word")]; return r

class Verdicts(unittest.TestCase):
    def test_against_the_rules_written_twice(self):
        """Random tables near every border: all verdicts and all numbers must agree."""
        old = z.DRAWS, s.DRAWS; z.DRAWS = s.DRAWS = 400; seen = {}; flat = lambda x: [x["share"], *x["range"]] if "share" in x else [x["mean"], *x["range"]]
        try:
            for seed in range(250):
                g = np.random.default_rng(seed); u = g.uniform; gains = u(.85, 2.5, 11) if seed % 3 else u(1.3, 2.5, 11); wide = lambda p, hi: u(0, hi) if g.random() < p else 0.; names = [f"{p}{q}" for p in s.SMOL["sources"] for q in ("", " | hub moved", " | hub held", " | pair+hub held")] + ["L2.H0 zero", "L2.H0 and pair zero"]
                bow = lambda d: 6 * d ** 2.5; w = u(.3, .7); mix = u(0, .4) * g.integers(2); shape = [lambda a, b: bow(w * a + (1 - w) * b), lambda a, b: w * bow(a) + (1 - w) * bow(b), lambda a, b: bow(a ** w * b ** (1 - w))]; i, j = g.permutation(3)[:2]
                out = fake(True, f=bow, weights=(w, 1 - w), cells=lambda a, b: (1 - mix) * shape[i](a, b) + mix * shape[j](a, b), gain=lambda n: gains[n], hub=u(.05, .2), pair=u(.45, .75), rest=u(0, .2), zero=u(-1.2, 1.2), alone=u(-.7, .7), moved=u(.2, 1.3), grown=u(-.12, .12), left=u(0, .9) if seed % 4 else u(.6, 1.5), start=u(0, 1), words=u(0, 1),
                           spread={n: wide(.5, 5.) for n in names} | {f"L2.H3 times {a}, L2.H8 times {b}": wide(.3, 6.) for a, b in s.CELLS})
                for c, x in out.items():   # a shift and noise of its own for every condition and every size
                    for k, v in x.items():
                        if k == "lead" and c != "clean": x[k] = v + g.normal(0, .08) + .1 * g.standard_normal(64)
                        if k.startswith("size") or k.startswith("asked"): x[k] = v + g.normal(0, .02) + (.05 if seed % 5 else 1.5) * g.standard_normal(64)
                a, b = s.judge(out, s.SMOL), second(out, s.SMOL); same = lambda p, q: self.assertTrue(np.allclose(p, q, atol=1e-9, equal_nan=True), (seed, p, q))
                mine = dict(A3=a["A3"]["verdict"], B1=a["B1"]["verdict"], three=a["B1"]["three"], B2=a["B2"]["verdict"], C1=a["C1"]["verdict"], C2=a["C2"]["verdict"], ok=a["back"]["ok"]); self.assertEqual(mine, {k: b[k] for k in mine}, seed)
                for k, v in mine.items(): seen.setdefault(k, {}).setdefault(v, 0); seen[k][v] += 1
                same(list(a["A3"]["errors"].values()), b["errors"]); self.assertEqual(a["A3"]["better_than_sum"], b["better"]); self.assertEqual(a["back"]["sources"], b["parts"]); same(flat(a["C1"]["left"]), b["left"])
                for p, rows in b["table"].items(): [same(flat(a["B1"]["parts"][p][q]), x) for q, x in zip(s.GROUPS, rows)]
                if b["parts"]: [same(flat(a["B1"]["shares"][q]), x) for q, x in zip(s.GROUPS, b["shares"])]; same(flat(a["B1"]["pair_and_hub"]), b["held"])
                if "roles" in b: [same(flat(a["B2"][q]), x) for q, x in zip(("without", "moved", "grown", "without_when_pair_is_off"), b["roles"])]
                if "halves" in b: [same(flat(a["C2"][q]), x) for q, x in zip(("start", "words"), b["halves"])]
                [same(flat(x), y) for x, y in zip((a["C1"]["L2.H3 from word"], a["C1"]["L2.H8 from word"], a["C2"]["copying, start"], a["C2"]["copying, words"]), b["moves"])]
                for c in ("clean", "word | clean"): same([a["C3"][c][q] for q in ("start", "own", "previous", "earlier")], [out[c][f"asked from {q}"].mean() for q in ("start", "own", "previous", "earlier")])
        finally: z.DRAWS, s.DRAWS = old
        for k, n in dict(A3=4, B1=4, three=4, B2=5, C1=4, C2=5).items(): self.assertGreaterEqual(len(seen[k]), n, seen)   # every kind of answer came up
    def test_every_rule_of_the_plan(self):
        few = lambda k: lambda n: 2. if n < k else .9; bow = lambda d: 6 * d * d; U = s.UNKNOWN; none = "bez werdyktu, za mało części"
        for change, want in (
            ({}, dict(A3=U, B1="nie niesie", three="wystarczają", B2=U, C1="zależy", C2="przez początek")), (dict(f=lambda d: 1.8 * d), "nie powtórzyło się"), (dict(f=lambda d: -6 * d), "nie powtórzyło się"),
            (dict(f=bow), dict(A3="suma")), *((dict(f=bow, cells=c), dict(A3=name)) for name, c in (("większy", lambda a, b: bow(max(a, b))), ("mniejszy", lambda a, b: bow(min(a, b))), ("każdy osobno", lambda a, b: (bow(a) + bow(b)) / 2), ("potrzebne oba", lambda a, b: bow(a ** .5 * b ** .5)))),
            (dict(f=bow, cells=lambda a, b: bow(a / 2 + b / 2) + (3 if 2 * (a + b) % 2 else -3)), dict(A3=U)), (dict(cells=lambda a, b: 3 * (a + b)), dict(A3=U)),   # straight harm: the sum and "each alone" predict the same
            (dict(gain=few(8)), dict(B1="nie niesie")), (dict(gain=few(7)), dict(B1=none, three=none, B2=none)),
            (dict(hub=.17, pair=.6), dict(B1="niesie", three="wystarczają")), (dict(hub=.12), dict(B1=U)), (dict(hub=.08), dict(B1="nie niesie")), (dict(hub=.05, pair=.6), dict(three="nie wystarczają")), (dict(hub=-.3), dict(B1="nie niesie", three="nie wystarczają")),
            (dict(zero=1, moved=1, grown=-.2, alone=2), dict(B2="hamulec")), (dict(zero=1, moved=1, grown=.2), dict(B2="hamulec, działa tylko razem z dopiskiem pary")), (dict(zero=-1, moved=1, grown=.2, alone=-1), dict(B2="pomocnik")), (dict(zero=-1, moved=1, grown=-.2, alone=-1), dict(B2="mieszana")),
            (dict(zero=-1, moved=1, grown=0, alone=-1), dict(B2=U)), (dict(zero=-1, moved=1, grown=.04, alone=-1), dict(B2=U)), (dict(zero=.4, moved=1, grown=.2), dict(B2=U)), (dict(zero=1, moved=.4), dict(B2=U)), (dict(zero=1, moved=-1), dict(B2=U)),
            (dict(left=.25), dict(C1="zależy")), (dict(left=.32), dict(C1="po części", C2="przez początek")), (dict(left=.72), dict(C1="tło", C2="nie dotyczy")), (dict(left=1.1), dict(C1="tło", C2="nie dotyczy")), (dict(left=1.5), dict(C1=U, C2=U)),
            (dict(start=0., words=1.), dict(C2="z drugiej ręki")), (dict(start=.5, words=.5), dict(C2="obiema drogami")), (dict(start=.9, words=.9), dict(C2="obiema drogami")), (dict(start=.5, words=.1), dict(C2=U)), (dict(start=0, words=0), dict(C2=U))):
            r = fake(**change); got = r["verdicts"]   # "the larger one" contradicts the precondition, so its name is read before that
            self.assertEqual(want, got if isinstance(want, str) else {k: r["A3"]["verdict"] if k == "A3" else got[k] for k in want}, change)
    def test_numbers_next_to_the_verdicts(self):
        """Every described number lands under its own name: two heads of different weight and a bent curve."""
        bow = lambda d: 6 * d * d; r = fake(f=bow, weights=(.3, .7)); a = r["A3"]; self.assertEqual(a["verdict"], "suma"); self.assertAlmostEqual(a["weights"][0], .3); self.assertAlmostEqual(a["weights"][1], .7); self.assertEqual(a["better_than_sum"], [])
        self.assertAlmostEqual(r["A1"]["half"]["share"], .25, 6); self.assertAlmostEqual(r["A1"]["curve"]["1.5"]["mean"], 6 - 13.5, 1); off = r["back"]["off"]
        for k, want in (("L2.H3", 6 - bow(.7)), ("L2.H8", 6 - bow(.3)), ("pair", 6)): self.assertAlmostEqual(off[k]["mean"], want, 1)
        self.assertEqual(r["A4"]["bend"]["L2.att"], dict(at_half=.25, length=2.)); m = r["A4"]["margins"]["L17.H3 margin"]; self.assertAlmostEqual(m["1.5"] - m["0.25"], 1.25, 6)
        self.assertEqual(fake(spread={"pair times 0.0": 99})["verdicts"], "nie powtórzyło się"); self.assertEqual(fake(spread={"L2.H3 times 0.0, L2.H8 times 1.0": 99})["verdicts"], "nie powtórzyło się")
    def test_spread_makes_a_rule_uncertain(self):
        parts = s.SMOL["sources"]; self.assertEqual(fake(hub=.2, spread={f"{p} | hub held": 6 for p in parts})["verdicts"]["B1"], s.UNKNOWN); self.assertEqual(fake(zero=1, moved=1, spread={"L2.H0 zero": 9})["verdicts"]["B2"], s.UNKNOWN)
        self.assertEqual(fake(zero=1, moved=1, spread={"L2.H0 and pair zero": 9})["verdicts"]["B2"], "hamulec")
    def test_shares_of_the_groups(self):
        """All orders by hand, with an effect that needs two groups together."""
        import itertools
        rng = np.random.default_rng(2); lost = {"": 0.} | {q: rng.random() for q in s.SETS}; cfg = s.SMOL; real = s.share; took = []
        out = None; base = np.linspace(-1, 1, 64) * .01
        for g in s.GROUPS:
            plain = np.mean([lost["+".join(x for x in s.GROUPS if x in o[:o.index(g) + 1])] - lost["+".join(x for x in s.GROUPS if x in o[:o.index(g)])] for o in itertools.permutations(s.GROUPS)]); took.append(plain)
        keep = s.judge
        def judge(out, cfg):
            for p in cfg["sources"]:
                for q in s.SETS: out[f"{p} | {q} held"]["lead"] = out[p]["lead"] - 2 * lost[q]
            return keep(out, cfg)
        s.judge = judge
        try: r = fake()
        finally: s.judge = keep
        for g, want in zip(s.GROUPS, took): self.assertLess(abs(r["B1"]["shares"][g]["share"] - want), 2e-3)
        self.assertLess(r["adds up"], 1e-9)

class Curves(unittest.TestCase):
    def test_rising(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            y = rng.standard_normal(9).cumsum(); c = s.rising(y); self.assertTrue((np.diff(c) >= 0).all())
            best = [max(min(y[i:j + 1].mean() for j in range(k, 9)) for i in range(k + 1)) for k in range(9)]; self.assertLess(abs(c - best).max(), 1e-9)   # the max-min formula
    def harm(self, kind, noise=0., n=64, size=12., seed=0):
        rng = np.random.default_rng(seed); d = np.array(s.DOSES); th = rng.uniform(.2, 1.3, (n, 31, 1)); f = dict(even=np.broadcast_to(d / 1.5, (n, 31, 13)), jump=(d > th) * 1., smooth=1 / (1 + np.exp(-(d - th) / .15)))[kind]
        return size * f + noise * rng.standard_normal((n, 31, 13))
    def test_jump(self):
        self.assertEqual(s.jump(self.harm("jump"))["verdict"], "skok"); self.assertEqual(s.jump(self.harm("jump", .8))["verdict"], "skok")
        for k in ("even", "smooth"): self.assertEqual(s.jump(self.harm(k))["verdict"], "bez skoku"); self.assertEqual(s.jump(self.harm(k, .8))["verdict"], "bez skoku")
        r = s.jump(self.harm("jump", size=4.)); self.assertEqual(r["verdict"], "bez werdyktu, za mało słów ze szkodą"); self.assertIsNone(r["median"])
        h = self.harm("even").copy(); h[:33] = self.harm("jump")[:33]; self.assertEqual(s.jump(h)["verdict"], s.UNKNOWN)
    def test_borders_of_the_jump(self):
        def one(p, size=12., some=1.): h = np.full((64, 31, 12), (1 - p) / 11); h[:, :, 5] = p; h = np.concatenate([np.zeros((64, 31, 1)), h.cumsum(2)], 2) * size; h[:, int(31 * some):] *= .1; return s.jump(h)
        for p, want in ((.33, "bez skoku"), (.37, s.UNKNOWN), (.48, s.UNKNOWN), (.52, "skok")): r = one(p); self.assertEqual(r["verdict"], want); self.assertAlmostEqual(r["median"], p); self.assertEqual(r["jumping"], float(p > .5))
        self.assertEqual(one(.52, 5.1)["verdict"], "skok"); self.assertIsNone(one(.52, 4.9)["median"]); self.assertEqual(one(.52, some=.55)["verdict"], "skok"); self.assertIsNone(one(.52, some=.45)["median"])
    def test_borders_of_the_rules(self):
        """The right rule plus an error of known size that no rule explains."""
        D = np.array(s.DOSES); A, B = np.array(s.CELLS).T; f = lambda d: 6 * d * d; sign = np.where(np.arange(12) % 2, 1, -1); span = 13.5; go = lambda x, noise=0.: s.rules(np.tile(f(D), (64, 1)) + 0., np.tile(x, (64, 1)) + noise * np.linspace(-1, 1, 64)[:, None] * sign, [.3, .7])
        true = dict(suma=f(.3 * A + .7 * B), większy=f(np.maximum(A, B)), mniejszy=f(np.minimum(A, B)), **{"tylko pierwsza": f(A), "tylko druga": f(B), "każdy osobno": .3 * f(A) + .7 * f(B), "potrzebne oba": f(A ** .3 * B ** .7)})
        for name, x in true.items():
            r = go(x); self.assertEqual(r["verdict"], name); self.assertLess(r["errors"][name], .005); self.assertEqual(name in r["better_than_sum"], name != "suma")
        self.assertEqual(go(true["suma"] + .045 * span * sign)["verdict"], "suma"); self.assertEqual(go(true["suma"] + .055 * span * sign)["verdict"], s.UNKNOWN); self.assertAlmostEqual(go(true["suma"] + .055 * span * sign)["errors"]["suma"], .055, 2)
        self.assertEqual(go(true["suma"], 60)["verdict"], s.UNKNOWN)
    def test_median_interval_by_a_plain_resampling(self):
        h = self.harm("smooth", 1.5, n=12); r = s.jump(h); ix = np.random.default_rng(5).integers(12, size=(s.DRAWS, 12)); part = [[np.diff(c).max() / (c[-1] - c[0]) for c in map(s.rising, t) ] for t in h]; self.assertGreaterEqual((h[..., -1] - h[..., 0]).min(), 5)
        m = np.percentile([np.median(np.concatenate([part[i] for i in row])) for row in ix[:400]], [2.5, 97.5]); self.assertLess(abs(np.array(r["range"]) - m).max(), .01); self.assertAlmostEqual(r["median"], float(np.median(part)))

class Memory(unittest.TestCase):
    def test_a_block_is_freed_before_the_next_one(self):
        """The first version kept what the layers add for all sizes of the note, and also the last block, so it would have met its own limit in the second block."""
        import tracemalloc
        m = net(0); data = texts(1, 48); every = s.DOSES; s.measure(m, *texts(1, 24), CFG, lambda *_: 0)
        def peak(n, doses):
            s.DOSES = doses; tracemalloc.start()
            try: s.measure(m, data[0][:n], data[1][:n], data[2], CFG, lambda *_: 0); return tracemalloc.get_traced_memory()[1]
            finally: tracemalloc.stop(); s.DOSES = every
        one = peak(24, every); self.assertLess(peak(48, every), 1.1 * one); self.assertLess(one, 1.1 * peak(24, (0., .5, 1., 1.5)))
    def test_cells_made_wrong_are_seen(self):
        import inspect; m = net(0); text = inspect.getsource(s.measure).replace("times({h1: a, h2: b})", "times({h1: a * a, h2: b})"); self.assertIn("a * a", text); space = dict(vars(s)); exec(text, space)
        self.assertIn("equal cells are not on the curve", s.broken(space["measure"](m, *texts(1, 24), CFG, lambda *_: 0)[1]))

class Checks(unittest.TestCase):
    """The checks themselves: all are there, the largest error counts, and a failed check takes the verdicts away."""
    def test_names_and_limits(self):
        out, chk, r = study(net(0), 1, n=24)
        self.assertEqual(set(chk), {"own pass differs from Batch", "first place differs between texts", "keeping the clean write changes something", "equal cells are not on the curve", "the change right after the heads is not linear", "both halves do not give the other write", "parts of the write do not add up", "values that are not finite", "shares of the groups do not add up"})
        self.assertEqual(s.broken({"a": 2e-4, "b": float("nan"), "c": 5e-5, "d": None, "parts of the write do not add up": 5e-4}), ["a", "b", "d"]); self.assertTrue(s.broken({"parts of the write do not add up": 2e-3})); self.assertEqual(s.finish({"adds up": .5}, {}), ["shares of the groups do not add up"])
    def study_with(self, name, wrong, m=None, data=None):
        real = getattr(z.Net, name) if name == "attention" else s.run; setattr(*((z.Net, "attention") if name == "attention" else (s, "run")), wrong(real))
        try: return s.broken(s.measure(m or synthetic.control(0), *(data or texts(3, 48)), CFG, lambda *_: 0)[1])
        finally: setattr(*((z.Net, "attention") if name == "attention" else (s, "run")), real)
    def test_an_error_at_the_words_next_to_a_huge_first_place(self):
        m = synthetic.control(0); data = texts(3, 24); m.emb[0] += 1000; m.emb[data[1]] += 1000
        def wrong(real):
            def f(n, l, x, hide=()): a, v = real(n, l, x, hide); v = v.copy(); v[:, :, 1:] *= 1.03 if l == 2 else 1; return a, v
            return f
        self.assertIn("own pass differs from Batch", self.study_with("attention", wrong, m, data))
    def test_an_error_only_in_the_first_block_or_only_when_heads_are_written(self):
        seen = [0]
        def first(real):
            def f(n, c, **how): seen[0] += 1; x = real(n, c, **how); return x * 1.01 if seen[0] == 1 else x
            return f
        self.assertEqual(self.study_with("run", first), ["own pass differs from Batch"])
        def heads(real):
            def f(n, c, **how): x = real(n, c, **how); return x * 1.01 if "heads" in how and "see" not in how else x
            return f
        self.assertEqual(self.study_with("run", heads), ["keeping the clean write changes something", "equal cells are not on the curve"])
    def test_first_place_and_layer_sums(self):
        data = texts(3, 24); real = z.build
        def wrong(words, head): r = real(words, head); r[3:5, 0] = (r[3:5, 0] + 7) % 40; return r
        s.build = wrong
        try: self.assertIn("first place differs between texts", s.broken(s.measure(synthetic.control(0), *data, CFG, lambda *_: 0)[1]))
        finally: s.build = real
        join = z.Batch.join; z.Batch.join = lambda b, l, w: join(b, l, w) + (1e-2 * join(b, l, w) ** 2 if l == 1 else 0)
        try: self.assertIn("the change right after the heads is not linear", s.broken(s.measure(net(0), *data, CFG, lambda *_: 0)[1]))
        finally: z.Batch.join = join
    def test_numbers_of_the_plan(self):
        c = s.SMOL; self.assertEqual((s.SEED, s.MEAN_SEED, s.TEXTS, s.MEAN_TEXTS, c["layer"], c["pair"], c["hub"], c["asked"], len(set(c["sources"])), c["block"]), (31007, 31008, 64, 32, 2, (3, 8), 0, 8, 11, 32)); self.assertEqual({h for v in c["watch"].values() for h in v}, {"L16.H0", "L17.H3", "L18.H6", "L18.H7"})
        import zagadka2; self.assertEqual(c["sources"], zagadka2.SMOL["sources"]); self.assertEqual(c["watch"], zagadka2.SMOL["watch"]); self.assertEqual(len(s.CELLS), 12); self.assertEqual(s.DOSES[0::12], (0, 1.5))

class Runs(unittest.TestCase):
    """The whole program on the trial network in an empty folder, with a clock that can be moved."""
    def go(self, late=None, judge=None):
        back, clock, count, real, judged = os.getcwd(), s.time, [0], s.run, s.judge; path = [os.path.abspath(x) for x in sys.path]; log = io.StringIO()
        class Clock: time = staticmethod(lambda: clock.time() + (41 * 60 if late and count[0] > late else 0))
        def run(*a, **k): count[0] += 1; return real(*a, **k)
        log.reconfigure = lambda **_: None
        with tempfile.TemporaryDirectory() as d:
            s.time, s.run, sys.path[:] = Clock, run, path; s.judge = judge or judged; os.chdir(d); stopped = None
            try:
                with contextlib.redirect_stdout(log): s.main(True)
            except SystemExit as e: stopped = str(e)
            finally: s.time, s.run, s.judge = clock, real, judged
            try:
                files = {n: json.loads(Path(n).read_bytes()) for n in os.listdir(".")}; raw = files.get("raw-trial3.json")
                with contextlib.redirect_stdout(io.StringIO()): r = s.again("raw-trial3.json") if raw and raw["texts_done"] else None
            finally: os.chdir(back)
        return files, stopped, r, log.getvalue()
    def test_whole(self):
        files, stopped, r, log = self.go(); self.assertIsNone(stopped); self.assertEqual(set(files), {"raw-trial3.json", "trial3.json"}); self.assertEqual(files["trial3.json"]["result"]["verdicts"], r["verdicts"]); self.assertEqual(r["verdicts"]["C2"], "przez początek"); self.assertIn("CHECKS OK", log); self.assertNotIn("NaN", json.dumps(files))
    def test_stopped_in_the_second_block(self):
        files, stopped, r, _ = self.go(late=s.conditions(CFG) + 20); self.assertIn("time limit", stopped); self.assertEqual(files["raw-trial3.json"]["texts_done"], 24); self.assertEqual(r["A3"]["verdict"], "suma"); self.assertEqual(r["verdicts"], "bieg przerwany, opis bez werdyktów"); self.assertNotIn("trial3.json", files)
    def test_stopped_in_the_first_block(self):
        files, stopped, r, _ = self.go(late=40); self.assertIn("time limit", stopped); self.assertEqual(files["raw-trial3.json"]["texts_done"], 0); self.assertIn("pair times 0.0", files["raw-trial3.json"]["values"])
    def test_a_judge_that_fails_keeps_the_numbers(self):
        def no(*_): raise ValueError("x")
        files, stopped, _, log = self.go(judge=no); self.assertFalse(files["trial3.json"]["checks_ok"]); self.assertIn("NOT VALID", log)
    def test_a_failed_check_takes_the_verdicts_away(self):
        real, s.LIMITS = s.LIMITS, dict(s.LIMITS, **{"own pass differs from Batch": -1.})
        try: files, stopped, _, log = self.go()
        finally: s.LIMITS = real
        self.assertEqual(files["trial3.json"]["result"]["verdicts"], "nieważne, kontrola nie przeszła"); self.assertFalse(files["trial3.json"]["checks_ok"]); self.assertIn("NOT VALID", log); self.assertIn("VERDICTS NOT VALID", log); self.assertIn("(nie liczy się) suma", log)
        with tempfile.TemporaryDirectory() as d:   # the same for a raw file that is judged later
            p = Path(d) / "raw.json"; raw = files["raw-trial3.json"]; raw["checks"]["own pass differs from Batch"] = None; p.write_text(json.dumps(raw), "utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as text: self.assertEqual(s.again(p)["verdicts"], "nieważne, kontrola nie przeszła")
            self.assertIn("VERDICTS NOT VALID", text.getvalue())
    def test_the_real_run_takes_the_texts_of_the_plan(self):
        """The first steps of the real run with everything that needs the model replaced."""
        class Stop(Exception): pass
        asked, kept = [], (z.fetch, z.Model, z.causes.identify, z.texts, s.forecast, sys.stdout)
        def forecast(m, words, cfg): asked.append((words, cfg)); raise Stop
        class Out(io.StringIO): reconfigure = lambda self, **_: None
        z.fetch, z.Model, z.causes.identify, z.texts, s.forecast, sys.stdout = lambda _: "folder", type("M", (), dict(load=staticmethod(lambda f: f))), lambda m, f: m, lambda m, seed, n: (asked.append((seed, n)), (np.full((n, 2), seed), np.zeros(n)))[1], forecast, Out()
        try: self.assertRaises(Stop, s.main, False)
        finally: z.fetch, z.Model, z.causes.identify, z.texts, s.forecast, sys.stdout = kept
        self.assertEqual(asked[:2], [(31007, 64), (31008, 32)]); self.assertTrue((asked[2][0] == 31007).all()); self.assertIs(asked[2][1], s.SMOL)
    def test_too_slow(self):
        real, s.forecast = s.forecast, lambda *_: 36 * 60
        try: files, stopped, _, _ = self.go()
        finally: s.forecast = real
        self.assertIn("too slow", stopped); self.assertEqual(files, {})
    def test_forecast_covers_every_run(self):
        """Clock: one second per layer passed and one per score."""
        now, clock, run, score, count = [0.], s.time, s.run, z.Net.score, [0]
        class Clock: time = staticmethod(lambda: now[0])
        def slow_run(*a, **k): now[0] += 3; count[0] += 1; return run(*a, **k)
        def slow_score(*a): now[0] += 1; return score(*a)
        s.time, s.run, z.Net.score = Clock, slow_run, slow_score
        try: need = s.forecast(net(0), texts(1, 48)[0], CFG); self.assertEqual(need, 4 * s.conditions(CFG) * 2); count[0] = 0; study(net(0), 1)
        finally: s.time, s.run, z.Net.score = clock, run, score
        self.assertLessEqual(count[0] + 2 * 3, 2 * s.conditions(CFG)); self.assertEqual(s.conditions(s.SMOL), 139)
    def test_wrong_numbers_are_seen(self):
        m = net(0); m.layers[2].down[:] = np.nan
        with np.errstate(all="ignore"): out, chk = s.measure(m, *texts(1, 24), CFG, lambda *_: 0)
        self.assertIn("values that are not finite", s.broken(chk)); self.assertRaises(ValueError, s.judge, out, CFG)
        m = synthetic.control(0); real = z.Net.attention
        def wrong(n, l, x, hide=()):
            a, v = real(n, l, x, hide); return a, (v * 1.03 if l == 1 else v)
        z.Net.attention = wrong
        try: chk = s.measure(m, *texts(3, 24), CFG, lambda *_: 0)[1]
        finally: z.Net.attention = real
        self.assertTrue({"own pass differs from Batch", "parts of the write do not add up", "both halves do not give the other write"} <= set(s.broken(chk)))

if __name__ == "__main__" and sys.argv[1:2] != ["look"]: unittest.main()
