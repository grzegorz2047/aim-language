"""Why does zeroing early parts improve copying? Plan: PLAN.md. Needs the debugger at 6f23b2c (batch, causes, model)."""
import hashlib, json, math, os, platform, re, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "research/debugger")
from netdbg import causes
from netdbg.batch import Batch, multiply
from netdbg.model import Model, Piece, fetch, parse_piece, rope, rotate, scale, softmax

SEED, TEXTS, DRAWS, EXACT, SHAKES = 31004, 64, 4000, 1e-4, range(1, 9)
SMOL = dict(early=3, block=32, norms=(3, 10, 16, 29), extra="L1.H1", control="L18.H8",
            brakes="L0.H1 L0.H2 L0.H3 L0.H6 L0.H8 L1.H0 L1.H2 L1.H6 L1.H7 L1.MLP L2.H3 L2.H8".split(),
            copy=("L16.H0", "L17.H3", "L18.H6", "L18.H7"), watch=dict(previous=("L16.H0", "L17.H8"), after=("L17.H3", "L18.H6", "L18.H7")))

class Net:
    def __init__(self, m):
        self.m, self.b, self.c = m, Batch(m), m.cfg

    def attention(self, l, x, hide=()):
        """Batch.attention in two steps: patterns and values. hide: heads that may not look at the first place (except from it)."""
        L, c = self.m.layers[l], self.c; n, T, _ = x.shape
        y = x * scale(x, c.eps)[..., None] * L.n1
        q, k, v = (multiply(y, w).reshape(n, T, count, c.head).transpose(0, 2, 1, 3) for w, count in ((L.q, c.heads), (L.k, c.groups), (L.v, c.groups)))
        cos, sin = rope(c, T)
        s = np.matmul(rotate(q, cos, sin), rotate(k, cos, sin)[:, self.b.groups].swapaxes(-1, -2)) / np.float32(np.sqrt(c.head))
        s[..., ~np.tri(T, dtype=bool)] = -np.inf
        for h in hide: s[:, h, 1:, 0] = -np.inf
        return softmax(s), v[:, self.b.groups]

    def run(self, clean, off=(), hold=None, hide=(), push=None, see=None):
        """off: Piece -> array written in its place. push: Piece -> vector added to the first place together with its write. hold: Piece -> fixed attention pattern. hide: heads blind to the first place."""
        off, hold, push = dict(off), dict(hold or {}), dict(push or {})
        first = min([p.layer for p in [*off, *hold, *hide, *push]], default=0 if see else self.c.layers)
        x = clean.resid[first] if first < self.c.layers else clean.last
        for l in range(first, self.c.layers):
            a, v = self.attention(l, x, [p.index for p in hide if p.layer == l])
            for p, pattern in hold.items():
                if p.layer == l: a[:, p.index] = pattern
            if see: see(l, x, a)
            z = np.matmul(a, v)
            for p, w in off.items():
                if p.kind == "H" and p.layer == l: z[:, p.index] = w
            x = x + self.b.join(l, z)
            for p, d in push.items():
                if p.kind == "H" and p.layer == l: x[:, 0] += d
            x = x + (off[Piece("MLP", l)] if Piece("MLP", l) in off else self.b.mlp(l, x))
            if Piece("MLP", l) in push: x[:, 0] += push[Piece("MLP", l)]
        return x

    def score(self, x, at, target):
        """Log odds of the right word and whether it is the top one, [texts, places]."""
        y = x[np.arange(len(x))[:, None], at]; n, k, d = y.shape; y = y.reshape(-1, d)
        logits = np.matmul(y * scale(y, self.c.eps)[:, None] * self.m.norm, self.m.emb.T).astype(np.float64)
        row = np.arange(len(y)); right = logits[row, target.ravel()]; logits[row, target.ravel()] = -np.inf; top = logits.max(-1)
        lead = right - top - np.log(np.exp(logits - top[:, None]).sum(-1))
        return lead.reshape(n, k), (right > top).reshape(n, k)

def own(clean, p):
    return clean.mlp[p.layer] if p.kind == "MLP" else clean.z[p.layer][:, p.index]

def size(m, p, w):
    """Length of what the part adds to the state when its inner output is w."""
    return float(np.linalg.norm(w if p.kind == "MLP" else np.matmul(m.layers[p.layer].o[:, p.index * m.cfg.head:(p.index + 1) * m.cfg.head], w)))

def shake(m, p, w, draw):
    """A random direction in the whole state, exactly as long as the write w that zeroing removes."""
    g = np.random.default_rng([SEED, p.layer, 99 if p.kind == "MLP" else p.index, draw]).standard_normal(m.cfg.width)
    return (g * (size(m, p, w) / np.linalg.norm(g))).astype(np.float32)

def build(words, head):
    return np.concatenate([head, words, words], 1)

def places(rows, half):
    """Words 2..half of the repeat: where they are predicted and what they are."""
    at = np.arange(rows.shape[1] - half, rows.shape[1] - 1)
    return np.tile(at, (len(rows), 1)), rows[:, at + 1]

def measure(m, words, other, sentences, cfg, tell=print, stop=lambda: None, save=lambda *_: None):
    """Every condition on every text. Returns {condition: {measure: one value per text}} and checks."""
    net, P, half = Net(m), (lambda s: parse_piece(s, m.cfg)), words.shape[1]
    parts = [str(p) for l in range(cfg["early"]) for p in (*(Piece("H", l, h) for h in range(m.cfg.heads)), Piece("MLP", l))]
    copy, out, chk, geo = [P(p) for p in cfg["copy"]], {}, {}, {}
    means = causes.Causes(m).means("ciagi", 2 * half + 1)[0]
    keep = lambda name, which, **v: [out.setdefault(name, {}).setdefault(k, np.full(n_all, np.nan)).__setitem__(which, x) for k, x in v.items()]
    worst = lambda name, v: chk.__setitem__(name, float(np.maximum(chk.get(name, 0.), v)))   # np.maximum keeps nan

    def put(name, which, x, at, target):
        lead, hit = net.score(x, at, target)
        keep(name, which, lead=lead.mean(1), lead_from_3=lead[:, 1:].mean(1), loss=np.logaddexp(0, -lead).mean(1), hit=hit.mean(1))
    n_all = len(words)
    heads = {"0": np.zeros((n_all, 1), int), "word": other[:, None], "none": np.zeros((n_all, 0), int), "1": np.ones((n_all, 1), int)}
    for k in range(0, n_all, cfg["block"]):
        which = np.arange(k, min(k + cfg["block"], n_all))
        for start, head in heads.items():
            rows = build(words, head)[which]; at, target = places(rows, half); clean = net.b.clean(rows)
            assert np.array_equal(target, words[which][:, 1:])
            put(f"start {start} | clean", which, clean.last, at, target)
            if start != "0":
                for p in map(P, cfg["brakes"]):
                    stop(); put(f"start {start} | {p} zero", which, net.run(clean, {p: np.zeros_like(own(clean, p))}), at, target)
                tell(f"texts {which[-1] + 1}/{n_all}, start {start}"); continue
            held = {}; late = lambda x: x[np.arange(len(x))[:, None], at]
            apart = lambda x: max(abs(x - clean.last).max() / abs(clean.last).max(), abs(late(x) - late(clean.last)).max() / abs(late(clean.last)).max())

            def watcher(name, store=None):
                def see(l, x, a):
                    if l in cfg["norms"]: keep(name, which, **{f"norm0 L{l}": np.linalg.norm(x[:, 0], axis=-1)})
                    if l == cfg["early"] and k == 0: geo[name] = x[0, 0].astype(np.float64)
                    row, q = np.arange(len(x))[:, None], at
                    for kind, back in (("previous", q - 1), ("after", q - half + 1)):
                        for h in map(P, cfg["watch"][kind]):
                            if h.layer == l: keep(name, which, **{f"{h} on start": a[row, h.index, q, 0].mean(1), f"{h} on {kind}": a[row, h.index, q, back].mean(1)})
                    if store is not None:
                        for h in copy:
                            if h.layer == l: store[h] = a[:, h.index].copy()
                return see
            x = net.run(clean, see=watcher("start 0 | clean", held)); worst("own pass differs from Batch", apart(x))
            worst("hold clean patterns", apart(net.run(clean, hold=held)))
            worst("first place differs between texts", max(abs(r[:, 0] - r[:1, 0]).max() / abs(r[:, 0]).max() for r in clean.resid))
            for name in parts:
                p = P(name); w = own(clean, p); first, rest = w.copy(), w.copy(); first[:, 0] = 0; rest[:, 1:] = 0
                if k == 0: worst("return own write", apart(net.run(clean, {p: w})))
                worst("mean moves the first place", abs(means[p][0] - w[:, 0]).max() / max(abs(w[:, 0]).max(), abs(w).max() / 100, 1e-30))
                for label, v in (("zero", np.zeros_like(w)), ("first", first), ("rest", rest), ("mean", np.broadcast_to(means[p], w.shape))):
                    stop(); c = f"{name} {label}"; put(c, which, net.run(clean, {p: v}, see=watcher(c)), at, target)
                if name in cfg["brakes"]:
                    for draw in SHAKES:
                        stop(); d = shake(m, p, w[0, 0], draw); c = f"{name} random {draw}"; put(c, which, net.run(clean, push={p: d}, see=watcher(c)), at, target)
                        worst("size of the random change", abs(np.linalg.norm(d) / size(m, p, w[0, 0]) - 1))
                    stop(); v = w.copy(); v[:, 0] *= 2; c = f"{name} double"; put(c, which, net.run(clean, {p: v}, see=watcher(c)), at, target)
                    stop(); put(f"{name} first, patterns held", which, net.run(clean, {p: first}, hold=held), at, target)
                tell(f"texts {which[-1] + 1}/{n_all}, {name}")
            put("copy heads blind to start", which, net.run(clean, hide=copy), at, target)
            put("control blind to start", which, net.run(clean, hide=[P(cfg["control"])]), at, target)
        save(out, {}, chk, int(which[-1]) + 1)
    plain = {}   # Ordinary sentences: every next word from the second place on.
    if sentences:
        T = max(map(len, sentences)) + 1; rows = np.zeros((len(sentences), T), int); real = np.zeros_like(rows, bool)
        for n, s in enumerate(sentences): rows[n, 1:len(s) + 1] = s; real[n, 1:len(s)] = True   # places that predict a real next word
        clean = net.b.clean(rows); at = np.tile(np.arange(T - 1), (len(rows), 1)); real = real[:, :-1]
        cost = lambda x: (np.logaddexp(0, -net.score(x, at, rows[:, 1:])[0]) * real).sum(1) / real.sum(1)
        plain["clean"] = cost(clean.last)
        for name in parts:
            stop(); p = P(name); plain[name] = cost(net.run(clean, {p: np.zeros_like(own(clean, p))}))
        tell("sentences")
    worst("values that are not finite", sum(int((~np.isfinite(v)).sum()) for x in (*out.values(), plain) for v in x.values())); save(out, plain, chk, n_all)
    return out, plain, chk, geo, parts

def safe(x):
    """The same data with None for numbers JSON cannot hold."""
    if isinstance(x, dict): return {k: safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [safe(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x

def broken(chk):
    return [k for k, v in chk.items() if not v <= EXACT]

def forecast(m, words, sentences, cfg):
    """Seconds the whole run should take, from one real pass and score of the first block."""
    net = Net(m); rows = build(words, np.zeros((len(words), 1), int))[:cfg["block"]]; at, target = places(rows, words.shape[1]); clean = net.b.clean(rows)
    t = time.time(); net.score(net.run(clean), at, target); t = time.time() - t; parts, b = cfg["early"] * (m.cfg.heads + 1), len(cfg["brakes"])
    return t * (math.ceil(len(words) / cfg["block"]) * (4 * parts + (len(SHAKES) + 2) * b + 3 * b + 10) + parts + len(sentences))

def interval(f, *v):
    """95% interval of f over paired resampling of texts."""
    ix = np.random.default_rng(5).integers(len(v[0]), size=(DRAWS, len(v[0])))
    return [float(x) for x in np.percentile(f(*(x[ix].mean(1) for x in v)), [2.5, 97.5])]

def stat(x):
    return dict(mean=float(x.mean()), range=interval(lambda a: a, x), texts_up=int((x > 0).sum()))

def name(total, first, rest):
    """Order of the rules as in the plan. Inputs: improvement per text."""
    t = stat(total)
    if t["mean"] < 1 or t["range"][0] <= 0: return "nie powtórzył się", None
    with np.errstate(all="ignore"):   # A resample with no total improvement gives no share, so the name is then "niepewne".
        ratio = lambda a, b: np.where(b.min() > 0, a / b, np.inf * np.sign(np.arange(len(b)) % 2 - .5))
        s, r = ({"share": float(x.mean() / total.mean()), "range": interval(ratio, x, total)} for x in (first, rest))
    a, b = s["share"], r["share"]
    if not max(x["range"][1] - x["range"][0] for x in (s, r)) / 2 <= .2: n = "niepewne"
    elif a >= .7 and b >= .7: n = "wystarcza każda z dwóch grup"
    elif a >= .7 and b <= .3: n = "przez początek" + (", reszta przeciwnie" if b < -.3 else "")
    elif b >= .7 and a <= .3: n = "przez dalsze słowa" + (", początek przeciwnie" if a < -.3 else "")
    elif min(a, b) < -.3: n = "przeciwne skutki"
    elif a <= .3 and b <= .3: n = "tylko razem"
    else: n = "po części tu i tu"
    return n, dict(first=s, rest=r, both_only=dict(share=1 - a - b, range=interval(lambda t, x, y: ratio(t - x - y, t), total, first, rest)))

def judge(out, plain, geo, parts, cfg):
    lead = lambda c, key="lead": out[c][key]
    gain = lambda c, start="0", key="lead": lead(c, key) - lead(f"start {start} | clean", key)
    r = dict(clean={k: {q: float(v.mean()) for q, v in out[k].items()} for k in out if k.endswith("| clean")}, parts={}, brakes={})
    for p in parts:
        r["parts"][p] = {k: stat(gain(f"{p} {k}")) for k in ("zero", "first", "rest", "mean")}
    for p in cfg["brakes"]:
        n, shares = name(*(gain(f"{p} {k}") for k in ("zero", "first", "rest"))); f = gain(f"{p} first")
        rnd = np.stack([gain(f"{p} random {d}") for d in SHAKES]); each = rnd.mean(1); g = np.random.default_rng(6)   # texts and directions are both resampled
        low, high = np.percentile([rnd[np.ix_(g.integers(len(rnd), size=len(rnd)), g.integers(len(f), size=len(f)))].mean() for _ in range(DRAWS)], [2.5, 97.5])
        helps = stat(f)["range"][0] > 0
        kind = "nieswoisty" if helps and low > 0 and each.mean() >= f.mean() / 2 else "swoisty" if helps and each.max() < f.mean() and each.mean() < f.mean() / 2 else "niepewne"
        r["brakes"][p] = dict(name=n, shares=shares, random=dict(mean=float(each.mean()), range=[float(low), float(high)]), random_each=np.round(each, 3).tolist(), double=stat(gain(f"{p} double")),
                              kind=kind, held=stat(gain(f"{p} first, patterns held")))
    B = r["brakes"]; done = [p for p in B if B[p]["name"] != "nie powtórzył się"]; n = len(done)
    enough = n >= 8 * len(B) / 12
    a = [p for p in done if B[p]["name"].startswith("przez początek")]
    b = [p for p in done if B[p]["name"].startswith("przez dalsze słowa") and abs(r["parts"][p]["mean"]["mean"]) <= .3]
    r["place"] = dict(replicated=n, start=len(a), later=len(b), verdict="za mało powtórzonych" if not enough else
                      "A: przez początek" if len(a) >= .8 * n else "B: stały dopisek" if len(b) >= .8 * n else "mieszany")
    u, w = (sum(x["kind"] == k for x in B.values()) for k in ("nieswoisty", "swoisty")); r["C"] = dict(unspecific=u, specific=w, verdict="nieswoiście" if u >= 8 * len(B) / 12 else "swoiście" if w >= 8 * len(B) / 12 else "nierozstrzygnięte")
    strong = [p for p in B if gain(f"{p} first").mean() >= 1]
    if strong:
        f, h = (sum(gain(f"{p} {k}") for p in strong) for k in ("first", "first, patterns held")); ci = interval(lambda x, y: np.where(x.min() > 0, 1 - y / x, np.inf * np.sign(np.arange(len(x)) % 2 - .5)), f, h)
        r["attention"] = dict(brakes=strong, removed=float(1 - h.mean() / f.mean()), range=ci,
                              verdict="przez uwagę tych głowic" if ci[0] >= .5 else "nie przez nią" if ci[1] <= .25 else "częściowo albo niepewne")
    else: r["attention"] = dict(brakes=[], verdict="nie ma czego sprawdzać")
    r["blind"] = {k: stat(gain(f"{k} blind to start")) for k in ("copy heads", "control")}
    d = {s: stat(lead(f"start {s} | clean", "lead_from_3") - lead("start 0 | clean", "lead_from_3")) for s in ("word", "none", "1")}
    guilty = all(d[s]["mean"] >= 1 and d[s]["range"][0] > .5 for s in ("word", "none")); innocent = all(-.5 < d[s]["range"][0] and d[s]["range"][1] < .5 for s in ("word", "none"))
    helpful = all(d[s]["mean"] <= -1 and d[s]["range"][1] < -.5 for s in ("word", "none"))
    r["D"] = dict(better=d, verdict="winny token 0" if guilty else "niewinny" if innocent else "token 0 pomaga" if helpful else "nierozstrzygnięte",
                  brakes={p: {s: float(gain(f"{p} zero" if s == "0" else f"start {s} | {p} zero", s, "lead_from_3").mean()) for s in ("0", "word", "none", "1")} for p in B})
    if plain:
        harm = {p: plain[p] - plain["clean"] for p in parts}; heads = [p for p in parts if ".H" in p and p != cfg["extra"]]
        x = np.mean([harm[p] for p in heads if p in B], 0) - np.mean([harm[p] for p in heads if p not in B], 0); s = stat(x)
        r["E"] = dict(clean_loss=float(plain["clean"].mean()), harm={p: stat(v) for p, v in harm.items()}, brakes_minus_others=s, verdict="poparte wstępnie" if s["range"][0] > 0 else "otwarte")
    v = {p: geo[f"{p} first"] - geo["start 0 | clean"] for p in cfg["brakes"] if f"{p} first" in geo}; names = list(v)
    M = np.stack([x / max(np.linalg.norm(x), 1e-30) for x in v.values()]); r["likeness"] = dict(brakes=names, cosine=np.round(np.matmul(M, M.T), 3).tolist(),
        change={p: float(np.linalg.norm(x) / np.linalg.norm(geo["start 0 | clean"])) for p, x in v.items()})
    return r

def report(r, out, chk, parts, cfg):
    f = lambda s: f"{s['mean']:+.3f} [{s['range'][0]:+.3f} {s['range'][1]:+.3f}]"
    bad = broken(chk)
    print("\nCHECKS", "FAILED " + str(bad) if bad else "OK", *(f"{k}: {v:.1e};" for k, v in chk.items())); print("\nCLEAN")
    for k, v in r["clean"].items(): print("  ", k, *(f"{q}={x:.3f}" for q, x in v.items()))
    print("\nPARTS, improvement in log odds: zero | first | rest | mean")
    for p in parts: print("  ", p, "*" if p in cfg["brakes"] else " ", " | ".join(f(r["parts"][p][k]) for k in ("zero", "first", "rest", "mean")))
    print("\nBRAKES")
    for p, x in r["brakes"].items():
        s = x["shares"]; t = "" if s is None else " ".join(f"{'both only' if k == 'both_only' else k}={v['share']:.3f} [{v['range'][0]:.3f} {v['range'][1]:.3f}]" for k, v in s.items())
        print("  ", p, "|", x["name"], "|", t, "| random", f(x["random"]), x["random_each"], "| double", f(x["double"]), "| held", f(x["held"]), "|", x["kind"])
    print("\nWATCH, change against clean")
    keys = [k for k in out["start 0 | clean"] if "norm0" in k or " on " in k]
    for p in cfg["brakes"]:
        for label in ("first", "rest", "random 1", "random 2", "double"):
            print("  ", p, label, *(f"{k}={float((out[f'{p} {label}'][k] - out['start 0 | clean'][k]).mean()):+.3f};" for k in keys if k in out[f"{p} {label}"] and (label == "first" or "norm0" in k or cfg["copy"][-2 if len(cfg["copy"]) > 1 else 0] in k)))
    for p in cfg["brakes"]: print("  ", p, *(f"{k}: nats {float((v['loss'] - out['start 0 | clean']['loss']).mean()):+.3f} hits {float((v['hit'] - out['start 0 | clean']['hit']).mean()):+.3f};" for k in ("zero", "first", "rest", "mean") for v in [out[f"{p} {k}"]]))
    print("\nVERDICTS" + (" NOT VALID, a check failed" if bad else ""))
    for k in ("place", "C", "attention"): print("  ", k, json.dumps(r[k], ensure_ascii=False))
    print("   blind", *(f"{k} {f(v)};" for k, v in r["blind"].items()))
    print("   D", r["D"]["verdict"], *(f"start {k}: {f(v)};" for k, v in r["D"]["better"].items()))
    for p, v in r["D"]["brakes"].items(): print("     ", p, *(f"start {k}: {x:+.3f};" for k, x in v.items()))
    if "E" in r:
        print("   E", r["E"]["verdict"], "clean loss", round(r["E"]["clean_loss"], 3), "brakes minus others", f(r["E"]["brakes_minus_others"]))
        print("     ", *(f"{p} {v['mean']:+.3f};" for p, v in r["E"]["harm"].items()))
    print("   likeness", *(f"\n      {p} change {r['likeness']['change'][p]:.3f} {row}" for p, row in zip(r["likeness"]["brakes"], r["likeness"]["cosine"])))

def texts(m, seed, n):
    """Repeated words as in causes.repeated, and one more word per text that the text does not use."""
    rows = causes.repeated(m, seed, n); half = (rows.shape[1] - 1) // 2; words, vocab = rows[:, 1:half + 1], m.tokenizer.get_vocab()
    assert np.array_equal(words, rows[:, half + 1:])
    pool = np.array(sorted(i for w, i in vocab.items() if re.fullmatch("Ġ[a-z]{3,}", w)) or sorted(vocab.values())); rng = np.random.default_rng([seed, 1])
    return words, np.array([rng.choice(np.setdiff1d(pool, [*w, 0, 1])) for w in words])

def main(trial):
    began, last = time.time(), [0.]
    def stop():
        if time.time() - began > 90 * 60: raise SystemExit("STOPPED: time limit")
        if Path("/proc/self/statm").exists() and int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") > 6_000_000_000: raise SystemExit("STOPPED: memory limit")
    def tell(t):
        if time.time() - last[0] > 60: last[0] = time.time(); print(round(last[0] - began), "s", t, flush=True)
    if trial:
        from netdbg import synthetic
        m = synthetic.control(0); L = m.cfg.layers - 1; cfg = dict(early=1, block=16, norms=(1,), extra="L0.H1", control=f"L{L}.H0", brakes=["L0.H0", "L0.MLP"], copy=(f"L{L}.H1",),
            watch=dict(previous=(f"L{L}.H0",), after=(f"L{L}.H1",)))
        words, other = texts(m, SEED, 32); sentences = [m.encode(synthetic.SENTENCE)] * 2
    else:
        folder = fetch(None); m = causes.identify(Model.load(folder), folder); cfg = SMOL
        words, other = texts(m, SEED, TEXTS); sentences = [m.encode(t) for t in causes.REFERENCE]
    name = "trial.json" if trial else "zagadka.json"; raw = Path("raw-" + name)
    values = lambda out, plain: dict(values={c: {k: np.round(v, 6).tolist() for k, v in x.items()} for c, x in out.items()}, sentences={k: np.round(v, 6).tolist() for k, v in plain.items()})
    def save(out, plain, chk, done):
        raw.write_text(json.dumps(safe(dict(format="zagadka raw 1", texts_done=done, checks=chk, **values(out, plain))), allow_nan=False), "utf-8"); print("SAVED", raw, "texts", done, "seconds", round(time.time() - began), flush=True)
    need = forecast(m, words, sentences, cfg); print("FORECAST", round(need / 60, 1), "minutes", flush=True)
    if need > 75 * 60: raise SystemExit("STOPPED: too slow here, nothing was measured")
    out, plain, chk, geo, parts = measure(m, words, other, sentences, cfg, tell, stop, save); r = judge(out, plain, geo, parts, cfg)
    Path(name).write_text(json.dumps(safe(dict(format="zagadka 1", seed=SEED, config=cfg, checks=chk, checks_ok=not broken(chk), result=r, words=words.tolist(), other=other.tolist(), files=getattr(m, "files", None),
        **values(out, plain))), ensure_ascii=False, allow_nan=False), "utf-8")
    report(r, out, chk, parts, cfg)
    print("\nDONE", name, "sha256", hashlib.sha256(Path(name).read_bytes()).hexdigest(), "seconds", round(time.time() - began), "texts", len(words), "conditions", len(out) + len(plain), "numpy", np.__version__, "python", platform.python_version())

if __name__ == "__main__":
    main(sys.argv[1:] == ["trial"])
