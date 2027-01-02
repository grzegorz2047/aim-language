"""How does the note of two heads harm copying, and what do L2.H0 and L2.H8 do? Plan: ../PLAN.md.
Needs the debugger at 6f23b2c, and zagadka.py and zagadka2.py of the earlier trials."""
import hashlib, itertools, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import zagadka as z
from zagadka import DRAWS, build, interval, parse_piece, places, safe, stat
from zagadka2 import run, share

SEED, MEAN_SEED, TEXTS, MEAN_TEXTS, EXACT = 31007, 31008, 64, 32, 1e-4
LIMITS = {"parts of the write do not add up": 1e-3, "both halves do not give the other write": 1e-3}
DOSES, GRID = tuple(i / 8 for i in range(13)), (0., .5, 1., 1.5)
CELLS = [(a, b) for a in GRID for b in GRID if a != b]
GROUPS = ("pair", "hub", "rest")
SETS = ["+".join(c) for n in range(1, 4) for c in itertools.combinations(GROUPS, n)]
SMOL = dict(block=32, layer=2, pair=(3, 8), hub=0, asked=8, sources="L0.H1 L0.H2 L0.H3 L0.H8 L1.H2 L1.H4 L1.H5 L1.H6 L1.H7 L1.H8 L1.MLP".split(),
            watch=dict(previous=("L16.H0",), after=("L17.H3", "L18.H6", "L18.H7")))
UNKNOWN = "nierozstrzygnięte"

def measure(m, words, other, spare, cfg, tell=print, stop=lambda: None, save=lambda *_: None):
    """Every condition on every text. Returns {condition: {measure: one value or one row per text}}, checks."""
    net, P, half, layer = z.Net(m), (lambda s: parse_piece(s, m.cfg)), words.shape[1], cfg["layer"]
    (h1, h2), hub, n_all, heads = cfg["pair"], cfg["hub"], len(words), range(m.cfg.heads); pair, asked = [h1, h2], cfg["asked"]
    groups = dict(pair=pair, hub=[hub], rest=[h for h in heads if h not in (h1, h2, hub)]); out, chk = {}, {}
    worst = lambda name, v: chk.__setitem__(name, float(np.maximum(chk.get(name, 0.), v)))   # np.maximum keeps nan
    apart = lambda x, y: abs(x - y).max() / max(abs(y).max(), 1e-30)
    far = lambda x, y: float(np.maximum(apart(x, y), apart(x[:, 1:], y[:, 1:])))   # the first place can be so large that it hides errors at the words
    keep = lambda name, which, **v: [out.setdefault(name, {}).setdefault(k, np.full((n_all, *np.shape(x)[1:]), np.nan)).__setitem__(which, x) for k, x in v.items()]

    # The size of a write: its projection on the mean write of the same head in other texts that start with token 0.
    spare_z = net.b.clean(build(spare, np.zeros((len(spare), 1), int))).z[layer][:, :, 1:].mean((0, 2)).astype(float)
    inner = [m.layers[layer].o[:, h * m.cfg.head:(h + 1) * m.cfg.head].astype(float) for h in heads]; mean = [o @ w for o, w in zip(inner, spare_z)]; both = mean[h1] + mean[h2]
    size = lambda w, h: w[:, 1:] @ (inner[h].T @ mean[h]) / (mean[h] @ mean[h])   # w: [texts, places, numbers] of one head
    along = lambda w, h: w[:, 1:] @ (inner[h].T @ both) / (both @ both)           # the same on the joint mean write of the pair

    def setter(hs, value):
        """Write value(z, a, v) of the listed heads at every place but the first."""
        def f(w, a, v): w[:, hs, 1:] = value(w, a, v)[:, hs, 1:]
        return f
    def times(factors):
        """Multiply the writes of the listed heads at every place but the first."""
        def f(w, a, v):
            for h, s in factors.items(): w[:, h, 1:] *= np.float32(s)
        return f
    def source(name):
        """Zero one early part at the first place only."""
        p = P(name)
        if p.kind == "MLP": return dict(blocks={p.layer: lambda y: y[:, 0].fill(0)})
        return dict(heads={p.layer: lambda w, a, v: w[:, p.index, 0].fill(0)})
    def pieces(a, v, h):
        """The write of head h at every place, by where it comes from: the first place, the word itself, the word before, earlier words."""
        T = a.shape[-1]; q = np.arange(T); start = a[:, h, :, :1] * v[:, h, :1]; own, back = np.zeros_like(start), np.zeros_like(start)
        own[:, 1:] = a[:, h, q[1:], q[1:], None] * v[:, h, 1:]; back[:, 2:] = a[:, h, q[2:], q[1:-1], None] * v[:, h, 1:-1]
        rest = a[:, h].copy(); rest[:, :, 0] = 0; rest[:, q, q] = 0; rest[:, q[2:], q[1:-1]] = 0
        return dict(start=start, own=own, previous=back, earlier=np.matmul(rest, v[:, h]))

    for k in range(0, n_all, cfg["block"]):
        which = np.arange(k, min(k + cfg["block"], n_all)); row = np.arange(len(which))[:, None]
        rows = build(words, np.zeros((n_all, 1), int))[which]; at, target = places(rows, half); clean = net.b.clean(rows); assert np.array_equal(target, words[which][:, 1:])
        rows_w = build(words, other[:, None])[which]; word = net.b.clean(rows_w); assert np.array_equal(rows_w[:, 1:], rows[:, 1:])
        Z, W = clean.z[layer], word.z[layer]; added = {}

        def put(name, **how):
            """Run one condition. Keep the score, the sizes of the writes and the watched attention. bend: also keep what every layer adds at the scored places."""
            stop(); base, bend = how.pop("base", clean), how.pop("bend", False); got, kept, x_in, last_w = {}, {}, {}, {}
            def see(l, x, a, w):
                if l == layer:
                    kept["w"] = w; got.update({f"size {name_of(h)}": size(w[:, h], h).mean(1) for h in (h1, h2, hub)}); got["size pair"] = (along(w[:, h1], h1) + along(w[:, h2], h2)).mean(1); got["hub along pair"] = along(w[:, hub], hub).mean(1)
                if bend and l >= layer: x_in[l], last_w[l] = x[row, at], net.b.join(l, w)[row, at]
                for kind, q in (("previous", at - 1), ("after", at - half + 1)):
                    for h in map(P, cfg["watch"][kind]):
                        if h.layer == l:
                            near, start = a[row, h.index, at, q], a[row, h.index, at, 0]; got[f"{h} on start"] = start.mean(1); got[f"{h} on {kind}"] = near.mean(1)
                            got[f"{h} margin"] = (np.log(np.maximum(near, 1e-30)) - np.log(np.maximum(start, 1e-30))).mean(1)   # the scores before the softmax, one minus the other
            x = run(net, base, see=see, **how); lead, hit = net.score(x, at, target)
            keep(name, which, lead=lead.mean(1), hit=hit.mean(1), **got, **({"by word": lead} if bend else {}))
            if bend and name in ("pair times 0.0", "pair times 0.5", "clean"):   # all 13 sizes would take more than 3 GB
                x_in[m.cfg.layers] = x[row, at]
                added[name] = {(l, kind): v.astype(float) for l in range(layer, m.cfg.layers) for kind, v in (("att", last_w[l]), ("mlp", x_in[l + 1] - x_in[l] - last_w[l]))}
            return x, kept
        name_of = lambda h: f"L{layer}.H{h}"; first, second, middle = name_of(h1), name_of(h2), name_of(hub)
        keep("note", which, **{f"weight {name_of(h)}": np.full(len(which), mean[h] @ both / (both @ both)) for h in pair})

        x, _ = put("clean", start=0, bend=True); worst("own pass differs from Batch", far(x, clean.last))
        x, _ = put("word | clean", base=word, start=0); worst("own pass differs from Batch", far(x, word.last))
        worst("first place differs between texts", max(apart(r[:, 0], r[:1, 0]) for r in clean.resid))
        worst("keeping the clean write changes something", far(run(net, clean, heads={layer: setter(list(heads), lambda *_: Z)}), clean.last))

        # A. The size of the note of the pair, together and one by one.
        cell, ends = (lambda a, b: {layer: times({h1: a, h2: b})}), {}
        for s in DOSES:
            if s != 1:
                x, _ = put(f"pair times {s}", bend=True, heads={layer: setter(pair, lambda w, a, v: w * np.float32(s))})
                if s in GRID: ends[s] = x
        for a, b in CELLS: put(f"{first} times {a}, {second} times {b}", heads=cell(a, b))
        for s in GRID:
            if s != 1: worst("equal cells are not on the curve", far(run(net, clean, heads=cell(s, s)), ends[s]))
        ends.clear()
        zero, one, mid = added["pair times 0.0"], added["clean"], added["pair times 0.5"]
        d1, d5 = (q[layer, "att"] - zero[layer, "att"] for q in (one, mid)); worst("the change right after the heads is not linear", abs(d5 - .5 * d1).max() / max(abs(d1).max(), 1e-30))
        for key in zero:
            d1, d5 = one[key] - zero[key], mid[key] - zero[key]; tag = f"L{key[0]}.{key[1]}"
            keep("bend", which, **{f"{tag} both": (d5 * d1).sum((1, 2)), f"{tag} whole": (d1 * d1).sum((1, 2))})
        del zero, one, mid, d1, d5; added.clear(); tell(f"texts {which[-1] + 1}/{n_all}, sizes"); save(out, chk, int(k))

        # B. Which heads of the layer carry the effect of each early part, and the role of the hub.
        for name in cfg["sources"]:
            how = source(name); _, kept = put(name, **how); new = kept["w"].copy()
            for s in SETS:
                hs = [h for g in s.split("+") for h in groups[g]]; put(f"{name} | {s} held", **(how | dict(heads={**how.get("heads", {}), layer: setter(hs, lambda *_: Z)})))
            put(f"{name} | hub moved", heads={layer: setter([hub], lambda *_, w=new: w)}); tell(f"texts {which[-1] + 1}/{n_all}, {name}"); save(out, chk, int(k))
        put(f"{middle} zero", heads={layer: times({hub: 0})}); put(f"{middle} and pair zero", heads={layer: times({hub: 0, h1: 0, h2: 0})})

        # C. Where the asked head takes its note from.
        for h in pair: put(f"{name_of(h)} from word", heads={layer: setter([h], lambda *_: W)})
        mixed = {}
        for label, places_w in (("start", slice(0, 1)), ("words", slice(1, None)), ("all", slice(None))):
            x = clean.resid[layer].copy(); x[:, places_w] = word.resid[layer][:, places_w]; a, v = net.attention(layer, x); mixed[label] = np.matmul(a, v)
        worst("both halves do not give the other write", apart(mixed["all"][:, asked, 1:], W[:, asked, 1:]))
        for label in ("start", "words"): put(f"{name_of(asked)} with {label} from word", heads={layer: setter([asked], lambda *_, w=mixed[label]: w)})
        for name, c in (("clean", clean), ("word | clean", word)):
            part = pieces(*net.attention(layer, c.resid[layer]), asked); worst("parts of the write do not add up", apart(sum(part.values())[:, 1:], c.z[layer][:, asked, 1:]))
            keep(name, which, **{f"asked from {q}": size(w, asked).mean(1) for q, w in part.items()})
        del clean, word, Z, W, mixed, part, c, v, a, x, kept; tell(f"texts {which[-1] + 1}/{n_all}, heads"); save(out, chk, int(which[-1]) + 1)   # free this block before the next one
    worst("values that are not finite", sum(int((~np.isfinite(v)).sum()) for x in out.values() for v in x.values())); save(out, chk, n_all)
    return out, chk

def broken(chk):
    return [k for k, v in chk.items() if v is None or not v <= LIMITS.get(k, EXACT)]

def draws(n):
    """How often each text is taken in each resample, the same resamples as in interval()."""
    ix = np.random.default_rng(5).integers(n, size=(DRAWS, n)); return np.stack([np.bincount(i, minlength=n) for i in ix]).astype(float)

def rising(y):
    """The closest curve that never falls (least squares)."""
    blocks = []
    for v in y:
        blocks.append([float(v), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            b, n = blocks.pop(); a, k = blocks.pop(); blocks.append([(a * k + b * n) / (k + n), k + n])
    return np.concatenate([np.full(n, v) for v, n in blocks])

def jump(harm):
    """harm: [texts, words, sizes]. The part of the harm of each word that falls on its largest step; the median with its interval over texts."""
    texts, words, _ = harm.shape; total = harm[..., -1] - harm[..., 0]; use = total >= 5; r = dict(words=int(use.sum()), of=texts * words, median=None, range=None, jumping=None)
    if 2 * r["words"] < r["of"]: return r | dict(verdict="bez werdyktu, za mało słów ze szkodą")
    part = np.full((texts, words), np.nan)
    for t, w in zip(*np.nonzero(use)): c = rising(harm[t, w]); part[t, w] = np.diff(c).max() / (c[-1] - c[0])
    t, _ = np.nonzero(use); v = part[use]; order = np.argsort(v); v, t = v[order], t[order]; reach = np.cumsum(draws(texts)[:, t], 1)
    lo, hi = np.percentile(v[(reach >= reach[:, -1:] / 2).argmax(1)], [2.5, 97.5]); r |= dict(median=float(np.median(v)), jumping=float((v >= .5).mean()), range=[float(lo), float(hi)])
    return r | dict(verdict="skok" if lo >= .5 else "bez skoku" if hi <= .35 else UNKNOWN)

def rules(curve, cells, weight):
    """Which rule joins the two notes? curve: harm [texts, DOSES], cells: harm [texts, CELLS], weight: the share of each head in the joint note."""
    at = lambda s: np.array([np.interp(s, DOSES, c) for c in curve]); a, b = np.array(CELLS).T; wa, wb = weight; names = ("suma", "większy", "mniejszy", "tylko pierwsza", "tylko druga", "każdy osobno", "potrzebne oba")
    guess = [at(wa * a + wb * b), at(np.maximum(a, b)), at(np.minimum(a, b)), at(a), at(b), wa * at(a) + wb * at(b), at(a ** max(wa, 0) * b ** max(wb, 0))]; n = len(curve); D = draws(n) / n
    miss = np.array([abs((g - cells).mean(0)).mean() for g in guess]); wide = np.array([abs(D @ (g - cells)).mean(1) for g in guess]); span = float(np.ptp(curve.mean(0)))
    less = lambda i, j: bool(np.percentile(wide[i] - wide[j], 97.5) < -1e-6);   # equal rules differ only by rounding
    best = int(miss.argmin())
    verdict = names[best] if miss[best] <= .05 * span and all(less(best, j) for j in range(len(names)) if j != best) else UNKNOWN
    return dict(errors={q: float(e / span) if span else None for q, e in zip(names, miss)}, span=span, weights=[float(wa), float(wb)], better_than_sum=[names[j] for j in range(1, len(names)) if less(j, 0)], verdict=verdict)

def judge(out, cfg):
    if any(not np.isfinite(v).all() for x in out.values() for v in x.values()): raise ValueError("unfinished texts or numbers that are not finite")
    layer, (h1, h2), sources = cfg["layer"], cfg["pair"], cfg["sources"]; first, second, hub, asked = (f"L{layer}.H{h}" for h in (h1, h2, cfg["hub"], cfg["asked"]))
    lead = lambda c: out[c]["lead"]; gain = lambda c, base="clean": lead(c) - lead(base); back = lambda s: s["mean"] >= 1 and s["range"][0] > 0
    sized = lambda s: "clean" if s == 1 else f"pair times {s}"; cell = lambda a, b: f"{first} times {a}, {second} times {b}"
    r = dict(clean={k: {q: float(v.mean()) for q, v in out[k].items() if v.ndim == 1} for k in ("clean", "word | clean")})
    off = {first: stat(gain(cell(0., 1.))), second: stat(gain(cell(1., 0.))), "pair": stat(gain(sized(0.)))}; gains = {p: stat(gain(p)) for p in sources}; done = [p for p in sources if back(gains[p])]
    r["back"] = dict(off=off, ok=all(map(back, off.values())), sources=len(done), of=len(sources)); enough = len(done) >= 8 * len(sources) / 11

    # A
    curve = np.stack([lead(sized(0.)) - lead(sized(s)) for s in DOSES], 1); by = np.stack([out[sized(0.)]["by word"] - out[sized(s)]["by word"] for s in DOSES], 2)
    r["A1"] = dict(half=share(curve[:, 4], curve[:, 8]), curve={str(s): stat(gain(sized(s))) for s in DOSES}); r["A2"] = jump(by)
    r["A3"] = rules(curve, np.stack([lead(sized(0.)) - lead(cell(a, b)) for a, b in CELLS], 1), [float(out["note"][f"weight {h}"].mean()) for h in (first, second)])
    tags = [k[:-5] for k in out["bend"] if k.endswith(" both")]; total = {t: out["bend"][f"{t} whole"].sum() for t in tags}
    r["A4"] = dict(bend={t: dict(at_half=float(out["bend"][f"{t} both"].sum() / total[t]) if total[t] > 0 else None, length=float(np.sqrt(out["bend"][f"{t} whole"].mean()))) for t in tags},
                   margins={k: {str(s): float(out[sized(s)][k].mean()) for s in DOSES} for k in out[sized(0.)] if k.endswith(" margin")})

    # B
    def lost(p, s): return gain(p) - gain(f"{p} | {s} held") if s else np.zeros(len(lead("clean")))
    def order_mean(p, g):
        """The mean effect of holding group g over all orders in which the three groups can be held."""
        others = [q for q in GROUPS if q != g]; joined = lambda *q: "+".join(x for x in GROUPS if x in q)
        return (2 * lost(p, g) + 2 * (lost(p, joined(*GROUPS)) - lost(p, joined(*others))) + sum(lost(p, joined(g, q)) - lost(p, q) for q in others)) / 6
    table = {p: dict(gain=gains[p], again=p in done, **({g: share(order_mean(p, g), gain(p)) for g in GROUPS} if p in done else {}), sizes={q: float(out[p][q].mean()) for q in (f"size {first}", f"size {second}", f"size {hub}", "size pair", "hub along pair")}) for p in sources}
    r["B1"] = dict(parts=table, verdict="bez werdyktu, za mało części", three="bez werdyktu, za mało części")
    if done:
        whole = sum(gain(p) for p in done); x = {g: share(sum(order_mean(p, g) for p in done), whole) for g in GROUPS}; x["all nine"] = share(sum(lost(p, "+".join(GROUPS)) for p in done), whole); three = share(sum(lost(p, "pair+hub") for p in done), whole)
        r["B1"] |= dict(shares=x, pair_and_hub=three); r["adds up"] = abs(sum(x[g]["share"] for g in GROUPS) - x["all nine"]["share"])
        if enough: r["B1"] |= dict(verdict="niesie" if x["hub"]["range"][0] >= .15 else "nie niesie" if x["hub"]["range"][1] <= .1 else UNKNOWN, three="wystarczają" if three["range"][0] >= .7 else "nie wystarczają" if three["range"][1] < .7 else UNKNOWN)
    sign = lambda s: 1 if s["mean"] >= .5 and s["range"][0] > 0 else -1 if s["mean"] <= -.5 and s["range"][1] < 0 else 0
    without = stat(gain(f"{hub} zero")); alone = stat(gain(f"{hub} and pair zero", sized(0.))); r["B2"] = dict(without=without, without_when_pair_is_off=alone, verdict="bez werdyktu, za mało części")
    if enough:
        moved = stat(np.mean([gain(f"{p} | hub moved") for p in done], 0)); grown = stat(np.mean([out[p][f"size {hub}"] - out["clean"][f"size {hub}"] for p in done], 0)); larger = 0 if abs(grown["mean"]) < .05 else 1 if grown["range"][0] > 0 else -1 if grown["range"][1] < 0 else 0
        role = {(1, 1, -1): "hamulec", (1, 1, 0): "hamulec", (1, 1, 1): "hamulec", (-1, 1, 1): "pomocnik", (-1, 1, -1): "mieszana"}.get((sign(without), sign(moved), larger), UNKNOWN)
        only = role != UNKNOWN and -.5 < alone["range"][0] and alone["range"][1] < .5; r["B2"] |= dict(moved=moved, grown=grown, only_with_the_pair=only, verdict=role + (", działa tylko razem z dopiskiem pary" if only else ""))

    # C
    size = lambda c, h=asked: out[c][f"size {h}"]; left = share(size("word | clean"), size("clean")); lo, hi = left["range"]; c1 = "zależy" if hi <= .3 else "tło" if lo >= .7 and hi <= 1.3 else "po części" if lo >= .15 and hi <= .85 else UNKNOWN
    r["C1"] = dict(left=left, verdict=c1, **{f"left of {h}": share(size("word | clean", h), size("clean", h)) for h in (first, second)}, **{f"{h} from word": stat(gain(f"{h} from word")) for h in (first, second)})
    gone = size("clean") - size("word | clean"); r["C2"] = {f"copying, {q}": stat(gain(f"{asked} with {q} from word")) for q in ("start", "words")}
    if c1 == "tło" or stat(gone)["range"][0] <= 0: r["C2"]["verdict"] = "nie dotyczy" if c1 == "tło" else UNKNOWN
    else:
        parts = {q: share(size("clean") - size(f"{asked} with {q} from word"), gone) for q in ("start", "words")}; a, b = parts["start"]["range"], parts["words"]["range"]
        r["C2"] |= parts | dict(verdict="z drugiej ręki" if b[0] >= .7 and a[1] <= .3 else "przez początek" if a[0] >= .7 and b[1] <= .3 else "obiema drogami" if min(a[0], b[0]) >= .15 else UNKNOWN)
    r["C3"] = {c: {q: float(out[c][f"asked from {q}"].mean()) for q in ("start", "own", "previous", "earlier")} for c in ("clean", "word | clean")}
    r["verdicts"] = dict(A2=r["A2"]["verdict"], A3=r["A3"]["verdict"], B1=r["B1"]["verdict"], three=r["B1"]["three"], B2=r["B2"]["verdict"], C1=c1, C2=r["C2"]["verdict"]) if r["back"]["ok"] else "nie powtórzyło się"
    return r

def report(r, chk, cfg):
    f = lambda s: f"{s['mean']:+.3f} [{s['range'][0]:+.3f} {s['range'][1]:+.3f}]"; g = lambda s: f"{s['share']:.3f} [{s['range'][0]:.3f} {s['range'][1]:.3f}]"; bad = broken(chk); ok = isinstance(r["verdicts"], dict); v = lambda x: x if ok and not bad else "(nie liczy się) " + x
    if bad: print("\nNOT VALID, a check failed. The verdicts below do not count.")
    print("\nCHECKS", "FAILED " + str(bad) if bad else "OK", *(f"{k}: {x:.1e};" if x is not None else f"{k}: none;" for k, x in chk.items())); print("\nCLEAN")
    for k, q in r["clean"].items(): print("  ", k, *(f"{a}={x:.3f}" for a, x in q.items()))
    print("\nBACK", "ok" if r["back"]["ok"] else "nie powtórzyło się", *(f"| {k} off {f(s)}" for k, s in r["back"]["off"].items()), "| parts", r["back"]["sources"], "of", r["back"]["of"])
    print("\nA1. harm at half the note, part of the usual harm", g(r["A1"]["half"]), *(f"\n   {s}: {f(x)}" for s, x in r["A1"]["curve"].items()))
    x = r["A2"]; print("\nA2. JUMP", v(x["verdict"]), "| words", x["words"], "of", x["of"], *(("| largest step", round(x["median"], 3), [round(q, 3) for q in x["range"]], "| part of the words with a step of at least half", round(x["jumping"], 3)) if x["range"] else ()))
    x = r["A3"]; print("\nA3. HOW THE NOTES JOIN", v(x["verdict"]), "| errors as part of the span", *(f"{k}={e:.3f};" if e is not None else f"{k}=none;" for k, e in x["errors"].items()), "| span", round(x["span"], 3), "| weights", [round(q, 3) for q in x["weights"]], "| better than the sum", x["better_than_sum"] or "none")
    print("\nA4. what each layer adds at half the note, 0.5 is linear", *(f"\n   {t} " + (f"{x['at_half']:.3f}" if x["at_half"] is not None else "none") + f" length {x['length']:.3f}" for t, x in r["A4"]["bend"].items())); print("   scores before the softmax, copied place minus start", *(f"\n   {k} " + " ".join(f"{s}:{x:+.3f}" for s, x in q.items()) for k, q in r["A4"]["margins"].items()))
    x = r["B1"]; print("\nB1. HUB", v(x["verdict"]), "| THREE HEADS", v(x["three"]), *((f"| {k} {g(s)}" for k, s in x["shares"].items()) if "shares" in x else ()), *((f"| pair and hub held {g(x['pair_and_hub'])}",) if "shares" in x else ()))
    for p, q in x["parts"].items(): print("  ", p, f(q["gain"]), "|", *((f"{k} {g(q[k])};" for k in GROUPS) if q["again"] else ("nie powtórzyło się;",)), *(f"{k} {n:.3f};" for k, n in q["sizes"].items()))
    x = r["B2"]; print("\nB2. ROLE", v(x["verdict"]), "| hub off", f(x["without"]), "| hub off when the pair is off", f(x["without_when_pair_is_off"]), *((f"| changed write moved {f(x['moved'])} | change of its size {f(x['grown'])}",) if "moved" in x else ()))
    x = r["C1"]; print("\nC1. TOKEN 0", v(x["verdict"]), "| left", g(x["left"]), *(f"| {k} {g(s) if 'share' in s else f(s)}" for k, s in x.items() if k not in ("left", "verdict")))
    x = r["C2"]; print("\nC2. WAY", v(x["verdict"]), *(f"| {k} {g(s) if 'share' in s else f(s)}" for k, s in x.items() if k != "verdict"))
    print("\nC3. WHERE THE NOTE COMES FROM", *(f"\n   {c} " + " ".join(f"{k}={n:.3f};" for k, n in q.items()) for c, q in r["C3"].items()))
    print("\nVERDICTS", "NOT VALID, a check failed" if bad else json.dumps(r["verdicts"], ensure_ascii=False))

def conditions(cfg):
    """How many runs one block takes, checks included. The two clean passes count as full runs."""
    return 2 + 2 + 1 + 12 + len(CELLS) + 3 + len(cfg["sources"]) * 9 + 2 + 4 + 2

def forecast(m, words, cfg):
    """Seconds for everything: one full pass over all layers with its score, times all conditions."""
    net = z.Net(m); rows = build(words, np.zeros((len(words), 1), int))[:cfg["block"]]; at, target = places(rows, words.shape[1]); clean = net.b.clean(rows); t = time.time(); net.score(run(net, clean, start=0), at, target)
    return (time.time() - t) * conditions(cfg) * -(-len(words) // cfg["block"])

def finish(r, chk):
    """The one check that needs the judge: the shares of the three groups add up to the effect of holding all heads."""
    if "adds up" in r: chk["shares of the groups do not add up"] = r["adds up"]
    return broken(chk)

def again(path):
    """Judge a raw file, also one of a stopped run: only whole blocks count."""
    d = json.loads(Path(path).read_text("utf-8")); n = d["texts_done"]
    if not n: raise SystemExit("no whole block in this file")
    out = {c: {k: np.array(v[:n], float) for k, v in q.items()} for c, q in d["values"].items()}; r = judge(out, d["config"]); bad = finish(r, d["checks"])
    if n < len(d["words"]): r["verdicts"] = "bieg przerwany, opis bez werdyktów"
    if bad: r["verdicts"] = "nieważne, kontrola nie przeszła"
    print("TEXTS", n, "of", len(d["words"])); report(r, d["checks"], d["config"]); return r

def main(trial):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace"); began, last = time.time(), [0.]
    def stop():
        if time.time() - began > 40 * 60: raise SystemExit("STOPPED: time limit")
        if Path("/proc/self/statm").exists() and int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") > 6_000_000_000: raise SystemExit("STOPPED: memory limit")
    def tell(t):
        if time.time() - last[0] > 60: last[0] = time.time(); print(round(last[0] - began), "s", t, flush=True)
    if trial:
        from testy3 import CFG, net, texts
        m, cfg = net(0), CFG; words, other, spare = texts(1, 48)
    else: folder = z.fetch(None); m = z.causes.identify(z.Model.load(folder), folder); cfg = SMOL; words, other = z.texts(m, SEED, TEXTS); spare, _ = z.texts(m, MEAN_SEED, MEAN_TEXTS)
    name = "trial3.json" if trial else "zagadka3.json"
    def write(path, **more):
        """First a new file, then the old one is replaced, so a stop never leaves half a file."""
        d = dict(seed=SEED, config=cfg, words=words.tolist(), other=other.tolist(), files=getattr(m, "files", None)) | more
        Path(path + ".new").write_text(json.dumps(safe(d), ensure_ascii=False, allow_nan=False), "utf-8"); os.replace(path + ".new", path)
    values = lambda out: {c: {k: np.round(v, 6).tolist() for k, v in x.items()} for c, x in out.items()}; shown = [0]
    def save(out, chk, done):
        write("raw-" + name, format="zagadka 3 raw 1", texts_done=done, checks=chk, values=values(out))
        if done != shown[0]: shown[0] = done; print("SAVED raw-" + name, "texts", done, "seconds", round(time.time() - began), flush=True)
    need = forecast(m, words, cfg); print("FORECAST", round(need / 60, 1), "minutes at most", flush=True)
    if need > 35 * 60: raise SystemExit("STOPPED: too slow here, nothing was measured")
    out, chk = measure(m, words, other, spare, cfg, tell, stop, save); bad = broken(chk)
    try: r = judge(out, cfg); bad = finish(r, chk)
    except ValueError as e: r = dict(why=str(e)); bad = bad or ["judge"]
    if bad: r["verdicts"] = "nieważne, kontrola nie przeszła"
    write(name, format="zagadka 3", checks=chk, checks_ok=not bad, result=r, values=values(out))
    print("\nDONE", name, "sha256", hashlib.sha256(Path(name).read_bytes()).hexdigest(), "seconds", round(time.time() - began), "texts", len(words), "conditions", sum("lead" in x for x in out.values()), "numpy", np.__version__, "python", platform.python_version(), flush=True)
    if "A1" in r: report(r, chk, cfg)
    else: print("NOT VALID", bad, r["why"])

if __name__ == "__main__":
    if sys.argv[1:2] == ["judge"]: sys.stdout.reconfigure(encoding="utf-8", errors="replace"); again(sys.argv[2])
    elif sys.argv[1:] in ([], ["trial"]): main(sys.argv[1:] == ["trial"])
    else: raise SystemExit("usage: zagadka3.py | zagadka3.py trial | zagadka3.py judge RAW.json")
