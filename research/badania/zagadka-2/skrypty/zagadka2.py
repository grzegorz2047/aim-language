"""Does a note copied from the first place harm copying? Plan: ../PLAN.md. Needs the debugger at 6f23b2c and zagadka.py of the first trial."""
import hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import zagadka as z
from zagadka import Piece, build, interval, own, parse_piece, places, safe, shake, stat

SEED, OTHER_SEED, TEXTS, OTHER_TEXTS, EXACT, LIMITS, SHAKES, DOSES = 31005, 31006, 64, 32, 1e-4, {"parts of the write do not add up": 1e-3}, range(1, 9), (0., .25, .5, .75, 1.5, 2.)
SMOL = dict(block=32, donors=8, layer=2, readers=(3, 8), shaken=("L0.H3", "L0.H8", "L1.H2", "L1.H7"),
            sources="L0.H1 L0.H2 L0.H3 L0.H8 L1.H2 L1.H4 L1.H5 L1.H6 L1.H7 L1.H8 L1.MLP".split(),
            watch=dict(previous=("L16.H0",), after=("L17.H3", "L18.H6", "L18.H7")))

def run(net, clean, heads=None, blocks=None, start=None, x=None, see=None, hide=()):
    """heads, blocks: {layer: f} changing the writes of heads [texts, heads, places, numbers] or the MLP write in place. f for heads gets (z, a, v).
    start, x: begin before this layer with this state. hide: heads of cfg layer blind to the first place, as (layer, head)."""
    heads, blocks = heads or {}, blocks or {}
    first = min([*heads, *blocks, *(l for l, _ in hide)], default=0) if start is None else start
    x = clean.resid[first] if x is None else x
    for l in range(first, net.c.layers):
        a, v = net.attention(l, x, [h for k, h in hide if k == l]); w = np.matmul(a, v)
        if l in heads: heads[l](w, a, v)
        if see: see(l, x, a, w)
        x = x + net.b.join(l, w); y = net.b.mlp(l, x)
        if l in blocks: blocks[l](y)
        x = x + y
    return x

def measure(m, words, other, spare, cfg, tell=print, stop=lambda: None, save=lambda *_: None):
    """Every condition on every text. Returns {condition: {measure: one value per text}}, checks."""
    net, P, half, layer, R = z.Net(m), (lambda s: parse_piece(s, m.cfg)), words.shape[1], cfg["layer"], list(cfg["readers"])
    rest, n_all = [h for h in range(m.cfg.heads) if h not in R], len(words); out, chk = {}, {}
    worst = lambda name, v: chk.__setitem__(name, float(np.maximum(chk.get(name, 0.), v)))   # np.maximum keeps nan
    apart = lambda x, y: abs(x - y).max() / abs(y).max()
    far = lambda x, y: float(np.maximum(apart(x, y), apart(x[:, 1:], y[:, 1:])))   # the first place can be so large that it hides errors at the words
    note = lambda w: net.b.join(layer, np.where(np.isin(np.arange(w.shape[1]), R)[None, :, None, None], w, 0))[:, 1:]   # what the readers add to the ordinary words

    def setter(hs, value):
        """Write value(z, a, v) of the listed heads at every place but the first."""
        def f(w, a, v): w[:, hs, 1:] = value(w, a, v)[:, hs, 1:]
        return f
    zero = lambda w, a, v: np.zeros_like(w)
    from_start = lambda w, a, v: a[..., :1] * v[:, :, :1]   # the share of the write that comes from the first place
    others = net.b.clean(build(spare, np.zeros((len(spare), 1), int))); mean_w = others.z[layer][:, :, 1:].mean((0, 2))[None, :, None]; u = note(others.z[layer]).mean((0, 1)).astype(float); del others

    def source(name):
        """Zero one early part at the first place only."""
        p = P(name)
        if p.kind == "MLP": return dict(blocks={p.layer: lambda y: y[:, 0].fill(0)}), p
        return dict(heads={p.layer: lambda w, a, v: w[:, p.index, 0].fill(0)}), p

    def early(c):
        """All early parts write at the first place what they write there in the run c."""
        heads, blocks = {}, {}
        for p in map(P, cfg["sources"]):
            if p.kind == "MLP": blocks[p.layer] = lambda y, v=c.mlp[p.layer][:, 0]: y.__setitem__((slice(None), 0), v)
            else: heads.setdefault(p.layer, []).append(p.index)
        return dict(blocks=blocks, heads={l: (lambda w, a, v, l=l, hs=hs: w.__setitem__((slice(None), hs, 0), c.z[l][:, hs, 0])) for l, hs in heads.items()})
    for k in range(0, n_all, cfg["block"]):
        which = np.arange(k, min(k + cfg["block"], n_all)); row = np.arange(len(which))[:, None]
        rows = build(words, np.zeros((n_all, 1), int))[which]; at, target = places(rows, half); clean = net.b.clean(rows); assert np.array_equal(target, words[which][:, 1:])
        rows_w = build(words, other[:, None])[which]; word = net.b.clean(rows_w); assert np.array_equal(rows_w[:, 1:], rows[:, 1:])
        Z, W = clean.z[layer], word.z[layer]; scale_u = (u @ u)

        def put(name, **how):
            """Run one condition and keep its score, the dose of the note and the watched attention."""
            stop(); base = how.pop("base", clean); got, kept = {}, {}
            def see(l, x, a, w):
                if l == layer: kept["note"], kept["w"] = note(w) @ u / scale_u, w
                if l == layer + 1: kept["x"] = x
                for kind, q in (("previous", at - 1), ("after", at - half + 1)):
                    for h in map(P, cfg["watch"][kind]):
                        if h.layer == l: got[f"{h} on start"] = a[row, h.index, at, 0].mean(1); got[f"{h} on {kind}"] = a[row, h.index, at, q].mean(1)
            x = how.pop("last") if "last" in how else run(net, base, see=see, **how); lead, hit = net.score(x, at, target)
            got |= dict(lead=lead.mean(1), loss=np.logaddexp(0, -lead).mean(1), hit=hit.mean(1), **({"dose": kept["note"].mean(1)} if "note" in kept else {}))
            if name == "clean": got |= {f"note in part {i + 1} of the text": v.mean(1) for i, v in enumerate(np.array_split(kept["note"], 4, 1))}
            for q, v in got.items(): out.setdefault(name, {}).setdefault(q, np.full(n_all, np.nan))[which] = v
            return x, kept
        x, _ = put("clean", start=0); worst("own pass differs from Batch", far(x, clean.last))
        x, _ = put("word | clean", base=word, start=0); worst("own pass differs from Batch", far(x, word.last))
        worst("first place differs between texts", max(apart(r[:, 0], r[:1, 0]) for r in clean.resid))
        both = {layer: setter(R, lambda *_: Z)}
        worst("keeping the clean write changes something", far(run(net, clean, heads=both), clean.last))
        worst("parts of the write do not add up", far(run(net, clean, heads={layer: setter(R, lambda w, a, v: from_start(w, a, v) + np.matmul(a[..., 1:], v[:, :, 1:]))}), clean.last))

        for name in cfg["sources"]:
            how, p = source(name); last, kept = put(f"{name}", **how); cut = kept["x"]; joint = clean.resid[layer + 1].copy(); joint[:, 1:] = cut[:, 1:]
            put(f"{name} | later only", start=layer + 1, x=joint)
            joint = clean.resid[layer + 1].copy(); joint[:, 0] = cut[:, 0]; put(f"{name} | first only", start=layer + 1, x=joint)
            worst("both halves do not give the whole", far(run(net, clean, start=layer + 1, x=cut), last))
            for label, hs in (("readers", R), ("other heads", rest), ("all heads", R + rest), *((f"L{layer}.H{h}", [h]) for h in range(m.cfg.heads))):
                hold = dict(how); hold["heads"] = {**how.get("heads", {}), layer: setter(hs, lambda *_: Z)}; put(f"{name} | {label} held", **hold)
            put(f"{name} | readers moved", heads={layer: setter(R, lambda *_, w=kept["w"]: w)})
            tell(f"texts {which[-1] + 1}/{n_all}, {name}"); save(out, chk, int(k))
        for name in cfg["shaken"]:
            p = P(name); w0 = own(clean, p)[0, 0]; inner = m.layers[p.layer].o[:, p.index * m.cfg.head:(p.index + 1) * m.cfg.head]
            for draw in SHAKES:
                d = shake(m, p, w0, draw); x = clean.resid[p.layer + 1].copy(); x[:, 0] = clean.mid[p.layer][:, 0] + d
                x[:, 0] += net.b.mlp(p.layer, clean.mid[p.layer][:, :1] + d)[:, 0]   # the change passes the MLP of the same layer, as in the first trial
                _, kept = put(f"{name} random {draw}", start=p.layer + 1, x=x); joint = clean.resid[layer + 1].copy(); joint[:, 1:] = kept["x"][:, 1:]; put(f"{name} random {draw} | later only", start=layer + 1, x=joint); worst("size of the random change", abs(np.linalg.norm(d) / np.linalg.norm(inner @ w0) - 1))
            tell(f"texts {which[-1] + 1}/{n_all}, random {name}"); save(out, chk, int(k))
        groups = {**{f"L{layer}.H{h}": [h] for h in R}, "readers": R}
        for label, hs in groups.items():
            put(f"{label} zero", heads={layer: setter(hs, zero)})
            put(f"{label} without start", heads={layer: setter(hs, lambda w, a, v: w - from_start(w, a, v))})
            put(f"{label} start only", heads={layer: setter(hs, from_start)})
        for h in rest: put(f"L{layer}.H{h} without start", heads={layer: setter([h], lambda w, a, v: w - from_start(w, a, v))})
        put("readers blind to start", hide=[(layer, h) for h in R])
        for s in DOSES: put(f"readers times {s}", heads={layer: setter(R, lambda w, a, v, s=s: w * np.float32(s))})
        put("readers constant", heads={layer: setter(R, lambda w, a, v: np.broadcast_to(mean_w, w.shape))})
        put("note from word", heads={layer: setter(R, lambda *_: W)});
        for d in range(1, cfg["donors"] + 1): put(f"note from other text {d}", heads={layer: setter(R, lambda *_, d=d: np.roll(Z, d, 0))})
        put("early parts from word", **early(word)); put("word | early parts from token 0", base=word, **early(clean))
        put("word | note from token 0", base=word, heads={layer: setter(R, lambda *_: Z)}); put("word | readers zero", base=word, heads={layer: setter(R, zero)})
        tell(f"texts {which[-1] + 1}/{n_all}, readers"); save(out, chk, int(which[-1]) + 1)
    worst("values that are not finite", sum(int((~np.isfinite(v)).sum()) for x in out.values() for v in x.values())); save(out, chk, n_all)
    return out, chk

def broken(chk):
    return [k for k, v in chk.items() if v is None or not v <= LIMITS.get(k, EXACT)]

def share(part, whole):
    """Part of the improvement with its interval. A resample without improvement makes the interval infinite."""
    with np.errstate(all="ignore"):
        ci = interval(lambda a, b: np.where(b.min() > 0, a / b, np.inf * np.sign(np.arange(len(b)) % 2 - .5)), part, whole)
    return dict(share=float(part.mean() / whole.mean()), range=ci, sure=bool((ci[1] - ci[0]) / 2 <= .2))

def judge(out, cfg):
    if any(not np.isfinite(x["lead"]).all() for x in out.values()): raise ValueError("unfinished texts or numbers that are not finite")
    lead = lambda c: out[c]["lead"]; gain = lambda c, base="clean": lead(c) - lead(base); layer, sources = cfg["layer"], cfg["sources"]; names = [f"L{layer}.H{h}" for h in cfg["readers"]]
    r = dict(clean={k: {q: float(v.mean()) for q, v in out[k].items()} for k in ("clean", "word | clean")}, sources={}); back = lambda s: s["mean"] >= 1 and s["range"][0] > 0
    for p in sources:
        g = gain(p); x = r["sources"][p] = dict(gain=stat(g), again=back(stat(g)))
        if x["again"]:
            a, b = x["later"], x["first"] = share(gain(f"{p} | later only"), g), share(gain(f"{p} | first only"), g)
            x["way"] = "niepewne" if not (a["sure"] and b["sure"]) else "przez dalsze słowa" if a["share"] >= .7 and b["share"] <= .3 else "przez pierwsze miejsce" if b["share"] >= .7 and a["share"] <= .3 else "po części"
    done = [p for p in sources if r["sources"][p]["again"]]; k = {w: sum(r["sources"][p]["way"] == w for p in done) for w in ("przez dalsze słowa", "przez pierwsze miejsce")}
    zero = {h: stat(gain(f"{h} zero")) for h in (*names, "readers")}
    r["back"] = dict(sources=len(done), readers=zero, ok=bool(len(done) >= 8 * len(sources) / 11 and all(map(back, zero.values()))))
    enough = len(done) >= 8 * len(sources) / 11
    r["1"] = dict(**k, verdict="TAK" if enough and k["przez dalsze słowa"] >= .8 * len(done) else "NIE" if enough and k["przez pierwsze miejsce"] >= .8 * len(done) else "mieszane")
    if done:
        whole = sum(gain(p) for p in done); lost = lambda label: whole - sum(gain(f"{p} | {label} held") for p in done); labels = ("readers", "other heads", "all heads", *(f"L{layer}.H{h}" for h in range(len(cfg["readers"]) + cfg["others"])))
        x = {q: share(lost(q), whole) for q in labels}; more = share(lost("readers") - lost("other heads"), whole); a = x["readers"]; b = share(sum(gain(f"{p} | readers moved") for p in done), whole)
        r["2"] = dict(lost=x, more_than_others=more, moved=b, verdict="TAK" if a["range"][0] >= .5 and more["range"][0] > 0 else "NIE" if a["range"][1] <= .25 and b["range"][1] <= .25 else
                      "wystarczają, ale nie są konieczne" if a["range"][1] <= .25 and b["range"][0] >= .5 else "częściowo")
    else: r["2"] = dict(verdict="częściowo")
    r["3"] = {}
    for h in names + ["readers"]:
        if not back(zero[h]): r["3"][h] = dict(verdict="częściowo albo niepewne"); continue
        a, b = (share(gain(f"{h} {q}"), gain(f"{h} zero")) for q in ("without start", "start only"))
        r["3"][h] = dict(without_start=a, without_rest=b, verdict="częściowo albo niepewne" if not (a["sure"] and b["sure"]) else "TAK" if a["share"] >= .7 and b["share"] <= .3 else "NIE" if a["share"] <= .3 else "częściowo albo niepewne")
    relief, harm, same = gain("note from word"), stat(gain("word | note from token 0", "word | clean")), np.mean([gain(f"note from other text {d}") for d in range(1, cfg["donors"] + 1)], 0); ok = back(zero["readers"])
    s, c = (share(x, gain("readers zero")) if ok else None for x in (relief, same))
    eased = bool(ok and s["share"] >= .7 and s["range"][0] > .5); hurt = harm["mean"] <= -1 and harm["range"][1] < -.5; calm = bool(ok and -.2 <= c["range"][0] and c["range"][1] <= .2); absent = bool(ok and s["range"][1] <= .3 and harm["range"][0] > -.5)
    r["4"] = dict(relief=stat(relief), relief_share=s, harm=harm, other_text=stat(same), other_text_share=c, eased=eased, hurt=hurt, verdict="bez werdyktu, kontrola nie przeszła" if not calm else "TAK" if eased and hurt else "NIE" if absent else "w jedną stronę" if eased or hurt else "niepewne")
    early = gain("early parts from word"); s = share(early, relief) if back(stat(relief)) else None
    r["5"] = dict(relief=stat(early), share_of_note=s, harm=stat(gain("word | early parts from token 0", "word | clean")), verdict="bez werdyktu, sam dopisek nie daje ulgi" if s is None else "TAK" if s["share"] >= .7 and s["range"][0] > .5 else "NIE" if s["range"][1] <= .3 else "częściowo")
    v = [r["1"]["verdict"], r["2"]["verdict"], *(r["3"][h]["verdict"] for h in names), r["4"]["verdict"], r["5"]["verdict"]]
    r["verdict"] = ("nie powtórzyło się" if not r["back"]["ok"] else "hipoteza potwierdzona" if all(x == "TAK" for x in v) else
                    "hipoteza odrzucona" if "NIE" in (v[0], v[1], *v[-2:]) or all(x == "NIE" for x in v[2:-2]) else "częściowo")
    dose = lambda c: float(out[c]["dose"].mean()); line = sorted([(dose(f"readers times {s}"), float(gain(f"readers times {s}").mean())) for s in DOSES] + [(dose("clean"), 0.)]); X, Y = zip(*line)
    points = {c: (dose(c), float(gain(f"{c} | later only").mean())) for c in (*sources, *(f"{p} random {d}" for p in cfg["shaken"] for d in SHAKES))}
    guess = np.interp([p[0] for p in points.values()], X, Y); real = np.array([p[1] for p in points.values()])
    n = len(sources); miss = abs(guess - real)
    r["dose"] = dict(line=line, points=points, error_parts=float(miss[:n].mean()), error_random=float(miss[n:].mean()), outside=sum(not X[0] <= p[0] <= X[-1] for p in points.values()), correlation=float(np.corrcoef(guess, real)[0, 1]) if np.ptp(guess) > 0 and np.ptp(real) > 0 else None)
    r["described"] = {c: stat(gain(c)) for c in out if c in ("readers constant", "readers blind to start") or c.endswith("without start") and c.split()[0] not in (*names, "readers")} | {"word | readers zero": stat(gain("word | readers zero", "word | clean"))}
    return r

def report(r, out, chk, cfg):
    f = lambda s: f"{s['mean']:+.3f} [{s['range'][0]:+.3f} {s['range'][1]:+.3f}]"; g = lambda s: f"{s['share']:.3f} [{s['range'][0]:.3f} {s['range'][1]:.3f}]"; bad = broken(chk)
    if bad: print("\nNOT VALID, a check failed. The verdicts below do not count.")
    print("\nCHECKS", "FAILED " + str(bad) if bad else "OK", *(f"{k}: {v:.1e};" for k, v in chk.items())); print("\nCLEAN")
    for k, v in r["clean"].items(): print("  ", k, *(f"{q}={x:.3f}" for q, x in v.items()))
    print("\n1. WAY", r["1"]["verdict"], json.dumps(r["1"], ensure_ascii=False))
    for p, x in r["sources"].items(): print("  ", p, f(x["gain"]), "| dose", round(float(out[p]["dose"].mean()), 3), "|", "nie powtórzyło się" if not x["again"] else f"later {g(x['later'])} first {g(x['first'])} | {x['way']}")
    print("\n2. READERS", r["2"]["verdict"], *(f"\n   {k} held, lost {g(v)}" for k, v in r["2"].get("lost", {}).items()), "\n   readers minus others", g(r["2"]["more_than_others"]) if "lost" in r["2"] else "", "\n   only the readers moved, kept " + g(r["2"]["moved"]) if "lost" in r["2"] else "")
    print("\n3. READS THE START", *(f"\n   {h} zero {f(r['back']['readers'][h])} | " + (f"without start {g(x['without_start'])} without rest {g(x['without_rest'])} | " if "without_start" in x else "") + x["verdict"] for h, x in r["3"].items()))
    x = r["4"]; print("\n4. TOKEN 0", x["verdict"], "| note from word", f(x["relief"]), g(x["relief_share"]) if x["relief_share"] else "", "| word text with note from token 0", f(x["harm"]), "| note from other text", f(x["other_text"]), g(x["other_text_share"]) if x["other_text_share"] else "")
    x = r["5"]; print("\n5. EARLY PARTS LEAVE THE TRACE", x["verdict"], "| their writes from word", f(x["relief"]), g(x["share_of_note"]) if x["share_of_note"] else "", "| word text with their writes from token 0", f(x["harm"]))
    print("\nDOSE line", *(f"{a:.3f}:{b:+.3f}" for a, b in r["dose"]["line"]), "| error of parts", round(r["dose"]["error_parts"], 3), "of random changes", round(r["dose"]["error_random"], 3), "outside the line", r["dose"]["outside"], "correlation", r["dose"]["correlation"]); print("  ", *(f"{k} {a:.3f}:{b:+.3f};" for k, (a, b) in r["dose"]["points"].items()))
    print("\nDESCRIBED", *(f"\n   {k} {f(v)}" for k, v in r["described"].items())); keys = [k for k in out["clean"] if " on " in k]
    print("\nWATCH, change against clean", *("\n   " + c + " " + " ".join(f"{k}={float((out[c][k] - out['clean'][k]).mean()):+.3f};" for k in keys) for c in (*cfg["sources"], "readers zero", "readers without start", "note from word") if all(k in out[c] for k in keys)))
    print("\nVERDICT", "NOT VALID, a check failed" if bad else r["verdict"], "| back:", json.dumps({k: v for k, v in r["back"].items() if k != "readers"}))

def conditions(cfg, heads):
    """How many runs one block takes, checks included."""
    return len(cfg["sources"]) * (8 + heads) + 2 * len(cfg["shaken"]) * len(SHAKES) + 3 * (len(cfg["readers"]) + 1) + heads - len(cfg["readers"]) + len(DOSES) + cfg["donors"] + 11

def forecast(m, words, cfg):
    """Seconds for everything: one full pass over all layers with its score, times all conditions."""
    net = z.Net(m); rows = build(words, np.zeros((len(words), 1), int))[:cfg["block"]]; at, target = places(rows, words.shape[1]); clean = net.b.clean(rows); t = time.time(); net.score(run(net, clean, start=0), at, target)
    return (time.time() - t) * conditions(cfg, m.cfg.heads) * -(-len(words) // cfg["block"])

def again(path):
    """Judge a raw file, also one of a stopped run: only whole blocks count."""
    d = json.loads(Path(path).read_text("utf-8")); n = d["texts_done"]
    if not n: raise SystemExit("no whole block in this file")
    out = {c: {k: np.array([np.nan if a is None else a for a in v[:n]], float) for k, v in q.items()} for c, q in d["values"].items()}; r = judge(out, d["config"])
    print("TEXTS", n, "of", len(d["words"])); report(r, out, d["checks"], d["config"]); return r

def main(trial):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    began, last = time.time(), [0.]
    def stop():
        if time.time() - began > 75 * 60: raise SystemExit("STOPPED: time limit")
        if Path("/proc/self/statm").exists() and int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") > 6_000_000_000: raise SystemExit("STOPPED: memory limit")
    def tell(t):
        if time.time() - last[0] > 60: last[0] = time.time(); print(round(last[0] - began), "s", t, flush=True)
    if trial:
        from testy2 import CFG, net, texts
        m, cfg = net(0), CFG; words, other, spare = texts(1, 48)
    else:
        folder = z.fetch(None); m = z.causes.identify(z.Model.load(folder), folder); cfg = dict(SMOL, others=m.cfg.heads - len(SMOL["readers"])); words, other = z.texts(m, SEED, TEXTS); spare, _ = z.texts(m, OTHER_SEED, OTHER_TEXTS)
    name = "trial2.json" if trial else "zagadka2.json"
    def write(path, **more):
        """First a new file, then the old one is replaced, so a stop never leaves half a file."""
        d = dict(seed=SEED, config=cfg, words=words.tolist(), other=other.tolist(), files=getattr(m, "files", None)) | more
        Path(path + ".new").write_text(json.dumps(safe(d), ensure_ascii=False, allow_nan=False), "utf-8"); os.replace(path + ".new", path)
    values = lambda out: {c: {k: np.round(v, 6).tolist() for k, v in x.items()} for c, x in out.items()}; shown = [0]
    def save(out, chk, done):
        write("raw-" + name, format="zagadka 2 raw 2", texts_done=done, checks=chk, values=values(out))
        if done != shown[0]: shown[0] = done; print("SAVED raw-" + name, "texts", done, "seconds", round(time.time() - began), flush=True)
    need = forecast(m, words, cfg); print("FORECAST", round(need / 60, 1), "minutes at most", flush=True)
    if need > 60 * 60: raise SystemExit("STOPPED: too slow here, nothing was measured")
    out, chk = measure(m, words, other, spare, cfg, tell, stop, save); bad = broken(chk)
    try: r = judge(out, cfg)
    except ValueError as e: r = dict(why=str(e)); bad = bad or ["judge"]
    if bad: r["verdict"] = "nieważne, kontrola nie przeszła"
    write(name, format="zagadka 2", checks=chk, checks_ok=not bad, result=r, values=values(out))
    print("\nDONE", name, "sha256", hashlib.sha256(Path(name).read_bytes()).hexdigest(), "seconds", round(time.time() - began), "texts", len(words), "conditions", len(out), "numpy", np.__version__, "python", platform.python_version(), flush=True)
    if "1" in r: report(r, out, chk, cfg)
    else: print("NOT VALID", bad, r["why"])

if __name__ == "__main__":
    if sys.argv[1:2] == ["judge"]: sys.stdout.reconfigure(encoding="utf-8", errors="replace"); again(sys.argv[2])
    elif sys.argv[1:] in ([], ["trial"]): main(sys.argv[1:] == ["trial"])
    else: raise SystemExit("usage: zagadka2.py | zagadka2.py trial | zagadka2.py judge RAW.json")
