"""Does the harm of the note need the answer of L2.MLP or L11.MLP to it? Plan: ../PLAN.md.
Needs the debugger at 6f23b2c, and zagadka.py and zagadka2.py of the earlier trials."""
import hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import zagadka as z
from netdbg.model import scale, silu
from zagadka import build, interval, parse_piece, places, safe, stat
from zagadka2 import run, share

SEED, TEXTS, EXACT, DRAWN, LEVELS, MARK = 31009, 64, 1e-4, 4, (.1, .25, .5), .25
LIMITS = {"two neurons and the others do not add up": 1e-3, "the note does not have the size asked for": 1e-3, "a random change has another length": 1e-3}
DOSES = (0., .5, 1., 1.5)
SMOL = dict(block=32, layer=2, pair=(3, 8), asked=(2, 11), beside=(10, 12), neurons=(90, 430), together=(2, 15), copying=(16, 18),
            watch=dict(previous=("L16.H0",), after=("L17.H3", "L18.H6", "L18.H7")),
            curve=(2.934, 2.921, 2.895, 2.809, 2.714, 2.414, 1.878, 1.099, 0.))   # the third trial: harm avoided when the note is 0, 1/8, ... 1 of its size
UNKNOWN, BACK = "nierozstrzygnięte", "nie powtórzyło się"
dose = lambda s: "clean" if s == 1 else f"note times {s}"
held = lambda l: f"L{l}.MLP held"

def measure(m, words, cfg, tell=print, stop=lambda: None, save=lambda *_: None):
    """Every condition on every text. Returns {condition: {measure: one value or one row per text}}, checks.
    "Held": the part writes at every place but the first what it writes in the run without the note, while the note itself stays."""
    net, P, half, layer, last = z.Net(m), (lambda s: parse_piece(s, m.cfg)), words.shape[1], cfg["layer"], m.cfg.layers
    n_all, later = len(words), range(layer, last); out, chk, ref = {}, {}, {}
    worst = lambda name, v: chk.__setitem__(name, float(np.maximum(chk.get(name, 0.), v)))   # np.maximum keeps nan
    apart = lambda x, y: abs(x - y).max() / max(abs(y).max(), 1e-30)
    far = lambda x, y: float(np.maximum(apart(x, y), apart(x[:, 1:], y[:, 1:])))   # the first place can be so large that it hides errors at the words. Used only for the last state
    def words_apart(x, y):
        """The largest error of one word next to the length of that word, or of the median word if that is longer. Large marked words cannot hide it. Without the first place."""
        x, y = x[:, 1:].astype(float), y[:, 1:].astype(float); size = np.linalg.norm(y, axis=-1); return (np.linalg.norm(x - y, axis=-1) / np.maximum(size, np.median(size) + 1e-30)).max()
    keep = lambda name, which, **v: [out.setdefault(name, {}).setdefault(k, np.full((n_all, *np.shape(x)[1:]), np.nan)).__setitem__(which, x) for k, x in v.items()]

    def times(s):
        """Multiply the writes of the pair at every place but the first."""
        def f(w, a, v):
            for h in cfg["pair"]: w[:, h, 1:] *= np.float32(s)
        return f
    def setter(value):
        """Write these numbers at every place but the first."""
        def f(w, *_): w[..., 1:, :] = value[..., 1:, :]
        return f
    def two(l, x):
        """What the two named neurons of this MLP write when the state before it is x."""
        L, ix = m.layers[l], list(cfg["neurons"]); y = x * scale(x, m.cfg.eps)[..., None] * L.n2
        return (silu(y @ L.gate[ix].T) * (y @ L.up[ix].T)) @ L.down[:, ix].T

    for k in range(0, n_all, cfg["block"]):
        which = np.arange(k, min(k + cfg["block"], n_all)); row = np.arange(len(which))[:, None]
        rows = build(words, np.zeros((n_all, 1), int))[which]; at, target = places(rows, half); assert np.array_equal(target, words[which][:, 1:])
        clean = net.b.clean(rows); note = net.b.join(layer, np.where(np.isin(np.arange(m.cfg.heads), cfg["pair"])[None, :, None, None], clean.z[layer], 0)); note[:, 0] = 0

        def put(name, full=False, **how):
            """Run one condition. Keep the score and the watched attention. full: also return every write from the layer of the note on, and keep the score of every word."""
            stop(); got, heads_w, mlp_w, blocks = {}, {}, {}, how.pop("blocks", {})
            if full:
                def copy(l):
                    def f(y):
                        if l in blocks: blocks[l](y)
                        mlp_w[l] = y.copy()
                    return f
                how["blocks"] = {l: copy(l) for l in later}
            elif blocks: how["blocks"] = blocks
            def see(l, x, a, w):
                if full and l >= layer: heads_w[l] = w.copy()
                if full and l == layer: heads_w["after"] = x + net.b.join(l, w)   # the state that the MLP of this layer gets
                for kind, q in (("previous", at - 1), ("after", at - half + 1)):
                    for h in map(P, cfg["watch"][kind]):
                        if h.layer == l:
                            near, start = a[row, h.index, at, q], a[row, h.index, at, 0]
                            got[f"{h} margin"] = (np.log(np.maximum(near, 1e-30)) - np.log(np.maximum(start, 1e-30))).mean(1)   # the scores before the softmax, one minus the other
            x = run(net, clean, see=see, **how); lead, hit = net.score(x, at, target)
            if name: keep(name, which, lead=lead.mean(1), hit=hit.mean(1), **got, **({"by word": lead} if full else {}))
            return x, heads_w, mlp_w

        # The size of the note, and the marks: the write at every word along the write of the same part at the first place.
        x1, _, one = put("clean", True, start=layer); worst("own pass differs from Batch", far(x1, clean.last))
        zero_x, zero_w, zero = put(dose(0.), True, heads={layer: times(0)}); writes, after = {1.: one, 0.: zero}, {0.: zero_w.pop("after")}
        for s in DOSES:
            if s not in writes: _, w, y = put(dose(s), True, heads={layer: times(s)}); writes[s], after[s] = {l: y[l] for l in cfg["asked"]}, w["after"]; del w, y
        for s, x in after.items(): worst("the note does not have the size asked for", words_apart(x, clean.mid[layer] - np.float32(1 - s) * note))
        for l in cfg["asked"]:
            r = ref.setdefault(l, one[l][0, 0].astype(float).copy())
            for s in DOSES:
                y = writes[s][l]; worst("the first place differs between texts or sizes", apart(y[:, 0], np.broadcast_to(r, y[:, 0].shape)))
                y = y[:, 1:].astype(float); keep("marks", which, **{f"L{l} at {s}": y @ r / (r @ r), f"L{l} length at {s}": np.linalg.norm(y, axis=-1) / np.linalg.norm(r)})
        keep("marks", which, **{f"L{l} first length": np.full(len(which), np.linalg.norm(ref[l])) for l in cfg["asked"]})
        writes.clear(); tell(f"texts {which[-1] + 1}/{n_all}, sizes")

        # Checks of the method itself.
        worst("writing the same again changes something", far(put(None, blocks={l: setter(one[l]) for l in later})[0], clean.last))
        worst("the note at its usual size changes something", far(put(None, heads={layer: times(1)})[0], clean.last))
        worst("writing everything does not give the run without the note", far(put(None, heads={l: setter(zero_w[l]) for l in later}, blocks={l: setter(zero[l]) for l in later})[0], zero_x))
        del zero_w, zero_x, x1

        # One part at a time no longer answers to the note.
        for l in later: put(held(l), blocks={l: setter(zero[l])})
        a, b = cfg["together"]; put("together held", blocks={l: setter(zero[l]) for l in range(a, b + 1)})
        mid0 = after[0.]; t1, t0 = two(layer, clean.mid[layer]), two(layer, mid0); keep("marks", which, **{f"L{layer} two neurons at 1.0": t1[:, 1:].astype(float) @ ref[layer] / (ref[layer] @ ref[layer])} if layer in ref else {})
        others = list(np.setdiff1d(np.arange(m.cfg.neurons), cfg["neurons"])); L = m.layers[layer]
        for t, x, whole in ((t0, mid0, zero), (t1, clean.mid[layer], one)):
            y = x * scale(x, m.cfg.eps)[..., None] * L.n2; worst("two neurons and the others do not add up", words_apart(t + (silu(y @ L.gate[others].T) * (y @ L.up[others].T)) @ L.down[:, others].T, whole[layer]))
        put("two neurons held", blocks={layer: setter(one[layer] - t1 + t0)}); tell(f"texts {which[-1] + 1}/{n_all}, parts")

        # The same length of change at every word, in a direction drawn for that word.
        for l in cfg["asked"]:
            change = np.linalg.norm((zero[l] - one[l]).astype(float), axis=-1, keepdims=True)
            for d in range(DRAWN):
                g = np.stack([np.random.default_rng([SEED, l, d, int(t)]).standard_normal(one[l].shape[1:]) for t in which]); g *= change / np.linalg.norm(g, axis=-1, keepdims=True)
                new = (one[l] + g).astype(np.float32); size = np.linalg.norm((new - one[l]).astype(float), axis=-1)[:, 1:]; c = change[:, 1:, 0]
                worst("a random change has another length", (abs(size - c) / np.maximum(c, 1e-6 * np.linalg.norm(one[l], axis=-1)[:, 1:] + 1e-30)).max())
                put(f"L{l}.MLP random {d}", blocks={l: setter(new)})
        del clean, one, zero, mid0, after, t1, t0, t, x, whole, y, g, new; tell(f"texts {which[-1] + 1}/{n_all}, random"); save(out, chk, int(which[-1]) + 1)
    for v in out.values():   # a part after the watched head cannot change it
        for k in out["clean"]:
            if k.endswith(" margin") and "lead" in v: v.setdefault(k, out["clean"][k].copy())
    worst("values that are not finite", sum(int((~np.isfinite(v)).sum()) for x in out.values() for v in x.values())); save(out, chk, n_all)
    return out, chk

def broken(chk):
    return [k for k, v in chk.items() if v is None or not v <= LIMITS.get(k, EXACT)]

def need(s):
    """The verdict of question B for a share with its interval."""
    lo, hi = s["range"]
    return "potrzebna" if lo >= .5 else "niepotrzebna" if hi <= .15 else "po części" if lo >= .15 and hi <= .5 else UNKNOWN

def weaker(s, curve):
    """How much weaker the note would have to be to avoid the same part of the harm, by the curve of the third trial."""
    c = np.array(curve) / curve[0]; return float(1 - np.interp(-min(max(s, 0), 1), -c, np.linspace(0, 1, len(c))))

def differs(a, b):
    """L11 next to its two neighbours, from the intervals of the two differences."""
    (a0, a1), (b0, b1) = a["range"], b["range"]; return "większa niż obie" if min(a0, b0) >= .15 else "jak sąsiednie" if min(a0, b0) >= -.15 and max(a1, b1) <= .15 else UNKNOWN

def judge(out, cfg):
    if any(not np.isfinite(v).all() for x in out.values() for v in x.values()): raise ValueError("unfinished texts or numbers that are not finite")
    lead = lambda c: out[c]["lead"]; gain = lambda c: lead(c) - lead("clean"); harm = gain(dose(0.)); h = stat(harm); marks = out["marks"]; half = marks[f"L{cfg['asked'][0]} at 1.0"].shape[1] // 2
    after = [k for k in out["clean"] if k.endswith(" margin")]
    r = dict(harm=h, back=h["mean"] >= 1 and h["range"][0] > 0, sizes={str(s): stat(gain(dose(s))) for s in DOSES}, margins={k: dict(clean=float(out["clean"][k].mean()), **{str(s): float((out[dose(s)][k] - out["clean"][k]).mean()) for s in DOSES if s != 1}) for k in after})

    # A
    r["A"], same, grown = {}, np.ones(len(harm), bool), np.zeros(len(harm)); rest = lambda on: dict(texts=int(on.sum()), harm=float(harm[on].mean()) if on.any() else None)
    for l in cfg["asked"]:
        on = {s: marks[f"L{l} at {s}"] >= MARK for s in DOSES}; still = (on[0.] == on[1.]).all(1); same &= still; change = abs(marks[f"L{l} at 1.0"] - marks[f"L{l} at 0.0"]).max(1); grown = np.maximum(grown, change)
        r["A"][f"L{l}"] = dict(first_length=float(marks[f"L{l} first length"].mean()), words=int(on[1.].size // 2),
            count={str(s): {str(c): [int((marks[f"L{l} at {s}"][:, q] >= c).sum()) for q in (slice(0, half), slice(half, None))] for c in LEVELS} for s in DOSES},
            texts_with_any={str(s): int(on[s].any(1).sum()) for s in DOSES}, added=[int((on[1.] & ~on[0.])[:, q].sum()) for q in (slice(0, half), slice(half, None))], removed=[int((on[0.] & ~on[1.])[:, q].sum()) for q in (slice(0, half), slice(half, None))],
            longest={str(s): float(marks[f"L{l} length at {s}"].max()) for s in DOSES}, no_mark_changes=rest(still) | dict(largest_change_there=float(change[still].max()) if still.any() else None), every_change_below_01=rest(change < .1))
    r["A"]["either"] = dict(no_mark_changes=rest(same), every_change_below_01=rest(grown < .1))
    k = f"L{cfg['layer']} two neurons at 1.0"
    if k in marks:
        full = marks[f"L{cfg['layer']} at 1.0"]; on = full >= MARK; new = on & (marks[f"L{cfg['layer']} at 0.0"] < MARK); r["A"]["two neurons"] = {n: float((marks[k][q] / full[q]).mean()) if q.any() else None for n, q in (("all", on), ("added", new))}

    # B
    def part(c): s = share(gain(c), harm); return s | dict(as_a_note_weaker_by=weaker(s["share"], cfg["curve"]), margins={k: float((out[c][k] - out["clean"][k]).mean()) for k in after})
    r["map"] = {c: part(c) for c in out if c.endswith(".MLP held")}; r["together"] = part("together held"); whole = gain(held(cfg["layer"])); r["two"] = part("two neurons held") | dict(of_the_whole_part=share(gain("two neurons held"), whole) if stat(whole)["range"][0] > .05 * h["mean"] else None)
    r["B"] = {}
    for l in cfg["asked"]:
        drawn = np.mean([gain(f"L{l}.MLP random {d}") for d in range(DRAWN)], 0); x = r["map"][held(l)]; r["B"][f"L{l}"] = {"share": x, "verdict if valid": need(x), "random": share(drawn, harm), "more than random": share(gain(held(l)) - drawn, harm), "holding makes it worse": x["range"][1] < -.15}
    l = cfg["asked"][1]; r["beside"] = {f"L{l} minus L{q}": share(gain(held(l)) - gain(held(q)), harm) for q in cfg["beside"]}; r["differs"] = differs(*r["beside"].values()) if r["B"][f"L{l}"]["verdict if valid"] in ("potrzebna", "po części") else "nie pytamy"
    r["verdicts"] = {k: x["verdict if valid"] for k, x in r["B"].items()} if r["back"] else BACK
    return r

def report(r, chk, cfg):
    f = lambda s: f"{s['mean']:+.3f} [{s['range'][0]:+.3f} {s['range'][1]:+.3f}]"; g = lambda s: f"{s['share']:.3f} [{s['range'][0]:.3f} {s['range'][1]:.3f}]"; bad = broken(chk); ok = isinstance(r["verdicts"], dict); v = lambda x: x if ok and not bad else "(nie liczy się) " + x
    cut = lambda s: " = note weaker by " + ("1.00 or more" if s["share"] >= 1 else f"{s['as_a_note_weaker_by']:.2f}"); num = lambda x: "none" if x is None else f"{x:.3f}"; moved = lambda s: " ".join(f"{k.split()[0]} {x:+.3f};" for k, x in s["margins"].items())
    if bad: print("\nNOT VALID, a check failed. The verdicts below do not count.")
    print("\nCHECKS", "FAILED " + str(bad) if bad else "OK", *(f"{k}: {x:.1e};" if x is not None else f"{k}: none;" for k, x in chk.items()))
    print("\nHARM", f(r["harm"]), "ok" if r["back"] else BACK, *(f"| note {s}: {f(x)}" for s, x in r["sizes"].items()))
    print("   scores of the copying heads before the softmax, previous word minus start for", ", ".join(cfg["watch"]["previous"]) + ", copied place minus start for", ", ".join(cfg["watch"]["after"]), *(f"\n      {k.split()[0]} clean {x['clean']:+.3f}" + "".join(f", note {s}: {x[str(s)]:+.3f}" for s in DOSES if s != 1) for k, x in r["margins"].items()))
    print("\nA. MARKS. Words with at least this part of the write at the first place: first copy, repeat")
    for l, x in r["A"].items():
        if not l.startswith("L"): continue
        print(f"   {l} length at the first place {x['first_length']:.1f}, words in each half {x['words']}"); [print(f"      note {s}:", *(f"{c}: {a}, {b};" for c, (a, b) in q.items()), "texts with any", x["texts_with_any"][s], "| longest write", f"{x['longest'][s]:.3f}") for s, q in x["count"].items()]
        y, q = x["no_mark_changes"], x["every_change_below_01"]; print("      the note adds", x["added"], "removes", x["removed"], "| no mark crosses the line:", y["texts"], "texts, harm", num(y["harm"]) + ", largest change there", num(y["largest_change_there"]), "| every change below 0.1:", q["texts"], "texts, harm", num(q["harm"]))
    y, q = r["A"]["either"]["no_mark_changes"], r["A"]["either"]["every_change_below_01"]; print("   in both parts at once: no mark crosses the line:", y["texts"], "texts, harm", num(y["harm"]), "| every change below 0.1:", q["texts"], "texts, harm", num(q["harm"]))
    if "two neurons" in r["A"]: print("   part of the marks written by the two neurons: all", num(r["A"]["two neurons"]["all"]) + ", added by the note", num(r["A"]["two neurons"]["added"]))
    print("\nB. WHAT THE HARM NEEDS: the part of the harm that disappears when the part is held. The weaker note is read from the curve of the third trial")
    for l, x in r["B"].items():
        beside = "not read, share at most 0.15" if x["share"]["share"] <= .15 else "a random change does not help" if x["random"]["range"][1] < 0 else "more than random " + g(x["more than random"])
        print(f"   {l}.MLP", v(x["verdict if valid"]), g(x["share"]) + cut(x["share"]), "| random change", g(x["random"]), "|", beside, "| margins", moved(x["share"]))
    print("   the two neurons alone", g(r["two"]) + cut(r["two"]), "| of the whole part", g(r["two"]["of_the_whole_part"]) if r["two"]["of_the_whole_part"] else "none", "| margins", moved(r["two"]))
    print("   layers", *cfg["together"], "together", g(r["together"]) + cut(r["together"]), "| margins", moved(r["together"])); print("  ", *(f"{k} {g(x)} |" for k, x in r["beside"].items()), f"L{cfg['asked'][1]} next to them:", r["differs"])
    for c, x in r["map"].items(): l = int(c[1:c.index(".")]); print("     ", c, g(x) + cut(x), "| margins", moved(x), *(["after the copying heads"] if l > cfg["copying"][1] else ["among the copying heads"] if l >= cfg["copying"][0] else []))
    print("\nVERDICTS", "NOT VALID, a check failed" if bad else json.dumps(r["verdicts"], ensure_ascii=False))
    for l, x in r["B"].items():
        if ok and not bad and x["holding makes it worse"]: print(f"   {l}: zatrzymanie pogarsza kopiowanie, więc o własnej szkodzie tej części nic nie wiadomo")

def conditions(cfg, layers):
    """How many runs one block takes at most, checks included. The clean pass counts as two."""
    return 2 + len(DOSES) + 3 + layers - cfg["layer"] + 2 + DRAWN * len(cfg["asked"])

def forecast(m, words, cfg):
    """Seconds for everything: one full pass over all layers with its score, times all conditions."""
    net = z.Net(m); rows = build(words, np.zeros((len(words), 1), int))[:cfg["block"]]; at, target = places(rows, words.shape[1]); clean = net.b.clean(rows); t = time.time(); net.score(run(net, clean, start=0), at, target)
    return (time.time() - t) * conditions(cfg, m.cfg.layers) * -(-len(words) // cfg["block"])

def again(path):
    """Judge a raw file, also one of a stopped run: only whole blocks count."""
    d = json.loads(Path(path).read_text("utf-8")); n = d["texts_done"]
    if not n: raise SystemExit("no whole block in this file")
    out = {c: {k: np.array(v[:n], float) for k, v in q.items()} for c, q in d["values"].items()}
    for v in out.values():
        for k in out["clean"]:
            if k.endswith(" margin") and "lead" in v: v.setdefault(k, out["clean"][k])
    try: r = judge(out, d["config"])
    except ValueError as e: print("NOT VALID", e, d["checks"]); return dict(why=str(e), verdicts="nieważne, kontrola nie przeszła")
    if n < len(d["words"]): r["verdicts"] = "bieg przerwany, opis bez werdyktów"
    if broken(d["checks"]): r["verdicts"] = "nieważne, kontrola nie przeszła"
    print("TEXTS", n, "of", len(d["words"])); report(r, d["checks"], d["config"]); return r

def main(trial):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace"); began, last = time.time(), [0.]; name = "trial4.json" if trial else "zagadka4.json"
    if not trial and any(Path(p).exists() for p in (name, "raw-" + name)): raise SystemExit("already run here: the trial is run once")
    try: import resource; peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024   # the largest so far, in bytes on Linux
    except ImportError: peak = None
    print("memory limit:", "on" if peak else "not available here", flush=True)
    def stop():
        if time.time() - began > 20 * 60: raise SystemExit("STOPPED: time limit")
        if peak and peak() > 6_000_000_000: raise SystemExit("STOPPED: memory limit")
    def tell(t):
        if time.time() - last[0] > 60: last[0] = time.time(); print(round(last[0] - began), "s", t, flush=True)
    if trial:
        from testy4 import CFG, net, texts
        m, cfg, words = net(0), CFG, texts(1, 48)
    else: folder = z.fetch(None); m = z.causes.identify(z.Model.load(folder), folder); cfg = SMOL; words, _ = z.texts(m, SEED, TEXTS)
    def write(path, **more):
        """First a new file, then the old one is replaced, so a stop never leaves half a file."""
        d = dict(seed=SEED, config=cfg, words=words.tolist(), files=getattr(m, "files", None)) | more
        Path(path + ".new").write_text(json.dumps(safe(d), ensure_ascii=False, allow_nan=False), "utf-8"); os.replace(path + ".new", path)
    values = lambda out: {c: {k: np.round(v, 6).tolist() for k, v in x.items()} for c, x in out.items()}; shown = [0]
    def save(out, chk, done):
        write("raw-" + name, format="zagadka 4 raw 1", texts_done=done, checks=chk, values=values(out))
        if done != shown[0]: shown[0] = done; print("SAVED raw-" + name, "texts", done, "seconds", round(time.time() - began), flush=True)
    expected = forecast(m, words, cfg); print("FORECAST", round(expected / 60, 1), "minutes at most, usually two thirds of it", flush=True)
    if expected > 24 * 60: raise SystemExit("STOPPED: too slow here, nothing was measured")
    out, chk = measure(m, words, cfg, tell, stop, save); bad = broken(chk); out = {c: {k: np.round(np.asarray(v, float), 6) for k, v in x.items()} for c, x in out.items()}   # the saved numbers are the judged ones
    try: r = judge(out, cfg)
    except ValueError as e: r = dict(why=str(e)); bad = bad or ["judge"]
    if bad: r["verdicts"] = "nieważne, kontrola nie przeszła"
    write(name, format="zagadka 4", checks=chk, checks_ok=not bad, result=r, values=values(out))
    print("\nDONE", name, "sha256", hashlib.sha256(Path(name).read_bytes()).hexdigest(), "seconds", round(time.time() - began), "texts", len(words), "conditions", sum("lead" in x for x in out.values()), "numpy", np.__version__, "python", platform.python_version(), flush=True)
    if "B" in r: report(r, chk, cfg)
    else: print("NOT VALID", bad, r["why"], chk)

if __name__ == "__main__":
    if sys.argv[1:2] == ["judge"]: sys.stdout.reconfigure(encoding="utf-8", errors="replace"); again(sys.argv[2])
    elif sys.argv[1:] in ([], ["trial"]): main(sys.argv[1:] == ["trial"])
    else: raise SystemExit("usage: zagadka4.py | zagadka4.py trial | zagadka4.py judge RAW.json")
