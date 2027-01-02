"""Do marks alone, written without the note, harm copying? Plan: ../PLAN.md.
Needs the debugger at 6f23b2c, and zagadka.py and zagadka2.py of the earlier trials."""
import hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import zagadka as z
from netdbg.model import scale, silu
from zagadka import DRAWS, build, parse_piece, places, safe, stat
from zagadka2 import run, share

SEED, TEXTS, EXACT, DRAWN, DONORS, MARK, QUIET, LIKE = 31011, 64, 1e-4, 8, 4, .1, .05, .2
LIMITS = {"two neurons and the others do not add up": 1e-3, "the state without the note is not as computed": 1e-3, "the state did not change as asked": 1e-3, "a control has another length": 1e-3, "own pass differs from Batch": 1e-3, "writing the same again changes something": 1e-3, "the answer and the note together give other log odds than the usual run": .02, "the same for one word": .2}   # the last two are differences of log odds, in the mean of a text and at one word, not parts
SMOL = dict(block=32, layer=2, pair=(3, 8), neurons=(90, 430), readers=(3, 9), watch=dict(previous=("L16.H0",), after=("L17.H3", "L18.H6", "L18.H7")))
UNKNOWN, BACK = "nierozstrzygnięte", "nie powtórzyło się"
CLEAN, ZERO = "with the note", "without the note"
donor = lambda d: f"pair of text +{d}"
KINDS = {"other neurons": lambda d: f"other neurons {d}", "random direction": lambda d: f"random direction {d}"}
QUESTIONS = ("pair", "mark only", "other words")
REST, WHOLE, MORE, OTHERS = "pair without the mark", "whole answer", "pair times 1.5", "all but the pair"

def measure(m, words, cfg, tell=print, stop=lambda: None, save=lambda *_: None):
    """Every condition on every text. Returns {condition: {measure: one value or one row per text}}, checks.
    "Change": what is added to the write of the MLP of the layer, at every place but the first."""
    net, P, half, layer = z.Net(m), (lambda s: parse_piece(s, m.cfg)), words.shape[1], cfg["layer"]
    n_all, L, ix = len(words), m.layers[layer], list(cfg["neurons"]); others = np.setdiff1d(np.arange(m.cfg.neurons), ix); assert n_all > DONORS
    out, chk = {}, {}
    worst = lambda name, v: chk.__setitem__(name, float(np.maximum(chk.get(name, 0.), v)))   # np.maximum keeps nan
    apart = lambda x, y: abs(x - y).max() / max(abs(y).max(), 1e-30)
    length = lambda x: np.linalg.norm(np.asarray(x, float), axis=-1)
    def words_apart(x, y):
        """The largest error of one word next to the length of that word, or of the median word if that is longer. Without the first place."""
        size = length(y[:, 1:]); return (length(x[:, 1:].astype(float) - y[:, 1:]) / np.maximum(size, np.median(size) + 1e-30)).max()
    far = lambda x, y: float(np.maximum(apart(x[:, 0], y[:, 0]), words_apart(x, y)))   # the first place and every word for itself: a long write cannot hide errors elsewhere
    keep = lambda name, which, **v: [out.setdefault(name, {}).setdefault(k, np.full((n_all, *np.shape(x)[1:]), np.nan)).__setitem__(which, x) for k, x in v.items()]
    def active(x, which):
        """The numbers by which these neurons multiply their output directions when the state before the MLP is x."""
        y = x * scale(x, m.cfg.eps)[..., None] * L.n2; return silu(y @ L.gate[which].T) * (y @ L.up[which].T)
    def rows_of(which): return build(words, np.zeros((n_all, 1), int))[which]
    def note_of(clean):
        x = net.b.join(layer, np.where(np.isin(np.arange(m.cfg.heads), cfg["pair"])[None, :, None, None], clean.z[layer], 0)); x[:, 0] = 0; return x
    blocks = [np.arange(k, min(k + cfg["block"], n_all)) for k in range(0, n_all, cfg["block"])]

    # First every text: what the note changes in the write of the MLP. A donor can be any text, so this comes before the runs.
    T, width, down = 2 * half + 1, m.cfg.width, L.down.T; act, whole, ref, note_size = np.zeros((n_all, T, 2), np.float32), np.zeros((n_all, T, width), np.float32), None, np.zeros((n_all, T))
    for which in blocks:
        stop(); clean = net.b.clean(rows_of(which)); note = note_of(clean); mid1, y1 = clean.mid[layer], clean.mlp[layer]; mid0 = mid1 - note; y0 = net.b.mlp(layer, mid0)
        for x, y in ((mid0, y0), (mid1, y1)): worst("two neurons and the others do not add up", words_apart(active(x, ix) @ down[ix] + active(x, others) @ down[others], y))
        act[which], whole[which], note_size[which] = active(mid1, ix) - active(mid0, ix), y1 - y0, length(note); ref = y1[0, 0].astype(float).copy() if ref is None else ref
        worst("the first place differs between texts", apart(y1[:, 0], np.broadcast_to(ref, y1[:, 0].shape))); del clean, note, mid1, mid0, y1, y0
    act[:, 0] = whole[:, 0] = 0; along = lambda x: x @ ref / (ref @ ref); tell("changes ready")
    first, second = act[..., :1] * down[ix[0]], act[..., 1:] * down[ix[1]]; pair = first + second; size = length(pair); mark = along(pair); sign = np.where(mark < 0, -1., 1.)
    unit = lambda x: x / np.maximum(length(x)[..., None], 1e-30)
    add = {"pair": pair, "mark only": mark[..., None] * ref, REST: pair - mark[..., None] * ref, "mark of the whole answer": along(whole)[..., None] * ref, **{donor(d): np.roll(pair, -d, 0) for d in range(1, DONORS + 1)}, "pair times 0.5": .5 * pair, "pair times 1.5": 1.5 * pair, "pair turned round": -pair,
           "pair spread evenly": np.broadcast_to(pair[:, 1:].mean(1, keepdims=True), pair.shape), "first neuron": first, "second neuron": second, WHOLE: whole, "all but the pair": whole - pair}
    # Controls: one direction for all words and texts, as for the mark, and at every word as long as the change of the pair. Directions that are nearly the mark or the pair itself are left out.
    usual = unit(pair.sum((0, 1))[None])[0]; like = lambda v: max(abs(v @ ref) / np.linalg.norm(ref), abs(v @ usual)); part = act.sum((0, 1)) * length(down[ix]); picked = {k: [] for k in KINDS}
    order = np.random.default_rng([SEED, 0]).permutation(others[length(down[others]) > 0]); mixes = (unit((part[:1, None] * unit(down[i])[None] + part[1:, None] * unit(down[j])[None]))[0] for i, j in zip(order[::2], order[1::2]))
    randoms = (unit(np.random.default_rng([SEED, 1, d]).standard_normal(width)[None])[0] for d in range(1000))
    for kind, source in zip(KINDS, (mixes, randoms)):
        for v in source:
            if len(picked[kind]) < DRAWN and like(v) < LIKE: add[KINDS[kind](len(picked[kind]))] = v * (size * sign)[..., None]; picked[kind].append(like(v))
        if len(picked[kind]) < DRAWN: raise SystemExit("too few directions unlike the mark")
    for name, x in add.items():
        if name.startswith(tuple(KINDS)): worst("a control has another length", (abs(length(x) - size)[:, 1:] / np.maximum(size[:, 1:], 1e-6 * np.linalg.norm(ref))).max())
    add = {k: (ZERO, np.array(v, np.float32)) for k, v in add.items()} | {"note, pair held": (CLEAN, (-pair).astype(np.float32)), "note, mark taken away": (CLEAN, (-mark[..., None] * ref).astype(np.float32))}
    for _, x in add.values(): x[:, 0] = 0
    marked = mark >= MARK; assert not marked[:, 0].any()
    keep("marks", np.arange(n_all), pair=mark[:, 1:], whole=along(whole)[:, 1:], length=size[:, 1:] / np.linalg.norm(ref), first=along(first)[:, 1:], note=note_size[:, 1:]); out["likeness"] = {k: np.tile(v, (n_all, 1)) for k, v in picked.items()}   # the same for every text

    for which in blocks:
        row = np.arange(len(which))[:, None]; rows = rows_of(which); at, target = places(rows, half); assert np.array_equal(target, words[which][:, 1:])
        clean = net.b.clean(rows); note = note_of(clean); seen = {}
        def put(name, base=None, change=None, look=None, **how):
            """Run one condition and keep its scores. base, change: the change is added to the write of the MLP in that run. look: {name: words} whose share of attention is kept."""
            stop(); got, state, look = {}, {}, {"own": marked[which]} if look is None else look; to_first, to = [], {k: [] for k in look}
            def copy(y): state["mlp"] = y.copy()
            def write(y): y[:, 1:] = (seen[base]["mlp"] + change)[:, 1:]
            if base == ZERO or name == ZERO: how["heads"] = {layer: lambda w, a, v: [w[:, h, 1:].fill(0) for h in cfg["pair"]]}
            how["blocks"] = {layer: copy if change is None else write}
            def see(l, x, a, w):
                if l == layer: state["before"] = x + net.b.join(l, w)
                if l == layer + 1: state["next"] = x.copy()
                if cfg["readers"][0] <= l <= cfg["readers"][1]:
                    q = a[row, :, at]; to_first.append(q[..., 0].mean(1)); [to[k].append(np.einsum("nqht,nt->nh", q, on) / q.shape[1]) for k, on in look.items()]
                for kind, q in (("previous", at - 1), ("after", at - half + 1)):
                    for h in map(P, cfg["watch"][kind]):
                        if h.layer == l: got[f"{h} margin"] = (np.log(np.maximum(a[row, h.index, at, q], 1e-30)) - np.log(np.maximum(a[row, h.index, at, 0], 1e-30))).mean(1)   # the scores before the softmax, one minus the other
            x = run(net, clean, see=see, **how); lead, hit = net.score(x, at, target)
            if change is not None:
                old = seen[base]["next"]; error = length(state["next"][:, 1:].astype(float) - old[:, 1:] - change[:, 1:]); least = np.maximum(length(change[:, 1:]).max(1, keepdims=True), np.maximum(1e-3 * np.median(length(old[:, 1:])), 1e-4 * length(old[:, 1:]).max(1, keepdims=True)))   # never below what rounding of the state itself can do
                worst("the state did not change as asked", (error / least).max()); worst("the first place changed", apart(state["next"][:, 0], old[:, 0]))
            if name: keep(name, which, lead=lead.mean(1), hit=hit.mean(1), **{"by word": lead, "to the first place": np.concatenate(to_first, 1)}, **{f"to marks {k}": np.concatenate(v, 1) for k, v in to.items()}, **got)
            return x, state, lead

        x1, seen[CLEAN], lead1 = put(CLEAN, start=layer); worst("own pass differs from Batch", far(x1, clean.last))
        cast = {k: marked[(which + d) % n_all] for d in range(1, DONORS + 1) for k in [str(d)]}
        x0, seen[ZERO], _ = put(ZERO, look={"own": marked[which], **cast}); worst("the state without the note is not as computed", words_apart(seen[ZERO]["before"], clean.mid[layer] - note))
        worst("writing the same again changes something", far(put(None, ZERO, np.zeros_like(note))[0], x0)); off = put(None, ZERO, whole[which] + note)[2] - lead1; worst("the answer and the note together give other log odds than the usual run", abs(off.mean(1)).max()); worst("the same for one word", abs(off).max()); tell(f"texts {which[-1] + 1}/{n_all}, checks")
        for name, (base, change) in add.items():
            d = next((str(d) for d in range(1, DONORS + 1) if name == donor(d)), None); put(name, base, change[which], None if d is None else {"own": cast[d]})
        tell(f"texts {which[-1] + 1}/{n_all}"); del clean, note, x1, x0, seen, lead1; save(out, chk, int(which[-1]) + 1)
    for v in [v for v in out.values() if "lead" in v]:   # a head before the change sees nothing of it
        for k in out[CLEAN]:
            if k.endswith(" margin") and "lead" in v: v.setdefault(k, out[CLEAN][k].copy())
    worst("values that are not finite", sum(int((~np.isfinite(v)).sum()) for x in out.values() for v in x.values())); save(out, chk, n_all)
    return out, chk

def broken(chk):
    return [k for k, v in chk.items() if v is None or not v <= LIMITS.get(k, EXACT)]

def enough(s):
    lo, hi = s["range"]
    return "wystarcza" if lo >= .5 else "nie wystarcza" if hi <= .15 else "po części" if lo >= .15 and hi <= .5 else UNKNOWN

def special(verdict, more, controls, reached, shorter=False):
    """Is this harm that of this direction, and not of any change as long? more: the two differences from the controls. controls: their own shares. reached: draws that harm as much. shorter: the change is shorter than the controls, so controls that harm as much say nothing."""
    if verdict not in ("wystarcza", "po części"): return "nie pytamy"
    if min(s["range"][0] for s in more) >= .15 and max(s["range"][1] for s in controls) < .5 and not reached: return "swoiste"
    return "nieswoiste" if max(s["range"][1] for s in more) <= .15 and min(s["range"][0] for s in controls) >= .15 and not shorter else "swoistość nierozstrzygnięta"

def reading(r):
    """What these numbers say, by the fixed rules of the plan: every question gets its sentence, then one conclusion."""
    q, b = r["questions"], r["beside"]; pair, mark, other = (q[k] for k in QUESTIONS); held = r["with the note"]["note, pair held"]["range"]; kind, kind2 = pair["special if valid"], mark["special if valid"]; low = lambda s: enough(s) == "nie wystarcza"
    size = lambda s: {"wystarcza": "co najmniej połowa szkody", "po części": "od 15% do 50% szkody", "nie wystarcza": "najwyżej 15% szkody"}.get(enough(s), "nierozstrzygnięte"); means = " i ".join(f"{100 * c['mean']['share']:.0f}%" for c in r["controls"].values())
    out = ["reakcja pary bez dopisku: " + size(pair)]
    if kind != "nie pytamy": out.append({"swoiste": "liczy się jej kierunek", "nieswoiste": "inne kierunki tej długości szkodzą co najmniej podobnie"}.get(kind, "nie wiadomo, czy liczy się jej kierunek") + f", inne dają średnio {means}")
    out.append("zatrzymanie pary przy dopisku zabiera co najmniej połowę szkody" if held[0] >= .5 else "zatrzymanie pary przy dopisku zabiera mniej niż połowę szkody" if held[1] < .5 else "nie wiadomo, czy zatrzymanie pary przy dopisku zabiera połowę szkody")
    out.append("sam znacznik z zapisu pary: " + size(mark) + ("" if kind2 == "nie pytamy" else ", liczy się jego kierunek" if kind2 == "swoiste" else ", nie wiadomo, czy liczy się jego kierunek"))
    out.append("zapis pary bez znacznika: " + size(b[REST])); out.append("zmiana pary z innego tekstu, w tych samych miejscach: " + size(other))
    if r["own words more"]["range"][0] >= .15: out.append("zmiana z własnego tekstu szkodzi bardziej niż z cudzego, nie wiadomo, czy chodzi o słowa, czy o cały tekst")
    if enough(pair) != "wystarcza": out += ["zmiana pary razy 1,5: " + size(b[MORE]), "cała reakcja L2.MLP: " + size(b[WHOLE]) + ", bez kontroli tej długości", "reakcja L2.MLP bez pary: " + size(b[OTHERS])]
    if enough(pair) == "wystarcza" and kind == "swoiste" and held[0] >= .5: end = "reakcja pary jest potrzebna i sama daje co najmniej połowę szkody" + (", a robi to znacznik" if enough(mark) == "wystarcza" and kind2 == "swoiste" and low(b[REST]) else "")
    elif held[0] >= .5 and all(map(low, (pair, mark, other, b[REST], b[MORE], b[WHOLE], b[OTHERS]))): end = "reakcja pary jest potrzebna, ale prawie cała szkoda wymaga też dopisku"
    elif kind == "nieswoiste" and kind2 != "swoiste": end = "o znacznikach nic nie wynika"
    else: end = "brak prostego wniosku"
    return out + ["WNIOSEK: " + end]

def ranks(x):
    _, inv, n = np.unique(x, return_inverse=True, return_counts=True); return (np.cumsum(n) - (n - 1) / 2)[inv]

def weights(n, shifts):
    """Resampled texts as counts. A row stands for a pair of texts, one that gets the change and one that gives it, so its weight is the product of both counts."""
    ix = np.random.default_rng(5).integers(n, size=(DRAWS, n)); w = np.stack([np.bincount(i, minlength=n) for i in ix]).astype(float)
    return [w * np.roll(w, -d, 1) for d in shifts]

def ends(v):
    v = v[np.isfinite(v)]; return [float(x) for x in np.percentile(v, [2.5, 97.5])] if len(v) else None

def share_given(costs, harm, w):
    """Part of the harm, mean over the shifts. The interval draws the texts that give and the texts that get."""
    own = np.sqrt(weights(len(harm), [0])[0]); whole = own @ harm / len(harm)
    with np.errstate(all="ignore"): part = np.mean([c @ v / c.sum(1) for v, c in zip(costs, w)], 0); ci = ends(part / whole) if whole.min() > 0 else None   # in a few texts a draw can hold no pair at all, it is then left out
    return dict(share=float(np.mean(costs) / harm.mean()), range=ci or [float("nan")] * 2)

def same_words(a, b):
    """Correlation of two harms over words, without the means of text and place."""
    a, b = (v - v.mean(1, keepdims=True) - v.mean(0) + v.mean() for v in (a, b)); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())) if a.any() and b.any() else None

def follows(x, y, w):
    """Mean rank correlation over the shifts. x, y: one array of texts for each shift."""
    def corr(a, b, c):
        t = c.sum(1); a, b = a - (c @ a / t)[:, None], b - (c @ b / t)[:, None]; return (c * a * b).sum(1) / np.sqrt((c * a * a).sum(1) * (c * b * b).sum(1))
    if any(np.ptp(v) == 0 for v in (*x, *y)): return None
    x, y = [[ranks(v) for v in q] for q in (x, y)]
    with np.errstate(all="ignore"): return dict(r=float(np.mean([corr(a, b, np.ones((1, len(a))))[0] for a, b in zip(x, y)])), range=ends(np.mean([corr(a, b, c) for a, b, c in zip(x, y, w)], 0)))

def nearby(marks, harm, w):
    """Harm of a word per 0.1 of a mark at the word asked from (mean of its two copies, which a donor marks alike) and at the word to copy. Means of text and place are taken away. marks, harm: one array for each shift."""
    half = marks[0].shape[1] // 2; k = np.arange(half - 1); flat = lambda v: v - v.mean(1, keepdims=True) - v.mean(0) + v.mean()
    X = [np.stack([flat(q) for q in ((a[:, half + k] + a[:, k]) / 2, a[:, 1 + k])], 2) for a in marks]; Y = [flat(h) for h in harm]
    A, B = (np.concatenate(v) for v in ([np.einsum("nki,nkj->nij", x, x) for x in X], [np.einsum("nki,nk->ni", x, y) for x, y in zip(X, Y)])); c = np.concatenate(w, 1); total = A.sum(0)
    if np.linalg.cond(total) > 1e10: return None
    b = np.linalg.solve(total, B.sum(0)); left = sum(((y - x @ b) ** 2).sum() for x, y in zip(X, Y)); AA, BB = np.einsum("bn,nij->bij", c, A), c @ B; good = np.linalg.cond(AA) < 1e10; drawn = np.linalg.solve(AA[good], BB[good][..., None])[..., 0]
    near = [np.maximum(np.maximum(a[:, half + k], a[:, 1 + k]), a[:, k]) for a in marks]; group = lambda f: dict(words=int(sum(f(a).sum() for a in near)), harm=float(np.concatenate([h[f(a)] for a, h in zip(near, harm)]).mean()) if any(f(a).any() for a in near) else None)
    return dict(slopes={n: dict(mean=float(b[i] / 10), range=ends(drawn[:, i] / 10)) for i, n in enumerate(("asked from", "to copy"))}, explained=float(1 - left / sum((y ** 2).sum() for y in Y)), marked=group(lambda a: a >= MARK), quiet=group(lambda a: a < QUIET))

def judge(out, cfg):
    if any(not np.isfinite(v).all() for x in out.values() for v in x.values()): raise ValueError("unfinished texts or numbers that are not finite")
    lead = lambda c: out[c]["lead"]; cost = lambda c: lead(ZERO) - lead(c); harm = cost(CLEAN); h = stat(harm); M = out["marks"]; after = [k for k in out[CLEAN] if k.endswith(" margin")]; shifts = range(1, DONORS + 1)
    moved = lambda c: {k: float((out[c][k] - out[ZERO][k]).mean()) for k in after}
    got = {k: cost(k) for k in ("pair", "mark only")}; costs = [cost(donor(d)) for d in shifts]; w = weights(len(harm), shifts)
    each = {kind: [cost(name(d)) for d in range(DRAWN)] for kind, name in KINDS.items()}
    r = dict(harm=h, back=h["mean"] >= 1 and h["range"][0] > 0, questions={}, controls={k: dict(mean=share(np.mean(v, 0), harm), draws=[float(x.mean() / h["mean"]) for x in v], likeness=[float(x) for x in out["likeness"][k][0]]) for k, v in each.items()})
    for k, v in got.items():
        s = share(v, harm); more = {kind: share(v - np.mean(x, 0), harm) for kind, x in each.items()}; reached = int(sum(x >= s["share"] for c in r["controls"].values() for x in c["draws"]))
        r["questions"][k] = s | {"verdict if valid": enough(s), "more": more, "reached": reached, "special if valid": special(enough(s), list(more.values()), [c["mean"] for c in r["controls"].values()], reached, k == "mark only")}
    s = share_given(costs, harm, w); r["questions"]["other words"] = s | {"verdict if valid": enough(s)}; r["own words more"] = share_given([got["pair"] - c for c in costs], harm, w)
    r["beside"] = {c: share(cost(c), harm) for c in out if "lead" in out[c] and c not in (CLEAN, ZERO, "pair", "mark only") and not c.startswith((*KINDS, "note, "))}
    r["with the note"] = {c: share(lead(c) - lead(CLEAN), harm) for c in out if c.startswith("note, ")}
    r["margins"] = {c: moved(c) for c in (CLEAN, "pair", "mark only", *map(donor, shifts))}
    own, given = M["pair"].sum(1), [np.roll(M["pair"].sum(1), -d) for d in shifts]; drawn = np.mean([v for x in each.values() for v in x], 0)
    plain = weights(len(harm), [0]); plain = [np.sqrt(plain[0])]   # a text with itself: its own count
    r["follows"] = {"given marks": follows(given, costs, w), "own marks": follows([own] * DONORS, costs, w), "harm of the controls, own marks": follows([own], [drawn], plain), "harm of the note, own marks": follows([own], [harm], plain), "harm of the note, length of the note": follows([M["note"].mean(1)], [harm], plain), "length of the note, own marks": follows([own], [M["note"].mean(1)], plain)}
    r["nearby"] = nearby([np.roll(M["pair"], -d, 0) for d in shifts], [out[ZERO]["by word"] - out[donor(d)]["by word"] for d in shifts], w)
    words = lambda c: out[ZERO]["by word"] - out[c]["by word"]; r["same words"] = {"pair": same_words(words("pair"), words(CLEAN)), "mark only": same_words(words("mark only"), words(CLEAN)), **{k: float(np.mean(v)) if None not in v else None for k, v in ((k, [same_words(words(f(d)), words(CLEAN)) for d in range(DRAWN)]) for k, f in KINDS.items())}}
    on = M["pair"] >= MARK; part = lambda x: float((x ** 2).sum()); r["marks"] = dict(words=int(on.size), marked=int(on.sum()), texts=int(on.any(1).sum()), fewest=int(on.sum(1).min()), most=int(on.sum(1).max()), pair_of_whole=float(M["pair"].sum() / M["whole"].sum()) if M["whole"].sum() else None, first_of_pair=float(M["first"].sum() / M["pair"].sum()) if M["pair"].sum() else None, pair_along_mark=part(M["pair"]) / part(M["length"]) if part(M["length"]) else None)
    look = lambda c, k, base="own": [(out[c][k] - out[ZERO][k if k == "to the first place" else f"to marks {base}"]).mean(0)]; r["attention"] = {}
    for c, bases in ((CLEAN, ["own"]), ("pair", ["own"]), ("mark only", ["own"]), ("other words", list(map(str, shifts)))):
        names = list(map(donor, shifts)) if c == "other words" else [c]; change = lambda k: np.mean([look(n, k, b)[0] for n, b in zip(names, bases)], 0); first, marks = change("to the first place"), change("to marks own"); before = np.mean([out[ZERO][f"to marks {b}"].mean(0) for b in bases], 0)
        heads = m_heads(cfg, len(first)); top = np.argsort(-marks)[:5]; r["attention"][c] = dict(first=float(first.mean()), marks=float(marks.mean()), marks_before=float(before.mean()), heads_up=int((marks > .01).sum()), heads=len(marks), top={heads[i]: [float(before[i]), float(marks[i]), float(first[i])] for i in top})
    r["verdicts"] = {k: q["verdict if valid"] for k, q in r["questions"].items()} | {k + ", this direction": q["special if valid"] for k, q in r["questions"].items() if "more" in q} if r["back"] else BACK; r["reading if valid"] = reading(r)
    return r

def m_heads(cfg, n):
    """Names of the heads whose attention is kept, in order."""
    a, b = cfg["readers"]; per = n // (b - a + 1); return [f"L{l}.H{h}" for l in range(a, b + 1) for h in range(per)]

def report(r, chk, cfg):
    f = lambda s: "none" if s is None else f"{s.get('mean', s.get('r')):+.3f} " + ("[no interval]" if s["range"] is None else f"[{s['range'][0]:+.3f} {s['range'][1]:+.3f}]"); g = lambda s: f"{s['share']:.3f} [{s['range'][0]:.3f} {s['range'][1]:.3f}]"
    bad = broken(chk); ok = isinstance(r["verdicts"], dict) and not bad; v = lambda x: x if ok else "(nie liczy się) " + x; num = lambda x: "none" if x is None else f"{x:.3f}"
    if bad: print("\nNOT VALID, a check failed. The verdicts below do not count.")
    print("\nCHECKS", "FAILED " + str(bad) if bad else "OK", *(f"{k}: {x:.1e};" if x is not None else f"{k}: none;" for k, x in chk.items()))
    print("\nHARM of the note", f(r["harm"]), "ok" if r["back"] else BACK); x = r["marks"]
    print("   words where the pair's answer is a mark of at least", MARK, x["marked"], "of", x["words"], "| texts with any", x["texts"], "| in one text", x["fewest"], "to", x["most"], "| the pair writes", num(x["pair_of_whole"]), "of all growth along the mark, the first neuron", num(x["first_of_pair"]), "of that | part of the pair's squared length along the mark", num(x["pair_along_mark"]))
    print("\nQUESTIONS. Harm of the change written without the note, as a part of the harm of the note")
    for k, q in r["questions"].items(): print(f"   {k}:", v(q["verdict if valid"]), g(q), *([] if "more" not in q else ["| is it this direction:", v(q["special if valid"]), *(f"| minus {n} {g(s)}" for n, s in q["more"].items()), "| draws that harm as much:", q["reached"]]))
    print("   the pair at its own words minus the pair at other words", g(r["own words more"]))
    print("   controls as long as the pair's change"); [print(f"      {k}: mean", g(c["mean"]), "| draws (cosine with the mark or the pair)", *(f"{x:.3f} ({y:.2f})" for x, y in sorted(zip(c["draws"], c["likeness"])))) for k, c in r["controls"].items()]
    print("\nBESIDE, no verdicts"); [print(f"   {k}", g(s)) for k, s in r["beside"].items()]; print("   with the note, part of the harm that disappears:", *(f"{k[6:]} {g(s)};" for k, s in r["with the note"].items()))
    print("   rank correlations.", *(f"{k}: {f(s)};" for k, s in r["follows"].items())); y = r["nearby"]
    if y: print("   harm of one word per 0.1 of a mark from another text:", *(f"{k} {f(s)};" for k, s in y["slopes"].items()), "explained", num(y["explained"]), "| words with such a mark at one of the three places", y["marked"]["words"], "harm", num(y["marked"]["harm"]) + ", words with less than", QUIET, "at all three", y["quiet"]["words"], "harm", num(y["quiet"]["harm"]))
    print("   does it harm the same words as the note, correlation over words without the means of text and place:", *(f"{k} {num(x)};" for k, x in r["same words"].items()))
    print("   scores of the copying heads before the softmax, previous word minus start for", ", ".join(cfg["watch"]["previous"]) + ", copied place minus start for", ", ".join(cfg["watch"]["after"]) + ", change from the run without the note"); [print(f"      {c}:", *(f"{k.split()[0]} {x:+.3f};" for k, x in s.items())) for c, s in r["margins"].items()]
    print("   attention of the heads in layers", *cfg["readers"], "from the words asked from. Mean change from the run without the note")
    for c, x in r["attention"].items(): print(f"      {c}: to the first place {x['first']:+.3f}, to marked words {x['marks']:+.3f} from {x['marks_before']:.3f}; heads that look there more by 0.01: {x['heads_up']} of {x['heads']}. Most:", *(f"{h} {a:.2f}{b:+.2f} (first {q:+.2f});" for h, (a, b, q) in x["top"].items()))
    print("\nVERDICTS", "NOT VALID, a check failed" if bad else json.dumps(r["verdicts"], ensure_ascii=False))
    print("READING", v("; ".join(r["reading if valid"])))

def table(out, d=None):
    """One line for a text, to carry the main numbers to another computer."""
    if d and d["texts_done"] < len(d["words"]): print("STOPPED RUN, texts", d["texts_done"], "of", len(d["words"]))
    if d and broken(d["checks"]): print("NOT VALID, a check failed", broken(d["checks"]))
    M, lead = out["marks"], lambda c: out[c]["lead"]; cols = {"without the note": lead(ZERO), "harm": lead(ZERO) - lead(CLEAN), **{k: lead(ZERO) - lead(k) for k in ("pair", "mark only", *(donor(d) for d in range(1, DONORS + 1)))}, **{k: lead(ZERO) - np.mean([lead(f(d)) for d in range(DRAWN)], 0) for k, f in KINDS.items()}, "own marks": M["pair"].sum(1), "length of the note": M["note"].mean(1)}
    lines = [" | ".join(cols), *(" ".join(f"{v[i]:.3f}" for v in cols.values()) for i in range(len(M["pair"])))]; t = "\n".join(lines) + "\n"; print(t + "sha256 of the table", hashlib.sha256(t.encode()).hexdigest())

def conditions():
    """How many runs one block takes at most, checks included. The clean passes of both rounds count as two each."""
    return 4 + 4 + 2 + DONORS + 10 + 2 * DRAWN + 2

def forecast(m, words, cfg):
    """Seconds for everything: one full pass over all layers with its score, times all conditions."""
    net = z.Net(m); rows = build(words, np.zeros((len(words), 1), int))[:cfg["block"]]; at, target = places(rows, words.shape[1]); clean = net.b.clean(rows); t = time.time(); net.score(run(net, clean, start=0), at, target)
    return (time.time() - t) * conditions() * -(-len(words) // cfg["block"])

def load(path):
    """Values, settings and checks of a raw file, also of a stopped run: only whole blocks count."""
    d = json.loads(Path(path).read_text("utf-8")); n = d["texts_done"]
    if not n: raise SystemExit("no whole block in this file")
    out = {c: {k: np.array(v[:n], float) for k, v in q.items()} for c, q in d["values"].items()}
    for v in out.values():
        for k in out[CLEAN]:
            if k.endswith(" margin") and "lead" in v: v.setdefault(k, out[CLEAN][k])
    return d, n, out

def again(path):
    d, n, out = load(path)
    if n < len(d["words"]): print("STOPPED RUN, texts", n, "of", len(d["words"]), d["checks"]); return dict(verdicts="bieg przerwany, bez werdyktów")   # donors can be texts that have no runs of their own
    try: r = judge(out, d["config"])
    except ValueError as e: print("NOT VALID", e, d["checks"]); return dict(why=str(e), verdicts="nieważne, kontrola nie przeszła")
    if broken(d["checks"]): r["verdicts"] = "nieważne, kontrola nie przeszła"
    print("TEXTS", n); report(r, d["checks"], d["config"]); return r

def main(trial):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace"); began, last = time.time(), [0.]; name = "trial5.json" if trial else "zagadka5.json"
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
        from testy5 import CFG, net, texts
        m, cfg, words = net(0), CFG, texts(1, 48)
    else: folder = z.fetch(None); m = z.causes.identify(z.Model.load(folder), folder); cfg = SMOL; words, _ = z.texts(m, SEED, TEXTS)
    def write(path, **more):
        """First a new file, then the old one is replaced, so a stop never leaves half a file."""
        d = dict(seed=SEED, config=cfg, words=words.tolist(), files=getattr(m, "files", None)) | more
        Path(path + ".new").write_text(json.dumps(safe(d), ensure_ascii=False, allow_nan=False), "utf-8"); os.replace(path + ".new", path)
    values = lambda out: {c: {k: np.round(v, 6).tolist() for k, v in x.items()} for c, x in out.items()}; shown = [0]
    def save(out, chk, done):
        write("raw-" + name, format="zagadka 5 raw 1", texts_done=done, checks=chk, values=values(out))
        if done != shown[0]: shown[0] = done; print("SAVED raw-" + name, "texts", done, "seconds", round(time.time() - began), flush=True)
    expected = forecast(m, words, cfg); print("FORECAST", round(expected / 60, 1), "minutes at most", flush=True)
    if expected > 24 * 60: raise SystemExit("STOPPED: too slow here, nothing was measured")
    out, chk = measure(m, words, cfg, tell, stop, save); bad = broken(chk); out = {c: {k: np.round(np.asarray(v, float), 6) for k, v in x.items()} for c, x in out.items()}   # the saved numbers are the judged ones
    try: r = judge(out, cfg)
    except ValueError as e: r = dict(why=str(e)); bad = bad or ["judge"]
    if bad: r["verdicts"] = "nieważne, kontrola nie przeszła"
    write(name, format="zagadka 5", checks=chk, checks_ok=not bad, result=r)
    print("\nDONE", name, "sha256", hashlib.sha256(Path(name).read_bytes()).hexdigest(), "raw", hashlib.sha256(Path("raw-" + name).read_bytes()).hexdigest(), "seconds", round(time.time() - began), "texts", len(words), "conditions", sum("lead" in x for x in out.values()), "numpy", np.__version__, "python", platform.python_version(), flush=True)
    if "questions" in r: report(r, chk, cfg)
    else: print("NOT VALID", bad, r["why"], chk)

if __name__ == "__main__":
    if sys.argv[1:2] in (["judge"], ["table"]) and len(sys.argv) == 3: sys.stdout.reconfigure(encoding="utf-8", errors="replace"); again(sys.argv[2]) if sys.argv[1] == "judge" else table(*load(sys.argv[2])[::-2])
    elif sys.argv[1:] in ([], ["trial"]): main(sys.argv[1:] == ["trial"])
    else: raise SystemExit("usage: zagadka5.py | zagadka5.py trial | zagadka5.py judge RAW.json | zagadka5.py table RAW.json")
