"""Does the harm grow with weak marks? Only saved numbers of the fourth trial, no model. Questions: PYTANIA.md.
Use: slabe.py RAW.json | slabe.py RAW.json table marks | slabe.py RAW.json table harm"""
import hashlib, json, sys
import numpy as np

LOW, MARK, DRAWS = .1, .25, 10000

def ranks(x):
    """Ranks along the last axis, equal values share their mean rank."""
    x = np.atleast_2d(x); out = np.empty(x.shape)
    for i, v in enumerate(x):
        _, inv, n = np.unique(v, return_inverse=True, return_counts=True); out[i] = (np.cumsum(n) - (n - 1) / 2)[inv]
    return out

def corr(a, b):
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    with np.errstate(all="ignore"): return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))

def spearman(x, y): return corr(ranks(x), ranks(y))

def drawn(n, seed=5): return np.random.default_rng(seed).integers(n, size=(DRAWS, n))

def ends(v):
    """95% interval, and how many resamples had no value."""
    ok = np.isfinite(v); return [float(x) for x in np.percentile(v[ok], [2.5, 97.5])] + [int((~ok).sum())]

def relation(x, y):
    """Spearman with its interval over texts and the share of random pairings that are at least as strong."""
    if len(x) < 8 or np.ptp(x) == 0 or np.ptp(y) == 0: return None
    ix = drawn(len(x)); r = float(spearman(x, y)[0]); lo, hi, lost = ends(spearman(x[ix], y[ix]))
    rx, ry = ranks(x)[0], ranks(y)[0]; rng = np.random.default_rng(6); luck = corr(rx[None], np.stack([rng.permutation(ry) for _ in range(DRAWS)]))
    return dict(r=r, lo=lo, hi=hi, n=len(x), lost=lost, chance=float((1 + (abs(luck) >= abs(r) - 1e-12).sum()) / (DRAWS + 1)))

def without(v, others):
    """What is left of the ranks of v after a linear fit on the ranks of the others."""
    r = ranks(v)[0]; X = np.column_stack([np.ones(len(r))] + [ranks(o)[0] for o in others]); return r - X @ np.linalg.lstsq(X, r, rcond=None)[0]

def partial(x, y, others):
    """Spearman of x and y with the others held, and its interval. The fit is made again in every resample."""
    if np.ptp(x) == 0 or np.ptp(y) == 0: return None
    f = lambda q: float(corr(without(x[q], [o[q] for o in others]), without(y[q], [o[q] for o in others])))
    lo, hi, lost = ends(np.array([f(q) for q in drawn(len(x))[:2000]])); return dict(r=f(np.arange(len(x))), lo=lo, hi=hi, n=len(x), lost=lost, chance=None)

def verdict(s): return "nie da się policzyć" if s is None else "rośnie" if s["lo"] > 0 else "maleje" if s["hi"] < 0 else "nie widać związku"

def line(x, y):
    """Least squares line: slope, and the part of the mean harm that is left where x is zero."""
    def f(a, b):
        ma, mb = a.mean(-1), b.mean(-1)
        with np.errstate(all="ignore"): k = ((a - ma[..., None]) * (b - mb[..., None])).sum(-1) / ((a - ma[..., None]) ** 2).sum(-1)
        return k, (mb - k * ma) / mb
    ix = drawn(len(x)); k, left = f(x, y); ks, ls = f(x[ix], y[ix]); return dict(slope=float(k), slope_range=ends(ks)[:2], left=float(left), left_range=ends(ls)[:2], lowest_x=float(x.min()), r=float(corr(x, y)))

def load(path):
    with open(path, encoding="utf-8") as f: d = json.load(f)
    v = d["values"]; n = d["texts_done"]; assert n == len(d["words"]), "unfinished"
    g = lambda c, k: np.array(v[c][k], float)[:n]; zero = "note times 0.0"; L, late = d["config"]["asked"]
    o = dict(L=L, late=late, harm=g(zero, "lead") - g("clean", "lead"), by_word=g(zero, "by word") - g("clean", "by word"), able=g(zero, "lead"), held=g(f"L{L}.MLP held", "lead") - g("clean", "lead"),
             random=g("clean", "lead") - np.mean([g(f"L{L}.MLP random {i}", "lead") for i in range(4)], 0), marks={l: {s: g("marks", f"L{l} at {s}") for s in ("0.0", "0.5", "1.0", "1.5")} for l in (L, late)})
    o["harm at"] = {s: g(zero, "lead") - g("clean" if s == "1.0" else f"note times {s}", "lead") for s in ("0.5", "1.0", "1.5")}
    assert np.allclose(o["by_word"].mean(1), o["harm"], atol=1e-5) and all(np.isfinite(x).all() for x in (o["harm"], o["by_word"], o["random"])), "the words do not give the text"
    return o

def weak(m): return ((m >= LOW) & (m < MARK)).sum(1).astype(float)

def same(o):
    """Texts in which no mark of either part crosses the line in either direction."""
    return np.all([((m["1.0"] >= MARK) == (m["0.0"] >= MARK)).all(1) for m in o["marks"].values()], 0)

def local(o):
    """Inside a text: harm of one predicted word against the growth of the write at three places, all three at once. Means of text and place are removed."""
    m = o["marks"][o["L"]]; g, y = m["1.0"] - m["0.0"], o["by_word"]; half = g.shape[1] // 2; k = np.arange(half - 1)
    flat = lambda a: a - a.mean(1, keepdims=True) - a.mean(0, keepdims=True) + a.mean()
    X = np.stack([flat(g[:, half + k]), flat(g[:, 1 + k]), flat(g[:, k])], -1); Y = flat(y)
    xx, xy = np.einsum("twi,twj->tij", X, X), np.einsum("twi,tw->ti", X, Y); b = np.linalg.solve(xx.sum(0), xy.sum(0)); ix = drawn(len(y))[:4000]; bs = np.linalg.solve(xx[ix].sum(1), xy[ix].sum(1)[..., None])[..., 0]
    return {n: dict(per_tenth=float(b[i] / 10), range=[float(q / 10) for q in np.percentile(bs[:, i], [2.5, 97.5])]) for i, n in enumerate(("słowo bieżące", "słowo do skopiowania", "słowo przed nim"))}, float(1 - ((Y - X @ b) ** 2).sum() / (Y ** 2).sum())

def analyse(o):
    L, late = o["L"], o["late"]; a, z, h = o["marks"][L]["1.0"], o["marks"][L]["0.0"], o["harm"]; W = weak(a) - weak(z); calm = same(o); half = a.shape[1] // 2; grown = (a - z).sum(1)
    strong = [(o["marks"][l]["1.0"] >= MARK).sum(1).astype(float) for l in (L, late)]
    r = dict(texts=len(h), calm=int(calm.sum()), W=W, harm=h, grown=grown, strong=strong, calm_texts=calm, main=relation(W, h), main_calm=relation(W[calm], h[calm]))
    r["other"] = {"po odjęciu mocnych znaczników i jakości kopiowania": partial(W, h, strong + [o["able"]]), "37 tekstów, po odjęciu jakości kopiowania": partial(W[calm], h[calm], [o["able"][calm]]), "jakość kopiowania bez dopisku i szkoda": relation(o["able"], h),
                  "losowa zmiana tej samej długości": relation(W, o["random"]), "suma zmian zapisu": relation(grown, h), "suma zmian zapisu, 37 tekstów": relation(grown[calm], h[calm]), "mocne znaczniki L2": relation(strong[0], h), f"mocne znaczniki L{late}": relation(strong[1], h),
                  "słabe w pierwszych słowach": relation(weak(a[:, :half]) - weak(z[:, :half]), h), "słabe w powtórce": relation(weak(a[:, half:]) - weak(z[:, half:]), h), f"słabe L{late}": relation(weak(o["marks"][late]["1.0"]) - weak(o["marks"][late]["0.0"]), h),
                  **{f"dopisek {s}": relation(weak(o["marks"][L][s]) - weak(z), o["harm at"][s]) for s in ("0.5", "1.5")}}
    r["line"], r["line_calm"] = line(grown, h), line(grown[calm], h[calm]); r["local"], r["local_r2"] = local(o); t = np.argsort(W, kind="stable"); r["thirds"] = [(float(W[q].min()), float(W[q].max()), len(q), float(h[q].mean())) for q in np.array_split(t, 3)]
    return r

def show(r):
    f = lambda s: "brak" if s is None else f"{s['r']:+.3f} [{s['lo']:+.3f} {s['hi']:+.3f}] n={s['n']}" + (f" p={s['chance']:.4f}" if s["chance"] is not None else "") + (f" lost={s['lost']}" if s["lost"] else "")
    print("TEXTS", r["texts"], "calm", r["calm"], "| W min median max", *np.percentile(r["W"], [0, 50, 100]), "| mean harm", round(float(r["harm"].mean()), 3), "calm", round(float(r["harm"][r["calm_texts"]].mean()), 3))
    print("1. ALL TEXTS", verdict(r["main"]), f(r["main"])); print("2. NO MARK CROSSES", verdict(r["main_calm"]), f(r["main_calm"])); print("THIRDS BY W (from, to, texts, mean harm)", *r["thirds"])
    for k, s in r["other"].items(): print("  ", k + ":", f(s))
    for k in ("line", "line_calm"): x = r[k]; print("  ", k, "harm per 1.0 of growth", f"{x['slope']:+.3f} [{x['slope_range'][0]:+.3f} {x['slope_range'][1]:+.3f}]", "| part of the harm left at zero growth", f"{x['left']:+.3f} [{x['left_range'][0]:+.3f} {x['left_range'][1]:+.3f}]", "| smallest growth", round(x["lowest_x"], 3), "| r", round(x["r"], 3))
    print("   INSIDE A TEXT, harm of one word per 0.1 of growth at:", *(f"{k} {x['per_tenth']:+.3f} [{x['range'][0]:+.3f} {x['range'][1]:+.3f}];" for k, x in r["local"].items()), "explained", round(r["local_r2"], 4))
    print("PER TEXT: W, strong L2, strong L11, growth, harm, calm"); print(*(f"{int(a)},{int(b)},{int(c)},{d:.3f},{e:.3f},{int(q)}" for a, b, c, d, e, q in zip(r["W"], *r["strong"], r["grown"], r["harm"], r["calm_texts"])), sep=" ")

def main(a):
    sys.stdout.reconfigure(encoding="utf-8"); f = open(a[0], "rb"); print("RAW sha256", hashlib.sha256(f.read()).hexdigest()); f.close(); o = load(a[0])
    if a[1:] == ["table", "marks"]: print("L2 with the note, thousandths, one text a line"); [print(*(int(round(x * 1000)) for x in t)) for t in o["marks"][o["L"]]["1.0"]]
    elif a[1:] == ["table", "harm"]: print("harm of every predicted word, hundredths, one text a line"); [print(*(int(round(x * 100)) for x in t)) for t in o["by_word"]]
    elif not a[1:]: show(analyse(o))
    else: raise SystemExit("usage: slabe.py RAW.json [table marks|harm]")

if __name__ == "__main__": main(sys.argv[1:])
