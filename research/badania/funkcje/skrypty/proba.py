"""Planted heads: which kind of rule finds them on a text that was left out? usage: proba.py [first seed] [seeds]"""
import sys, time, json
import numpy as np
from reguly import *

def texts(rng, n=6, length=80, vocab=60):
    out = []
    for _ in range(n):
        p = 1 / np.arange(1, vocab + 1); ids = rng.choice(vocab, size=length, p=p / p.sum()); marks = (ids < 3) * 1.; out.append((ids, marks))
    return out
def ix(name): return NAMES.index(name)
def planted(kind, rng, ids, marks, world, noise=None):
    """True pattern of a made-up head."""
    L = len(ids); A = np.zeros((L, L))
    for q in range(L):
        f = features(ids, marks, q); s = rng.standard_normal(q + 1) * (world["noise"] if noise is None else noise)
        if kind == "match or start": s += 7 * f[:, ix("first")] + 8 * f[:, ix("after same word")]
        elif kind == "recent words, some louder": s += 2 * f[:, ix("first")] - 1.5 * f[:, ix("log distance")] + 2.5 * f[:, ix("punctuation")]
        elif kind == "word loudness by id": s += 3 * f[:, ix("first")] + world["loud"][ids[:q + 1]]
        elif kind == "lags 5-7": s += 3 * f[:, ix("first")] + 4 * f[:, ix("lag5")] + 5 * f[:, ix("lag6")] + 4 * f[:, ix("lag7")] + 4.5 * f[:, ix("same word")]
        elif kind == "fixed mixture": A[q, 0] += .4; A[q, max(q - 1, 0)] += .6; continue
        elif kind == "half by place": s += (6 if q >= 72 else 2) * f[:, ix("first")] + 5 * f[:, ix("lag1")]
        elif kind == "hidden pairs": s = world["pairs"][ids[q], ids[:q + 1]] * 2.5
        A[q, :q + 1] = soft(s)
    return A
KINDS = ["match or start", "recent words, some louder", "word loudness by id", "lags 5-7", "fixed mixture", "half by place", "hidden pairs"]

def trial(kind, seed, places=range(64, 80), noise=.5):
    rng = np.random.default_rng([seed, KINDS.index(kind)]); vocab = 60; world = dict(noise=noise, loud=rng.standard_normal(vocab) * 2, pairs=rng.standard_normal((vocab, vocab))); E = rng.standard_normal((vocab, 64)) * np.exp(-np.arange(64) / 12); data = []
    for ids, marks in texts(rng, vocab=vocab):
        v = E[ids] + .3 * rng.standard_normal((len(ids), 64)) * np.exp(-np.arange(64) / 12); v[0] = .3 * E[0]; data.append((ids, marks, planted(kind, rng, ids, marks, world), v))
    r, X = Rows(data, places), read_values(data, places); res = {k: [] for k in ("2 reads", "4 reads", "4 reads signed", "4 reads, bit", "score, pattern", "score, write", "12 free per place", "true rule, no noise")}; chosen = []
    bits = {"same word seen": np.array([(i[:q] == i[q]).any() for i, *_ in data for q in places]), "after punctuation": np.array([bool(m[q - 1]) for _, m, *_ in data for q in places]), "late": np.array([q >= 72 for _ in data for q in places])}
    for t in range(6):
        a, b = np.nonzero(r.text != t)[0], np.nonzero(r.text == t)[0]; put = lambda k, y: res[k].append(float(error(y, r, b)[0]))
        for k, kw in (("2 reads", dict(most=2)), ("4 reads", {}), ("4 reads signed", dict(signed=True))): p, c = mixture(r, X, a, **kw); put(k, mix_write(X, b, p, c))
        fits = {n: mixture(r, X, a, state=s) for n, s in bits.items() if 8 <= s[a].sum() <= len(a) - 8}
        if fits:
            n = min(fits, key=lambda n: (error(mix_write(X, a, *fits[n], bits[n]), r, a) ** 2).mean()); put("4 reads, bit", mix_write(X, b, *fits[n], bits[n]))
        pick, th = score_rule(r, a, write=False); put("score, pattern", np.einsum("nj,njd->nd", r.pattern(pick, th, b), r.v[b])); th = fit_write(r, pick, a, th); put("score, write", np.einsum("nj,njd->nd", r.pattern(pick, th, b), r.v[b])); chosen.append([(NAMES[k], round(float(x), 1)) for k, x in zip(pick, th)])
        y = []
        for n in b: c = np.linalg.lstsq(X[n].T, r.y[n], rcond=1e-10)[0]; y.append(c @ X[n])
        put("12 free per place", np.stack(y)); ids, marks, _, v = data[t]; A = planted(kind, rng, ids, marks, world, 0); put("true rule, no noise", np.stack([A[q][:q + 1] @ v[:q + 1] for q in places]))
    return dict(kind=kind, seed=seed, worst={k: round(max(v), 3) if v else None for k, v in res.items()}, rules=chosen[0])
if __name__ == "__main__":
    first, n, start, noise = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); got = {}
    for kind in KINDS:
        for seed in range(first, first + n): d = trial(kind, seed, range(start, 80), noise); got.setdefault(kind, []).append(d)
        keys = list(got[kind][0]["worst"]); print(f"{kind:26}", *(f"{k}: {np.median([d['worst'][k] if d['worst'][k] is not None else np.nan for d in got[kind]]):.3f} |" for k in keys)); print("      ", got[kind][0]["rules"], flush=True)
