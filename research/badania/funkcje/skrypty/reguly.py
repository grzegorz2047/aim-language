"""Readable rules for one attention head in the score domain, compared with fixed mixtures of reads. Made-up data only.
Score rule: a(q, .) = softmax over places j <= q of sum_k theta_k * feature_k(q, j), with theta constant over positions and texts."""
import itertools
import numpy as np

LAGS = 8
NAMES = ["first"] + [f"lag{d}" for d in range(LAGS)] + ["same word", "after same word", "punctuation", "log distance", "after punctuation"]

def features(ids, marks, q):
    """[places, features] for one query place q. Uses only visible words, never the attention."""
    j = np.arange(q + 1); before = np.maximum(j - 1, 0); f = np.zeros((q + 1, len(NAMES))); f[0, 0] = 1
    for d in range(LAGS):
        if q - d > 0: f[q - d, 1 + d] = 1
    f[:, 9] = (ids[j] == ids[q]) & (j < q); f[:, 10] = (ids[before] == ids[q]) & (j > 0) & (before < q)
    f[:, 11] = marks[j]; f[:, 12] = np.log1p(q - j); f[:, 13] = marks[before] * (j > 0); return f

def soft(s):
    e = np.exp(s - s.max()); return e / e.sum()

class Rows:
    """Query places of several texts, padded to one length. y: the true write after O, v: the values after O."""
    def __init__(self, texts, places):
        self.text, F, A, V, Y = [], [], [], [], []
        for t, (ids, marks, a, v) in enumerate(texts):
            for q in places: self.text.append(t); F.append(features(ids, marks, q)); A.append(a[q][:q + 1]); V.append(v[:q + 1]); Y.append(a[q][:q + 1] @ v[:q + 1])
        n, J = len(F), max(map(len, F)); pad = lambda xs: np.stack([np.concatenate([x, np.zeros((J - len(x), *x.shape[1:]))]) for x in xs])
        self.text, self.f, self.a, self.v, self.y = np.array(self.text), pad(F), pad(A), pad(V), np.stack(Y); self.on = np.arange(J) < np.array([len(x) for x in F])[:, None]
    def pattern(self, pick, theta, rows=slice(None)):
        s = self.f[rows][..., pick] @ theta; s = np.where(self.on[rows], s, -np.inf); s = np.exp(s - s.max(1, keepdims=True)); return s / s.sum(1, keepdims=True)

def fit_pattern(r, pick, rows, ridge=1e-3, steps=30):
    """Least KL from the true pattern: a convex problem, Newton steps with halving."""
    f, a, th = r.f[rows][..., pick], r.a[rows], np.zeros(len(pick)); n = len(a)
    loss = lambda p, th: -(a * np.log(np.maximum(p, 1e-300))).sum() / n + ridge / 2 * th @ th
    p = r.pattern(pick, th, rows); now = loss(p, th)
    for _ in range(steps):
        mu = np.einsum("nj,njk->nk", p, f); g = np.einsum("nj,njk->k", p - a, f) / n + ridge * th; H = np.einsum("nj,njk,njl->kl", p, f, f, optimize=True) / n - mu.T @ mu / n + ridge * np.eye(len(pick)); d = np.linalg.solve(H, g); t = 1.
        while t > 1e-6:
            q = r.pattern(pick, th - t * d, rows); new = loss(q, th - t * d)
            if new <= now: break
            t /= 2
        else: break
        done = now - new < 1e-10; th, p, now = th - t * d, q, new
        if done: break
    return th

def fit_write(r, pick, rows, th, steps=40, ridge=1e-4):
    """Least squared error of the write after O, each text with equal weight; damped Gauss-Newton from the pattern fit."""
    f, v, y = r.f[rows][..., pick], r.v[rows], r.y[rows]; text = r.text[rows]; w = np.zeros(len(text))
    for t in np.unique(text): w[text == t] = 1 / (y[text == t] ** 2).sum()
    w = np.sqrt(w / len(np.unique(text))); start, damp = th, 1e-2
    def err(th): p = r.pattern(pick, th, rows); e = w[:, None] * (np.einsum("nj,njd->nd", p, v) - y); return p, e, (e ** 2).sum() + ridge * ((th - start) ** 2).sum()
    p, e, now = err(th)
    for _ in range(steps):
        mu = np.einsum("nj,njk->nk", p, f); J = np.einsum("nj,njk,njd->ndk", p, f, v, optimize=True) - np.einsum("nk,nd->ndk", mu, np.einsum("nj,njd->nd", p, v)); J = (w[:, None, None] * J).reshape(-1, len(pick)); H = J.T @ J + ridge * np.eye(len(pick)); g = J.T @ e.ravel() + ridge * (th - start); good = False
        while damp < 1e6:
            new = th - np.linalg.solve(H + damp * np.diag(np.diag(H)), g); q, e2, val = err(new)
            if val < now: good = True; break
            damp *= 4
        if not good: break
        done = now - val < 1e-9; th, p, e, now, damp = new, q, e2, val, damp / 4
        if done: break
    return th

def error(y_hat, r, rows):
    """Relative L2 of the write, per text."""
    t = r.text[rows]; return np.array([np.linalg.norm((y_hat - r.y[rows])[t == k]) / np.linalg.norm(r.y[rows][t == k]) for k in np.unique(t)])

def score_rule(r, rows, most=4, write=True, pool=range(len(NAMES))):
    """Greedy choice of at most `most` features. Each step is judged on texts left out of the fit, inside `rows`."""
    texts = np.unique(r.text[rows]); inside = lambda keep: rows[np.isin(r.text[rows], keep)]; pick, best = [], np.inf
    def cv(c):
        out = []
        for t in texts:
            a, b = inside([x for x in texts if x != t]), inside([t]); th = fit_pattern(r, c, a); p = r.pattern(c, th, b); out.append(error(np.einsum("nj,njd->nd", p, r.v[b]), r, b)[0] ** 2)
        return np.mean(out)
    while len(pick) < most:
        cand = {k: cv(pick + [k]) for k in pool if k not in pick}; k = min(cand, key=cand.get)
        if cand[k] > .98 * best: break
        pick.append(k); best = cand[k]
    th = fit_pattern(r, pick, rows); return pick, fit_write(r, pick, rows, th) if write else th

# Fixed mixtures of reads, the class used so far.
READS = ["first"] + [f"lag{d}" for d in range(LAGS)] + ["last same word", "after last same word", "last punctuation", "mean 4", "mean 8", "mean all"]
def reads(ids, marks, q):
    """[reads, places]: every read is a distribution over places; a missing one falls back to the first place."""
    R = np.zeros((len(READS), q + 1)); R[0, 0] = 1
    for d in range(LAGS): R[1 + d, max(q - d, 0)] = 1
    same = np.nonzero(ids[:q] == ids[q])[0]; R[9, same[-1] if len(same) else 0] = 1; R[10, same[-1] + 1 if len(same) else 0] = 1; m = np.nonzero(marks[:q + 1])[0]; R[11, m[-1] if len(m) else 0] = 1
    R[12, -4:] = 1 / len(R[12, -4:]); R[13, -8:] = 1 / len(R[13, -8:]); R[14] = 1 / (q + 1); return R
def read_values(texts, places): return np.stack([reads(i, m, q) @ v[:q + 1] for i, m, _, v in texts for q in places])

def simplex_fit(G, b, steps=300):
    """Least c'Gc - 2b'c on the simplex by trying every support (few reads)."""
    k = len(b); best = (np.inf, None)
    for n in range(1, k + 1):
        for s in itertools.combinations(range(k), n):
            s = list(s); K = np.block([[G[np.ix_(s, s)] + 1e-9 * np.trace(G) * np.eye(n), np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]]); c = np.linalg.lstsq(K, np.append(b[s], 1), rcond=None)[0][:n]
            if (c < -1e-9).any(): continue
            val = c @ G[np.ix_(s, s)] @ c - 2 * b[s] @ c
            if val < best[0]: z = np.zeros(k); z[s] = c; best = (val, z)
    return best

def mixture(r, X, rows, most=4, signed=False, state=None):
    """Fixed coefficients of at most `most` reads, chosen greedily; with `state` one set of coefficients per value of a yes/no bit."""
    w = np.zeros(len(rows)); text = r.text[rows]
    for t in np.unique(text): w[text == t] = 1 / (r.y[rows][text == t] ** 2).sum()
    st = np.zeros(len(rows), int) if state is None else state[rows].astype(int); out = {}
    parts = {s: (np.einsum("n,nkd,nld->kl", w[st == s], X[rows][st == s], X[rows][st == s], optimize=True), np.einsum("n,nkd,nd->k", w[st == s], X[rows][st == s], r.y[rows][st == s], optimize=True)) for s in np.unique(st)}
    def solve(c):
        total, coef = 0, {}
        for s, (G, b) in parts.items():
            g, h = G[np.ix_(c, c)], b[c]
            if signed: z = np.linalg.solve(g + 1e-6 * np.trace(g) * np.eye(len(c)), h); val = z @ g @ z - 2 * h @ z
            else: val, z = simplex_fit(g, h)
            total += val; coef[s] = z
        return total, coef
    pick = []; now = None
    while len(pick) < most:
        cand = {k: solve(pick + [k]) for k in range(len(READS)) if k not in pick}; k = min(cand, key=lambda q: cand[q][0]); pick.append(k); now = cand[k]
    return pick, now[1]
def mix_write(X, rows, pick, coef, state=None):
    st = np.zeros(len(rows), int) if state is None else state[rows].astype(int); C = np.stack([coef.get(s, next(iter(coef.values()))) for s in st]); return np.einsum("nk,nkd->nd", C, X[rows][:, pick])
