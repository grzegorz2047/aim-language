"""Written by an independent reviewer. Independent float64 single-text forward, compared with measure() for SMOL names on a 30x9x3 random network."""
import numpy as np, zagadka as z, losowa_siec as e
from netdbg import causes
half = 6; V = e.V
def rep(model, seed, n):
    rng = np.random.default_rng(seed); s = np.stack([rng.choice(np.arange(2, V), half, replace=False) for _ in range(n)])
    return np.concatenate([np.zeros((n, 1), int), s, s], 1)
causes.repeated = rep
m = e.rnd(size=.25, seed=3); c = m.cfg
W = [{k: getattr(l, k).astype(float) for k in ("n1", "q", "k", "v", "o", "n2", "gate", "up", "down")} for l in m.layers]
E = m.emb.astype(float)

def rms(x): return x / np.sqrt((x * x).mean() + c.eps)
def rot(u, t):
    h = c.head // 2; out = u.copy()
    for i in range(h):
        a = t / c.theta ** (2 * i / c.head); out[i] = u[i] * np.cos(a) - u[i + h] * np.sin(a); out[i + h] = u[i + h] * np.cos(a) + u[i] * np.sin(a)
    return out

states = []
def forward(ids, edit=None, push=None, pattern=None, hide=()):
    """edit(l, kind, h, t, write_inner) -> new inner write. Returns state, patterns, inner writes."""
    T = len(ids); x = [E[i].copy() for i in ids]; pats, inner = {}, {}; states[:] = []
    for l in range(c.layers):
        w = W[l]; y = [rms(v) * w["n1"] for v in x]; add = [np.zeros(c.width) for _ in ids]
        Q = [w["q"] @ v for v in y]; K = [w["k"] @ v for v in y]; U = [w["v"] @ v for v in y]
        for h in range(c.heads):
            g = h * c.groups // c.heads; n = c.head; A = np.zeros((T, T))
            q = [rot(Q[t][h * n:h * n + n], t) for t in range(T)]; k = [rot(K[t][g * n:g * n + n], t) for t in range(T)]
            for t in range(T):
                s = np.array([q[t] @ k[u] / np.sqrt(n) for u in range(t + 1)])
                if (l, h) in hide and t > 0: s[0] = -np.inf
                p = np.exp(s - s.max()); A[t, :t + 1] = p / p.sum()
            if pattern and (l, h) in pattern: A = pattern[l, h]
            pats[l, h] = A
            for t in range(T):
                o = sum(A[t, u] * U[u][g * n:g * n + n] for u in range(t + 1)); inner[l, h, t] = o
                if edit: o = edit(l, h, t, o)
                add[t] = add[t] + w["o"][:, h * n:h * n + n] @ o
        x = [a + b for a, b in zip(x, add)]
        if push and push[0] == l and push[1] != "MLP": x[0] = x[0] + push[2]
        for t in range(T):
            y = rms(x[t]) * w["n2"]; a = w["gate"] @ y; o = w["down"] @ (a / (1 + np.exp(-a)) * (w["up"] @ y)); inner[l, "MLP", t] = o
            if edit: o = edit(l, "MLP", t, o)
            x[t] = x[t] + o
        if push and push[0] == l and push[1] == "MLP": x[0] = x[0] + push[2]
        states.append(np.linalg.norm(x[0]))
    return x, pats, inner

def logodds(x, ids):
    T = len(ids); r = []
    for t in range(T - half, T - 1):
        g = E @ (rms(x[t]) * m.norm); p = ids[t + 1]; o = np.delete(g, p); r.append(g[p] - o.max() - np.log(np.exp(o - o.max()).sum()))
    return np.array(r)

words, other = z.texts(m, z.SEED, 3); cfg = dict(z.SMOL, block=2)
sent = [[5, 6, 7, 8], [9, 10], [11, 12, 13, 14, 15, 16]]
out, plain, chk, geo, parts = z.measure(m, words, other, sent, cfg, lambda *_: None)
print("checks", chk)
fit = [forward(r)[2] for r in rep(m, causes.FIT_SEED, 32)[:32]]
n = 2; ids = [0, *words[n], *words[n]]; T = len(ids); base = forward(ids); worst = {}
def cmp(label, name, got):
    a = logodds(got[0], ids if "start" not in name or "blind" in name else cur); b = out[name]
    worst[label] = max(worst.get(label, 0), abs(a.mean() - b["lead"][n]), abs(a[1:].mean() - b["lead_from_3"][n]), abs(np.logaddexp(0, -a).mean() - b["loss"][n]))
cur = ids; cmp("clean", "start 0 | clean", base)
copyset = [(int(p[1:3]), int(p.split("H")[1])) for p in cfg["copy"]]
for p in ("L0.H1", "L1.MLP", "L2.H8", "L1.H6"):
    l = int(p[1]); h = "MLP" if "MLP" in p else int(p.split("H")[1]); me = lambda a, b: a == l and b == h
    mean = [np.mean([f[l, h, t] for f in fit], 0) for t in range(T)]
    E1 = lambda f: (lambda a, b, t, o: f(t, o) if me(a, b) else o)
    cmp("zero", f"{p} zero", forward(ids, E1(lambda t, o: 0 * o)))
    first = forward(ids, E1(lambda t, o: 0 * o if t == 0 else o)); cmp("first", f"{p} first", first); worst["norm0"] = max(worst.get("norm0", 0), *(abs(states[q - 1] / out[f"{p} first"][f"norm0 L{q}"][n] - 1) for q in cfg["norms"] if f"norm0 L{q}" in out[f"{p} first"]))
    cmp("rest", f"{p} rest", forward(ids, E1(lambda t, o: o if t == 0 else 0 * o)))
    cmp("mean", f"{p} mean", forward(ids, E1(lambda t, o: mean[t])))
    cmp("double", f"{p} double", forward(ids, E1(lambda t, o: 2 * o if t == 0 else o)))
    cmp("held", f"{p} first, patterns held", forward(ids, E1(lambda t, o: 0 * o if t == 0 else o), pattern={k: base[1][k] for k in copyset}))
    w0 = base[2][l, h, 0]; d = z.shake(m, z.parse_piece(p), w0.astype(np.float32), 3).astype(float); cmp("random", f"{p} random 3", forward(ids, push=(l, h, d)))
    full = w0 if h == "MLP" else W[l]["o"][:, h * 16:h * 16 + 16] @ w0; worst["random length"] = max(worst.get("random length", 0), abs(np.linalg.norm(d) / np.linalg.norm(full) - 1))
    for kind, hs in cfg["watch"].items():
        for q in hs:
            A = first[1][int(q[1:3]), int(q.split("H")[1])]; at = range(T - half, T - 1); cw = lambda t: ids[t]
            back = [A[t, t - 1] if kind == "previous" else A[t, [i for i in range(1, half + 1) if ids[i] == ids[t]][0] + 1] for t in at]
            worst["watch"] = max(worst.get("watch", 0), abs(np.mean(back) - out[f"{p} first"][f"{q} on {kind}"][n]), abs(np.mean([A[t, 0] for t in at]) - out[f"{p} first"][f"{q} on start"][n]))
cmp("blind copy", "copy heads blind to start", forward(ids, hide=copyset)); cmp("blind control", "control blind to start", forward(ids, hide=[(18, 8)]))
for s, head in (("word", [int(other[n])]), ("none", []), ("1", [1])):
    cur = [*head, *words[n], *words[n]]; cmp("starts clean", f"start {s} | clean", forward(cur)); cmp("starts brake zero", f"start {s} | L2.H3 zero", forward(cur, lambda a, b, t, o: 0 * o if (a, b) == (2, 3) else o))
def nats(s, edit=None):
    r = [0, *s]; x = forward(r, edit)[0]; v = []
    for t in range(1, len(r) - 1): g = E @ (rms(x[t]) * m.norm); v.append(np.log(np.exp(g - g.max()).sum()) + g.max() - g[r[t + 1]])
    return np.mean(v)
worst["sentences"] = max(max(abs(nats(s) - plain["clean"][i]), abs(nats(s, lambda a, b, t, o: 0 * o if (a, b) == (1, 4) else o) - plain["L1.H4"][i])) for i, s in enumerate(sent))
print("largest gap, independent vs measure():", {k: f"{v:.1e}" for k, v in worst.items()})
assert max(worst.values()) < 1e-4, worst
print("for scale, effect sizes", {k: round(float((out[f'L0.H1 {k}']['lead'] - out['start 0 | clean']['lead'])[n]), 4) for k in ("zero", "first", "rest", "mean", "double", "first, patterns held", "random 3")})
