"""Checks of the cases that do not use the tested engine: how well the true state and the best own rule of the asked family replace the group."""
import sys, numpy as np
from siec import *
from przypadki import KINDS, build

def damage(net, t, layer, s, put, clean):
    p, q = clean[:, :-1], logsoft(run(net, t, layer, s, put)[0])[:, :-1]; i = t[:, 1:, None]
    return np.array([(np.exp(p) * (p - q)).sum(-1).mean(), (np.take_along_axis(p, i, 2) - np.take_along_axis(q, i, 2)).mean()])

def mean_rule(y):     # position 0 apart, as agreed
    first, later = y[:, 0].mean(0), y[:, 1:-1].mean((0, 1)); return lambda n: np.concatenate([np.broadcast_to(first, (n, 1, D)), np.broadcast_to(later, (n, T - 1, D))], 1)

def table(t, y, entries):
    i, v = t[:, :-1].ravel(), y[:, :-1].reshape(-1, D); m = v.mean(0); rows = {k: v[i == k].mean(0) for k in np.unique(i)}
    best = sorted(rows, key=lambda k: -(i == k).sum() * ((rows[k] - m) ** 2).sum())[:entries]; left = ~np.isin(i, best); d = v[left].mean(0) if left.any() else m
    return lambda t, z: np.where(np.isin(t, best)[..., None], np.array([rows.get(k, d) for k in range(V)])[t], d)

def threshold(z, y, g, hints):
    """Own search over the same family: below the threshold a constant, above it a constant plus one linear term in one direction."""
    x, v = z[:, :-1].reshape(-1, D), y[:, :-1].reshape(-1, D); best = (np.inf, None)
    c = x - x.mean(0); m = v - v.mean(0); lin = np.linalg.solve(c.T @ c + 1e-3 * np.eye(D), c.T @ m); us = [*hints, *np.linalg.svd(lin)[0].T[:4], *np.linalg.svd(c.T @ abs(m))[0].T[:2], *g.standard_normal((20, D))]
    for u in us:
        for sign in (1, -1):
            a = x @ u * sign
            for cut in np.quantile(a, np.linspace(.05, .95, 19)):
                on = a > cut; lo = v[~on].mean(0); xm, hi = x[on].mean(0), v[on].mean(0); cx, cy = x[on] - xm, v[on] - hi; d = np.linalg.eigh(cy.T @ cy)[1][:, -1]; k = np.linalg.solve(cx.T @ cx + 1e-3 * on.sum() * np.eye(D), cx.T @ (cy @ d))
                e = ((v[~on] - lo) ** 2).sum() + ((cy - np.outer(cx @ k, d)) ** 2).sum()
                if e < best[0]: best = e, (u * sign, cut, lo, hi, xm, k, d)
    u, cut, lo, hi, xm, k, d = best[1]; return lambda t, z: np.where((z @ u > cut)[..., None], hi + ((z - xm) @ k)[..., None] * d, lo)

def strongest(c):
    """|h| on texts A, and all neurons in the order of their mean write (the search of the engine starts from the first 32)."""
    h = abs(flat(c["net"], c["a"], c["layer"])[1]); return h, np.argsort(-h.mean(0) * np.linalg.norm(c["net"]["layers"][c["layer"]]["w_down"], axis=0))

def coactive(c, starts):
    """Own greedy search for the four neurons with the highest mean cosine of |h|, from each of the `starts` strongest neurons."""
    h, order = strongest(c); n = h / np.linalg.norm(h, axis=0); q = n.T @ n; best = (-np.inf, None)
    for j in order[:starts]:
        s = [int(j)]
        while len(s) < 4: m = q[s].mean(0); m[s] = -np.inf; s.append(int(m.argmax()))
        best = max(best, (q[np.ix_(s, s)][np.triu_indices(4, 1)].mean(), sorted(s)), key=lambda b: b[0])
    return np.array(best[1])

def measure(kind, seed, c):
    net, s, a, b, layer = (c[k] for k in ("net", "group", "a", "b", "layer")); w = net["layers"][layer]; family = KINDS[kind][1]; g = np.random.default_rng([seed, 9])
    (la, (za, ha)), (lb, (zb, hb)) = run(net, a, layer), run(net, b, layer); y = ha[..., s] @ w["w_down"][:, s].T; yb = hb[..., s] @ w["w_down"][:, s].T; ca, cb = logsoft(la), logsoft(lb); m = mean_rule(y); sa, sb = c["state"](a), c["state"](b)
    assert np.allclose(damage(net, b, layer, s, yb, cb), 0, atol=1e-12)
    own = table(a, y, 8) if family == "token_lookup" else threshold(za, y, g, np.linalg.svd(w["w_gate"][:, s])[0].T[:4]); by = np.stack([y[:, :-1][sa[:, :-1] == k].mean(0) if (sa[:, :-1] == k).any() else y.mean((0, 1)) for k in range(16)])
    B = lambda put: damage(net, b, layer, s, put, cb); mean, zero = B(m(len(b))), B(0 * yb); mine = B(own(b, zb)); first = m(len(a))
    r = dict(mean=mean, zero=zero, by_state=1 - B(by[sb]) / mean, own=1 - mine / mean, own_zero=1 - mine / zero, own_A=1 - damage(net, a, layer, s, own(a, za), ca) / damage(net, a, layer, s, first, ca))
    if family == "threshold_rank1" and KINDS[kind][4] == ["PASS"]: r["own_blind"] = 1 - B(threshold(za, y, np.random.default_rng([seed, 10]), [])(b, zb)) / mean   # without the gates as hints
    h, hs = ha[:, :-1].reshape(-1, H), np.setdiff1d(np.arange(H), s); e, f = energy(h, w, s), fires(h, s); near = [abs(energy(h, w, q) / e - 1) < .3 and abs(fires(h, q) / f - 1) < .3 for q in (g.choice(hs, 4, replace=False) for _ in range(400))]
    x = net["embed"][b]
    for o in net["layers"][:layer + 1]: x = x + attention(norm(x), o); before = x; z = norm(x); x = x + (silu(z @ o["w_gate"]) * (z @ o["w_up"])) @ o["w_down"].T
    size = lambda q: np.sqrt((q ** 2).mean(-1))[:, :-1]; r |= dict(scale=(size(x) / size(x - yb)).max(), matched=np.mean(near), fire=f, energy=e, on=np.bincount(sb.ravel()) / sb.size)
    p = cb[:, :-1]; r |= dict(entropy=-(np.exp(p) * p).sum(-1).mean(), loss=-np.take_along_axis(p, b[:, 1:, None], 2).mean()); return r

def check(kind, seed):
    c = build(kind, seed)
    if kind != "szukaj_nic": return c, measure(kind, seed, c)
    c["group"] = coactive(c, 32); q = measure(kind, seed, c | dict(group=coactive(c, H))); return c, measure(kind, seed, c) | {k + "_all": q[k] for k in ("own", "own_zero", "scale")}   # the groups that a search can return

if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    for kind in sys.argv[2:] or KINDS: print(kind, {k: np.round(v, 4) if np.ndim(v) else float(f"{v:.3g}") for k, v in check(kind, int(sys.argv[1]))[1].items()}, flush=True)
