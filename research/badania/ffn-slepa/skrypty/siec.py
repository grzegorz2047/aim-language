"""Own small SwiGLU + RMSNorm networks with known answers (no code of the tested engine is used here)."""
import numpy as np

V, D, H, L, HEADS, T, EPS = 64, 32, 96, 3, 4, 24, 1e-6
CONST, F, CTX, OUT, DC = 0, (1, 2, 3), 4, (5, 6, 7, 8), 9   # axes before the rotation; 10.. hold the content of a word
silu = lambda z: z / (1 + np.exp(-np.clip(z, -500, 500)))
norm = lambda x: x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
logsoft = lambda z: (lambda m: z - m - np.log(np.exp(z - m).sum(-1, keepdims=True)))(z.max(-1, keepdims=True))

def attention(x, w):
    b, t, d = x.shape; cut = lambda m: (x @ m).reshape(b, t, HEADS, d // HEADS).transpose(0, 2, 1, 3)
    q, k, v = cut(w["w_q"]), cut(w["w_k"]), cut(w["w_v"]); s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(d // HEADS)
    s = np.where(np.triu(np.ones((t, t), bool), 1), -np.inf, s); a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
    return (a @ v).transpose(0, 2, 1, 3).reshape(b, t, d) @ w["w_o"]

def run(net, tokens, layer=None, group=None, put=None):
    """Logits, and the input and the activations of `layer`; `put` replaces what the group writes there."""
    x = net["embed"][tokens]; seen = None
    for i, w in enumerate(net["layers"]):
        x = x + attention(norm(x), w); z = norm(x); h = silu(z @ w["w_gate"]) * (z @ w["w_up"]); y = h @ w["w_down"].T
        if i == layer:
            seen = z, h
            if put is not None: y = y - h[..., group] @ w["w_down"][:, group].T + put
        x = x + y
    return norm(x) @ net["lm_head"], seen

def sample(net, g, n, allow=None):
    """Texts drawn from the network itself, so that the unchanged network is the best predictor of them."""
    t = g.integers(V, size=(n, 1)) if allow is None else (np.where(allow(np.zeros((n, 0), int)), 0, -np.inf) + g.gumbel(size=(n, V))).argmax(-1)[:, None]
    while t.shape[1] < T:
        p = logsoft(run(net, t)[0][:, -1])
        if allow is not None: p = np.where(allow(t), p, -np.inf)
        t = np.hstack([t, (p + g.gumbel(size=p.shape)).argmax(-1)[:, None]])
    return t

def distinct(draw, n, taken=()):
    """`n` texts without repeats, also not of `taken`; two texts that differ only in the last word count as one."""
    seen, out = {tuple(t[:-1]) for t in taken}, []
    for _ in range(50):
        for t in draw(n):
            if tuple(t[:-1]) not in seen: seen.add(tuple(t[:-1])); out.append(t)
        if len(out) >= n: return np.array(out[:n])
    raise ValueError("the network repeats itself")

def base(g, special):
    """A network without any planted neurons. `special`: words of the rare class of each feature."""
    d = lambda *s: g.standard_normal(s); e = np.zeros((V, D)); e[:, CONST] = 2
    for i, f in enumerate(F):
        on = np.zeros(V, bool); on[special[i] if special[i] is not None else g.permutation(V)[:V // 2]] = True; e[:, f] = np.where(on, 1, -1)
    c = d(V, D - 10); e[:, 10:] = 3 * c / np.linalg.norm(c, axis=1, keepdims=True); layers = []
    for _ in range(L):
        w = dict(w_q=.5 * d(D, D), w_k=.5 * d(D, D), w_v=.1 * d(D, D), w_o=.1 * d(D, D)); w["w_o"][:, :10] *= .05
        w["w_gate"], w["w_up"] = d(D, H) * .3, d(D, H) * .3; w["w_down"] = np.zeros((D, H)); layers.append(w)
    head = np.zeros((D, V)); head[10:] = .5 * d(D - 10, V); head[CONST] = .15 * d(V); head[list(F) + [CTX]] = .25 * d(4, V); head[list(OUT)] = 3 * d(4, V)
    return dict(embed=e, layers=layers, lm_head=head)

def reader(net, axis=F[0]):
    """Head 0 of layer 0 looks for an earlier word of the class of `axis` and notes on CTX whether there was one."""
    w = net["layers"][0]; w["w_q"][:, :8] = 0; w["w_k"][:, :8] = 0; w["w_v"][:, :8] = 0; w["w_o"][:8] = 0
    w["w_q"][CONST, 0] = 2.5; w["w_k"][axis, 0] = 2.5; w["w_v"][axis, 0] = 1; w["w_o"][0, CTX] = 1

def plant(g, w, group, axis, outs, size, up=None):
    """Neurons that are on when `axis` is positive and then write a fixed amount (or one with the sign of axis `up`)."""
    for j, o in zip(group, outs):
        w["w_gate"][:, j] = .02 * g.standard_normal(D); w["w_gate"][axis if np.isscalar(axis) else axis[list(group).index(j)], j] = g.uniform(2.6, 3.8)
        w["w_up"][:, j] = .01 * g.standard_normal(D); w["w_up"][CONST if up is None else up, j] = g.uniform(.15, .22) * (1 if up is None else 2)
        w["w_down"][:, j] = 0; w["w_down"][10:, j] = .02 * size * g.standard_normal(D - 10); w["w_down"][o, j] = size * g.uniform(.85, 1.15)

energy = lambda h, w, s: np.linalg.norm(h[:, s] @ w["w_down"][:, s].T, axis=1).mean()
fires = lambda h, s: (abs(h[:, s]) > .05).mean()
flat = lambda net, tokens, layer: [a[:, :-1].reshape(-1, a.shape[-1]) for a in run(net, tokens, layer)[1]]

def ordinary(g, net, layer, others, tokens, rate, goal, pairs=False):
    """Random neurons, scaled so that a random four of them fires with `rate` and writes `goal`. In pairs: two that almost cancel."""
    w = net["layers"][layer]; z, _ = flat(net, tokens, layer); grid = np.geomspace(.02, 30, 60)
    for i, j in enumerate(others):
        if pairs and i % 2:
            for n, c in (("w_gate", 1), ("w_up", 1), ("w_down", -.98)): w[n][:, j] = c * w[n][:, others[i - 1]]
            continue
        a, b = z @ w["w_gate"][:, j], z @ w["w_up"][:, j]; r = np.array([(abs(silu(s * a) * s * b) > .05).mean() for s in grid]); s = grid[abs(r - rate * g.uniform(.85, 1.15)).argmin()]
        w["w_gate"][:, j] *= s; w["w_up"][:, j] *= s; v = g.standard_normal(D); v[:5] *= .05; v[list(OUT)] *= .3; v[DC] *= .3
        w["w_down"][:, j] = v / np.linalg.norm(v) / (abs(silu(s * a) * s * b).mean() + 1e-12) * g.lognormal(0, .25)
    h = flat(net, tokens, layer)[1]; w["w_down"][:, others] *= goal / np.median([energy(h, w, g.choice(others, 4, replace=False)) for _ in range(200)])

def turn(g, net):
    """Rotate the whole residual stream, so that no axis has a visible meaning."""
    q = np.linalg.qr(g.standard_normal((D, D)))[0]; net["embed"] = net["embed"] @ q; net["lm_head"] = q.T @ net["lm_head"]
    for w in net["layers"]:
        for k in ("w_q", "w_k", "w_v", "w_gate", "w_up", "w_down"): w[k] = q.T @ w[k]
        w["w_o"] = w["w_o"] @ q
    return q
