"""What does the score of a head with rotary positions depend on? Query = mean + rest, key = mean + rest gives four exact parts:
distance alone, the read word (with its distance), the asking word (with distance), and the match of both. Made-up heads only.
Means come from other texts. usage: podzial.py"""
import numpy as np

D, L = 64, 80
FREQ = 10000. ** (-np.arange(0, D, 2) / D)
def turn(x, places):
    """Rotary turn of [places, D]; pairs are (i, i + D/2)."""
    a = places[:, None] * FREQ; c, s = np.cos(a), np.sin(a); u, w = x[:, :D // 2], x[:, D // 2:]; return np.concatenate([u * c - w * s, u * s + w * c], 1)
def score(Q, K):
    p = np.arange(len(Q)); return turn(Q, p) @ turn(K, p).T / np.sqrt(D)
def pattern(s, rows):
    s = s[rows].copy(); s[np.arange(len(s[0])) > np.array(rows)[:, None]] = -np.inf; s = np.exp(s - s.max(1, keepdims=True)); return s / s.sum(1, keepdims=True)
def kl(a, p): return float((a * (np.log(np.maximum(a, 1e-300)) - np.log(np.maximum(p, 1e-300)))).sum(1).mean())

def parts(Q, K, mq, mk, k0):
    """Exact parts of the score. The first place keeps its own key k0: it is the same for every text only if its word is."""
    M = np.tile(mk, (len(K), 1)); M[0] = k0; B = np.tile(mq, (len(Q), 1)); return dict(distance=score(B, M), read=score(B, K - M), ask=score(Q - B, M), match=score(Q - B, K - M))
LADDER = (("distance",), ("distance", "read"), ("distance", "ask"), ("distance", "read", "ask"), ("distance", "read", "ask", "match"))

def head(kind, rng, vocab=60):
    """Query and key tables per word. Every word also carries noise of the context."""
    u, w = rng.standard_normal((2, D)); u, w = u / np.linalg.norm(u), w / np.linalg.norm(w); Q, K = .3 * rng.standard_normal((2, vocab, D))
    if kind == "distance":                       # the previous word: query and key differ by a turn of one step
        K += 3 * np.ones(D) * 1.5; Q += turn(np.ones((2, D)) * 4.5, np.array([0, -1]))[1]
    elif kind == "read": low = np.zeros(D); low[[20, 25, 30, 52, 57, 62]] = 1; Q += 6 * low; K += 1.2 * rng.standard_normal((vocab, 1)) * low * 2
    elif kind == "match": low = rng.standard_normal((vocab, D)); low[:, FREQ.repeat(2).reshape(-1, 2).T.ravel() > .05] = 0; Q += 3.2 * low; K += 3.2 * low
    return Q, K

if __name__ == "__main__":
    p = 1 / np.arange(1, 61); p /= p.sum(); rows = list(range(64, 80)); print("KL of the true pattern from the pattern of some parts, as a part of the KL from the distance-free, word-free uniform pattern; 0 is perfect")
    for kind in ("distance", "read", "match", "nothing"):
        got = []
        for seed in range(6):
            rng = np.random.default_rng([seed, 7]); Q, K = head(kind, rng); ids = rng.choice(60, size=(7, L), p=p); ids[:, 0] = ids[0, 0]; noise = lambda: .15 * rng.standard_normal((7, L, D)); q, k = Q[ids] + noise(), K[ids] + noise()
            mq, mk, k0 = q[1:, 1:].mean((0, 1)), k[1:, 1:].mean((0, 1)), k[1:, 0].mean(0); s = score(q[0], k[0]); x = parts(q[0], k[0], mq, mk, k0); assert abs(sum(x.values()) - s).max() < 1e-9
            a = pattern(s, rows); whole = kl(a, pattern(0 * s, rows)); got.append([kl(a, pattern(sum(x[n] for n in c), rows)) / whole for c in LADDER] + [whole])
        m = np.median(got, 0); print(f"{kind:10}", *(f"{'+'.join(c)}: {v:.3f} |" for c, v in zip(LADDER, m)), f"uniform KL {m[-1]:.2f}")
