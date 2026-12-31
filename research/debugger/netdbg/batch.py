"""Wiele tekstów naraz i wyłączanie całych głowic oraz bloków MLP.

Runner pokazuje jedno zdanie z każdej strony. Tutaj liczy się czas: warstwy przed wyłączoną częścią bierzemy
z przebiegu bez zmian, a logity liczymy tylko w miejscach pomiaru. Krótsze teksty dopełniamy z prawej strony.
Słowo nie widzi dalszych słów, więc dopełnienie nie zmienia wyniku.
"""

import numpy as np

from .model import Piece, rope, rotate, scale, silu, softmax


def multiply(x, w):
    """x @ w.T jednym dużym mnożeniem, dla dowolnej liczby pierwszych wymiarów."""
    return (x.reshape(-1, x.shape[-1]) @ w.T).reshape(*x.shape[:-1], len(w))


class Clean:
    """Zapis przebiegu bez zmian: stan przed warstwą, po uwadze oraz wyniki głowic i MLP."""

    def __init__(self, ids):
        self.ids, self.resid, self.mid, self.z, self.mlp, self.last = ids, [], [], [], [], None


class Batch:
    def __init__(self, model):
        self.m, self.cfg = model, model.cfg
        self.groups = [model.group(h) for h in range(model.cfg.heads)]

    def attention(self, layer, x):
        """Wzory uwagi [teksty, głowice, słowa, słowa] i wyniki głowic [teksty, głowice, słowa, liczby]."""
        L, c = self.m.layers[layer], self.cfg
        n, T, _ = x.shape
        y = x * scale(x, c.eps)[..., None] * L.n1

        def project(w, count):
            return multiply(y, w).reshape(n, T, count, c.head).transpose(0, 2, 1, 3)
        cos, sin = rope(c, T)
        q, k = rotate(project(L.q, c.heads), cos, sin), rotate(project(L.k, c.groups), cos, sin)
        scores = q @ k[:, self.groups].swapaxes(-1, -2) / np.float32(np.sqrt(c.head))
        scores[..., ~np.tri(T, dtype=bool)] = -np.inf
        a = softmax(scores)
        return a, a @ project(L.v, c.groups)[:, self.groups]

    def mlp(self, layer, x):
        L = self.m.layers[layer]
        y = x * scale(x, self.cfg.eps)[..., None] * L.n2
        return multiply(silu(multiply(y, L.gate)) * multiply(y, L.up), L.down)

    def join(self, layer, z):
        n, _, T, _ = z.shape
        return multiply(z.transpose(0, 2, 1, 3).reshape(n, T, -1), self.m.layers[layer].o)

    def clean(self, ids, see=None):
        t = Clean(np.asarray(ids))
        x = self.m.emb[t.ids]
        for l in range(self.cfg.layers):
            t.resid.append(x)
            a, z = self.attention(l, x)
            if see:
                see(l, a)
            t.z.append(z)
            x = x + self.join(l, z)
            t.mid.append(x)
            t.mlp.append(self.mlp(l, x))
            x = x + t.mlp[l]
        t.last = x
        return t

    def run(self, clean, off, see=None):
        """Stan na końcu po zastąpieniu wyników wskazanych części. off: Piece -> None (zero) albo tablica."""
        wrong = [str(p) for p in off if p.kind not in ("H", "MLP")]
        if wrong:
            raise ValueError(f"Tutaj można wyłączyć tylko całą głowicę albo blok MLP, a nie {', '.join(wrong)}.")
        if not off:
            return clean.last
        first = min(p.layer for p in off)
        x = clean.resid[first]
        for l in range(first, self.cfg.layers):
            heads = {p.index: v for p, v in off.items() if p.kind == "H" and p.layer == l}
            if l == first and not heads:
                x = clean.mid[l]
            else:
                if l == first and see is None:
                    z = clean.z[l]
                else:
                    a, z = self.attention(l, x)
                    if see:
                        see(l, a)
                if heads:
                    z = z.copy()
                    for h, value in heads.items():
                        z[:, h] = 0 if value is None else value
                x = x + self.join(l, z)
            block = Piece("MLP", l)
            if block not in off:
                x = x + self.mlp(l, x)
            elif off[block] is not None:
                x = x + off[block]
        return x

    def loss(self, x, places):
        """Błąd w natach, FP64, w miejscach (tekst, słowo, oczekiwane następne słowo)."""
        b, i, target = (np.asarray(v) for v in places)
        out = np.empty(len(b))
        for s in range(0, len(b), 1024):
            y = x[b[s:s + 1024], i[s:s + 1024]]
            logits = ((y * scale(y, self.cfg.eps)[:, None] * self.m.norm) @ self.m.emb.T).astype(np.float64)
            top = logits.max(-1)
            out[s:s + 1024] = np.log(np.exp(logits - top[:, None]).sum(-1)) + top \
                - logits[np.arange(len(y)), target[s:s + 1024]]
        return out
