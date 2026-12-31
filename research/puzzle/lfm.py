"""LFM3-1.7B w NumPy, z możliwością wyłączania klocków i podmiany wzorów. Tylko CPU.

Klocek (l, h) w warstwie uwagi to głowica h. W warstwie splotowej to odległość h:
to, co splot bierze ze słowa stojącego h miejsc wcześniej (0-6).
Wkład klocka liczymy po normie, która zamyka warstwę, ze skalą tej warstwy. Wkłady sumują się więc do wyniku warstwy.
"""
import json
from pathlib import Path

import numpy as np

from smol import Plan, bf16, mul

SHA = "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Lfm:
    def __init__(self, folder, first=0):
        """first: pomiń wagi wcześniejszych warstw. Przebieg wymaga wtedy zapisu z `cache`."""
        folder = Path(folder)
        c = json.loads((folder / "config.json").read_text())
        self.types = c["layer_types"]
        self.L, self.H, self.KV = c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]
        self.d, self.dh, self.V, self.K = c["hidden_size"], c["head_dim"], c["vocab_size"], c["conv_L_cache"]
        self.eps, self.window = np.float32(c["norm_eps"]), c["sliding_window"]
        w = bf16(folder / "model.safetensors", lambda n: "layers." not in n or int(n.split(".")[2]) >= first)
        self.E, self.norm = w["model.embed_tokens.weight"], w["model.embedding_norm.weight"]
        names = dict(n1="operator_norm", p1="post_operator_norm", n2="ffn_norm", p2="post_ffn_norm",
                     g="feed_forward.w1", u="feed_forward.w3", dn="feed_forward.w2")
        att = dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.o_proj",
                   qn="self_attn.q_norm", kn="self_attn.k_norm", gate="self_attn.gate_proj")
        conv = dict(i="conv.in_proj", o="conv.out_proj", c="conv.conv")
        self.W = [{k: w[f"model.layers.{l}.{n}.weight"] for k, n in (names | (conv if t == "conv" else att)).items()}
                  if l >= first else None for l, t in enumerate(self.types)]
        self.freq = {}
        for t, r in c["rope_parameters"].items():
            f = 1.0 / r["rope_theta"] ** (np.arange(0, self.dh, 2, dtype=np.float32) / self.dh)
            f[int(r.get("partial_rotary_factor", 1.0) * self.dh // 2):] = 0
            self.freq[t] = f.astype(np.float32)

    def is_conv(self, l):
        return self.types[l] == "conv"

    def pieces(self, l):
        return self.K if self.is_conv(l) else self.H

    def name(self, p):
        return f"{p[0]}/s{p[1]}" if self.is_conv(p[0]) else f"{p[0]}/{p[1]}"

    def rms(self, x, g):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps) * g

    def rope(self, x, f):
        a = np.outer(np.arange(x.shape[2], dtype=np.float32), f)
        c, s, h = np.cos(a), np.sin(a), self.dh // 2
        x1, x2 = x[..., :h], x[..., h:]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)

    def split(self, x):
        B, T, n = x.shape
        return x.reshape(B, T, n // self.dh, self.dh).transpose(0, 2, 1, 3)

    def soft(self, l, q, k):
        T = q.shape[2]
        s = q @ k.swapaxes(-1, -2) * np.float32(self.dh ** -0.5)
        ok = np.tril(np.ones((T, T), bool))
        if self.types[l] == "sliding_attention":
            ok &= ~np.tril(np.ones((T, T), bool), -self.window)
        s = np.where(ok, s, np.float32(-np.inf))
        s = np.exp(s - s.max(-1, keepdims=True))
        return s / s.sum(-1, keepdims=True)

    def heads(self, l, n, pattern):
        """Wzory i wyniki głowic po bramkach: [B, H, T, T], [B, H, T, dh]."""
        w, f, r = self.W[l], self.freq[self.types[l]], self.H // self.KV
        q = self.rope(self.rms(self.split(mul(n, w["q"])), w["qn"]), f)
        k = self.rope(self.rms(self.split(mul(n, w["k"])), w["kn"]), f).repeat(r, 1)
        pat = self.soft(l, q, k)
        for h in range(self.H):
            if (l, h) in pattern:
                pat[:, h] = pattern[l, h]
        z = pat @ self.split(mul(n, w["v"])).repeat(r, 1)
        return pat, z * sigmoid(mul(n, w["gate"])).transpose(0, 2, 1)[..., None]

    def one_head(self, l, h, n):
        """Wynik jednej głowicy dla podanego wejścia: [B, T, dh]."""
        w, f, dh, g = self.W[l], self.freq[self.types[l]], self.dh, h // (self.H // self.KV)
        q = self.rope(self.rms(mul(n, w["q"][h * dh:(h + 1) * dh]), w["qn"])[:, None], f)
        k = self.rope(self.rms(mul(n, w["k"][g * dh:(g + 1) * dh]), w["kn"])[:, None], f)
        z = self.soft(l, q, k)[:, 0] @ mul(n, w["v"][g * dh:(g + 1) * dh])
        return z * sigmoid(mul(n, w["gate"][h:h + 1]))

    def lags(self, l, n, swap):
        """Części splotu dla odległości 0-6: [7, B, T, d]. swap: {odległość: skąd naprawdę bierze słowo}."""
        w = self.W[l]
        b, c, x = np.split(mul(n, w["i"]), 3, -1)
        u, out = b * x, []
        for j in range(self.K):
            m, y = swap.get(j, j), np.zeros_like(u)
            y[:, m:] = u[:, :u.shape[1] - m]
            out.append(c * y * w["c"][:, 0, self.K - 1 - j])
        return np.stack(out)

    def run(self, ids, plan=None, cache=None, see=None):
        """Ostatni zapis przed normą końcową. `see(l, wzory, części, wkład)` podgląda warstwę.

        Plan jak w smol.py: `mean` podaje średni wkład klocka [T, d], `pattern` w splocie to numer odległości.
        """
        plan = plan or Plan()
        start = plan.first() if cache and not see else 0
        x = cache[start] if cache and start else self.E[ids]
        keep, gone = [], np.float32(0)
        A, Bs, means, _ = plan.cut or ((), (), {}, "")
        for l in range(start, self.L):
            w = self.W[l]
            keep.append(x)
            n = self.rms(x, w["n1"])
            B, T, _ = x.shape
            if self.is_conv(l):
                pat = None
                z = self.lags(l, n, {h: p for (ll, h), p in plan.pattern.items() if ll == l})
                y = mul(z.sum(0), w["o"])
                raw = lambda h: mul(z[h], w["o"])
            else:
                pat, z = self.heads(l, n, plan.pattern)
                for h in range(self.H):
                    if (l, h) in Bs:
                        z[:, h] = self.one_head(l, h, self.rms(x - gone, w["n1"]))
                y = mul(z.transpose(0, 2, 1, 3).reshape(B, T, self.d), w["o"])
                raw = lambda h: mul(z[:, h], w["o"][:, h * self.dh:(h + 1) * self.dh])
            scale = w["p1"] / np.sqrt((y * y).mean(-1, keepdims=True) + self.eps)
            part = lambda h: raw(h) * scale
            y = y * scale
            if see:
                see(l, pat, z, part)
            for h in range(self.pieces(l)):
                if (l, h) in plan.mean:
                    y = y - part(h) + plan.mean[l, h]
                if (l, h) in plan.zero:
                    y = y - part(h)
                if (l, h) in A:
                    gone = gone + part(h) - means[l, h]
            x = x + y
            n = self.rms(x, w["n2"])
            g = mul(n, w["g"])
            x = x + self.rms(mul(g * sigmoid(g) * mul(n, w["u"]), w["dn"]), w["p2"])
        self.kept = keep
        return x

    def logits(self, x):
        return mul(self.rms(x, self.norm), self.E)
