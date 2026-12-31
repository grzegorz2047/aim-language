"""SmolLM2 w NumPy, z możliwością wyłączania głowic i podmiany ich wzorów. Tylko CPU.

Każda głowica ma nazwę (warstwa, numer), liczone od zera. Wariant obliczeń opisuje Plan.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

SHA = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"


def bf16(path, keep=lambda name: True):
    """Wagi BF16 bez zaokrągleń w FP32. `keep` wybiera, które wczytać."""
    raw = np.memmap(path, np.uint8, "r")
    n = int(raw[:8].view("<u8")[0])
    head = json.loads(bytes(raw[8:8 + n]))
    out = {}
    for name, t in head.items():
        if name == "__metadata__" or not keep(name):
            continue
        if t["dtype"] != "BF16":
            raise ValueError(f"{name}: {t['dtype']}")
        a, b = t["data_offsets"]
        u = np.frombuffer(raw[8 + n + a:8 + n + b].tobytes(), "<u2").astype("<u4") << 16
        out[name] = u.view("<f4").reshape(t["shape"])
    return out


def mul(x, w):
    """x @ w.T jednym dużym mnożeniem zamiast osobnego dla każdego tekstu."""
    return (x.reshape(-1, x.shape[-1]) @ w.T).reshape(*x.shape[:-1], len(w))


@dataclass
class Plan:
    """Co zmienić w jednym przebiegu."""
    mean: dict = field(default_factory=dict)      # (l, h) -> średni wynik [T, d_head]
    zero: set = field(default_factory=set)        # (l, h) z zerowym wynikiem
    pattern: dict = field(default_factory=dict)   # (l, h) -> wzór [B, T, T]
    gate: dict = field(default_factory=dict)      # (l, h) -> (maska [B, T], średnia [T, d_head]) poza maską
    cut: tuple = ()                               # (nadawcy A, odbiorcy B, średnie A, wejścia "qkv")

    def first(self):
        ls = [l for l, _ in (*self.mean, *self.zero, *self.pattern, *self.gate)]
        if self.cut:
            ls += [l for l, _ in self.cut[0]]
        return min(ls, default=0)


class Smol:
    def __init__(self, folder):
        folder = Path(folder)
        c = json.loads((folder / "config.json").read_text())
        self.L, self.H, self.KV = c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]
        self.d, self.V = c["hidden_size"], c["vocab_size"]
        self.dh, self.eps, self.theta = self.d // self.H, np.float32(c["rms_norm_eps"]), c["rope_theta"]
        w = bf16(folder / "model.safetensors")
        self.E = w["model.embed_tokens.weight"]
        self.norm = w["model.norm.weight"]
        p, s = "model.layers.%d.", ".weight"
        self.W = [{k: w[p % l + n + s] for k, n in dict(
            n1="input_layernorm", n2="post_attention_layernorm", q="self_attn.q_proj", k="self_attn.k_proj",
            v="self_attn.v_proj", o="self_attn.o_proj", g="mlp.gate_proj", u="mlp.up_proj", dn="mlp.down_proj",
        ).items()} for l in range(self.L)]

    def rms(self, x, g):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps) * g

    def rope(self, x):
        """x: [B, h, T, dh]"""
        T, h = x.shape[2], self.dh // 2
        f = 1.0 / self.theta ** (np.arange(0, self.dh, 2, dtype=np.float32) / self.dh)
        a = np.outer(np.arange(T, dtype=np.float32), f.astype(np.float32))
        c, s = np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)
        x1, x2 = x[..., :h], x[..., h:]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)

    def split(self, x, n):
        B, T, _ = x.shape
        return x.reshape(B, T, n, self.dh).transpose(0, 2, 1, 3)

    def out(self, l, h, z):
        """Wkład głowicy do wspólnego zapisu. z: [..., dh]"""
        return z @ self.W[l]["o"][:, h * self.dh:(h + 1) * self.dh].T

    def attend(self, l, x):
        """Wzory i wyniki wszystkich głowic. Zwraca wzór [B, H, T, T], wartości [B, KV, T, dh]."""
        w, r = self.W[l], self.H // self.KV
        q = self.rope(self.split(mul(x, w["q"]), self.H))
        k = self.rope(self.split(mul(x, w["k"]), self.KV)).repeat(r, 1)
        return self.soft(q, k), self.split(mul(x, w["v"]), self.KV)

    def soft(self, q, k):
        T = q.shape[2]
        s = q @ k.swapaxes(-1, -2) / np.float32(np.sqrt(self.dh))
        s = np.where(np.tril(np.ones((T, T), bool)), s, np.float32(-np.inf))
        s = np.exp(s - s.max(-1, keepdims=True))
        return s / s.sum(-1, keepdims=True)

    def cut_head(self, l, h, x, xc, ports):
        """Wynik głowicy, która na wybranych wejściach nie dostaje sygnału od A."""
        w, dh, g = self.W[l], self.dh, h // (self.H // self.KV)
        n, nc = self.rms(x, w["n1"]), self.rms(xc, w["n1"])
        pick = lambda p: nc if p in ports else n
        q = self.rope((pick("q") @ w["q"][h * dh:(h + 1) * dh].T)[:, None])
        k = self.rope((pick("k") @ w["k"][g * dh:(g + 1) * dh].T)[:, None])
        v = pick("v") @ w["v"][g * dh:(g + 1) * dh].T
        return (self.soft(q, k)[:, 0] @ v)

    def run(self, ids, plan=None, cache=None, see=None):
        """Zwraca ostatni zapis przed normą końcową. `see(l, wzory, z)` podgląda warstwę.

        cache: lista zapisów wejściowych warstw z przebiegu bez zmian.
        """
        plan = plan or Plan()
        start = plan.first() if cache and not see else 0
        x = cache[start] if cache and start else self.E[ids]
        keep, gone = [], np.float32(0)
        if plan.cut:
            A, Bs, means, ports = plan.cut
        for l in range(start, self.L):
            w = self.W[l]
            keep.append(x)
            pat, v = self.attend(l, self.rms(x, w["n1"]))
            for h in range(self.H):
                if (l, h) in plan.pattern:
                    pat[:, h] = plan.pattern[l, h]
            z = pat @ v.repeat(self.H // self.KV, 1)          # [B, H, T, dh]
            if plan.cut:
                for h in range(self.H):
                    if (l, h) in Bs:
                        z[:, h] = self.cut_head(l, h, x, x - gone, ports)
            for h in range(self.H):
                if (l, h) in plan.gate:
                    m, mean = plan.gate[l, h]
                    z[:, h] = np.where(m[..., None], z[:, h], mean)
                if (l, h) in plan.mean:
                    z[:, h] = plan.mean[l, h]
                if (l, h) in plan.zero:
                    z[:, h] = 0
            if see:
                see(l, pat, z)
            if plan.cut:
                for h in range(self.H):
                    if (l, h) in A:
                        gone = gone + self.out(l, h, z[:, h] - means[l, h])
            B, _, T, _ = z.shape
            x = x + mul(z.transpose(0, 2, 1, 3).reshape(B, T, self.d), w["o"])
            y = self.rms(x, w["n2"])
            g = mul(y, w["g"])
            x = x + mul(g / (1 + np.exp(-g)) * mul(y, w["u"]), w["dn"])
        self.kept = keep
        return x

    def logits(self, x):
        return mul(self.rms(x, self.norm), self.E)

    def loss(self, ids, x, chunk=8):
        """Błąd przewidywania słowa i+1 na pozycji i: [B, T-1], w natach."""
        out = []
        for a in range(0, len(ids), chunk):
            s = self.logits(x[a:a + chunk, :-1]).astype(np.float64)
            m = s.max(-1, keepdims=True)
            lse = np.log(np.exp(s - m).sum(-1)) + m[..., 0]
            out.append(lse - np.take_along_axis(s, ids[a:a + chunk, 1:, None], -1)[..., 0])
        return np.concatenate(out)
