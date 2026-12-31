"""Nanbeige4.3-3B w NumPy, z możliwością wyłączania głowic i podmiany ich wzorów. Tylko CPU.

Model ma 22 warstwy i przechodzi przez nie dwa razy, a po każdym przejściu działa norma końcowa.
Głowica ma więc nazwę (użycie, numer): użycia 0-21 to pierwsze przejście, a 22-43 drugie.
27/3 to głowica 3 z warstwy 5 w drugim przejściu.
Wagi zostają na dysku w BF16. W pamięci w FP32 jest naraz tylko to, co właśnie liczymy.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from smol import Plan, mul

SHA = {"model-00001-of-00002.safetensors": "77c7bb12fccd97c6a8df862029a2433519b4d183222450f8f0627dcd7420fe5f",
       "model-00002-of-00002.safetensors": "eb7d0fdba95d4491c6da9473099b5143964d398a0c68510def3ac0c3027b2405"}
NAMES = dict(n1="input_layernorm", n2="post_attention_layernorm", q="self_attn.q_proj", k="self_attn.k_proj",
             v="self_attn.v_proj", o="self_attn.o_proj", g="mlp.gate_proj", u="mlp.up_proj", dn="mlp.down_proj")


class Weights:
    """Wagi BF16 z pliku, zamieniane bez zaokrągleń na FP32 dopiero przy użyciu."""

    def __init__(self, folder):
        self.raw, self.pool, self.room = {}, ThreadPoolExecutor(4), {}
        for f in sorted(Path(folder).glob("model-*.safetensors")):
            b = np.memmap(f, np.uint8, "r")
            n = int(b[:8].view("<u8")[0])
            for name, t in json.loads(bytes(b[8:8 + n])).items():
                if name != "__metadata__":
                    if t["dtype"] != "BF16":
                        raise ValueError(f"{name}: {t['dtype']}")
                    i, j = t["data_offsets"]
                    self.raw[name] = b[8 + n + i:8 + n + j].view("<u2").reshape(t["shape"])

    def get(self, name, rows=slice(None), room=None):
        """`room`: nazwa bufora, który wolno nadpisać przy następnym odczycie."""
        a = self.raw[name][rows]
        key = (room, a.shape)
        out = self.room.get(key) if room else None
        if out is None:
            out = np.empty(a.shape, "<u4")
            if room:
                self.room[key] = out
        cut = np.linspace(0, len(a), 5).astype(int)
        list(self.pool.map(lambda i: np.left_shift(a[cut[i]:cut[i + 1]], np.uint32(16), out=out[cut[i]:cut[i + 1]],
                                                   dtype="<u4"), range(4)))
        return out.view("<f4")


class Nanbeige:
    def __init__(self, folder):
        c = json.loads((Path(folder) / "config.json").read_text())
        if (c["rope_scaling"], c["attention_bias"], c["skip_loop_final_norm"], c["loop_loss_weights"]) != (None, False, False, []):
            raise ValueError("Nieobsługiwana odmiana modelu")
        self.real, self.loops = c["num_hidden_layers"], c["num_loops"]
        self.L, self.H, self.KV = self.real * self.loops, c["num_attention_heads"], c["num_key_value_heads"]
        self.d, self.dh, self.V = c["hidden_size"], c["head_dim"], c["vocab_size"]
        self.eps, self.w = np.float32(c["rms_norm_eps"]), Weights(folder)
        self.norm = self.w.get("model.norm.weight")
        f = 1.0 / c["rope_theta"] ** (np.arange(0, self.dh, 2, dtype=np.float32) / self.dh)
        self.freq = f.astype(np.float32)

    def weight(self, l, k, rows=slice(None)):
        """Waga użycia l. Oba przejścia biorą te same liczby. Następny odczyt tej samej wagi nadpisuje poprzedni."""
        return self.w.get(f"model.layers.{l % self.real}.{NAMES[k]}.weight", rows, k)

    def pieces(self, l):
        return self.H

    def is_conv(self, l):
        return False

    def name(self, p):
        return f"{p[0]}/{p[1]}"

    def scale(self, x):
        return 1 / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps)

    def rms(self, x, g):
        return x * self.scale(x) * g

    def rope(self, x):
        a, h = np.outer(np.arange(x.shape[2], dtype=np.float32), self.freq), self.dh // 2
        c, s, x1, x2 = np.cos(a), np.sin(a), x[..., :h], x[..., h:]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)

    def split(self, x):
        B, T, n = x.shape
        return x.reshape(B, T, n // self.dh, self.dh).transpose(0, 2, 1, 3)

    def soft(self, q, k):
        T = q.shape[2]
        s = q @ k.swapaxes(-1, -2) / np.float32(np.sqrt(self.dh))
        s = np.where(np.tril(np.ones((T, T), bool)), s, np.float32(-np.inf))
        s = np.exp(s - s.max(-1, keepdims=True))
        return s / s.sum(-1, keepdims=True)

    def one_head(self, l, h, n):
        """Wynik jednej głowicy dla podanego wejścia: [B, T, dh]."""
        dh, g = self.dh, h // (self.H // self.KV)
        part = lambda k, i: mul(n, self.weight(l, k, slice(i * dh, (i + 1) * dh)))
        return self.soft(self.rope(part("q", h)[:, None]), self.rope(part("k", g)[:, None]))[:, 0] @ part("v", g)

    def out(self, l, h, z):
        """Wkład głowicy do wspólnego zapisu. z: [..., dh]"""
        return z @ self.weight(l, "o")[:, h * self.dh:(h + 1) * self.dh].T

    def run(self, ids, plan=None, cache=None, see=None, keep=None, stop=None):
        """Ostatni zapis po normie drugiego przejścia. `see(l, wzory, wyniki, część)` podgląda użycie warstwy.

        Plan jak w smol.py. `keep`: użycia, których wejście zapamiętać w `kept`.
        `stop`: skończ przed tym użyciem i oddaj jego wejście.
        """
        plan = plan or Plan()
        start = plan.first() if cache and not see else 0
        x = cache[start] if cache and start else self.w.raw["model.embed_tokens.weight"][ids].astype("<u4")
        x = x if x.dtype == np.float32 else (x << 16).view("<f4")
        saved, gone, r = {}, np.float32(0), self.H // self.KV
        A, Bs, means, _ = plan.cut or ((), (), {}, "")
        for l in range(start, self.L):
            if l == stop:
                break
            if keep is None or l in keep:
                saved[l] = x
            n1 = self.weight(l, "n1")
            n = self.rms(x, n1)
            B, T, _ = x.shape
            q = self.rope(self.split(mul(n, self.weight(l, "q"))))
            k = self.rope(self.split(mul(n, self.weight(l, "k"))))
            pat = np.concatenate([self.soft(q[:, g * r:(g + 1) * r], k[:, g:g + 1]) for g in range(self.KV)], 1)
            for h in range(self.H):
                if (l, h) in plan.pattern:
                    pat[:, h] = plan.pattern[l, h]
            z = pat @ self.split(mul(n, self.weight(l, "v"))).repeat(r, 1)
            for h in range(self.H):
                if (l, h) in Bs:
                    z[:, h] = self.one_head(l, h, self.rms(x - gone, n1))
                if (l, h) in plan.mean:
                    z[:, h] = plan.mean[l, h]
                if (l, h) in plan.zero:
                    z[:, h] = 0
            if see:
                see(l, pat, z, lambda h: z[:, h])
            for h in range(self.H):
                if (l, h) in A:
                    gone = gone + self.out(l, h, z[:, h] - means[l, h])
            x = x + mul(z.transpose(0, 2, 1, 3).reshape(B, T, -1), self.weight(l, "o"))
            n = self.rms(x, self.weight(l, "n2"))
            g = mul(n, self.weight(l, "g"))
            x = x + mul(g / (1 + np.exp(-g)) * mul(n, self.weight(l, "u")), self.weight(l, "dn"))
            if l % self.real == self.real - 1:
                s = self.scale(x) * self.norm
                x, gone = x * s, gone * s       # sygnał od A przechodzi przez normę z tą samą skalą
        self.kept = saved
        return x

    def logits(self, x, parts=16):
        cut = np.linspace(0, self.V, parts + 1).astype(int)
        return np.concatenate([mul(x, self.w.get("lm_head.weight", slice(a, b), "head")) for a, b in zip(cut, cut[1:])], -1)
