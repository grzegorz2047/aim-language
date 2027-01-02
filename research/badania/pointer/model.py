"""SmolLM2-135M-Instruct w NumPy z wag lokalnego pliku ONNX: ściskanie wag, ochrona części i zysk z kopiowania.

Obliczenia są te same co w research/puzzle/smol.py (commit 73e0393), bez wyłączania głowic.
"""
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

ONNX_SIZE = 540345794
L, H, KV, D, DH = 30, 9, 3, 576, 64
EPS, THETA = np.float32(1e-5), 100000
PARTS = {"q": "attn.q_proj", "k": "attn.k_proj", "v": "attn.v_proj", "o": "attn.o_proj",
         "g": "mlp.gate_proj", "u": "mlp.up_proj", "dn": "mlp.down_proj"}
ATT, MLP = "qkvo", ("g", "u", "dn")
CIRCUIT = ((16, 0), (17, 3), (18, 6), (18, 7))
GROUP = 32
HALF = 32


def export(onnx_path, out):
    """Zapisz wagi jako .npy w układzie [wyjście, wejście]. Raz, dla wszystkich przebiegów."""
    import onnx
    from onnx import numpy_helper
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m = onnx.load(onnx_path)
    low = 0
    for t in m.graph.initializer:
        if t.data_type != onnx.TensorProto.FLOAT or "cache" in t.name:
            continue
        a = numpy_helper.to_array(t)
        low += int(np.count_nonzero(a.view("<u4") & 0xFFFF))
        if ".MatMul." in t.name:
            a = a.T
        name = t.name.replace("model.layers.", "").replace(".MatMul.weight", "").replace(".weight", "")
        np.save(out / f"{name}.npy", np.ascontiguousarray(a))
    return low


class Model:
    def __init__(self, folder):
        f = Path(folder)
        load = lambda n: np.load(f / f"{n}.npy", mmap_mode="r")
        self.E = np.array(load("model.embed_tokens"))
        self.norm = np.array(load("30.final_norm_layernorm"))
        self.W = [{"n1": np.array(load(f"{l}.input_layernorm")), "n2": np.array(load(f"{l}.post_attention_layernorm")),
                   **{k: load(f"{l}.{n}") for k, n in PARTS.items()}} for l in range(L)]


def squeeze(w, bits, group=GROUP):
    """Zaokrąglenie symetryczne do `bits` bitów, osobna skala na każde `group` wag jednego wiersza."""
    top = 2 ** (bits - 1) - 1
    x = np.asarray(w).reshape(len(w), -1, group or w.shape[1])
    scale = np.abs(x).max(-1, keepdims=True) / np.float32(top)
    safe = np.where(scale > 0, scale, np.float32(1))
    return (np.clip(np.rint(x / safe), -top, top) * scale).reshape(w.shape).astype(np.float32)


def keep_heads(heads):
    """Ochrona głowic: ich wiersze Q, kolumny O i całe grupy K/V, z których korzystają."""
    out = {}
    for l, h in heads:
        g = h // (H // KV)
        out.setdefault((l, "q"), []).append(("row", h * DH))
        out.setdefault((l, "o"), []).append(("col", h * DH))
        for p in "kv":
            out.setdefault((l, p), []).append(("row", g * DH))
    return out


def keep_parts(layers, parts):
    return {(l, p): "all" for l in layers for p in parts}


def chosen(shape, rule):
    """Maska wag wskazanych przez regułę: "all", None albo lista wierszy i kolumn głowic."""
    mask = np.full(shape, rule == "all")
    for kind, a in rule if isinstance(rule, list) else ():
        mask[(slice(a, a + DH),) if kind == "row" else (slice(None), slice(a, a + DH))] = True
    return mask


def damaged(model, bits, keep=None, only=None, group=GROUP):
    """Wagi po ściśnięciu i liczba wag bez zmian.

    keep: te wagi zostają dokładne, reszta jest ściśnięta. only: ściśnięte są tylko te wagi.
    """
    out, exact = [], 0
    for l in range(L):
        row = dict(model.W[l])
        for p in PARTS:
            w = model.W[l][p]
            same = ~chosen(w.shape, only.get((l, p))) if only is not None else chosen(w.shape, (keep or {}).get((l, p)))
            exact += int(same.sum())
            if not same.all():
                row[p] = np.where(same, w, squeeze(w, bits, group))
        out.append(row)
    return out, exact


def mul(x, w):
    return (x.reshape(-1, x.shape[-1]) @ w.T).reshape(*x.shape[:-1], len(w))


def rms(x, g):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * g


def rope(x):
    T, h = x.shape[2], DH // 2
    f = (1.0 / THETA ** (np.arange(0, DH, 2, dtype=np.float32) / DH)).astype(np.float32)
    a = np.outer(np.arange(T, dtype=np.float32), f)
    c, s = np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)
    x1, x2 = x[..., :h], x[..., h:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def split(x, n):
    B, T, _ = x.shape
    return x.reshape(B, T, n, DH).transpose(0, 2, 1, 3)


def run(model, W, ids):
    x = model.E[ids]
    B, T = ids.shape
    mask = np.tril(np.ones((T, T), bool))
    for w in W:
        n = rms(x, w["n1"])
        q = rope(split(mul(n, w["q"]), H))
        k = rope(split(mul(n, w["k"]), KV)).repeat(H // KV, 1)
        s = np.where(mask, q @ k.swapaxes(-1, -2) / np.float32(np.sqrt(DH)), np.float32(-np.inf))
        s = np.exp(s - s.max(-1, keepdims=True))
        z = (s / s.sum(-1, keepdims=True)) @ split(mul(n, w["v"]), KV).repeat(H // KV, 1)
        x = x + mul(z.transpose(0, 2, 1, 3).reshape(B, T, D), w["o"])
        y = rms(x, w["n2"])
        g = mul(y, w["g"])
        x = x + mul(g / (1 + np.exp(-g)) * mul(y, w["u"]), w["dn"])
    return x


def logits(model, x):
    return mul(rms(x, model.norm), model.E)


def words(tokenizer_json):
    vocab = json.loads(Path(tokenizer_json).read_text("utf8"))["model"]["vocab"]
    return np.array(sorted(i for w, i in vocab.items() if re.fullmatch("Ġ[a-z]{3,}", w)))


def repeated(w, seed, n=32):
    """[n, 65]: znak początku, 32 różne losowe słowa i te same słowa jeszcze raz. Jak dane.py."""
    rng = np.random.default_rng(seed)
    s = np.stack([rng.choice(w, HALF, replace=False) for _ in range(n)])
    return np.concatenate([np.zeros((n, 1), s.dtype), s, s], 1)


def digest(x):
    return sha256(np.asarray(x, "<i8").tobytes()).hexdigest()


def score(model, W, ids):
    """Na ciąg: średni błąd słów 2..32 w pierwszej i drugiej połowie oraz odsetek trafień w drugiej."""
    x = run(model, W, ids)
    out = []
    for b in range(len(ids)):
        s = logits(model, x[b, 1:2 * HALF]).astype(np.float64)
        t = ids[b, 2:]
        top = s.max(-1, keepdims=True)
        nll = np.log(np.exp(s - top).sum(-1)) + top[:, 0] - s[np.arange(len(t)), t]
        hit = s.argmax(-1) == t
        out.append([nll[:HALF - 1].mean(), nll[HALF:].mean(), hit[HALF:].mean()])
    return np.array(out)
