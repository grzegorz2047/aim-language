"""Model w NumPy z możliwością złożenia każdego kawałka z innych wag i liczenia od wybranego miejsca.

Działania są te same co w claude-uszkodzenia/model.py. Kawałek 2l to uwaga warstwy l, a 2l+1 to jej MLP.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EPS, THETA = np.float32(1e-5), 100000
NAZWY = {"q": "attn.q_proj", "k": "attn.k_proj", "v": "attn.v_proj", "o": "attn.o_proj",
         "g": "mlp.gate_proj", "u": "mlp.up_proj", "dn": "mlp.down_proj"}
CZESCI = (("q", "k", "v", "o"), ("g", "u", "dn"))
BLOK = 64


@dataclass(frozen=True)
class Wymiary:
    L: int = 30
    H: int = 9
    KV: int = 3
    DH: int = 64


class Model:
    """Wagi z katalogu .npy (układ [wyjście, wejście]) zapisanego przez claude-uszkodzenia/model.py export."""

    def __init__(self, katalog, wym=Wymiary()):
        f = Path(katalog)
        self.wym = wym
        self.n = 2 * wym.L
        self.E = np.load(f / "model.embed_tokens.npy", mmap_mode="r")
        self.norma = np.array(np.load(f / f"{wym.L}.final_norm_layernorm.npy"))
        self.normy = [np.array(np.load(f / f"{i // 2}.{'post_attention' if i % 2 else 'input'}_layernorm.npy"))
                      for i in range(self.n)]
        self.dokladne = [{p: np.load(f / f"{i // 2}.{NAZWY[p]}.npy", mmap_mode="r") for p in CZESCI[i % 2]}
                         for i in range(self.n)]
        self.wag = [sum(w.size for w in k.values()) for k in self.dokladne]


def mul(x, w):
    return (x.reshape(-1, x.shape[-1]) @ w.T).reshape(*x.shape[:-1], len(w))


def rms(x, g):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * g


def obrot(x, DH):
    T, h = x.shape[1], DH // 2
    f = (1.0 / THETA ** (np.arange(0, DH, 2, dtype=np.float32) / DH)).astype(np.float32)
    a = np.outer(np.arange(T, dtype=np.float32), f)
    c, s = np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)
    x1, x2 = x[..., :h], x[..., h:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def uwaga(wym, n, w, x):
    T = len(x)
    dziel = lambda y, ile: y.reshape(T, ile, wym.DH).transpose(1, 0, 2)
    y = rms(x, n)
    q = obrot(dziel(mul(y, w["q"]), wym.H), wym.DH)
    k = obrot(dziel(mul(y, w["k"]), wym.KV), wym.DH).repeat(wym.H // wym.KV, 0)
    s = np.where(np.tril(np.ones((T, T), bool)), q @ k.swapaxes(-1, -2) / np.float32(np.sqrt(wym.DH)),
                 np.float32(-np.inf))
    s = np.exp(s - s.max(-1, keepdims=True))
    z = (s / s.sum(-1, keepdims=True)) @ dziel(mul(y, w["v"]), wym.KV).repeat(wym.H // wym.KV, 0)
    return x + mul(z.transpose(1, 0, 2).reshape(T, -1), w["o"])


def mlp(n, w, x):
    y = rms(x, n)
    g = mul(y, w["g"])
    return x + mul(g / (1 + np.exp(-g)) * mul(y, w["u"]), w["dn"])


def kawalek(model, i, w, x):
    return mlp(model.normy[i], w, x) if i % 2 else uwaga(model.wym, model.normy[i], w, x)


def wejscie(model, y):
    """Token 0, potem tekst bez ostatniego tokenu. Oceniamy wszystkie tokeny tekstu."""
    y = np.asarray(y)
    return np.asarray(model.E[np.concatenate([[0], y[:-1]])])


def bieg(model, W, x, od=0):
    for i in range(od, model.n):
        x = kawalek(model, i, W[i], x)
    return x


def stany(model, W, x):
    """Stan przed każdym kawałkiem i na końcu, razem n + 1."""
    out = [x]
    for i in range(model.n):
        out.append(kawalek(model, i, W[i], out[-1]))
    return out


def blad(model, x, y):
    """Średni błąd (nat na token) wszystkich tokenów tekstu."""
    y, suma = np.asarray(y), 0.0
    x = rms(x, model.norma)
    for a in range(0, len(y), BLOK):
        s = mul(x[a:a + BLOK], model.E).astype(np.float64)
        t = y[a:a + BLOK]
        top = s.max(-1)
        suma += (np.log(np.exp(s - top[:, None]).sum(-1)) + top - s[np.arange(len(t)), t]).sum()
    wynik = float(suma / len(y))
    if not np.isfinite(wynik):
        raise ValueError("błąd modelu nie jest liczbą skończoną")
    return wynik


def eksport(plik_onnx, katalog):
    """Zapisz dokładne wagi z pliku ONNX jako .npy [wyjście, wejście]. Jak w claude-uszkodzenia/model.py."""
    import onnx
    from onnx import numpy_helper
    katalog = Path(katalog)
    katalog.mkdir(parents=True, exist_ok=True)
    for t in onnx.load(plik_onnx).graph.initializer:
        if t.data_type != onnx.TensorProto.FLOAT or "cache" in t.name:
            continue
        a = numpy_helper.to_array(t)
        if ".MatMul." in t.name:
            a = a.T
        nazwa = t.name.replace("model.layers.", "").replace(".MatMul.weight", "").replace(".weight", "")
        np.save(katalog / f"{nazwa}.npy", np.ascontiguousarray(a))
