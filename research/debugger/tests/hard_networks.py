"""Sieci ułożone tak, żeby szukanie zapasu mogło się pomylić. Inna budowa niż w netdbg/synthetic.py.

Tokeny: 0–11 odpowiedzi, 12–21 wypełnienie, 22 początek, 23 koniec. Tekst ma jedną odpowiedź i sieć ma ją powtórzyć na końcu.
"""

import numpy as np

from netdbg.model import Config, Model
from netdbg.runner import Runner

ANSWERS, FILLERS, START, END, VOCAB, WIDTH = 12, 10, 22, 23, 24, 128


class Net:
    def __init__(self, seed, layers=4, ballast=6.0, gain=0.5, heads=4, neurons=24):
        rng = self.rng = np.random.default_rng([seed, 991])
        self.c = Config(layers=layers, heads=heads, groups=heads, head=64, width=WIDTH, neurons=neurons, vocab=VOCAB, eps=1e-5, theta=1e8)
        q = np.linalg.qr(rng.standard_normal((WIDTH, WIDTH)))[0]
        self.word, self.carry, self.flag = q[:VOCAB], q[VOCAB:VOCAB + ANSWERS], q[40]
        self.always, self.answer, self.start, self.end = q[60:64]
        self.ballast = ballast
        emb = 2 * self.word + ballast * self.always
        emb[:ANSWERS] += 2 * self.answer
        emb[START] += 2 * self.start
        emb[END] += 2 * self.end
        self.rms = np.sqrt((ballast ** 2 + 8) / WIDTH)
        self.w = {"model.embed_tokens.weight": emb, "model.norm.weight": np.full(WIDTH, gain)}
        size = heads * 64
        for l in range(layers):
            for name, shape in (("self_attn.q_proj", (size, WIDTH)), ("self_attn.k_proj", (size, WIDTH)), ("self_attn.v_proj", (size, WIDTH)), ("self_attn.o_proj", (WIDTH, size)),
                                ("mlp.gate_proj", (neurons, WIDTH)), ("mlp.up_proj", (neurons, WIDTH)), ("mlp.down_proj", (WIDTH, neurons))):
                self.w[f"model.layers.{l}.{name}.weight"] = rng.standard_normal(shape) * 0.003
            for name in ("input_layernorm", "post_attention_layernorm"):
                self.w[f"model.layers.{l}.{name}.weight"] = np.ones(WIDTH)
        self.free = {l: list(rng.permutation(heads)) for l in range(layers)}

    def part(self, layer, name):
        return self.w[f"model.layers.{layer}.{name}_proj.weight"]

    def head(self, layer, strength, sleeps=False, tells=0.0, carried=False, to_carry=False, only=range(ANSWERS)):
        """Głowica pisze odpowiedź. sleeps: milczy, gdy jest znak „zrobione”. tells: stawia ten znak. only: działa tylko dla tych odpowiedzi."""
        h = int(self.free[layer].pop())
        rows, only, g, unit = slice(h * 64, h * 64 + 64), list(only), 5 * self.rms, self.rms / 2
        q, k, v = (self.part(layer, f"self_attn.{n}")[rows] for n in "qkv")
        o = self.part(layer, "self_attn.o")[:, rows]
        q[14:20], k[14:20] = g * self.end, g * (self.end if carried else self.answer)
        k[20:26], q[20:26] = g * self.start, 0.3 * g * self.end + (4 * g * self.flag if sleeps else 0)
        v[only] = (self.carry if carried else self.word)[only]
        o[:, only] = strength * unit * (self.carry if to_carry else self.word)[only].T + tells * unit * self.flag[:, None]
        return f"L{layer}.H{h}"

    def mlp(self, layer, strength):
        """Blok, który zawsze przepisuje odpowiedź z kierunku carry."""
        gate, up, down = (self.part(layer, f"mlp.{n}") for n in ("gate", "up", "down"))
        k = 6 * self.rms
        gate[:ANSWERS] = k * self.carry - k * self.always / self.ballast
        up[:ANSWERS] = self.rms * self.always / self.ballast
        down[:, :ANSWERS] = strength / 6 * self.word[:ANSWERS].T
        return f"L{layer}.MLP"

    def model(self):
        return Model(self.c, {k: np.ascontiguousarray(v, np.float32) for k, v in self.w.items()}, None, "sieć próbna")


def texts(count, seed):
    rng, out = np.random.default_rng([seed, 992]), []
    for _ in range(count):
        row = list(rng.integers(ANSWERS, ANSWERS + FILLERS, int(rng.integers(5, 10))))
        row.insert(int(rng.integers(len(row) + 1)), int(rng.integers(ANSWERS)))
        out.append([START, *map(int, row), END])
    return out


def later(kind, backup, count=1, seed=0):
    """Wczesna głowica z zapasem albo bez, a dalej niezależne części, które normalizacja tylko wzmacnia."""
    n = Net(seed, 3 + count, *((6, 0.5) if count == 1 else (8, 0.7)))
    n.head(0, 2, to_carry=True)
    pair = [n.head(1, 6, tells=2)] + ([n.head(2, 6 * backup, sleeps=True)] if backup else [])
    for l in range(3, 3 + count):
        n.mlp(l, 3) if kind == "mlp" else n.head(l, 3, carried=True)
    return n.model(), [tuple(pair)] if backup else []


def independent(count, strength, ballast, gain, seed=0):
    n = Net(seed, 4, ballast, gain)
    for j in range(count):
        n.head(1 + j % 3, strength)
    return n.model()


def passenger(strength, seed=0):
    """Prawdziwa para i trzecia głowica, która działa tylko dla trzech odpowiedzi."""
    n = Net(seed, 5)
    pair = n.head(1, 6, tells=2), n.head(2, 6, sleeps=True)
    n.head(4, strength, only=np.random.default_rng(seed).choice(ANSWERS, 3, replace=False))
    return n.model(), [pair]


def hidden(size, backup, seed=0):
    """Duży stały kierunek, który blok L3 usuwa. Bez tego bloku stan jest wiele razy większy, a blok L4 czyta ten kierunek.

    Ze skalą wejścia z sieci bez zmian L4 dopisuje wtedy bardzo dużo, a naprawdę prawie nic. Niczego nie przejmuje.
    """
    n = Net(seed, 5)
    known = np.stack([*n.word, *n.carry, n.flag, n.always, n.answer, n.start, n.end, n.rng.standard_normal(WIDTH)])
    big, small = np.linalg.qr(known.T)[0][:, -1], n.rms
    n.w["model.embed_tokens.weight"] += size * big
    n.rms = np.sqrt((n.ballast ** 2 + 8 + size ** 2) / WIDTH)
    n.head(0, 2, to_carry=True)
    pair = [n.head(1, 6, tells=2)] + ([n.head(2, 6, sleeps=True)] if backup else [])
    gate, up, down = (n.part(3, f"mlp.{x}") for x in ("gate", "up", "down"))
    gate[20], up[20], down[:, 20] = 6 * n.rms * big / size, n.rms * big / size, -size * big / 6
    gate, up, down = (n.part(4, f"mlp.{x}") for x in ("gate", "up", "down"))
    gate[:ANSWERS], up[:ANSWERS], down[:, :ANSWERS] = small * big, small * n.carry, n.word[:ANSWERS].T
    return n.model(), [tuple(pair)] if backup else []


def spoiled(size, seed=0):
    """Głowica L1 pisze odpowiedź, stawia znak „zrobione” i znosi duży kierunek. Blok L2 przejmuje odpowiedź, gdy znaku nie ma.

    Jeden neuron bloku L2 czyta duży kierunek i psuje odpowiedź 0. Po wyłączeniu głowicy teksty z tą odpowiedzią mają dużą liczbę
    ujemną, a ze skalą wejścia z sieci bez zmian jest ona wiele razy większa.
    """
    n = Net(seed)
    known = np.stack([*n.word, *n.carry, n.flag, n.always, n.answer, n.start, n.end, n.rng.standard_normal(WIDTH)])
    big, small, full = np.linalg.qr(known.T)[0][:, -1], n.rms, np.sqrt((n.ballast ** 2 + 8 + size ** 2) / WIDTH)
    n.head(0, 2, to_carry=True)
    name = n.head(1, 6, tells=2)
    h = int(name.split("H")[1])
    gate, up, down = (n.part(0, f"mlp.{x}") for x in ("gate", "up", "down"))
    gate[21], up[21], down[:, 21] = 3 * small * n.end, small * n.end / 2, size / 6 * big
    n.part(1, "self_attn.q")[h * 64:h * 64 + 64] *= full / small
    n.part(1, "self_attn.o")[:, h * 64:h * 64 + ANSWERS] -= size * small / 2 * big[:, None]
    gate, up, down = (n.part(2, f"mlp.{x}") for x in ("gate", "up", "down"))
    gate[:ANSWERS], up[:ANSWERS] = 6 * small * (n.carry - n.flag), small * n.always / n.ballast
    down[:, :ANSWERS] = 2 * size / 9 * n.word[:ANSWERS].T
    gate[22], up[22], down[:, 22] = big, big / WIDTH, 10 * (n.word[:ANSWERS].mean(0) - n.word[0])
    left = Runner(n.model()).run(texts(1, seed)[0], [f"{name}=off"]).resid[3][-1]   # Blok L3 usuwa to, co zostało z dużego kierunku.
    rest = float(big @ left)
    unit = np.sqrt((left ** 2).mean()) / rest
    gate, up, down = (n.part(3, f"mlp.{x}") for x in ("gate", "up", "down"))
    gate[20], up[20], down[:, 20] = 6 * unit * big, unit * big, -rest / 6 * big
    return n.model(), [(name, "L2.MLP")]


def two_blocks(seed=0):
    n = Net(seed)
    n.head(0, 2, to_carry=True)
    blocks = n.mlp(1, 6), n.mlp(2, 6)
    return n.model(), blocks
