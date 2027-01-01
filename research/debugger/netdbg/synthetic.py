"""Mała sieć z ukrytymi, znanymi mechanizmami i sieć losowa, w której nie ma czego znaleźć.

Ukryte mechanizmy (planted):
    L0.H0            przenosi poprzednie słowo do osobnego miejsca w stanie („poprzednie było…”)
    L1.H0            szuka miejsca, w którym poprzednie słowo było takie jak bieżące, i kopiuje słowo stamtąd
    L0.H0 -> L1.K0   połączenie, bez którego L1.H0 nie wie, gdzie patrzeć
    L1.H2            dopasowuje takie same słowa, ale nic ważnego nie zapisuje
    L1.N3            gdy widzi „kot”, zapisuje „mleko”
    L2.N5            powtórka L1.N3
    L2.H0            powtórka L1.H0, o wiele słabsza
    L2.H3            martwa głowica: wszystkie wagi zapisu są zerami
Dla zdania „sad lis dom las lis” sieć odpowiada więc „dom”.
"""

from dataclasses import replace

import numpy as np

from .model import Config, Model


WORDS = ("kot mleko lis dom sad las pies ryba most droga rower okno stół lampa książka zegar ptak drzewo "
         "rzeka góra morze statek chleb ser jabłko gruszka śliwka zupa sól cukier list klucz zamek wieża "
         "szkoła lekcja piłka lalka czapka but").split()
CFG = Config(layers=3, heads=4, groups=2, head=64, width=128, neurons=16, vocab=len(WORDS), eps=1e-5, theta=1e8)
SENTENCE = "sad lis dom las lis"


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token=WORDS[-1]))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return t


def _random(rng, size, c=CFG):
    w = {"model.embed_tokens.weight": rng.standard_normal((CFG.vocab, CFG.width)) / 4,
                 "model.norm.weight": np.ones(CFG.width)}
    for l in range(c.layers):
        shapes = {"self_attn.q_proj": (c.heads * c.head, c.width), "self_attn.k_proj": (c.groups * c.head, c.width),
                  "self_attn.v_proj": (c.groups * c.head, c.width), "self_attn.o_proj": (c.width, c.heads * c.head),
                  "mlp.gate_proj": (c.neurons, c.width), "mlp.up_proj": (c.neurons, c.width),
                  "mlp.down_proj": (c.width, c.neurons)}
        for name, shape in shapes.items():
            w[f"model.layers.{l}.{name}.weight"] = rng.standard_normal(shape) * size
        for name in ("input_layernorm", "post_attention_layernorm"):
            w[f"model.layers.{l}.{name}.weight"] = np.ones(c.width)
    return w


def _model(w, name, c=CFG):
    return Model(c, {k: np.ascontiguousarray(v, np.float32) for k, v in w.items()}, _tokenizer(), name)


def control(seed=0):
    """Sieć losowa. Widok wag ma tu odpowiedzieć „nic nie znaleziono”."""
    return _model(_random(np.random.default_rng(seed), 0.05), "sieć losowa (kontrola)")


def planted(seed=0):
    c, rng = CFG, np.random.default_rng(seed)
    w = _random(rng, 0.004)
    n = c.vocab
    # Trzy miejsca w stanie: bieżące słowo, poprzednie słowo i stała. Losowy obrót ukrywa je w wymiarach.
    basis = np.linalg.qr(rng.standard_normal((c.width, c.width)))[0]
    word, before, always = basis[:n], basis[n:2 * n], basis[2 * n]
    w["model.embed_tokens.weight"] = 2.0 * word + always

    def part(layer, name):
        return w[f"model.layers.{layer}.{name}.weight"]

    def rows(layer, name, i):
        return part(layer, name)[i * c.head:(i + 1) * c.head]

    def out(layer, i):
        return part(layer, "self_attn.o_proj")[:, i * c.head:(i + 1) * c.head]
    half = c.head // 2
    fast, slow = np.arange(12), np.arange(12, half)   # Szybkie obroty mierzą odległość, wolne prawie jej nie widzą.
    turn = c.theta ** (-fast / half)
    pair = np.concatenate([slow, slow + half])[:n]
    # L0.H0: największa zgodność dokładnie jedno słowo wcześniej.
    rows(0, "self_attn.q_proj", 0)[fast] = 6 * always
    rows(0, "self_attn.k_proj", 0)[fast] = 6 * np.cos(turn)[:, None] * always
    rows(0, "self_attn.k_proj", 0)[fast + half] = 6 * np.sin(turn)[:, None] * always
    rows(0, "self_attn.v_proj", 0)[:n] = word
    out(0, 0)[:, :n] = 0.4 * before.T
    # L1.H0 i jej słaba powtórka L2.H0: bieżące słowo pasuje do zapisu „poprzednie było…”.
    for layer, strength in ((1, 1.5), (2, 0.02)):
        rows(layer, "self_attn.q_proj", 0)[pair] = 4 * word
        rows(layer, "self_attn.k_proj", 0)[pair] = 4 * before
        rows(layer, "self_attn.v_proj", 0)[:n] = word
        out(layer, 0)[:, :n] = strength * word.T
    # L1.H2: dopasowuje takie same słowa.
    rows(1, "self_attn.q_proj", 2)[pair] = 2 * word
    rows(1, "self_attn.k_proj", 1)[pair] = 2 * word
    # Neuron „kot” -> „mleko” i jego powtórka.
    for layer, i, strength in ((1, 3, 1.0), (2, 5, 0.3)):
        part(layer, "mlp.gate_proj")[i] = 2 * word[0] - 0.8 * always
        part(layer, "mlp.up_proj")[i] = always
        part(layer, "mlp.down_proj")[:, i] = strength * word[1]
    out(2, 3)[:] = 0
    return _model(w, "mała sieć z ukrytą odpowiedzią")


SPARE = {"para": "jedna głowica zapasowa", "lancuch": "zapas i zapas zapasu", "rownolegle": "dwie głowice robią zawsze to samo",
         "brak": "jedna głowica bez zapasu", "hamulec": "głowica, która tylko hamuje inną"}
START = WORDS[-1]   # Zdania dla tych sieci zaczynają się tym słowem. Uśpiona głowica patrzy na nie i nic nie przenosi.


def spare(kind, seed=0):
    """Sieć ze znanym zapasem dla głowicy kopiującej. Zwróć sieć i listę prawdziwych zestawów.

    Głowica kopiująca zapisuje obok słowa znak „zrobione”. Zapasowa szuka tak samo, ale gdy widzi ten znak, patrzy na słowo startowe.
    Miejsca głowic losuje ziarno, żeby szukanie nie mogło polegać na numerach.
    """
    if kind not in SPARE:
        raise ValueError(f"Rodzaje sieci: {', '.join(SPARE)}.")
    c, rng = replace(CFG, layers=5), np.random.default_rng([seed, 77])
    w, n = _random(rng, 0.004, c), c.vocab
    basis = np.linalg.qr(rng.standard_normal((c.width, c.width)))[0]
    word, before, now = basis[:n], basis[n:2 * n], basis[2 * n:3 * n]   # now: bieżące słowo, którego kopiowanie nie zmienia.
    always, done, half = basis[3 * n], basis[3 * n + 1], c.head // 2
    w["model.embed_tokens.weight"] = 2.0 * word + now + always
    fast, slow = np.arange(12), np.arange(12, half)
    turn, pair, last = c.theta ** (-fast / half), np.concatenate([slow, slow + half])[:n], n - 1

    def rows(layer, name, i):
        return w[f"model.layers.{layer}.self_attn.{name}.weight"][i * c.head:(i + 1) * c.head]

    def out(layer, h):
        return w[f"model.layers.{layer}.self_attn.o_proj.weight"][:, h * c.head:(h + 1) * c.head]

    def group(h):
        return h * c.groups // c.heads
    h = int(rng.integers(c.heads))
    rows(0, "q_proj", h)[fast] = 6 * always
    rows(0, "k_proj", group(h))[fast] = 6 * np.cos(turn)[:, None] * always
    rows(0, "k_proj", group(h))[fast + half] = 6 * np.sin(turn)[:, None] * always
    rows(0, "v_proj", group(h))[:n] = word
    out(0, h)[:, :n] = 0.4 * before.T

    def copier(layer, strength, sleeps, tells=True):
        h = int(rng.integers(c.heads))
        rows(layer, "q_proj", h)[pair] = 24 * now
        rows(layer, "k_proj", group(h))[pair] = 4 * before
        rows(layer, "k_proj", group(h))[pair[last]] = 16 * now[last]
        rows(layer, "v_proj", group(h))[:last] = 2 * now[:last]
        if sleeps:
            rows(layer, "q_proj", h)[pair[last]] += 40 * done
        out(layer, h)[:, :last] = strength * word[:last].T + (1.5 * done[:, None] if tells else 0)
        return f"L{layer}.H{h}"
    if kind == "hamulec":   # Pierwsza głowica nic nie kopiuje. Zapisuje tylko „zrobione” i usypia drugą.
        copier(1, 0.0, False)
        copier(2, 1.5, True, False)
        return _model(w, f"sieć z zapasem: {SPARE[kind]}", c), []
    names = [copier(1, 1.5, False, kind != "rownolegle")]
    for layer in {"para": (2,), "lancuch": (2, 3), "rownolegle": (2,), "brak": ()}[kind]:
        names.append(copier(layer, 1.5, kind != "rownolegle", kind != "rownolegle"))
    return _model(w, f"sieć z zapasem: {SPARE[kind]}", c), [tuple(names)] if len(names) > 1 else []


def copying(count, seed=0):
    """Zdania dla spare(): słowo startowe, różne słowa i na końcu jedno z nich jeszcze raz."""
    rng = np.random.default_rng([seed, 78])
    texts = []
    for _ in range(count):
        s = list(rng.choice(WORDS[2:-1], int(rng.integers(5, 10)), replace=False))
        texts.append(" ".join([START, *s, s[int(rng.integers(0, len(s) - 2))]]))
    return texts
