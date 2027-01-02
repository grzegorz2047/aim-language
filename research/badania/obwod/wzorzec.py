"""Niezależny wzorzec FP64 dla SPEC.md (punkty 1-5) i SPEC-1.1.md (części A, B i C). Jeden plik, tylko NumPy, nic z debuggera.

Liczy jeden tekst naraz, bez dopełnienia, pętlami po słowach i głowicach. Ma być czytelny, nie szybki.

Wagi: słownik tablic o nazwach z pliku SafeTensors (model.layers.0.self_attn.q_proj.weight i tak dalej).
Konfiguracja: Cfg albo dowolny obiekt z tymi samymi polami.
Nazwy składników: "L1.H2" to zapis głowicy 2 w warstwie 1, "L1.MLP" to zapis FFN w warstwie 1.
Grupy: słownik {nazwa grupy: lista składników}. Widok wskazuje się zbiorem nazw grup.
Kanał: "L1.V0" to wszystkie głowice warstwy 1 z grupy V0, "L1.V0+L1.V1" to obie grupy, "L1.H2" to jedna głowica.
Maska źródeł: bit i = źródło i zastąpione. Maska 0 = przebieg A.

Uruchomienie tego pliku wykonuje self_test().
"""

from dataclasses import dataclass
from itertools import combinations
import sys

import numpy as np


FIRST = 2   # Miary pomijają słowa 0 i 1.


@dataclass(frozen=True)
class Cfg:
    layers: int
    heads: int
    groups: int
    head: int
    width: int
    neurons: int
    vocab: int
    eps: float
    theta: float


# Sieć.

def layer_weights(w, l, dtype=np.float64):
    """Wagi warstwy l w podanej precyzji. Wynik = W @ x."""
    part = {"n1": "input_layernorm", "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
            "o": "self_attn.o_proj", "n2": "post_attention_layernorm", "gate": "mlp.gate_proj",
            "up": "mlp.up_proj", "down": "mlp.down_proj"}
    return {name: np.asarray(w[f"model.layers.{l}.{key}.weight"], np.float32).astype(dtype)
            for name, key in part.items()}


def rope_tables(cfg, length, dtype):
    """Kosinus i sinus dla każdego słowa i każdej pary wymiarów. Zawsze policzone w FP32, tak jak w zwykłym przebiegu modelu,
    a dopiero potem zrzutowane na podaną precyzję."""
    f = np.float32
    freq = f(1) / f(cfg.theta) ** (np.arange(0, cfg.head, 2, dtype=f) / f(cfg.head))
    angle = np.arange(length, dtype=f)[:, None] * freq
    return np.cos(angle).astype(dtype), np.sin(angle).astype(dtype)


def rotate(x, cos, sin):
    """Obróć jeden wektor. Wymiar i tworzy parę z wymiarem i + połowa."""
    a, b = x[:len(x) // 2], x[len(x) // 2:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin])


def norm_scale(x, eps):
    """Skala normy jednego słowa: 1 / sqrt(średnia(x²) + eps)."""
    return 1 / np.sqrt(np.mean(x * x) + x.dtype.type(eps))


def head_inputs(cfg, W, head, x, scales=None):
    """Q przed i po RoPE, K po RoPE oraz V jednej głowicy. Podane scales zastępują skalę normy policzoną z x."""
    n, group = cfg.head, head // (cfg.heads // cfg.groups)
    wq, wk, wv = W["q"][head * n:(head + 1) * n], W["k"][group * n:(group + 1) * n], W["v"][group * n:(group + 1) * n]
    cos, sin = rope_tables(cfg, len(x), x.dtype)
    raw, q, k, v = (np.zeros((len(x), n), x.dtype) for _ in range(4))
    for t in range(len(x)):
        y = x[t] * (norm_scale(x[t], cfg.eps) if scales is None else scales[t]) * W["n1"]
        raw[t] = wq @ y
        q[t] = rotate(raw[t], cos[t], sin[t])
        k[t] = rotate(wk @ y, cos[t], sin[t])
        v[t] = wv @ y
    return raw, q, k, v


def pattern(q, k):
    """Punkty przed softmax i uwaga. Późniejsze słowa: punkty -inf, uwaga 0."""
    length, n = q.shape
    points, att = np.full((length, length), -np.inf, q.dtype), np.zeros((length, length), q.dtype)
    for t in range(length):
        for u in range(t + 1):
            points[t, u] = q[t] @ k[u] / q.dtype.type(n) ** 0.5
        e = np.exp(points[t, :t + 1] - points[t, :t + 1].max())
        att[t, :t + 1] = e / e.sum()
    return points, att


def mix(att, v):
    """z = uwaga @ V, słowo po słowie."""
    return np.stack([att[t, :t + 1] @ v[:t + 1] for t in range(len(v))])


def write(cfg, W, head, z):
    """Zapis głowicy do stanu: h = z @ O^T."""
    o = W["o"][:, head * cfg.head:(head + 1) * cfg.head]
    return np.stack([o @ row for row in z])


def ffn(cfg, W, x):
    out = np.zeros_like(x)
    for t in range(len(x)):
        y = x[t] * norm_scale(x[t], cfg.eps) * W["n2"]
        g = W["gate"] @ y
        out[t] = W["down"] @ (g / (1 + np.exp(-np.maximum(g, -80))) * (W["up"] @ y))
    return out


def run_layer(cfg, W, x, replace=None):
    """Jedna warstwa. replace: {głowica: z} zastępuje wyjścia głowic przed O."""
    z, h, after = [], [], x
    for head in range(cfg.heads):
        _, q, k, v = head_inputs(cfg, W, head, x)
        z.append(mix(pattern(q, k)[1], v))
        if replace and head in replace:
            z[head] = np.array(replace[head], x.dtype)
        h.append(write(cfg, W, head, z[head]))
        after = after + h[head]
    f = ffn(cfg, W, after)
    return {"z": z, "h": h, "ffn": f, "out": after + f}


def state_before(w, cfg, tokens, s):
    """Stan przed warstwą s ze zwykłego przebiegu FP32. Inna kolejność działań FP32 daje inne ostatnie bity,
    więc przy porównaniu z innym programem trzeba obu stronom podać ten sam stan."""
    x = np.asarray(w["model.embed_tokens.weight"], np.float32)[np.asarray(tokens)]
    for l in range(s):
        x = run_layer(cfg, layer_weights(w, l, np.float32), x)["out"]
    return x


# 1. Zastępowanie źródeł. Każda funkcja zwraca {głowica: z o kształcie (słowa, szerokość głowicy)}.

def source_outputs(w, cfg, s, heads, x_s):
    """Zwykłe z wybranych głowic warstwy s."""
    z = run_layer(cfg, layer_weights(w, s), np.asarray(x_s, np.float64))["z"]
    return {h: z[h] for h in heads}


def source_zero(cfg, heads, length):
    return {h: np.zeros((length, cfg.head)) for h in heads}


def mean_by_position(texts, length):
    """texts: z jednej głowicy, po jednej tablicy (słowa, szerokość) na tekst. Wynik: średnie dla słów 0, 1 i t >= 2.
    Dla t >= 2 najpierw średnia wewnątrz tekstu, potem po tekstach z równą wagą. Tekst bez takich słów pomijamy."""
    kinds = [[z[0] for z in texts if len(z) > 0], [z[1] for z in texts if len(z) > 1],
             [sum(z[2:]) / len(z[2:]) for z in texts if len(z) > 2]]
    if any(not kind for kind in kinds[:length]):
        raise ValueError("Teksty do średniej są za krótkie.")
    return np.stack([sum(kinds[min(t, 2)]) / len(kinds[min(t, 2)]) for t in range(length)])


def source_mean(w, cfg, s, heads, length, other_states):
    """Średnie z osobnych tekstów. other_states: stany przed warstwą s, po jednym na tekst."""
    outputs = [source_outputs(w, cfg, s, heads, x) for x in other_states]
    return {h: mean_by_position([z[h] for z in outputs], length) for h in heads}


def source_donor(w, cfg, s, heads, length, donor_state):
    if len(donor_state) != length:
        raise ValueError("Dawca musi mieć tyle samo słów.")
    return source_outputs(w, cfg, s, heads, donor_state)


def source_constant(cfg, heads, length, vectors):
    """vectors: {głowica: wektor}."""
    return {h: np.stack([np.array(vectors[h], np.float64).reshape(cfg.head)] * length) for h in heads}


# 2. Składniki.

def check_sources(cfg, x, s, t, replace):
    if not 0 <= s < t < cfg.layers:
        raise ValueError("Warstwa s musi być przed warstwą t, a obie muszą istnieć.")
    if not replace or any(not 0 <= h < cfg.heads or np.shape(z) != (len(x), cfg.head) for h, z in replace.items()):
        raise ValueError("Złe głowice źródłowe albo zły rozmiar zastąpienia.")


def run_pair(w, cfg, x_s, s, t, replace):
    """Przebiegi A i B od warstwy s do wejścia warstwy t oraz składniki różnicy.

    Wynik: A i B {warstwa: wynik run_layer}, xA i xB {warstwa: stan przed nią}, parts {składnik: zmiana}.
    Kolejność w parts: źródła, FFN(s), potem dla każdej warstwy pośredniej głowice i FFN."""
    x = np.asarray(x_s, np.float64)
    check_sources(cfg, x, s, t, replace)
    A, B, xA, xB, parts = {}, {}, {s: x}, {s: x}, {}
    for l in range(s, t):
        W = layer_weights(w, l)
        A[l] = run_layer(cfg, W, xA[l])
        B[l] = run_layer(cfg, W, xB[l], replace if l == s else None)
        xA[l + 1], xB[l + 1] = A[l]["out"], B[l]["out"]
        for h in sorted(replace) if l == s else range(cfg.heads):
            parts[f"L{l}.H{h}"] = B[l]["h"][h] - A[l]["h"][h]
        parts[f"L{l}.MLP"] = B[l]["ffn"] - A[l]["ffn"]
    return {"s": s, "t": t, "A": A, "B": B, "xA": xA, "xB": xB, "parts": parts}


def default_groups(run):
    """Grupy: źródła razem, każde FFN osobno, uwaga każdej warstwy pośredniej razem."""
    groups = {}
    for name in run["parts"]:
        layer, kind = name.split(".")
        groups.setdefault(name if kind == "MLP" else f"{layer}.H", []).append(name)
    return groups


def check_groups(run, groups):
    names = [name for group in groups.values() for name in group]
    if len(groups) > 6 or len(names) != len(set(names)) or set(names) != set(run["parts"]):
        raise ValueError("Grupy (najwyżej 6) muszą być rozłączne i razem dawać wszystkie składniki.")


# 3. Widoki.

def changed_state(run, groups, chosen):
    """x_U = x_t(A) + zmiany z wybranych grup, dodawane w kolejności składników, a nie w kolejności grup."""
    names = [name for group in chosen for name in groups[group]]
    x = run["xA"][run["t"]]
    for name, change in run["parts"].items():
        if name in names:
            x = x + change
    return x


def look(w, cfg, t, r, x_q, x_kv, scales=None):
    """Głowica r: Q z x_q, a K i V z x_kv. scales: skala normy dla Q, gdy nie ma być liczona na nowo."""
    W = layer_weights(w, t)
    raw, q, _, _ = head_inputs(cfg, W, r, x_q, scales)
    _, _, k, v = head_inputs(cfg, W, r, x_kv)
    points, att = pattern(q, k)
    z = mix(att, v)
    return {"q_raw": raw, "q": q, "points": points, "att": att, "z": z, "h": write(cfg, W, r, z)}


def all_views(w, cfg, run, r, groups):
    """{frozenset nazw grup: widok} dla każdego podzbioru, a pod kluczem "pelna" pełna zmiana."""
    check_groups(run, groups)
    t, views = run["t"], {}
    for size in range(len(groups) + 1):
        for chosen in combinations(groups, size):
            views[frozenset(chosen)] = look(w, cfg, t, r, changed_state(run, groups, chosen), run["xA"][t])
    views["pelna"] = look(w, cfg, t, r, run["xB"][t], run["xB"][t])
    return views


def frozen_query(w, cfg, run, r, groups, chosen):
    """Q przed i po RoPE, gdy skala normy jest wzięta z A. Tylko do kontroli liniowości."""
    t = run["t"]
    scales = [norm_scale(x, cfg.eps) for x in run["xA"][t]]
    return head_inputs(cfg, layer_weights(w, t), r, changed_state(run, groups, chosen), scales)[:2]


# 4. Miary.

def mean_dot(a, b):
    """Średnia po słowach t >= 2 z iloczynu skalarnego."""
    if len(a) <= FIRST:
        raise ValueError("Tekst ma mniej niż 3 słowa.")
    return float(sum(a[t] @ b[t] for t in range(FIRST, len(a))) / (len(a) - FIRST))


def mean_square(a):
    """Średnia po słowach t >= 2 z kwadratu długości."""
    return mean_dot(a, a)


def cosine(a, b):
    """Kosinus z sum po słowach t >= 2. None, gdy któraś norma jest zerem."""
    ab, aa, bb = (sum(float(p[t] @ q[t]) for t in range(FIRST, len(a))) for p, q in ((a, b), (a, a), (b, b)))
    return None if aa == 0 or bb == 0 else ab / (aa ** 0.5 * bb ** 0.5)


def text_fields(views, groups, family=None):
    """Pola tekstu, wspólne dla wszystkich grup. family: rodzina podana przez użytkownika albo None."""
    none, full = views[frozenset()], views[frozenset(groups)]
    h = none["h"][FIRST:]
    return {"n": len(h), "rodzina": family, "h_suma": sum(h), "h_kwadrat": float(sum(row @ row for row in h)),
            "D": mean_square(full["h"] - none["h"]),
            "pelna": mean_square(views["pelna"]["h"] - none["h"]),
            "D_q": mean_square(full["q"] - none["q"])}


def four_views(views, groups, chosen):
    """Widoki: żadna grupa, tylko M, wszystkie, wszystkie bez M."""
    every, chosen = frozenset(groups), frozenset(chosen)
    if not chosen <= every:
        raise ValueError("Nie ma takiej grupy.")
    return views[frozenset()], views[chosen], views[every], views[every - chosen]


def measures(views, groups, chosen):
    """Miary dla M = chosen (zbiór nazw grup). Klucze z _q dotyczą q po RoPE."""
    none, only, full, without = four_views(views, groups, chosen)
    result = {"pelna": mean_square(views["pelna"]["h"] - none["h"]),
              "cos": cosine(only["h"] - none["h"], full["h"] - none["h"])}
    for key, end in (("h", ""), ("q", "_q")):
        d, s, e = full[key] - none[key], only[key] - none[key], without[key] - none[key]
        result |= {"D" + end: mean_square(d), "S" + end: mean_square(s), "N" + end: mean_square(full[key] - without[key]),
                   "E" + end: mean_square(e), "iloczyn_S" + end: mean_dot(s, d), "iloczyn_ME" + end: mean_dot(s, e)}
    return result


def identity(views, groups, chosen):
    """Kontrola miar: {"h" albo "q": (średnia ||d - s - e||² wprost, S + N - 2 iloczyn_S + 2 iloczyn_ME)}."""
    none, only, full, without = four_views(views, groups, chosen)
    m, result = measures(views, groups, chosen), {}
    for key, end in (("h", ""), ("q", "_q")):
        d, s, e = full[key] - none[key], only[key] - none[key], without[key] - none[key]
        result[key] = (mean_square(d - s - e),
                       m["S" + end] + m["N" + end] - 2 * m["iloczyn_S" + end] + 2 * m["iloczyn_ME" + end])
    return result


# 5. Kanały warstwy pośredniej.

def channel_heads(cfg, text):
    """Odczytaj nazwę kanału, na przykład "L1.V0+L1.V1" albo "L1.H2". Zwraca (warstwa, głowice)."""
    layers, heads, size = set(), set(), cfg.heads // cfg.groups
    for name in text.split("+"):
        layer, piece = name.strip().split(".")
        kind, index = piece[0], int(piece[1:])
        if layer[0] != "L" or kind not in "VH" or not 0 <= index < (cfg.groups if kind == "V" else cfg.heads):
            raise ValueError(f"Nie ma takiego kanału: {name}.")
        layers.add(int(layer[1:]))
        heads |= set(range(index * size, (index + 1) * size)) if kind == "V" else {index}
    if len(layers) != 1:
        raise ValueError("Kanał musi leżeć w jednej warstwie.")
    return layers.pop(), sorted(heads)


def channels(w, cfg, run, l, heads, x_changed=None):
    """Zmiana zapisu głowic warstwy l: tylko przez V, tylko przez Q i K, cała oraz reszta = cała - V - QK.

    Wejście po zmianie to x_l(B) albo podany stan x_changed. Skala normy jest liczona z tego stanu.
    Wynik: {głowica: {"V", "QK", "calosc", "reszta"}}, każda tablica o kształcie (słowa, szerokość stanu)."""
    if not run["s"] < l < run["t"]:
        raise ValueError("Warstwa pośrednia musi leżeć między s i t.")
    W, xa = layer_weights(w, l), run["xA"][l]
    xb = run["xB"][l] if x_changed is None else np.asarray(x_changed, np.float64)
    result = {}
    for h in heads:
        _, qa, ka, va = head_inputs(cfg, W, h, xa)
        _, qb, kb, vb = head_inputs(cfg, W, h, xb)
        att_a, att_b = pattern(qa, ka)[1], pattern(qb, kb)[1]
        base = write(cfg, W, h, mix(att_a, va))
        by_v = write(cfg, W, h, mix(att_a, vb)) - base
        by_qk = write(cfg, W, h, mix(att_b, va)) - base
        whole = write(cfg, W, h, mix(att_b, vb)) - base
        result[h] = {"V": by_v, "QK": by_qk, "calosc": whole, "reszta": whole - by_v - by_qk}
    return result


def channel_rest(result):
    """Reszta jako jedna liczba: średnia po słowach t >= 2 z ||suma reszt wybranych głowic||²."""
    return mean_square(sum(c["reszta"] for c in result.values()))


def channel_view(w, cfg, run, r, result, channel):
    """Widok kanału: x_t(A) plus sama zmiana głowic z result drogą "V", "QK" albo "calosc". Nic więcej się nie zmienia."""
    x_a = x = run["xA"][run["t"]]
    for h in sorted(result):
        x = x + result[h][channel]
    return look(w, cfg, run["t"], r, x, x_a)


def channel_measures(views, groups, view):
    """S i zgodność kierunku dla widoku z channel_view."""
    none, full = views[frozenset()], views[frozenset(groups)]
    return {"S": mean_square(view["h"] - none["h"]), "cos": cosine(view["h"] - none["h"], full["h"] - none["h"]),
            "S_q": mean_square(view["q"] - none["q"])}


# SPEC-1.1, część C. Maski źródeł.

def mixed(f, pick, mask=0):
    """Różnica mieszana dla źródeł z pick (numery bitów). f: {maska: liczba albo tablica}. Źródła spoza pick zostają z A.
    Na przykład f(12) - f(1) - f(2) + f(0), liczone źródło po źródle: (f(12) - f(2)) - (f(1) - f(0)).
    Dzięki temu źródło, które nic nie zmienia, daje dokładne zero także w trójce."""
    if not pick:
        return f[mask]
    *rest, last = pick
    return mixed(f, rest, mask | 1 << last) - mixed(f, rest, mask)


def interactions(f, count):
    """Różnice mieszane każdej pary źródeł i trójki. f: {maska: tablica (słowa, szerokość)}.

    Wynik: {krotka numerów źródeł: {"wektor", "kwadrat", "energia"}}. kwadrat to średnia ||wektor||² po t >= 2.
    energia to ta sama różnica mieszana, ale z liczb średnia ||f||². Niezerowa energia nie oznacza, że wektory się nie sumują."""
    energy, result = {mask: mean_square(a) for mask, a in f.items()}, {}
    for size in range(2, count + 1):
        for pick in combinations(range(count), size):
            vector = mixed(f, pick)
            result[pick] = {"wektor": vector, "kwadrat": mean_square(vector), "energia": mixed(energy, pick)}
    return result


def source_masks(w, cfg, x_s, s, t, r, replace, sources=None):
    """Osobny przebieg dla każdego podzbioru 1-3 źródeł. sources: kolejność głowic (bit i = sources[i]), domyślnie jak w replace.

    Wynik: sources, x {maska: stan przed warstwą t} oraz dla wariantów "Q" (K i V z A) i "pelna":
    views[wariant] {maska: widok}, D[wariant] i D_q[wariant] {maska: liczba względem maski 0},
    interactions[wariant]["h" albo "q"] {krotka numerów źródeł: wynik interactions}."""
    sources = list(replace) if sources is None else list(sources)
    x_s = np.asarray(x_s, np.float64)
    check_sources(cfg, x_s, s, t, replace)
    if not 1 <= len(sources) <= 3 or len(set(sources)) != len(sources) or set(sources) != set(replace):
        raise ValueError("Maski wymagają od 1 do 3 różnych źródeł, tych samych co w zastąpieniu.")
    if not 0 <= r < cfg.heads:
        raise ValueError("Nie ma takiej głowicy r.")
    states = {}
    for mask in range(1 << len(sources)):
        chosen = {h: replace[h] for i, h in enumerate(sources) if mask >> i & 1}
        x = x_s
        for l in range(s, t):
            x = run_layer(cfg, layer_weights(w, l), x, chosen if l == s else None)["out"]
        states[mask] = x
    result = {"sources": sources, "x": states, "views": {}, "D": {}, "D_q": {}, "interactions": {}}
    for way in ("Q", "pelna"):
        views = {mask: look(w, cfg, t, r, x, states[0] if way == "Q" else x) for mask, x in states.items()}
        result["views"][way] = views
        result["D"][way] = {mask: mean_square(view["h"] - views[0]["h"]) for mask, view in views.items()}
        result["D_q"][way] = {mask: mean_square(view["q"] - views[0]["q"]) for mask, view in views.items()}
        result["interactions"][way] = {key: interactions({mask: view[key] for mask, view in views.items()}, len(sources))
                                       for key in ("h", "q")}
    return result


# Całość dla jednego tekstu.

def analyze(w, cfg, x_s, s, t, r, replace, groups=None, family=None):
    """Punkty 2-4 dla jednego tekstu. Zwraca run, groups, views, text (pola tekstu) i measures {grupa: miary}."""
    if len(x_s) <= FIRST:
        raise ValueError("Tekst ma mniej niż 3 słowa.")
    if not 0 <= r < cfg.heads:
        raise ValueError("Nie ma takiej głowicy r.")
    run = run_pair(w, cfg, x_s, s, t, replace)
    groups = default_groups(run) if groups is None else groups
    views = all_views(w, cfg, run, r, groups)
    return {"run": run, "groups": groups, "views": views, "text": text_fields(views, groups, family),
            "measures": {g: measures(views, groups, [g]) for g in groups}}


# Losowe sieci i kontrola wzorca.

def random_network(seed, groups=None, head=None, layers=None):
    """Mała losowa sieć. Zwraca (wagi FP32, Cfg). Wagi Q i K dają punkty o rozrzucie około 2."""
    rng = np.random.default_rng(seed)
    groups = groups or int(rng.integers(1, 4))
    heads = groups * int(rng.integers(2 if groups == 1 else 1, 4))
    cfg = Cfg(layers or int(rng.integers(4, 6)), heads, groups, head or int(rng.choice([8, 16])),
              int(rng.integers(20, 41)), int(rng.integers(12, 30)), 50,
              float(rng.choice([1e-5, 1e-3])), float(rng.choice([100, 10000])))

    def normal(shape, size):
        return (rng.standard_normal(shape) * size).astype(np.float32)
    w = {"model.embed_tokens.weight": normal((cfg.vocab, cfg.width), 0.7),
         "model.norm.weight": rng.uniform(0.5, 1.5, cfg.width).astype(np.float32)}
    inside, outside = cfg.width ** -0.5, (cfg.heads * cfg.head) ** -0.5
    for l in range(cfg.layers):
        sizes = {"self_attn.q_proj": ((cfg.heads * cfg.head, cfg.width), 1.4 * inside),
                 "self_attn.k_proj": ((cfg.groups * cfg.head, cfg.width), 1.4 * inside),
                 "self_attn.v_proj": ((cfg.groups * cfg.head, cfg.width), inside),
                 "self_attn.o_proj": ((cfg.width, cfg.heads * cfg.head), outside),
                 "mlp.gate_proj": ((cfg.neurons, cfg.width), 1.5 * inside),
                 "mlp.up_proj": ((cfg.neurons, cfg.width), 1.5 * inside),
                 "mlp.down_proj": ((cfg.width, cfg.neurons), cfg.neurons ** -0.5)}
        for name, (shape, size) in sizes.items():
            w[f"model.layers.{l}.{name}.weight"] = normal(shape, size)
        for name in ("input_layernorm", "post_attention_layernorm"):
            w[f"model.layers.{l}.{name}.weight"] = rng.uniform(0.4, 1.6, cfg.width).astype(np.float32)
    return w, cfg


def hand_cases(exact, refused):
    """Małe przypadki z wynikami policzonymi ręcznie. Liczby są tak dobrane, że działania FP64 są dokładne."""
    # Średnia: słowa t >= 2 dają w tekstach 3 i (7 + 9 + 14) / 3 = 10, więc 6,5. Przy wadze słów byłoby 8,25.
    a, b, c = (np.array(z, float)[:, None] for z in ([1, 2, 3], [5, 6, 7, 9, 14], [9, 10]))
    exact("ręcznie: średnia dwóch tekstów", mean_by_position([a, b], 4)[:, 0], [3, 4, 6.5, 6.5])
    exact("ręcznie: tekst bez słów t >= 2", mean_by_position([a, b, c], 3)[:, 0], [5, 6, 6.5])
    exact("ręcznie: tekst bez słowa 1", mean_by_position([a, b, c[:1]], 2)[:, 0], [5, 4])
    exact("ręcznie: krótki cel, krótkie teksty", mean_by_position([c], 2)[:, 0], [9, 10])
    refused("brak słów t >= 2 do średniej", mean_by_position, [c], 3)
    refused("brak słowa 1 do średniej", mean_by_position, [c[:1]], 2)
    refused("brak tekstów do średniej", mean_by_position, [], 1)

    # Miary: słowo 2 ma d = (3, 4), s = (0, 2), e = (2, 1). Słowo 3 bez zmian. Słowa 0 i 1 to śmieci, które nie mogą wejść.
    def view(junk, *change):
        h = np.array([[junk, 1], [7, junk], [1, 1], [2, 0]], float)
        h[2] += change
        return {"h": h, "q": 2 * h}
    views = {frozenset(): view(50, 0, 0), frozenset("M"): view(60, 0, 2), frozenset("R"): view(70, 2, 1),
             frozenset("MR"): view(80, 3, 4), "pelna": view(90, 6, 8)}
    groups = {"M": [], "R": []}
    f = text_fields(views, groups, "bajki")
    exact("ręcznie: pola tekstu", [f["n"], f["h_kwadrat"], *f["h_suma"], f["D"], f["pelna"], f["D_q"]], [2, 6, 3, 1, 12.5, 50, 50])
    exact("ręcznie: rodzina", [f["rodzina"], text_fields(views, groups)["rodzina"]], ["bajki", None])
    m = measures(views, groups, "M")
    hand = {"D": 12.5, "S": 2, "N": 5, "E": 2.5, "iloczyn_S": 4, "iloczyn_ME": 1}
    for key, value in hand.items():
        exact("ręcznie: " + key, [m[key], m[key + "_q"]], [value, 4 * value])
    exact("ręcznie: cos", m["cos"], 8 / (4 ** 0.5 * 25 ** 0.5))
    exact("ręcznie: ||d - s - e||²", [*identity(views, groups, "M")["h"], *identity(views, groups, "M")["q"]], [1, 1, 4, 4])

    # Różnice mieszane: x, y, z = 1, gdy źródło 0, 1, 2 jest zastąpione. Tylko słowo 2 ma znaczenie.
    def table(function):
        return {mask: np.array([[mask ** 2, 3], [mask, mask ** 3], function(*(mask >> i & 1 for i in range(3)))], float)
                for mask in range(8)}
    one = interactions(table(lambda x, y, z: (x * y * z, 2 * x * y)), 3)
    exact("ręcznie: kwadraty różnic", [one[p]["kwadrat"] for p in ((0, 1), (0, 2), (1, 2), (0, 1, 2))], [4, 0, 0, 1])
    exact("ręcznie: różnice energii", [one[p]["energia"] for p in ((0, 1), (0, 2), (1, 2), (0, 1, 2))], [4, 0, 0, 1])
    exact("ręcznie: wektor trójki", one[0, 1, 2]["wektor"][2], [1, 0])
    # Wektory się sumują, więc ich różnice są zerem. Energia (x + 2y + 3z + 1)² ma iloczyny 2 * 1 * 2, 2 * 1 * 3 i 2 * 2 * 3.
    flat = interactions(table(lambda x, y, z: (x + 2 * y + 3 * z + 1, 0)), 3)
    exact("ręcznie: energia bez wektora, wektory", [v["kwadrat"] for v in flat.values()], [0, 0, 0, 0])
    exact("ręcznie: energia bez wektora, energie", [v["energia"] for v in flat.values()], [4, 6, 12, 0])
    exact("ręcznie: jedno źródło nie ma par", len(interactions({0: np.ones((3, 1)), 1: np.ones((3, 1))}, 1)), 0)

    cfg = Cfg(3, 6, 2, 8, 20, 12, 50, 1e-5, 100.0)
    exact("nazwa kanału: jedna grupa", channel_heads(cfg, "L1.V1"), (1, [3, 4, 5]))
    exact("nazwa kanału: dwie grupy i głowica", [channel_heads(cfg, "L1.V0+L1.V1")[1], channel_heads(cfg, "L1.H2+L1.V1")[1]],
          [[0, 1, 2, 3, 4, 5], [2, 3, 4, 5]])
    refused("kanał spoza sieci", channel_heads, cfg, "L1.V2")
    refused("kanał w dwóch warstwach", channel_heads, cfg, "L1.V0+L2.V0")


def self_test(seeds=range(6), log=print):
    """Sprawdź tożsamości wzorca na losowych sieciach. Zwraca True, gdy wszystkie się zgadzają."""
    worst, least = {}, {}   # Największy błąd względny tożsamości. Najmniejsza różnica, która ma być widoczna.

    def same(name, a, b, size=None):
        a, b = np.asarray(a), np.asarray(b)
        size = np.abs(b).max() if size is None else size
        error = float(np.abs(a - b).max() / (size or 1))
        worst[name] = max(worst.get(name, 0.0), error if np.isfinite(error) else np.inf)   # NaN to błąd, nie zgodność.

    def exact(name, a, b):
        good = a == b if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) else np.array_equal(a, b)
        worst[name] = max(worst.get(name, 0.0), 0.0 if good else np.inf)

    def refused(name, function, *args):
        try:
            function(*args)
            worst["odmowa: " + name] = np.inf
        except ValueError:
            worst["odmowa: " + name] = 0.0

    def differ(name, a, b):
        gap = float(np.abs(np.asarray(a) - b).max() / np.abs(b).max())
        least[name] = min(least.get(name, np.inf), gap if np.isfinite(gap) else 0.0)

    def rope64(cfg, length):
        angle = np.arange(length)[:, None] / cfg.theta ** (np.arange(0, cfg.head, 2) / cfg.head)
        return np.cos(angle), np.sin(angle)

    hand_cases(exact, refused)

    for seed in seeds:
        w, cfg = random_network(seed, groups=seed % 3 + 1, head=(8, 16)[seed // 3 % 2])
        rng = np.random.default_rng(1000 + seed)
        s, t = ((0, 2), (1, 3), (0, 3))[seed % 3]
        r, length = int(rng.integers(cfg.heads)), (3, 6, 8)[seed % 3]
        heads = sorted(rng.choice(cfg.heads, min(2, cfg.heads), replace=False).tolist())
        log(f"sieć {seed}: warstw {cfg.layers}, głowic {cfg.heads} po {cfg.head}, grup K/V {cfg.groups}, "
            f"źródła L{s}.H{heads}, cel L{t}.H{r}, słów {length}")
        x_s, donor = (state_before(w, cfg, rng.integers(cfg.vocab, size=length), s) for _ in range(2))
        others = [state_before(w, cfg, rng.integers(cfg.vocab, size=n), s) for n in (2, 3, 5)]
        own = source_outputs(w, cfg, s, heads, x_s)
        mean = source_mean(w, cfg, s, heads, length, others)
        rows = [source_outputs(w, cfg, s, heads, x)[heads[0]] for x in others]
        same("średnia: wzór", mean[heads[0]][2:], np.tile((rows[1][2] + rows[2][2:].mean(0)) / 2, (length - 2, 1)))
        differ("średnia ważona słowami zamiast tekstami", np.concatenate([z[2:] for z in rows]).mean(0), mean[heads[0]][2])
        same("średnia: wzór", mean[heads[0]][:2], np.mean([z[:2] for z in rows], 0))
        sources = {"zero": source_zero(cfg, heads, length), "srednia": mean,
                   "dawca": source_donor(w, cfg, s, heads, length, donor),
                   "stala": source_constant(cfg, heads, length, {h: rng.standard_normal(cfg.head) for h in heads})}
        differ("uwaga nie jest równa", look(w, cfg, s, heads[0], *[np.asarray(x_s, np.float64)] * 2)["att"][1, :2], 0.5)
        tables, wide = rope_tables(cfg, length, np.float64), rope64(cfg, length)
        for one, own32, own64 in zip(tables, rope_tables(cfg, length, np.float32), wide):
            exact("RoPE: tablice FP64 to rzut tablic FP32", [one.dtype == np.float64, np.array_equal(one, own32)], [True, True])
            same("RoPE: tablice bliskie FP64 (błąd razy 1e-3)", one * 1e-3, own64 * 1e-3, 1)
        for replace in sources.values():
            a = analyze(w, cfg, x_s, s, t, r, replace, family="a")
            run, groups, views = a["run"], a["groups"], a["views"]
            every, none = frozenset(groups), frozenset()
            xa, xb = run["xA"][t], run["xB"][t]
            same("suma składników = x_t(B) - x_t(A)", sum(run["parts"].values()), xb - xa)
            # Liniowość przy skali z A: każdy podzbiór to suma przyrostów pojedynczych grup.
            start = frozen_query(w, cfg, run, r, groups, none)
            steps = {g: [b - c for b, c in zip(frozen_query(w, cfg, run, r, groups, [g]), start)] for g in groups}
            for chosen in views:
                if chosen in ("pelna", none):
                    continue
                now = frozen_query(w, cfg, run, r, groups, chosen)
                for i, name in enumerate(("przed RoPE", "po RoPE")):
                    same(f"liniowość q {name}", sum(steps[g][i] for g in chosen), now[i] - start[i])
            exact("widok pusty ma q z A", start[1], views[none]["q"])
            # Widok wszystkich grup: Q z B, K i V z A.
            W = layer_weights(w, t)
            _, qb, kb, vb = head_inputs(cfg, W, r, xb)
            _, qa, ka, va = head_inputs(cfg, W, r, xa)
            same("widok wszystkich ma Q z B", views[every]["q"], qb)
            points, att = pattern(qb, ka)
            same("widok wszystkich: uwaga z Q(B), K(A)", views[every]["att"], att)
            same("widok wszystkich: h z Q(B), K(A), V(A)", views[every]["h"], write(cfg, W, r, mix(att, va)))
            same("pełna zmiana = zwykła warstwa na x_t(B)", views["pelna"]["h"], run_layer(cfg, W, xb)["h"][r])
            differ("K i V z B zamiast A", views["pelna"]["h"], views[every]["h"])
            differ("skala normy z A zamiast nowej", frozen_query(w, cfg, run, r, groups, every)[1], views[every]["q"])
            differ("RoPE pominięte", views[every]["q_raw"][1:], views[every]["q"][1:])
            # Miary na brzegach i na liczbach policzonych innym wzorem.
            m = measures(views, groups, every)
            same("M = wszystkie: S = N = D", [m["S"], m["N"], m["S_q"], m["N_q"]], [m["D"], m["D"], m["D_q"], m["D_q"]])
            same("M = wszystkie: cos = 1", m["cos"], 1.0)
            same("D = średnia sum kwadratów", m["D"], np.square(views[every]["h"] - views[none]["h"])[2:].sum(-1).mean())
            same("M = wszystkie: iloczyn_S = D", [m["iloczyn_S"], m["iloczyn_S_q"]], [m["D"], m["D_q"]])
            exact("M = wszystkie: E = iloczyn_ME = 0", [m[k] for k in ("E", "E_q", "iloczyn_ME", "iloczyn_ME_q")], [0.0] * 4)
            h = views[none]["h"][2:]
            same("h_suma i h_kwadrat: wzór", [*a["text"]["h_suma"], a["text"]["h_kwadrat"]], [*h.sum(0), np.square(h).sum()])
            exact("pola tekstu = pola miar", [a["text"][k] for k in ("n", "rodzina", "D", "pelna", "D_q")],
                  [length - 2, "a"] + [m[k] for k in ("D", "pelna", "D_q")])
            for g, one in a["measures"].items():
                for key, (direct, formula) in identity(views, groups, [g]).items():
                    same(f"||d - s - e||² z miar, {key}", formula, direct, one["D" if key == "h" else "D_q"])
                same("iloczyn_S = cos * pierwiastek(S D)", one["iloczyn_S"], (one["cos"] or 0) * (one["S"] * one["D"]) ** 0.5, one["D"])
                rest = measures(views, groups, every - {g})
                exact("E = S dopełnienia, iloczyn_ME symetryczny", [one["E"], one["E_q"], one["iloczyn_ME"], one["iloczyn_ME_q"]],
                      [rest["S"], rest["S_q"], rest["iloczyn_ME"], rest["iloczyn_ME_q"]])
                differ("N policzone jak S", one["N"], one["S"])
                differ("E policzone jak N", one["N"], one["E"])
                differ("iloczyn_ME policzony jak iloczyn_S", one["iloczyn_S"], one["iloczyn_ME"])
                part = changed_state(run, groups, [g])
                differ("przeciwny znak składnika", look(w, cfg, t, r, 2 * xa - part, xa)["h"], views[frozenset([g])]["h"])
            exact("kolejność grup nie zmienia stanu", changed_state(run, dict(reversed(groups.items())), every),
                  changed_state(run, groups, every))
            x = xa
            for change in run["parts"].values():
                x = x + change
            exact("stan: składniki po kolei", changed_state(run, groups, every), x)
            turned = np.stack([rotate(row, *(table[i] for table in wide)) for i, row in enumerate(views[every]["q_raw"])])
            differ("RoPE z tablic FP64 (razy 1e3)", views[every]["q"] + 1e3 * (turned - views[every]["q"]), views[every]["q"])
            # Kanały każdej warstwy pośredniej.
            for l in range(s + 1, t):
                group = f"L{l}.H"
                parts = channels(w, cfg, run, l, range(cfg.heads))
                WL = layer_weights(w, l)
                for h, c in parts.items():
                    exact("kanały: całość = składnik", c["calosc"], run["parts"][f"L{l}.H{h}"])
                    _, q0, k0, v0 = head_inputs(cfg, WL, h, run["xA"][l])
                    _, q1, k1, v1 = head_inputs(cfg, WL, h, run["xB"][l])
                    product = write(cfg, WL, h, mix(pattern(q1, k1)[1] - pattern(q0, k0)[1], v1 - v0))
                    same("kanały: reszta = Δuwaga @ ΔV @ O^T", c["reszta"], product, np.abs(c["calosc"]).max())
                whole = channel_view(w, cfg, run, r, parts, "calosc")
                exact("kanał „całość” = widok tylko M", whole["h"], views[frozenset([group])]["h"])
                by_v, by_qk = (channel_view(w, cfg, run, r, parts, c) for c in ("V", "QK"))
                differ("kanał V a kanał QK", by_v["q"], by_qk["q"])
                # Kanał jednej grupy K/V: to samo co widok z grupą złożoną tylko z tych głowic.
                seen = []
                for g in range(cfg.groups):
                    layer, chosen = channel_heads(cfg, f"L{l}.V{g}")
                    some = channels(w, cfg, run, layer, chosen)
                    names = [f"L{l}.H{h}" for h in chosen]
                    split = {"kanał": names, "inne": [n for n in run["parts"] if n not in names]}
                    exact("kanał grupy = widok tylko tych głowic", channel_view(w, cfg, run, r, some, "calosc")["h"],
                          look(w, cfg, t, r, changed_state(run, split, ["kanał"]), xa)["h"])
                    seen.append(channel_view(w, cfg, run, r, some, "V")["q"])
                both = channels(w, cfg, run, *channel_heads(cfg, "+".join(f"L{l}.V{g}" for g in range(cfg.groups))))
                exact("kanał wszystkich grup = wszystkie głowice", channel_view(w, cfg, run, r, both, "V")["q"], by_v["q"])
                if cfg.groups > 1:
                    differ("zamiana grup V0 i V1", seen[0], seen[1])
        # Maski źródeł: najwyżej trzy źródła w kolejności nierosnącej, żeby zamiana bitów była widoczna.
        three = sorted(rng.choice(cfg.heads, min(3, cfg.heads), replace=False).tolist(), reverse=True)
        replace = source_constant(cfg, three, length, {h: 2 * rng.standard_normal(cfg.head) for h in three})
        masks = source_masks(w, cfg, x_s, s, t, r, replace)
        last, a = len(masks["views"]["Q"]) - 1, analyze(w, cfg, x_s, s, t, r, replace)
        every, none = frozenset(a["groups"]), frozenset()
        exact("maski: kolejność źródeł i liczba masek", [masks["sources"], last + 1], [three, 2 ** len(three)])
        exact("maska 0 = A, maska pełna = B: stany", np.stack([masks["x"][0], masks["x"][last]]),
              np.stack([a["run"]["xA"][t], a["run"]["xB"][t]]))
        for key in ("h", "q"):
            for way in ("Q", "pelna"):
                exact("maska 0 = widok bez zmian", masks["views"][way][0][key], a["views"][none][key])
            same("maska pełna, Q = widok wszystkich grup", masks["views"]["Q"][last][key], a["views"][every][key])
            exact("maska pełna, pelna = pełna zmiana", masks["views"]["pelna"][last][key], a["views"]["pelna"][key])
        same("maska pełna: D", [masks["D"]["Q"][last], masks["D"]["pelna"][last], masks["D_q"]["Q"][last]],
             [a["text"][k] for k in ("D", "pelna", "D_q")])
        exact("maska 0: D = 0", [masks[k][way][0] for k in ("D", "D_q") for way in ("Q", "pelna")], [0.0] * 4)
        for mask in range(1, last + 1):
            some = {h: replace[h] for h, bit in zip(three, f"{mask:03b}"[::-1]) if bit == "1"}
            exact("maska = osobny przebieg z jej źródłami", masks["x"][mask], run_pair(w, cfg, x_s, s, t, some)["xB"][t])
        turned = source_masks(w, cfg, x_s, s, t, r, replace, three[::-1])
        for mask in range(last + 1):
            back = sum(1 << len(three) - 1 - i for i in range(len(three)) if mask >> i & 1)
            exact("odwrócona kolejność = odwrócone bity", turned["x"][back], masks["x"][mask])
        fewer = source_masks(w, cfg, x_s, s, t, r, {h: replace[h] for h in three[:2]})
        exact("dwa źródła = pierwsze cztery maski trzech", np.stack(list(fewer["x"].values())),
              np.stack([masks["x"][m] for m in range(4)]))
        single = source_masks(w, cfg, x_s, s, t, r, {three[0]: replace[three[0]]})
        exact("jedno źródło: dwie maski, bez interakcji", [list(single["x"]), single["interactions"]["Q"]["h"]], [[0, 1], {}])
        for way in ("Q", "pelna"):
            f = {mask: view["h"] for mask, view in masks["views"][way].items()}
            found = masks["interactions"][way]["h"]
            # Zmiana pełnej maski to zmiany pojedynczych źródeł plus wszystkie różnice mieszane, na wektorach i na energii.
            same("maski: pojedyncze + interakcje = całość", sum(f[1 << i] - f[0] for i in range(len(three)))
                 + sum(v["wektor"] for v in found.values()), f[last] - f[0])
            e = {mask: float(np.square(a[2:]).sum(-1).mean()) for mask, a in f.items()}
            same("maski: to samo na energii", sum(e[1 << i] - e[0] for i in range(len(three)))
                 + sum(v["energia"] for v in found.values()), e[last] - e[0], max(e.values()))
            if len(three) == 3:
                same("trójka: wzór ze specyfikacji", found[0, 1, 2]["wektor"],
                     f[7] - f[3] - f[5] - f[6] + f[1] + f[2] + f[4] - f[0], np.abs(f[7] - f[0]).max())
            for v in found.values():
                differ("interakcja energii podana jako interakcja wektorów", v["energia"], v["kwadrat"])
        differ("zamienione bity masek", masks["x"][1] - masks["x"][0], masks["x"][2] - masks["x"][0])
        refused("źródło poza zastąpieniem", source_masks, w, cfg, x_s, s, t, r, replace, [*three[:-1], -1])
        refused("cztery źródła", source_masks, w, cfg, x_s, s, t, r,
                source_zero(cfg, range(4), length) if cfg.heads > 3 else {9: 0})

        # Brak zmiany: zera dokładne, a cos nieokreślony.
        a = analyze(w, cfg, x_s, s, t, r, own)
        for part in a["run"]["parts"].values():
            exact("brak zmiany: składniki = 0", part, np.zeros_like(part))
        for view in a["views"].values():
            for key in view:
                exact("brak zmiany: widoki bez różnic", view[key], a["views"][frozenset()][key])
        for m in a["measures"].values():
            exact("brak zmiany: miary = 0, cos = None", list(m.values()), [None if k == "cos" else 0.0 for k in m])
        for way in source_masks(w, cfg, x_s, s, t, r, own)["interactions"].values():
            for found in way.values():
                for v in found.values():
                    exact("brak zmiany: interakcje = 0", [v["kwadrat"], v["energia"]], [0.0, 0.0])
        for l in range(s + 1, t):
            for c in channels(w, cfg, a["run"], l, range(cfg.heads)).values():
                exact("brak zmiany: kanały = 0", np.stack(list(c.values())), np.zeros((4, length, cfg.width)))
        norms = [w[f"model.layers.{l}.{n}.weight"] for l in range(cfg.layers)
                 for n in ("input_layernorm", "post_attention_layernorm")]
        for i, j in combinations(range(len(norms)), 2):
            differ("wagi norm różne w warstwach", norms[i], norms[j])

    good = True
    log("Tożsamości (największy błąd względny, granica 1e-9):")
    for name, error in worst.items():
        good &= error <= 1e-9
        log(f"  {'dobrze' if error <= 1e-9 else 'BŁĄD  '} {error:8.1e}  {name}")
    log("Czułość (najmniejsza różnica względna, musi być ponad 1e-6):")
    for name, gap in least.items():
        good &= gap > 1e-6
        log(f"  {'dobrze' if gap > 1e-6 else 'BŁĄD  '} {gap:8.1e}  {name}")
    log("Interakcja energii (||h||²) nie oznacza interakcji wektorów: może być niezerowa, gdy wektory dokładnie się sumują.")
    log("Wynik: wszystko się zgadza." if good else "Wynik: są błędy.")
    return good


if __name__ == "__main__":
    sys.exit(0 if self_test() else 1)
