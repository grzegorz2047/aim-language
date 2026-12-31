"""Druga wersja wag: zaokrąglona na miejscu albo z innego katalogu.

Reguła zaokrąglania, taka sama dla INT8 i INT4. Dotyczy macierzy uwagi (Q, K, V, O), MLP (gate, up, down) i tabeli słów:
    1. Każdy wiersz macierzy (jedna liczba wyniku) dzielimy na grupy po 32 kolejne wagi. Ostatnia może być krótsza.
    2. Krok grupy to największa wartość bezwzględna podzielona przez 127 (INT8) albo 7 (INT4), liczona w FP32.
    3. Waga to najbliższa liczba całkowita kroków, a przy remisie parzysta. Zera przesunięcia nie ma.
    4. Do obliczeń wraca liczba całkowita razy krok, w FP32. Grupa samych zer zostaje zerami.
Wagi normalizacji zostają bez zmian. Obliczenia w sieci dalej są w FP32: zaokrąglone są tylko wagi.
"""

import copy
import re

import numpy as np

from .causes import identify
from .model import Model


GROUP = 32
BITS = {"int8": 8, "int4": 4}
ATTENTION, MLP = ("n1", "q", "k", "v", "o"), ("n2", "gate", "up", "down")
RULE = ("Każdy wiersz macierzy w grupach po 32 kolejne wagi. Krok = największa wartość bezwzględna w grupie / {limit}. "
        "Waga = najbliższa całkowita liczba kroków (remis do parzystej) razy krok, FP32. Normalizacje bez zmian.")


def rounded(w, bits):
    """Zaokrąglona kopia macierzy według reguły z początku pliku."""
    limit = np.float32(2 ** (bits - 1) - 1)
    out = np.empty_like(w)
    for start in range(0, w.shape[1], GROUP):
        part = w[:, start:start + GROUP]
        step = np.abs(part).max(1, keepdims=True) / limit
        out[:, start:start + GROUP] = np.rint(part / np.where(step == 0, np.float32(1), step)) * step
    return out


def names(cfg):
    """Części, które można zamienić razem z wagami. K i V są wspólne dla kilku głowic, więc uwaga warstwy idzie w całości."""
    return ["emb", *(f"L{l}.{kind}" for l in range(cfg.layers) for kind in ("uwaga", "MLP")), "norma"]


def parse_parts(parts, cfg):
    """Lista części do zaokrąglenia. Puste albo „wszystko” znaczy wszystkie macierze. L3 to uwaga i MLP warstwy 3."""
    known, found = names(cfg)[:-1], set()
    for p in parts or ["wszystko"]:
        m = re.fullmatch(r"L(\d+)", p)
        more = known if p == "wszystko" else [f"L{int(m[1])}.uwaga", f"L{int(m[1])}.MLP"] if m else [p]
        if not set(more) <= set(known):
            raise ValueError(f"Nie da się zaokrąglić {p!r}. Przykłady: L3.uwaga, L3.MLP, L3, emb, wszystko.")
        found |= set(more)
    return [p for p in known if p in found]


def tensors(model, part):
    """Miejsca w modelu, w których leżą wagi części: (obiekt, nazwa)."""
    if part in ("emb", "norma"):
        return [(model, "emb" if part == "emb" else "norm")]
    layer, kind = part[1:].split(".")
    return [(model.layers[int(layer)], name) for name in (ATTENTION if kind == "uwaga" else MLP)]


def fork(model):
    """Kopia modelu, w której można podmieniać całe macierze. Same liczby są wspólne, więc kopia prawie nic nie waży."""
    new = copy.copy(model)
    new.layers = [copy.copy(layer) for layer in model.layers]
    return new


def swapped(host, donor, parts):
    """Model host z wagami wskazanych części wziętymi z modelu donor."""
    new = fork(host)
    for part in parts:
        for (to, name), (source, _) in zip(tensors(new, part), tensors(donor, part)):
            setattr(to, name, getattr(source, name))
    return new


def same(a, b, part):
    """Czy wagi części są w obu modelach identyczne co do bitu."""
    return all(getattr(x, n) is getattr(y, n) or np.array_equal(getattr(x, n).view(np.uint32), getattr(y, n).view(np.uint32))
               for (x, n), (y, _) in zip(tensors(a, part), tensors(b, part)))


def round_model(model, bits, parts=None):
    new = fork(model)
    for part in parse_parts(parts, model.cfg):
        for place, name in tensors(new, part):
            w = getattr(place, name)
            if w.ndim == 2:
                setattr(place, name, rounded(w, bits))
    return new


def load_other(folder, model):
    """Wagi z innego katalogu. Kształty i słownik muszą być takie same."""
    other = identify(Model.load(folder), folder)
    if other.cfg != model.cfg:
        raise ValueError("Drugi model ma inne kształty albo ustawienia, więc nie da się go porównać część po części.")
    if other.tokenizer.get_vocab() != model.tokenizer.get_vocab():
        raise ValueError("Drugi model ma inny słownik.")
    return other
