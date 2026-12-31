"""Trzecia runda: jedna postać reguły B dla SmolLM2 i LFM3.

Każde miejsce, do którego słowo i może zajrzeć, dostaje punkty. Uwaga to punkty podzielone przez ich sumę.
 - początek tekstu: POCZATEK punktów,
 - miejsce z ważnym słowem: WAZNE punktów, każde inne: 1 punkt,
 - miejsce, przed którym stało to samo słowo co teraz: punkty razy ZGODNE,
   razy 2 za każde kolejne zgodne słowo z rzędu (najwyżej 4 słowa) i razy 1/8, gdy bieżące słowo jest pospolite.
Ważne słowo zaczyna się od litery A-Z, a do tego jest pisane wielką literą albo dokleja się do poprzedniego tokenu.
Pospolite słowa to lista 50 z drugiej rundy bez znaków - i @. Pospolite słowo nigdy nie jest ważne.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

import lfm_test
from regula2 import common, lengths

HERE = Path(__file__).resolve().parent
#          POCZATEK ZGODNE WAZNE
NUMBERS = {(14, 5): (100, 400, 2), (22, 14): (100, 10, 10),
           (17, 3): (3000, 700, 2), (18, 6): (5000, 2000, 2), (18, 7): (20000, 1000, 2)}
NEXT, COMMON, BACK = 2.0, 0.125, 4


def tables(tok, name):
    """Dwie tabele token -> tak/nie: ważne i pospolite. Zależą tylko od słownika."""
    n = max(tok.get_vocab().values()) + 1
    special = {i for i in range(n) if tok.id_to_token(i) and tok.id_to_token(i).startswith("<|")}
    often = {i for i in (common() if name == "smol" else lfm_test.common()).tolist()
             if tok.id_to_token(i).lstrip("Ġ") not in ("-", "@")}
    every = set((common() if name == "smol" else lfm_test.common()).tolist())
    big = np.zeros(n, bool)
    for t, i in tok.get_vocab().items():
        w = t[1:] if t[0] == "Ġ" else t
        big[i] = bool(w) and w[0].isascii() and w[0].isalpha() and (t[0] != "Ġ" or w[0].isupper())
    big[list(special | every)] = False
    small = np.zeros(n, bool)
    small[list(often)] = True
    return big, small


@lru_cache(None)
def saved(name):
    with np.load(HERE / f"wyniki/slowa-{name}.npz") as z:
        return [np.unpackbits(z[k])[:int(z["n"])].astype(bool) for k in ("wazne", "pospolite")]


def points(ids, big, small, start, match, weight):
    n = lengths(ids, BACK)
    bonus = match * np.where(small[ids], COMMON, 1.0)[..., None] * NEXT ** (n - 1.0)
    p = np.where(big[ids], weight, 1.0)[:, None, :] * np.where(n > 0, bonus, 1)
    p[..., 0] = start
    return p * np.tril(np.ones(p.shape[1:]))


def rule_b3(ids, name, head):
    p = points(ids, *saved(name), *NUMBERS[head])
    return (p / p.sum(-1, keepdims=True)).astype(np.float32)


if __name__ == "__main__":
    import sys
    import dane
    for name, folder in zip(("smol", "lfm"), sys.argv[1:]):
        big, small = tables(dane.tokenizer(folder), name)
        np.savez(HERE / f"wyniki/slowa-{name}.npz", n=len(big), wazne=np.packbits(big), pospolite=np.packbits(small))
        print(name, "tokenów:", len(big), "ważnych:", big.sum(), "pospolitych:", small.sum(), dane.digest(np.stack([big, small])))
