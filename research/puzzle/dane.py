"""Teksty do badania: wybór klocków i końcowe sprawdzenie. Te same dane przy każdym uruchomieniu."""
from hashlib import sha256
import re
import sys

import numpy as np

WIKI = {"validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
        "test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"}
START = 0          # <|endoftext|>, dodawany przed każdym tekstem
HALF = 32


def tokenizer(folder):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(str(folder) + "/tokenizer.json")
    return t.compile() if hasattr(t, "compile") else t


def words(tok):
    """Całe angielskie słowa zapisane jednym tokenem: spacja i co najmniej 3 małe litery."""
    return np.array(sorted(i for w, i in tok.get_vocab().items() if re.fullmatch("Ġ[a-z]{3,}", w)))


def repeated(tok, seed, n=32):
    """[n, 65]: znak początku, 32 różne losowe słowa i te same 32 słowa jeszcze raz."""
    rng, w = np.random.default_rng(seed), words(tok)
    s = np.stack([rng.choice(w, HALF, replace=False) for _ in range(n)])
    return np.concatenate([np.full((n, 1), START), s, s], 1)


def articles(path, split):
    import pyarrow.parquet as pq
    if sha256(open(path, "rb").read()).hexdigest() != WIKI[split]:
        raise ValueError(f"Inna suma pliku {path}")
    out = []
    for row in pq.read_table(path)["text"].to_pylist():
        if re.fullmatch(r" = [^=].*[^=] = \n", row):
            out.append("")
        if out:
            out[-1] += row
    return out


def natural(tok, path, split, n, size=256):
    """Fragmenty po 256 tokenów: najpierw początek każdego artykułu, potem kolejne części.

    Zwraca [n, 257] i numer artykułu dla każdego fragmentu.
    """
    ids = [list(tok.encode(a).ids) for a in articles(path, split)]
    rows, who = [], []
    for part in range(100):
        for a, x in enumerate(ids):
            piece = x[part * size:(part + 1) * size]
            if len(piece) == size and len(rows) < n:
                rows.append([START] + piece)
                who.append(a)
    if len(rows) != n:
        raise ValueError("Za mało tekstu")
    return np.array(rows), np.array(who)


def digest(x):
    return sha256(np.asarray(x, "<i8").tobytes()).hexdigest()


if __name__ == "__main__":
    model, wiki = sys.argv[1:]
    tok = tokenizer(model)
    print("słów:", len(words(tok)))
    print("ciągi, wybór:  ", digest(repeated(tok, 1)))
    print("ciągi, koniec: ", digest(repeated(tok, 2)))
    for split, n in (("validation", 32), ("test", 64)):
        x, who = natural(tok, f"{wiki}/{split}.parquet", split, n)
        print(f"WikiText {split}:", digest(x), "artykułów:", len(set(who)))
