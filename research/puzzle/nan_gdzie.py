"""Poza kryteriami, po pomiarze końcowym: dokąd patrzy 80 klocków na tekstach roboczych, a dokąd kazałaby im patrzeć reguła.

python nan_gdzie.py MODEL WIKI      wynik: wyniki/nanbeige-gdzie.json
"""
import json
from pathlib import Path
import sys

import numpy as np

import dane
from nan_test import STEP, label, spots, texts
from nan_wiele import MAIN, SUMS, blocks, choice, rule
from nanbeige import Nanbeige
from regula2 import lengths
from regula3 import BACK

PLACES = ["pierwsze słowo tekstu", "po wcześniejszym wystąpieniu", "bieżące słowo", "poprzednie słowo", "reszta"]


def shares(w, ids, where):
    """Uwaga [tekst, skąd, dokąd] w miejscach pomiaru, podzielona na PLACES. Każde miejsce liczy się raz, w tej kolejności."""
    t = ids.shape[1]
    n, i = lengths(ids, BACK)[where] > 0, where[1]
    col = np.arange(t)[None]
    masks, used = [], np.zeros_like(n)
    for a in (np.broadcast_to(col == 0, n.shape), n, col == i[:, None], col == i[:, None] - 1, np.ones_like(n)):
        masks.append(a & ~used)
        used = used | a
    return np.array([(w[where] * a).sum(-1).mean() for a in masks])


def main(folder, wiki):
    m, tok, S = Nanbeige(folder), dane.tokenizer(folder), blocks(MAIN)
    rep = {"opis": "Poza kryteriami, po pomiarze końcowym, na pierwszych 16 tekstach roboczych. Część uwagi w miejscach pomiaru.", "miejsca": PLACES}
    for kind in SUMS:
        ids, got = texts(tok, wiki, kind, False)[:STEP], {}
        where = np.nonzero(spots(ids, kind))
        m.run(ids, see=lambda l, pat, z, part: got.update({p: shares(pat[:, p[1]], ids, where) for p in S if p[0] == l}), keep=(), stop=S[-1][0] + 1)
        a = np.array([got[p] for p in S])
        rep[kind] = {"reguła": shares(rule(ids, choice()["wspólne"]), ids, where).round(4).tolist(), "średnia z 80 klocków": a.mean(0).round(4).tolist(),
                     "klocki": {label([p]): v.round(4).tolist() for p, v in zip(S, a)}}
        print(kind, rep[kind]["reguła"], rep[kind]["średnia z 80 klocków"], flush=True)
    (Path(__file__).resolve().parent / "wyniki/nanbeige-gdzie.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", "utf8")


if __name__ == "__main__":
    main(*sys.argv[1:])
