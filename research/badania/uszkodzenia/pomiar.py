"""Licz wskazane warianty: pomiar.py WAGI TOKENIZER WYNIKI ZIARNO CIĄGÓW NAZWA...

Nazwa: `dokladny`, poziom (`b8`, `b4`, `b3`, `b2` albo `w...`) lub poziom z ochroną, np. `b3+P4`, `b3+K07`.
"""
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np

import model as M

PROTECT = {
    "P4": M.keep_heads(M.CIRCUIT),
    "U18": M.keep_parts(range(16, 19), M.ATT),
    "U24": M.keep_parts(range(16, 25), M.ATT),
    "UW": M.keep_parts(range(M.L), M.ATT),
    "MW": M.keep_parts(range(M.L), M.MLP),
}
CONTROL_SEED, CONTROLS = 22, 20


def matched():
    """Wszystkie zestawy kontrolne: te same warstwy, inne grupy K/V, tyle samo wag."""
    r = M.H // M.KV
    used = {(l, h // r) for l, h in M.CIRCUIT}
    free = lambda l: [g for g in range(M.KV) if (l, g) not in used]
    one = lambda l: [((l, h),) for g in free(l) for h in range(g * r, g * r + r)]
    two = [tuple((18, h) for h in c) for g in free(18) for c in combinations(range(g * r, g * r + r), 2)]
    return [a + b + c for a, b, c in product(one(16), one(17), two)]


def controls():
    every = matched()
    pick = np.random.default_rng(CONTROL_SEED).choice(len(every), CONTROLS, replace=False)
    return [every[i] for i in sorted(pick)]


def weights(model, name):
    if name == "dokladny":
        return model.W, None
    level, _, what = name.partition("+")
    bits, group = int(level[1:]), {"b": M.GROUP, "w": None}[level[0]]
    if not what:
        return M.damaged(model, bits, group=group)
    if what == "T4":
        return M.damaged(model, bits, only=PROTECT["P4"], group=group)
    keep = M.keep_heads(controls()[int(what[1:])]) if what[0] == "K" else PROTECT[what]
    return M.damaged(model, bits, keep=keep, group=group)


def main(folder, tok, out, seed, n, *names):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = M.Model(folder)
    ids = M.repeated(M.words(tok), int(seed), int(n))
    for name in names:
        W, exact = weights(model, name)
        np.savez(out / f"{name}.npz", wynik=M.score(model, W, ids), teksty=M.digest(ids))
        print(name, "dokładnych wag:", exact, "teksty:", M.digest(ids)[:12], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
