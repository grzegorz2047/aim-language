"""Czytelne reguły uwagi. Każda mówi, na które wcześniejsze słowo patrzeć.

Reguła jest hipotezą o głowicy, nie jej opisem. Na ile pasuje, pokazuje porównanie
z prawdziwą uwagą, a czy wystarcza do tej samej odpowiedzi, próba L3.H1~nazwa.
"""

import numpy as np


RULES = {
    "poprzednie": "patrz na poprzednie słowo (pierwsze słowo patrzy na siebie)",
    "samo_siebie": "patrz na to samo miejsce",
    "pierwsze": "patrz zawsze na pierwsze słowo",
    "rowno": "patrz po równo na wszystkie słowa do tego miejsca",
    "takie_samo": "patrz na ostatnie wcześniejsze takie samo słowo, a gdy go nie ma, na pierwsze",
    "po_takim_samym": "patrz na słowo tuż po ostatnim takim samym, a gdy go nie ma, na pierwsze",
}


def pattern(rule, ids):
    T = len(ids)
    a = np.zeros((T, T), np.float32)
    for p in range(T):
        last = max((s for s in range(p) if ids[s] == ids[p]), default=None)
        if rule == "rowno":
            a[p, :p + 1] = np.float32(1) / np.float32(p + 1)
            continue
        a[p, {"poprzednie": max(p - 1, 0), "samo_siebie": p, "pierwsze": 0,
              "takie_samo": 0 if last is None else last,
              "po_takim_samym": 0 if last is None else last + 1}[rule]] = 1
    return a


def compare(attn, ids):
    """Dla każdej reguły podaj część uwagi, która się z nią pokrywa, od słowa nr 1. 1 oznacza zgodność."""
    if len(ids) < 2:
        return []
    result = [(rule, float(np.minimum(attn, pattern(rule, ids))[1:].sum(-1).mean())) for rule in RULES]
    return sorted(result, key=lambda r: -r[1])
