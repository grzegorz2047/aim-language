"""Druga runda: reguła B, która mówi także, kiedy ufać powtórzeniu."""
import json
from pathlib import Path

import numpy as np

BACK = 4        # ile słów wstecz porównujemy
COMMON = Path(__file__).with_name("wyniki") / "pospolite.json"


def lengths(ids, back=BACK):
    """[B, T, T]: ile słów z rzędu, kończąc na i, zgadza się ze słowami stojącymi tuż przed k."""
    B, T = ids.shape
    prev = np.concatenate([np.full((B, 1), -1), ids[:, :-1]], 1)
    hit = (ids[:, :, None] == prev[:, None, :]) & np.tril(np.ones((T, T), bool))
    run, out = hit, hit.astype(int)
    for n in range(1, back):
        moved = np.zeros_like(hit)
        moved[:, n:, n:] = hit[:, :-n, :-n]
        run = run & moved
        out += run
    return out


def rule_b2(ids, common, back=BACK):
    """Połowa uwagi na miejsca z najdłuższą zgodnością, reszta na początek tekstu.

    Bez zgodności cała uwaga trafia na początek. Pospolite słowo wymaga zgodności co najmniej 2 słów.
    """
    n = lengths(ids, back)
    best = n.max(-1)
    trust = best >= np.where(np.isin(ids, common), 2, 1)
    place = (n == best[..., None]) & (n > 0) & trust[..., None]
    p = np.where(trust, 0.5, 0)[..., None] * place / np.maximum(place.sum(-1, keepdims=True), 1)
    p[..., 0] += np.where(trust, 0.5, 1)
    return p.astype(np.float32)


def common():
    return np.array(json.loads(COMMON.read_text("utf8"))["numery"])
