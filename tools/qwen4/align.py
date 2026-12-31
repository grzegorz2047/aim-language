"""Dopasowanie neuronów SwiGLU bez modyfikacji wag i wykonywania modelu.

Dla neuronu h składnik wyjścia to down[:, h] * SiLU(gate[h] @ x) * (up[h] @ x).
Wspólny znak up i down znosi się w tym iloczynie. Bramka nie ma tej symetrii.
Przestawienie sumowanych składników może zmienić zaokrąglenia w arytmetyce FP.
"""

from heapq import heappop, heappush

import numpy as np


_ROLES = ("gate", "up", "down")
_TILE = 1 << 20


def _rows(weights):
    if not isinstance(weights, dict) or set(weights) != set(_ROLES):
        raise ValueError("Oczekiwano trzech macierzy gate, up i down.")
    for role, a in weights.items():
        if (type(a) is not np.ndarray or a.dtype != np.float32 or a.ndim != 2 or not a.size
                or not np.isfinite(a.min()) or not np.isfinite(a.max())):
            raise ValueError(f"Wymagana skończona macierz FP32 dla {role}.")
    hidden, width = weights["gate"].shape
    out, columns = weights["down"].shape
    if weights["up"].shape != (hidden, width) or columns != hidden or min(width, out) < 2:
        raise ValueError("Niezgodne wymiary SwiGLU lub brak współrzędnych do oceny.")
    return weights["gate"], weights["up"], weights["down"].T


def _unit(a, parity):
    # Normalizuj dopiero po podziale. Zerowy wektor nie daje dowodu zgodności.
    rows = a[:, parity::2].astype(np.float64, order="C")
    lengths = np.sqrt(np.einsum("ij,ij->i", rows, rows))
    lengths[lengths == 0] = 1
    rows /= lengths[:, None]
    return rows


def _scores(train, rows):
    (gate, g), (up, u), (down, d) = train
    paired = u[rows] @ up.T
    paired += d[rows] @ down.T
    negative = paired < 0
    np.abs(paired, out=paired)
    paired += g[rows] @ gate.T
    return paired, negative


def _greedy(train):
    """Najlepsza wolna para globalnie. Remisy według celu, potem bazy."""
    n = len(train[0][0])
    perm = np.empty(n, np.int32)
    signs = np.empty(n, np.int8)
    taken = np.zeros(n, bool)
    queue = []
    # Dla dużego hidden przechowuj tylko najlepszą ofertę dla każdego neuronu.
    # Stara oferta jest górnym ograniczeniem wyniku po zajęciu kolejnych kolumn.
    tile = max(1, _TILE // n)
    cache = _scores(train, slice(None)) if n <= tile else None

    def offer(rows):
        if cache is None:
            values, negative = _scores(train, rows)
        else:
            values, negative = cache[0][rows], cache[1][rows]
        values[:, taken] = -np.inf
        for i, j in enumerate(values.argmax(axis=1)):
            heappush(queue, (-float(values[i, j]), rows.start + i, int(j), bool(negative[i, j])))

    for start in range(0, n, tile):
        offer(slice(start, start + tile))
    while queue:
        _, i, j, negative = heappop(queue)
        if taken[j]:
            offer(slice(i, i + 1))
            continue
        perm[i], signs[i], taken[j] = j, -1 if negative else 1, True
    return perm, signs


def _evaluate(pairs, perm, signs):
    aligned, baseline = {}, {}
    for role, (base, target) in zip(_ROLES, pairs):
        raw = np.einsum("ij,ij->i", base, target)
        matched = np.einsum("ij,ij->i", base[perm], target)
        if role != "gate":
            matched *= signs
        baseline[role] = float(raw.clip(-1, 1).mean())
        aligned[role] = matched.clip(-1, 1)
    means = sum(aligned.values()) / 3
    summary = {k: float(v.mean()) for k, v in aligned.items()}
    summary["mean"] = float(means.mean())
    baseline["mean"] = sum(baseline.values()) / 3
    return summary, baseline, means, aligned


def _exact(base, target, perm, signs):
    """Zlicz pełne wektory zgodne bitowo, łącznie ze znakiem zera."""
    exact, baseline = {}, {}
    flip = (signs < 0).astype(np.uint32) << 31
    for role, a, b in zip(_ROLES, base, target):
        x, y = a.view(np.uint32), b.view(np.uint32)
        baseline[role] = np.all(x == y, axis=1)
        selected = x[perm]
        if role != "gate":
            selected ^= flip[:, None]
        exact[role] = np.all(selected == y, axis=1)

    def counts(masks):
        masks["all"] = np.logical_and.reduce(list(masks.values()))
        return {k: int(v.sum()) for k, v in masks.items()}

    return counts(exact), counts(baseline)


def align(base: dict, target: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Zwróć indeksy bazy dla kolejnych neuronów celu, znaki up/down i raport.

    Dopasowanie i wybór top wykorzystują tylko współrzędne 0, 2, 4, ...
    Test i baseline dotyczą pozostałych współrzędnych. Baseline zachowuje
    oryginalną kolejność i znaki. Exact obejmuje obie części każdego wektora.
    Dla zerowej normy przyjmujemy wkład kosinusowy równy zero.
    """
    a, b = _rows(base), _rows(target)
    if any(x.shape != y.shape for x, y in zip(a, b)):
        raise ValueError("Baza i cel muszą mieć takie same wymiary.")
    train = [(_unit(x, 0), _unit(y, 0)) for x, y in zip(a, b)]
    perm, signs = _greedy(train)
    fit, raw_fit, scores, _ = _evaluate(train, perm, signs)
    del train
    i = int(scores.argmax())
    test = ((_unit(x, 1), _unit(y, 1)) for x, y in zip(a, b))
    held, raw_held, unseen, roles = _evaluate(test, perm, signs)
    exact, raw_exact = _exact(a, b, perm, signs)
    top = dict(target=i, base=int(perm[i]), sign=int(signs[i]), train=float(scores[i]),
               test=float(unseen[i]), test_roles={k: float(v[i]) for k, v in roles.items()})
    stats = dict(hidden=len(perm), width=a[0].shape[1], out=a[2].shape[1],
                 permuted=int(np.count_nonzero(perm != np.arange(len(perm)))),
                 negative_signs=int(np.count_nonzero(signs < 0)),
                 train=fit, baseline_train=raw_fit, test=held, baseline=raw_held,
                 exact=exact, exact_baseline=raw_exact, top=top,
                 strong_test=int(np.count_nonzero(unseen >= .5)))
    return perm, signs, stats
