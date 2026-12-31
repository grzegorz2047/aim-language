"""AIM 6. Obliczenia czytnika z jawnych wag. Wykonanie wymaga wyłącznie NumPy."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


PORTS = ("output", "length", "status", "original", "suggestion", "confidence",
         "checked", "valid", "margin", "top_ids", "top_scores")
STATUS = ("MATCH", "CORRECTED", "NO_MATCH", "LOW_SCORE", "BAD_INPUT", "AMBIGUOUS", "NUMERIC_ERROR")
MATCH, CORRECTED, NO_MATCH, LOW_SCORE, BAD_INPUT, AMBIGUOUS, NUMERIC_ERROR = range(len(STATUS))
UNIT = 10**9
MIN_MASS = 100  # 10^-7 po przeskalowaniu
PPM = 10**6
MAX_SCORE = 2**28
MAX_BATCH = 1024
PIXELS = 64
CLASSES = 10
PREFIX = "model.reader."


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Spec:
    name: str
    model: str
    fields: int
    top: int
    scale: int
    limit: int
    modulus: int
    remainder: int
    threshold: int
    tables: tuple

    def __post_init__(self):
        for name in (self.name, self.model):
            require(isinstance(name, str) and name.isidentifier() and len(name) <= 128,
                    "Nieprawidłowa nazwa programu lub modelu.")
        for value, lo, hi, label in ((self.fields, 1, 8, "fields"), (self.top, 1, 10, "top"),
                                     (self.limit, 1, 8, "limit"), (self.scale, 1, 1024, "scale"),
                                     (self.modulus, 2, 65535, "moduł"), (self.threshold, 0, PPM, "threshold")):
            require(type(value) is int and lo <= value <= hi, f"{label} wymaga liczby {lo}…{hi}.")
        require(type(self.remainder) is int and 0 <= self.remainder < self.modulus,
                "Reszta poza zakresem modułu.")
        require(self.limit <= self.top**self.fields, "Limit przekracza liczbę różnych kombinacji.")
        require(len(self.tables) == self.fields and all(len(row) == CLASSES and
                all(type(x) is int and 0 <= x <= 65535 for x in row) for row in self.tables),
                "Każda pozycja wymaga tabeli 10 liczb 0…65535.")
        require(prior(self) > 0, "Żaden numer nie spełnia tej reguły.")

    @property
    def width(self):
        return PIXELS * self.fields

    def describe(self):
        return {**vars(self), "tables": [list(r) for r in self.tables], "width": self.width,
                "output": self.fields, "max_batch": MAX_BATCH}


@lru_cache(maxsize=32)
def prior(spec):
    """Ile liczb z zerami wiodącymi spełnia regułę? Dokładny splot reszt."""
    counts = np.zeros(spec.modulus, np.int64)
    counts[0] = 1
    for table in spec.tables:
        counts = sum(np.roll(counts, n % spec.modulus) for n in table)
    return int(counts[spec.remainder])


@lru_cache(maxsize=32)
def patterns(fields, top, limit):
    """Układy rang wg pomysłu Claude’a z examples/roadmap/propose.py."""
    rows = []

    def add(prefix, room):
        if len(prefix) == fields:
            rows.append(prefix)
        else:
            for i in range(min(room, top)):
                add(prefix + (i,), room // (i+1))

    add((), limit)
    result = np.array(sorted(rows, key=lambda x: (sum(x), x)), np.int64)
    result.flags.writeable = False
    return result


@lru_cache(maxsize=32)
def exp_table(scale):
    # Po odległości 22 masa w jednostkach 10^-9 zaokrągla się do zera.
    data = np.rint(UNIT * np.exp(-np.arange(22 * scale + 1, dtype=np.float64) / scale)).astype(np.int64)
    data.flags.writeable = False
    return data


def constants(spec):
    return {"rule.table": np.asarray(spec.tables, np.int64).ravel(),
            "rule.modulus": np.array(spec.modulus, np.int64),
            "rule.remainder": np.array(spec.remainder, np.int64),
            "rule.prior": np.array(prior(spec), np.int64),
            "rule.threshold": np.array(spec.threshold, np.int64),
            "quality.exp": exp_table(spec.scale),
            "rank.patterns": patterns(spec.fields, spec.top, spec.limit)}


def checked_rows(spec, rows):
    require(isinstance(rows, np.ndarray) and rows.dtype == np.uint8 and rows.ndim == 2 and
            rows.shape[1] == spec.width, f"Podaj tablicę uint8[B,{spec.width}].")
    require(len(rows) <= MAX_BATCH, f"Za dużo rekordów naraz. Limit wynosi {MAX_BATCH}.")


def scores(layers, rows):
    x = rows.reshape(-1, PIXELS).astype(np.float64)
    for i, (w, bias) in enumerate(layers):
        if i:
            x = np.maximum(0, x)
        x = (x.astype(np.float64, copy=False) @ w.T.astype(np.float64) + bias).astype(np.float32)
    return x.reshape(len(rows), rows.shape[1] // PIXELS, CLASSES)


def quantize(spec, raw):
    """Najbliższa wielokrotność 1/scale. Połówki do parzystej."""
    z = raw.astype(np.float64) * spec.scale
    ok = np.isfinite(z) & (np.abs(z) <= MAX_SCORE)
    return np.rint(np.where(ok, z, 0)).astype(np.int64), ~ok.all(axis=(1, 2))


def rank(spec, q):
    """Zwróć indeksy klas, oceny, numery, koszty, masy i informację o remisie."""
    b, n, k = len(q), spec.fields, spec.limit
    order = np.argsort(-q, axis=2, kind="stable")
    sorted_scores = np.take_along_axis(q, order, 2)
    ties = np.any(sorted_scores[:, :, 0] == sorted_scores[:, :, 1], axis=1)
    ids = order[:, :, :spec.top]
    values = sorted_scores[:, :, :spec.top]
    loss = sorted_scores[:, :, :1] - sorted_scores
    table = exp_table(spec.scale)
    numerator = table[np.minimum(loss, len(table)-1)]
    denominator = numerator.sum(2, keepdims=True)
    probability = (numerator * UNIT + denominator // 2) // denominator
    pat = patterns(n, spec.top, k)
    index = np.arange(n), pat
    cost = loss[:, index[0], index[1]].sum(2)
    pick = np.argsort(cost, axis=1, kind="stable")[:, :k]
    row = np.arange(b)[:, None, None]
    digits = ids[row, index[0], pat[pick]]
    per_field = probability[row, index[0], pat[pick]]
    mass = np.full((b, k), UNIT, np.int64)
    for i in range(n):
        mass = (mass * per_field[:, :, i] + UNIT // 2) // UNIT
    return ids, values, digits, np.take_along_axis(cost, pick, 1), mass, ties


def decide(spec, q, bad, numeric):
    b, k = len(q), spec.limit
    ids, values, digits, cost, mass, ties = rank(spec, q)
    selected = np.asarray(spec.tables, np.int64)[np.arange(spec.fields), digits]
    valid = selected.sum(2) % spec.modulus == spec.remainder
    count = valid.sum(1, dtype=np.int64)
    row, first = np.arange(b), valid.argmax(1)
    some = count > 0
    selected_mass = mass[row, first]
    agree = (mass * valid).sum(1)
    rest = np.maximum(UNIT - mass.sum(1), 0) * prior(spec) // (10**spec.fields)
    supported = some & (selected_mass >= MIN_MASS)
    quality = np.where(supported, selected_mass * PPM // np.maximum(agree + rest, 1), 0)
    later = valid & (np.arange(k) > first[:, None])
    second = np.where(later, cost, 2**40).min(axis=1)
    gap = np.where(count > 1, second - cost[row, first], -1)
    status = np.where(first == 0, MATCH, CORRECTED)
    status = np.where(~supported | (quality < spec.threshold), LOW_SCORE, status)
    status = np.where(ties | (gap == 0), AMBIGUOUS, status)
    status = np.where(some, status, NO_MATCH)
    status = np.where(numeric, NUMERIC_ERROR, status)
    status = np.where(bad, BAD_INPUT, status).astype(np.int64)
    ok = ~(bad | numeric)
    text = digits[row, first] + 48
    output = np.where((status == MATCH)[:, None], text, 0).astype(np.uint8)
    suggestion = np.where((status == CORRECTED)[:, None], text, 0).astype(np.uint8)
    original = np.where(ok[:, None], digits[:, 0] + 48, 0).astype(np.uint8)
    length = (status == MATCH).astype(np.int64) * spec.fields
    return (output, length, status, original, suggestion, np.where(ok, quality, 0),
            ok.astype(np.int64)*k, np.where(ok, count, 0), np.where(ok, gap, -1),
            np.where(ok[:, None, None], ids, 0).astype(np.uint8), np.where(ok[:, None, None], values, 0))


def execute(spec, layers, rows):
    checked_rows(spec, rows)
    fields = rows.reshape(len(rows), spec.fields, PIXELS)
    bad = np.any(rows > 16, axis=1) | (fields.max(2) == 0).any(1)
    q, numeric = quantize(spec, scores(layers, rows))
    return decide(spec, q, bad, numeric)
