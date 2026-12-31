"""Dokładny model probabilistyczny zmiany w drukarni i synteza wag sieci ReLU."""
from bisect import bisect_left
from pathlib import Path
import sys

import numpy as np


SLOTS = 160                  # 8 godzin, 3 minuty na próbę
MACHINES = 4
RISKS = 16
DEN = 128
RECOVER = 8                  # prawdopodobieństwo powrotu do pracy = 8/128
MAX_JOBS = 255
HERE = Path(__file__).resolve().parent


def active_slots(risk, slots=SLOTS):
    """Rozkład liczby aktywnych przedziałów. Wspólny mianownik wynosi 128**slots."""
    if type(risk) is not int or not 0 <= risk < RISKS:
        raise ValueError("Poziom ryzyka musi należeć do zakresu 0…15.")
    running = [1]
    paused = [0]
    for _ in range(slots):
        work = [0, *running]    # aktywny przedział daje po jednej próbie na stanowisko
        idle = [*paused, 0]
        running = [(DEN-risk) * a + RECOVER * b for a, b in zip(work, idle)]
        paused = [risk * a + (DEN-RECOVER) * b for a, b in zip(work, idle)]
    return [a+b for a, b in zip(running, paused)]


def tails(slots=SLOTS):
    """P(X >= jobs) dla X ~ Bin(n, 1/2) jako liczniki o wspólnym mianowniku 2**(4*slots)."""
    total = MACHINES * slots
    row = [1] + [0] * MAX_JOBS
    result = []
    for n in range(total + 1):
        result.append([p << (total - n) for p in row])
        row = [2 * row[0], *(a+b for a, b in zip(row, row[1:]))]
    return result


def meets(dist, table, machines, jobs):
    # Prawdopodobieństwo osiągnięcia liczby jobs wynosi co najmniej 19/20.
    mass = sum(p * table[a * machines][jobs] for a, p in enumerate(dist) if a * machines >= jobs)
    return 20 * mass >= 19 * (DEN ** (len(dist) - 1)) * table[0][0]


def solve(jobs, risk, table):
    """Odpowiedź na pojedyncze zapytanie bez zapisanych decyzji."""
    dist = active_slots(risk)
    if type(jobs) is not int or not 1 <= jobs <= MAX_JOBS:
        raise ValueError("Liczba zleceń musi należeć do zakresu 1…255.")
    return solve_with_dist(jobs, dist, table)


def solve_with_dist(jobs, dist, table):
    i = bisect_left(range(1, MACHINES + 1), True,
                    key=lambda m: meets(dist, table, m, jobs))
    return i + 1 if i < MACHINES else 0


def frontiers(table):
    """Maksymalna dopuszczalna wielkość partii przy 1, 2, 3 i 4 stanowiskach."""
    result = []
    for r in range(RISKS):
        dist = active_slots(r)
        result.append([bisect_left(range(1, MAX_JOBS + 1), True,
                                   key=lambda j: not meets(dist, table, m, j))
                       for m in range(1, MACHINES + 1)])
    return result


def lookup(frontier, jobs, risk):
    i = bisect_left(frontier[risk], jobs)
    return i + 1 if i < MACHINES else 0


def layers(frontier):
    """Zakoduj schodki jako sumę ramp ReLU i wybór największego logitu."""
    # Wejście do drugiej warstwy to q, r, max(0,r-1), ..., max(0,r-14).
    first = np.zeros((RISKS, 2), np.float32)
    first[0, 0] = 1
    first[1:, 1] = 1
    offsets = np.array([0, *range(0, 1-RISKS, -1)], np.float32)
    # S_1 = 0. S_(k+1) - S_k = 2q - 2*limit(r,k) - 1.
    # Po czterech stanowiskach rolę następnej klasy pełni 0 (brak rozwiązania).
    w = np.zeros((MACHINES+1, RISKS), np.float32)
    b = np.zeros(MACHINES+1, np.float32)
    cumulative = np.cumsum(2*np.array(frontier, np.int64) + 1, axis=1)
    for k in range(1, MACHINES + 1):
        index = (k + 1) % (MACHINES + 1)
        values = -cumulative[:, k-1]
        b[index] = values[0]
        w[index] = [2*k, values[1]-values[0], *np.diff(values, n=2)]
    return ((first, offsets), (w, b))


def encode(frontier):
    sys.path.insert(0, str(HERE.parents[1]))
    try:
        from aim_lang.core.contracts import Contract
        from aim_lang.core.models import export_classifier
    finally:
        sys.path.pop(0)
    schema = Contract(("jobs", "risk"), ("over", "one", "two", "three", "four"))
    return export_classifier(layers(frontier), schema)[0]


if __name__ == "__main__":
    limits = frontiers(tails())
    dest = HERE / "capacity.safetensors"
    dest.write_bytes(encode(limits))
    print(dest)
    for risk, row in enumerate(limits):
        print(f"{risk:2}  {row}")
