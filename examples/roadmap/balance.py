"""Punkt odniesienia do projektu AIM 5.0. Dwie identyczne drukarki, całe zlecenia."""

import argparse
from collections import Counter
import json
from math import gcd
from random import Random


MAX_JOBS = 24


def validate(jobs):
    if len(jobs) > MAX_JOBS or any(type(t) is not int or not 1 <= t <= 255 for t in jobs):
        raise ValueError("Podaj do 24 całkowitych czasów od 1 do 255 minut.")


def bound(jobs):
    """Każdy czas zakończenia jest wielokrotnością wspólnego dzielnika."""
    unit = gcd(*jobs) or 1
    half = (sum(jobs) // unit + 1) // 2
    return max(max(jobs, default=0), half * unit)


def loads(jobs, mask):
    """Bit i równy 1 kieruje zlecenie i do A, pozostałe zlecenia trafiają do B."""
    if type(mask) is not int or not 0 <= mask < 1 << len(jobs):
        raise ValueError("Maska zawiera pozycję spoza kolejki.")
    left = sum(t for i, t in enumerate(jobs) if mask >> i & 1)
    return left, sum(jobs) - left


def exact(jobs):
    """Suma podzbioru najbliższa połowy od dołu + odtworzenie przydziału."""
    reachable = 1  # bit 0
    history = []
    limit = (1 << (sum(jobs) // 2 + 1)) - 1
    for t in jobs:
        history.append(reachable)
        reachable |= (reachable << t) & limit
    target = reachable.bit_length() - 1
    mask = 0
    for i in reversed(range(len(jobs))):
        if not (history[i] >> target) & 1:
            mask |= 1 << i
            target -= jobs[i]
    return mask


def greedy(jobs):
    """Najpierw dłuższe zlecenia (LPT). Remisy według pozycji i na korzyść A."""
    delta = mask = 0
    for i in sorted(range(len(jobs)), key=jobs.__getitem__, reverse=True):
        if delta <= 0:
            mask |= 1 << i
            delta += jobs[i]
        else:
            delta -= jobs[i]
    return mask


def improve(jobs, mask):
    """Jedna najlepiej wyrównująca zamiana lub przeniesienie zlecenia."""
    a, b = loads(jobs, mask)
    delta = a - b
    best, choice = abs(delta), mask
    for i, t in enumerate(jobs):
        if bool(mask >> i & 1) != (delta > 0):
            continue
        moved = mask ^ (1 << i)
        gap = abs(abs(delta) - 2 * t)
        if gap < best:
            best, choice = gap, moved
        for j, u in enumerate(jobs):
            if (mask >> j & 1) == (mask >> i & 1):
                continue
            gap = abs(abs(delta) - 2 * (t - u))
            if gap < best:
                best, choice = gap, moved ^ (1 << j)
        if best <= 1:
            break
    return choice


def compare(jobs):
    validate(jobs)
    lower = bound(jobs)
    initial = greedy(jobs)
    changed = initial if max(loads(jobs, initial)) == lower else improve(jobs, initial)
    result = {"lower_bound": lower}
    for name, mask in (("lpt", initial), ("repair", changed), ("exact", exact(jobs))):
        pair = loads(jobs, mask)
        result[name] = {"mask": mask, "loads": pair, "minutes": max(pair)}
    return result


def survey(count, seed):
    if count < 1:
        raise ValueError("Liczba kolejek musi być dodatnia.")
    rng = Random(seed)
    totals = Counter()
    for _ in range(count):
        result = compare([rng.randint(1, 255) for _ in range(MAX_JOBS)])
        optimum = result["exact"]["minutes"]
        lower = result["lower_bound"]
        totals["bound_attainable"] += optimum == lower
        for name in ("lpt", "repair"):
            time = result[name]["minutes"]
            totals[name + "_certified"] += time == lower
            totals[name + "_optimal"] += time == optimum
    return {"queues": count, "size": MAX_JOBS, "seed": seed, **totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--jobs", type=int, nargs="*", help="Czasy kolejnych zleceń w minutach")
    mode.add_argument("--sample", type=int, help="Liczba losowych kolejek po 24 zlecenia")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        report = compare(args.jobs) if args.jobs is not None else survey(args.sample, args.seed)
        print(json.dumps(report, indent=2))
    except ValueError as exc:
        parser.error(str(exc))
