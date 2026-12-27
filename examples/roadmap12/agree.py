"""Claude's agree experiment, adapted for the AIM roadmap. No language extension."""
from itertools import product
from typing import NamedTuple

import numpy as np


def rules():
    """Rows are candidate rules, columns are all possible messages."""
    sender, size, attached, weekend = np.array(list(product(range(6), range(12),
                                                           range(2), range(2)))).T
    # -1 means any value. The size interval is inclusive.
    table = []
    for who in range(-1, 6):
        for lo in range(12):
            for hi in range(lo, 12):
                inside = ((who < 0) | (sender == who)) & (lo <= size) & (size <= hi)
                for file, day in product((-1, 0, 1), repeat=2):
                    table.append(inside & ((file < 0) | (attached == file))
                                 & ((day < 0) | (weekend == day)))
    # Lexicographic order fixes the meaning of Claude's random rule indices.
    return np.unique(table, axis=0)


def agree(votes):
    """Return a unanimous decision or None to ask for a label."""
    if len(votes) and np.all(votes == votes[0]):
        return bool(votes[0])
    return None


class Trial(NamedTuple):
    questions: int
    silent_errors: int
    late_errors: int
    conflict: bool


def simulate(table, truth, stream, *, noise, seed, audit):
    """audit=None uses exact recall, 0..1 checks this fraction of unanimous decisions."""
    rng = np.random.default_rng(seed)
    active = np.arange(len(table))
    seen = {}
    questions = errors = late = 0
    conflict = False

    for t, item in enumerate(stream):
        if audit is None or conflict:
            answer = seen.get(item)
        else:
            answer = agree(table[active, item])
            if answer is not None and rng.random() < audit:
                answer = None

        if answer is None:
            questions += 1
            label = bool(truth[item]) ^ (rng.random() < noise)
            seen[item] = label
            if audit is not None and not conflict:
                active = active[table[active, item] == label]
                conflict = not len(active)  # Switch to exact recall for the rest of the stream.
        elif answer != truth[item]:
            errors += 1
            late += t >= 200
    return Trial(questions, errors, late, conflict)


def scenario(table, rng, outside):
    """Choose one rule or a union that cannot be represented by one rule."""
    while True:
        truth = table[rng.integers(len(table))]
        if outside:
            truth = truth | table[rng.integers(len(table))]
        if not 0.08 < truth.mean() < 0.60:
            continue
        if outside and (table == truth).all(axis=1).any():
            continue
        return truth, rng.integers(table.shape[1], size=400)


def main():
    table = rules()
    print(f"{len(table)} reguł, {table.shape[1]} rekordów, po 150 strumieni × 400 wiadomości")
    print("przypadek      metoda          pytania  błędy   p95  po 200  konflikty")
    for seed, name, noise in [(1, "jedna reguła", 0), (2, "poza klasą", 0),
                              (3, "szum 5%", 0.05)]:
        rng = np.random.default_rng(seed)
        cases = [scenario(table, rng, outside=seed == 2) for _ in range(150)]
        for method, audit in [("pamięć", None), ("agree", 0), ("agree + 10%", 0.10)]:
            trials = [simulate(table, truth, stream, noise=noise, seed=i, audit=audit)
                      for i, (truth, stream) in enumerate(cases)]
            q, errors, late, conflicts = np.array(trials).T
            print(f"{name:14} {method:15} {q.mean():6.1f} {errors.mean():6.2f}"
                  f" {np.percentile(errors, 95):5.0f} {late.mean():7.2f} {conflicts.sum():6d}")


if __name__ == "__main__":
    main()
