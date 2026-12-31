"""Porównanie jakości ośmiu kolejności planowania z wieloma losowymi próbami."""

import argparse
from collections import defaultdict
import hashlib
import heapq
import json
import os
from pathlib import Path
from random import Random
from statistics import median
import sys

if __name__ == "__main__":
    for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[env] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
from examples.roadmap import balance
from aim_lang.planning.graph import PROPOSER
from aim_lang.planning.training import _dataset, load_proposer


SEEDS = tuple(range(20))
PLACEBO = 2026


def kk(jobs):
    """Jedna maska: połącz dwa największe elementy, ustawiając je po przeciwnych stronach."""
    heap = [(-t, i, 1 << i, 0) for i, t in enumerate(jobs)]
    heapq.heapify(heap)
    for k in range(len(jobs) - 1):
        a, _, a1, a2 = heapq.heappop(heap)
        b, _, b1, b2 = heapq.heappop(heap)
        heapq.heappush(heap, (a - b, len(jobs) + k, a1 | b2, a2 | b1))
    return heap[0][2] if heap else 0


def _hits(jobs, priorities, target):
    """Czy poprawiony przydział osiąga docelową różnicę? Wiersze mają jedną długość."""
    times = np.asarray(jobs, np.int32)
    count, width = times.shape
    # Przetwarzaj wiersze wszystkich porównywanych zestawów jednocześnie.
    scores = times[:, None, :] + priorities[None, :, :width]
    order = np.argsort(-scores, axis=2, kind="stable")
    cases = np.arange(count)[:, None]
    heads = np.arange(len(priorities))[None, :]
    left = np.empty(order.shape, dtype=bool)
    gap = np.zeros(order.shape[:2], np.int32)
    for i in range(width):
        index = order[:, :, i]
        add = gap <= 0
        left[cases, heads, index] = add
        value = times[cases, index]
        gap += np.where(add, value, -value)
    heavy = left == (gap > 0)[:, :, None]
    gap = np.abs(gap)
    match = gap == target[:, None]
    # Tablica obecności na lżejszej drukarce. Czas 0 oznacza przeniesienie bez zamiany.
    light = np.zeros((*gap.shape, 256), bool)
    light[cases[:, :, None], heads[:, :, None], np.where(heavy, 0, times[:, None, :])] = True
    light[:, :, 0] = True
    for goal in (target, -target):
        delta = (gap - goal[:, None]) // 2
        needed = times[:, None, :] - delta[:, :, None]
        available = np.take_along_axis(light, np.clip(needed, 0, 255), axis=2)
        match |= np.any(heavy & (needed >= 0) & (needed <= 255) & available, axis=2)
    return match


def _compare(candidate, controls):
    wins = (controls < candidate).sum()
    return {"confirmed": int(candidate), "random_tied_or_better": int(len(controls) - wins),
            "above_random_max": bool(wins == len(controls))}


def assess(queues, weights):
    """Licz tylko plany potwierdzone dolnym ograniczeniem. Bez pomiarów prędkości."""
    shortlists = defaultdict(list)
    attainable = lpt = improved = kk_count = 0
    for jobs in queues:
        lower = balance.bound(jobs)
        if max(balance.loads(jobs, balance.exact(jobs))) != lower:
            continue
        attainable += 1
        kk_count += int(max(balance.loads(jobs, kk(jobs))) == lower)
        initial = balance.greedy(jobs)
        direct = max(balance.loads(jobs, initial)) == lower
        lpt += int(direct)
        if direct or max(balance.loads(jobs, balance.improve(jobs, initial))) == lower:
            improved += 1
        else:
            shortlists[len(jobs)].append((jobs, 2 * lower - sum(jobs)))

    sets = [weights]
    for seed in (*SEEDS, PLACEBO):
        sets.append(np.random.default_rng(seed).integers(0, 256, (8, 24)))
    priority = np.concatenate(sets, axis=0).astype(np.int32)
    counts = np.full(len(sets), improved, np.int64)
    for rows in shortlists.values():
        for i in range(0, len(rows), 64):
            jobs, target = zip(*rows[i:i + 64])
            hits = _hits(jobs, priority, np.array(target, np.int32))
            counts += hits.reshape(len(jobs), len(sets), 8).any(axis=2).sum(axis=0)
    controls = counts[1:-1]
    return {"rows": len(queues), "attainable": attainable, "lpt": lpt,
            "repair": improved, "kk": kk_count,
            "candidate": _compare(counts[0], controls), "placebo": _compare(counts[-1], controls),
            "random": {"counts": controls.tolist(), "min": int(controls.min()),
                       "median": float(median(controls.tolist())), "max": int(controls.max())}}


def groups(count=10000, other=3000):
    rng = Random(501)
    yield "uniform24", 501, [[rng.randint(1, 255) for _ in range(24)] for _ in range(count)]
    rng = Random(502)
    yield "medium9_14", 502, [[rng.randint(1, 255) for _ in range(rng.randint(9, 14))]
                              for _ in range(other)]
    rng = Random(503)
    yield "long23", 503, [[rng.randint(200, 255) for _ in range(23)] for _ in range(other)]


def measure(proposal, count=10000, other=3000):
    if min(count, other) < 1:
        raise ValueError("Podaj dodatnie liczby kolejek.")
    raw = Path(proposal).read_bytes()
    weights = load_proposer(raw)[PROPOSER]
    known = _dataset(HERE / "train.csv").groups | _dataset(HERE / "valid.csv").groups
    report = {}
    for key, seed, rows in groups(count, other):
        if any(tuple(sorted(jobs)) in known for jobs in rows):
            raise ValueError(f"{key}: kolejka występuje także w danych treningu lub walidacji.")
        report[key] = {"seed": seed, **assess(rows, weights)}
    return {"proposal_sha256": hashlib.sha256(raw).hexdigest(),
            "control_seeds": list(SEEDS), "placebo_seed": PLACEBO,
            "groups": report, "consistent_advantage": {
                key: all(group[key]["above_random_max"] for group in report.values())
                for key in ("candidate", "placebo")
            }}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=Path, default=HERE / "proposer.safetensors")
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--other", type=int, default=3000)
    args = parser.parse_args()
    try:
        print(json.dumps(measure(args.proposal, args.count, args.other), indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"controls: {error}\n")
