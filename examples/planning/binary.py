"""Porównanie propozycji równoległych i kolejnych ruchów przy równym budżecie głowic."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))

from aim_lang.planning.graph import MAX_JOBS, PROPOSER, _constants, _loads, _repair
from aim_lang.planning.training import (HEADS, POOL_SIZE, _dataset, _examples, _select, load_proposer)


METHODS = ("bits", "pairs", "moves")


def masks(method, fixed, args, weights):
    """Jedna maska na wiersz wag. Przy remisach zachowujemy pozycję z wejścia."""
    jobs, n = args[:2]
    bits = fixed["plan.bits"]
    if method == "moves":
        # Kolejne decyzje jak w planner_graph, ale zapamiętaj maski sprzed naprawy.
        scores = jobs[:n] + weights[:, :n]
        order = np.argsort(-scores, axis=1, kind="stable")
        result = np.zeros(len(weights), np.int64)
        delta = np.zeros_like(result)
        for i in order.T:
            left = delta <= 0
            result += np.where(left, bits[i], 0)
            delta += np.where(left, jobs[i], -jobs[i])
        return result

    # Numer kolumny wag to ranga czasu w kolejce. Po sortowaniu nie ma pętli
    # zależnej od dotychczasowych decyzji, także przy nieparzystym n.
    order = np.argsort(-jobs[:n], kind="stable")
    if method == "bits":
        selected = weights >= 128
    elif method == "pairs":
        first = weights[:, 0::2] >= weights[:, 1::2]
        selected = np.stack((first, ~first), axis=2).reshape(len(weights), MAX_JOBS)
    else:
        raise ValueError(f"Nieznana metoda {method!r}.")
    return selected[:, :n] @ bits[order]


def _proof(fixed, args, proposed):
    if np.any((proposed < 0) | (proposed >= 1 << args[1])):
        raise ValueError("Propozycja zawiera pozycję spoza kolejki.")
    a, b, _, before = _loads(fixed, args, proposed)
    repaired = _repair(args[0], fixed["plan.bits"], proposed, a - b)
    after = _loads(fixed, args, repaired)[3]
    if np.any(before & ~after):
        raise ValueError("Naprawa utraciła dowód.")
    return before, after


def fit(train, pool):
    """Maksymalizuj pokrycie po naprawie, poza kolejkami już obsłużonymi przez LPT."""
    fixed = _constants("fast", False)
    hits = {key: [] for key in METHODS}
    for args, optimum, _, repaired in _examples(train):
        if repaired or optimum != args[3]:
            continue
        for key in METHODS:
            candidates = masks(key, fixed, args, pool)
            hits[key].append(_proof(fixed, args, candidates)[1])
    return {key: _select(hit) for key, hit in hits.items()}


def _summarize(rows):
    result = {"rows": len(rows), "attainable": sum(r["attainable"] for r in rows)}
    for key in ("lpt", *METHODS):
        before, after = (sum(r[key][i] for r in rows) for i in (0, 1))
        entry = {"before": before, "after": after}
        if key != "lpt":
            entry.update(
                with_lpt_before=sum(r["lpt"][0] or r[key][0] for r in rows),
                with_lpt_after=sum(r["lpt"][1] or r[key][1] for r in rows),
                first_eight_after=sum(r[key][2] for r in rows),
                first_eight_with_lpt_after=sum(r["lpt"][1] or r[key][2] for r in rows),
            )
        result[key] = entry
    result["unique_after_lpt"] = {
        method: sum(not r["lpt"][1] and r[method][1] and not r[other][1] for r in rows)
        for method, other in (("pairs", "moves"), ("moves", "pairs"))
    }
    return result


def evaluate(data, pool, selection):
    fixed = _constants("fast", False)
    rows = []
    # Głowice 0…7 bez selekcji dają kontrolę z takim samym kosztem propozycji.
    weights = {key: np.concatenate((pool[indices], pool[:HEADS]))
               for key, (indices, _) in selection.items()}
    for args, optimum, direct, repaired in _examples(data):
        attainable = bool(optimum == args[3])
        row = {"n": int(args[1]), "attainable": attainable, "lpt": (direct, repaired)}
        for key in METHODS:
            candidates = masks(key, fixed, args, weights[key])
            before, after = _proof(fixed, args, candidates)
            if not attainable and after.any():
                raise ValueError("Sprzeczność z niezależnym rozwiązaniem dokładnym.")
            row[key] = (bool(before[:HEADS].any()), bool(after[:HEADS].any()),
                        bool(after[HEADS:].any()))
        rows.append(row)
    return {
        "sha256": data.digest, "groups": len(data.groups), "all": _summarize(rows),
        "full": _summarize([r for r in rows if r["n"] == MAX_JOBS]),
        "short": _summarize([r for r in rows if r["n"] < MAX_JOBS]),
    }


def compare(train_path, valid_path, *, seed=42, check_weights=None):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Ziarno musi należeć do zakresu 0…4294967295.")
    train, valid = _dataset(train_path), _dataset(valid_path)
    if train.groups & valid.groups:
        raise ValueError("Trening i walidacja mają wspólne grupy kolejek.")
    pool = np.random.default_rng(seed).integers(0, 256, (POOL_SIZE, MAX_JOBS)).astype(np.float32)
    selection = fit(train, pool)
    if check_weights is not None:
        actual = load_proposer(Path(check_weights).read_bytes())[PROPOSER]
        if not np.array_equal(pool[selection["moves"][0]], actual):
            raise ValueError("Inne przesunięcia priorytetów w pliku wag i w doświadczeniu.")
    training = evaluate(train, pool, selection)
    for key, (_, gains) in selection.items():
        stats = training["all"]
        if sum(gains) != stats[key]["with_lpt_after"] - stats["lpt"]["after"]:
            raise ValueError("Niezgodność liczby nowych potwierdzeń treningowych.")
    return {
        "seed": seed, "pool": POOL_SIZE, "heads": HEADS, "checked_weights": check_weights is not None,
        "chosen": {key: ids for key, (ids, _) in selection.items()},
        "gains": {key: gains for key, (_, gains) in selection.items()},
        "train": training, "valid": evaluate(valid, pool, selection),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=HERE / "train.csv")
    parser.add_argument("--valid", type=Path, default=HERE / "valid.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-weights", type=Path, help="Porównaj ruchy z istniejącymi wagami.")
    args = parser.parse_args()
    try:
        report = compare(args.train, args.valid, seed=args.seed, check_weights=args.check_weights)
        print(json.dumps(report, indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"binary: {exc}\n")


if __name__ == "__main__":
    main()
