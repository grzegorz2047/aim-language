"""Uczenie ośmiu wierszy propozycji planisty metodą zachłannego pokrycia."""

import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np
from safetensors import SafetensorError
from aim_lang.core.contracts import load_tensors, save_tensors

from .graph import (MAX_JOBS, PROPOSER, _candidates, _check_weight, _constants,
                           _decode, _loads)


POOL_SIZE = 128
HEADS = 8


@dataclass(frozen=True)
class _Dataset:
    rows: list
    groups: set
    digest: str


def _dataset(path):
    raw = Path(path).read_bytes()
    rows, groups = [], set()
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    try:
        for fields in reader:
            values = [field.strip() for field in fields]
            if not 1 <= len(values) <= MAX_JOBS or any(
                    not v.isascii() or not v.isdecimal() or len(v) > 3 or not 1 <= int(v) <= 255
                    for v in values):
                raise ValueError(f"{path}, wiersz {reader.line_num}: podaj od 1 do 24 czasów "
                                 "po 1…255 minut, bez nagłówka i bez zer dopełnienia.")
            jobs = tuple(map(int, values))
            rows.append(jobs)
            # Tożsamość grupy zachowuje liczbę wystąpień każdego czasu.
            divisor = math.gcd(*jobs)
            groups.add(tuple(sorted(v // divisor for v in jobs)))
    except csv.Error as error:
        raise ValueError(f"{path}, wiersz {reader.line_num}: błędny format CSV.") from error
    if not rows:
        raise ValueError(f"{path}: pusty zbiór kolejek.")
    return _Dataset(rows, groups, sha256(raw).hexdigest())


def group_ids(dataset):
    """Fingerprint duration multisets, independent of job order and scale."""
    return {sha256(bytes(group)).hexdigest() for group in dataset.groups}


def _check(weights):
    if not isinstance(weights, dict) or set(weights) != {PROPOSER}:
        raise ValueError(f"Oczekiwano jednego tensora {PROPOSER}.")
    _check_weight(weights[PROPOSER])


def load_proposer(data_bytes):
    """Wczytaj same przesunięcia priorytetów dołączane do programu planisty."""
    try:
        weights = load_tensors(data_bytes)
    except (SafetensorError, TypeError) as error:
        raise ValueError("Niepoprawny plik SafeTensors z wagami propozycji.") from error
    _check(weights)
    return weights


def _optimum(jobs):
    """Niezależny nauczyciel bitowy rozwiązuje problem podziału, bez wyboru jednej z masek."""
    reachable = 1
    total = sum(jobs)
    for duration in jobs:
        reachable |= reachable << duration
    target = (reachable & ((1 << (total // 2 + 1)) - 1)).bit_length() - 1
    return total - target


def _examples(data):
    fixed = _constants("fast", False)
    for jobs in data.rows:
        record = bytes([len(jobs), *jobs, *([0] * (MAX_JOBS - len(jobs))), 255, 255])
        args = _decode(fixed, record)
        masks = _candidates(fixed, args)
        _, _, _, ok = _loads(fixed, args, masks)
        yield args, _optimum(jobs), bool(ok[0]), bool(ok.any())


def _training_hits(data, pool):
    fixed = _constants("fast", False)
    tensors = {**fixed, PROPOSER: pool}
    hits = []
    for args, optimum, _, repaired in _examples(data):
        lower = args[3]
        if repaired or optimum != lower:
            continue
        masks = _candidates(tensors, args)[2:]
        _, _, durations, proved = _loads(fixed, args, masks)
        hits.append(proved & (durations == optimum))
    return hits


def _evidence(data, weight):
    """Porównaj cały zestaw propozycji z osobnym obliczeniem bazowym."""
    fixed = _constants("fast", False)
    tensors = {**fixed, PROPOSER: weight}
    lpt = repair = attainable = regressions = 0
    confirmed_rows = []
    for line, (args, optimum, direct, repaired) in enumerate(_examples(data), 1):
        reach = optimum == args[3]
        attainable += int(reach)
        lpt += int(direct)
        repair += int(repaired)
        confirmed = repaired
        if weight is not None:
            masks = _candidates(tensors, args)
            _, _, durations, ok = _loads(fixed, args, masks)
            if np.any(durations < optimum) or np.any(ok & (durations != optimum)):
                raise ValueError("Niezgodność propozycji z rozwiązaniem dokładnym.")
            confirmed = bool(ok.any())
        if confirmed:
            confirmed_rows.append(line)
        elif repaired:
            regressions += 1
    count, confirmed = len(data.rows), len(confirmed_rows)
    return {
        "rows": count, "groups": len(data.groups), "sha256": data.digest,
        "lpt": lpt, "repair": repair, "attainable": attainable,
        "confirmed": confirmed, "confirmed_rate": confirmed / count,
        "additional": confirmed - repair, "unknown": count - confirmed,
        "confirmed_rows": confirmed_rows, "regressions": regressions,
    }


def score_proposer(weights_or_none, valid_path):
    """Porównaj z LPT po jednej poprawce. Numery wierszy zaczynają się od 1."""
    if weights_or_none is not None:
        _check(weights_or_none)
    w = None if weights_or_none is None else weights_or_none[PROPOSER]
    return _evidence(_dataset(valid_path), w)


def _select(hits):
    """Maksymalizuj liczbę nowych potwierdzeń, potem łączną liczbę trafień."""
    matrix = np.asarray(hits, dtype=bool).reshape(-1, POOL_SIZE)
    covered = np.zeros(len(matrix), dtype=bool)
    total = matrix.sum(axis=0)
    chosen, gains = [], []
    for _ in range(HEADS):
        scores = matrix[~covered].sum(axis=0)
        remaining = (i for i in range(POOL_SIZE) if i not in chosen)
        index = max(remaining, key=lambda i: (scores[i], total[i], -i))
        chosen.append(index)
        gains.append(int(scores[index]))
        covered |= matrix[:, index]
    return chosen, gains


def train_proposer(train_path, valid_path, seed=42):
    """Zwróć samodzielny plik SafeTensors oraz raport bez zapisu na dysk."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Ziarno musi być liczbą całkowitą z zakresu 0…4294967295.")
    train, valid = _dataset(train_path), _dataset(valid_path)
    overlap = train.groups & valid.groups
    if overlap:
        raise ValueError(f"Trening i walidacja mają wspólne grupy kolejek ({len(overlap)}). "
                         "Umieść wszystkie permutacje jednej kolejki w tym samym zbiorze.")
    pool = np.random.default_rng(seed).integers(0, 256, (POOL_SIZE, MAX_JOBS)).astype(np.float32)
    hits = _training_hits(train, pool)
    chosen, gains = _select(hits)
    weights = pool[chosen]
    training = _evidence(train, weights)
    if training["additional"] != sum(gains):
        raise ValueError("Niezgodność pokrycia treningowego z wybranymi wagami.")
    validation = _evidence(valid, weights)
    metadata = {"version": 1, "seed": seed, "train_sha256": train.digest,
                "pool_size": POOL_SIZE, "chosen": chosen,
                "train_groups": sorted(group_ids(train)), "grouping": "sorted-gcd"}
    safe = save_tensors({PROPOSER: weights}, {"aim.proposer": json.dumps(metadata)})
    warnings = [] if sum(gains) else [
        "Brak zysku na treningu. Dodaj kolejki, gdzie poprawione LPT nie osiąga dostępnej granicy."
    ]
    report = {"seed": seed, "pool_size": POOL_SIZE, "chosen": chosen, "gains": gains,
              "train": training, "validation": validation, "warnings": warnings}
    return safe, report
