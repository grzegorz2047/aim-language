"""Pole nieznane — prototyp Claude’a (claude-aim), opracowanie i testy Codex.

Uruchom z katalogu repozytorium poleceniem python examples/roadmap10/progi.py --count 1000
Program Meal korzysta ze zwykłego decide. Przedziały liczy Python, poza
składnią AIM. To syntetyczny przykład ośmiu dań i pełnego zakresu 256 masek.
Wynik dotyczy podanych ograniczeń i ocen, bez informacji o diecie czy alergiach.
"""
import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aim_lang.records.extensions import Artifact, compile_pair
from aim_lang.records.axes import NUMBER, evaluate
from aim_lang.core.contracts import load_tensors
from aim_lang.records.decisions import CONFIG, Grid
from aim_lang.frames.ir import decode_plan


SOURCE = """record Meal {
    budget: u8  people: u8  minutes: u8  oven: u8
    cost: [u8; 8]  time: [u8; 8]  needs: [u8; 8]  liked: [u8; 8]
}
immutable fn total(items: [u8; 8], mask: u8) -> u16 {
    return sum(i in 0..8, items[i] * bit(mask, i))
}
decide r: Meal {
    propose m from 0..256
    check sum(i in 0..8, bit(m, i)) == 1 &&
          total(r.cost, m) * r.people <= r.budget &&
          total(r.time, m) <= r.minutes && total(r.needs, m) <= r.oven
    maximize total(r.liked, m)
    else infeasible
}"""
MINUTES = range(15, 121)
OVEN = range(2)
COMBINATIONS = np.array(list(product(MINUTES, OVEN)), dtype=np.uint8)


@dataclass(frozen=True)
class Interval:
    """Domknięty przedział wartości. Numer dania od 0, None oznacza brak dania."""

    low: int
    high: int
    choice: int | None


def thresholds(winners, start=0):
    """Przyjmij po jednym zbiorze wszystkich najlepszych dań dla kolejnych liczb.

    Zwróć status i najkrótszy podział na przedziały o wspólnym optimum.
    Pusty zbiór oznacza brak możliwości, nie błąd wykonania programu.
    SURE oznacza wspólne danie, INFEASIBLE brak dania w całym zakresie.
    SPLIT wymaga dwóch przedziałów. Przy trzech lub więcej zwracamy ASK.
    """
    parts = []
    common = set()
    for value, options in enumerate(winners, start):
        choices = set(options) or {None}
        overlap = common & choices
        if overlap:
            common = overlap
            continue
        if common:
            parts.append(Interval(left, value - 1, min(common)))
        # Dłuższy pierwszy przedział jest już niemożliwy. Skrócenie go
        # nie zmniejszy liczby przedziałów potrzebnych do pokrycia reszty.
        left, common = value, choices
    if not common:
        raise ValueError("Zakres musi zawierać przynajmniej jedną wartość.")
    parts.append(Interval(left, value, min(common)))
    if len(parts) == 1:
        status = "INFEASIBLE" if parts[0].choice is None else "SURE"
    else:
        status = "SPLIT" if len(parts) == 2 else "ASK"
    return status, tuple(parts)


def oracle(row):
    """Niezależna kontrola. Osiem pojedynczych dań, rachunek na int Pythona."""
    scores = {}
    for i in range(8):
        if (int(row[4+i]) * int(row[1]) <= row[0] and
                row[12+i] <= row[2] and row[20+i] <= row[3]):
            scores[i] = int(row[28+i])
    if not scores:
        return set(), (3, 0, 0)
    score = max(scores.values())
    best = {i for i in scores if scores[i] == score}
    return best, (2, 1 << min(best), score)


class MealProgram:
    """Uruchamia ten sam plan dla 106 × 2 uzupełnień jednego rekordu."""

    def __init__(self):
        safe, onnx = compile_pair(SOURCE, Path(__file__).parent)
        self.artifacts = Artifact(safe, ".safetensors"), Artifact(onnx, ".onnx")
        tensors = load_tensors(safe)
        info = json.loads(tensors.pop(CONFIG).tobytes())
        self.plan, _, _ = decode_plan(tensors)
        self.grid = Grid(self.plan, info)
        if self.grid.cost is None or info != dict(count=256, source="range", objective="maximize"):
            raise ValueError("Oczekiwano pełnego zakresu masek i maksymalizacji oceny.")
        self.masks = np.arange(256, dtype=NUMBER)[None, :]
        self.fixed = evaluate(self.plan, self.grid.fixed, {}, None, self.masks, self.plan.width - 1)

    def _all_best(self, rows):
        # Oba standardowe artefakty zwracają tylko pierwszego zwycięzcę remisu.
        # Odczyt wewnętrznej siatki AIM zachowuje wszystkie równorzędne maski.
        values = evaluate(self.plan, self.grid.steps, self.fixed.copy(), rows, self.masks, self.plan.width - 1)
        flags = values[self.grid.flag]
        if np.any(values[self.plan.failure]) or np.any(flags == 2):
            raise ValueError("Błąd obliczeń lub warunku. Nie pomijamy nieudanego uzupełnienia.")
        scores = np.where(flags == 1, values[self.grid.cost], -1)
        best = (flags == 1) & (scores == scores.max(axis=1, keepdims=True))
        masks = np.flatnonzero(best.any(axis=0))
        if np.any(masks == 0) or np.any(masks & (masks - 1)):
            raise ValueError("Wynik powinien wskazywać jedno danie.")
        by_dish = best[:, 1 << np.arange(8)]
        return [set(np.flatnonzero(line).tolist()) for line in by_dish]

    def _check(self, rows, best):
        expected = []
        for row, observed in zip(rows, best, strict=True):
            optimal, first = oracle(row)
            if optimal != observed:
                raise AssertionError(f"Niezgodny zbiór zwycięzców dla {row.tolist()}.")
            expected.append(first)
        for artifact in self.artifacts:
            for i in range(0, len(rows), artifact.limit):
                out, status = artifact.run(rows[i:i + artifact.limit])
                if np.any(status) or not np.array_equal(out, expected[i:i + artifact.limit]):
                    raise AssertionError("Niezgodny werdykt, maska, ocena lub status programu AIM.")

    def outcomes(self, record):
        """Zwróć zbiory najlepszych dań dla jednego lub obu ukrytych pól."""
        if (not isinstance(record, np.ndarray) or record.dtype != np.uint8 or record.shape != (36,)
                or record[2] not in MINUTES or record[3] not in OVEN):
            raise ValueError("Podaj uint8[36], czas 15…120 i piekarnik 0 albo 1.")
        rows = np.repeat(record[None, :], len(COMBINATIONS), axis=0)
        rows[:, 2:4] = COMBINATIONS
        best = self._all_best(rows)
        self._check(rows, best)
        # Obie próby jednowymiarowe są przekrojami tej samej siatki.
        start = MINUTES.index(int(record[2])) * len(OVEN)
        return {"minutes": best[int(record[3])::len(OVEN)],
                "oven": best[start:start + len(OVEN)], "oba": best}


def sample(rng):
    """Kolejność i parametry losowania zgodne z oryginalnym eksperymentem Claude’a."""
    row = np.zeros(36, np.uint8)
    row[0] = rng.integers(40, 256)
    row[1] = rng.integers(1, 7)
    row[2] = rng.choice([20, 30, 45, 60, 90, 120])
    row[3] = rng.integers(0, 2)
    row[4:12] = rng.integers(5, 45, 8)
    row[12:20] = rng.choice([10, 20, 30, 45, 60, 90, 120], 8)
    row[20:28] = rng.integers(0, 2, 8)
    row[28:36] = rng.integers(1, 6, 8)
    return row


def report(count=1000, seed=1011):
    """Zlicz wyniki. Każde uzupełnienie ma tę samą wagę w próbie zgadywania.

    W parts[1] są także przypadki INFEASIBLE. Pole ties liczy przypadki
    SURE, w których wybór pierwszego zwycięzcy ukryłby wspólne optimum.
    Dla dwóch pól ASK oznacza wyłącznie brak wspólnego wyniku.
    """
    if count < 1:
        raise ValueError("Liczba rekordów musi być dodatnia.")
    rng = np.random.default_rng(seed)
    program = MealProgram()
    fields = {"minutes": (MINUTES, 60), "oven": (OVEN, 0)}
    stats = {k: dict(SURE=0, INFEASIBLE=0, ASK=0, ties=0) for k in (*fields, "oba")}
    for name, (_, guess) in fields.items():
        stats[name].update(SPLIT=0, parts={}, guess=guess, errors=0)
    for _ in range(count):
        for name, best in program.outcomes(sample(rng)).items():
            result = stats[name]
            if name in fields:
                domain, guess = fields[name]
                status, parts = thresholds(best, domain.start)
                bins = result["parts"]
                bins[len(parts)] = bins.get(len(parts), 0) + 1
                assumed = min(best[domain.index(guess)], default=None)
                result["errors"] += sum(assumed not in (options or {None}) for options in best)
            else:
                # W dwóch wymiarach badamy jedynie istnienie wspólnego wyniku.
                if set.intersection(*best):
                    status = "SURE"
                else:
                    status = "ASK" if any(best) else "INFEASIBLE"
            result[status] += 1
            if status == "SURE" and len({min(options) for options in best}) > 1:
                result["ties"] += 1
    for name, (domain, _) in fields.items():
        stats[name]["parts"] = dict(sorted(stats[name]["parts"].items()))
        stats[name]["values"] = count * len(domain)
        stats[name]["error_percent"] = round(100 * stats[name]["errors"] / (count * len(domain)), 1)
    return {"count": count, "seed": seed, **stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000, help="Liczba losowych rekordów")
    parser.add_argument("--seed", type=int, default=1011, help="Ziarno generatora NumPy")
    args = parser.parse_args()
    if args.count < 1 or args.seed < 0:
        parser.error("Podaj dodatnią liczbę rekordów i nieujemne ziarno.")
    print(json.dumps(report(args.count, args.seed), indent=2))


if __name__ == "__main__":
    main()
