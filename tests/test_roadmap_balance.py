"""Sprawdzenie punktów odniesienia do projektu AIM 5.0 bez kompilatora."""

from itertools import product
from random import Random
import unittest

from examples.roadmap import balance


class BalanceTests(unittest.TestCase):
    def assert_optimal(self, jobs):
        result = balance.compare(jobs)
        # Niezależny pełny przegląd. Pierwsze zlecenie można skierować do A.
        def objective(bits):
            first = sum(t for t, left in zip(jobs, bits) if left)
            return max(first, sum(jobs) - first)

        oracle = min(objective((True,) + bits)
                     for bits in product((False, True), repeat=max(len(jobs) - 1, 0)))
        self.assertEqual(result["exact"]["minutes"], oracle, jobs)
        self.assertLessEqual(result["lower_bound"], oracle)
        self.assertLessEqual(oracle, result["repair"]["minutes"])
        self.assertLessEqual(result["repair"]["minutes"], result["lpt"]["minutes"])
        for name in ("lpt", "repair", "exact"):
            plan = result[name]
            self.assertTrue(0 <= plan["mask"] < 1 << len(jobs))
            self.assertEqual(sum(plan["loads"]), sum(jobs))
            self.assertEqual(plan["minutes"], objective(
                tuple(bool(plan["mask"] & (1 << i)) for i in range(len(jobs)))))

    def test_exact_against_enumeration(self):
        for n in range(7):
            for jobs in product((1, 2, 5), repeat=n):
                self.assert_optimal(jobs)
        rng = Random(21)
        for n in range(7, 13):
            for _ in range(8):
                self.assert_optimal([rng.randint(1, 255) for _ in range(n)])

    def test_examples(self):
        def summary(jobs):
            row = balance.compare(jobs)
            return [row["lower_bound"], *(row[k]["minutes"] for k in ("lpt", "repair", "exact"))]

        self.assertEqual(summary([3, 3, 2, 2, 2]), [6, 7, 6, 6])
        self.assertEqual(summary([1, 3, 3, 3, 5, 5]), [10, 11, 11, 10])
        self.assertEqual(summary([3, 3, 4]), [5, 6, 6, 6])
        self.assertEqual(summary([3, 3, 3]), [6, 6, 6, 6])
        self.assertEqual(summary([255] * 24), [3060] * 4)
        self.assertEqual(summary([255, 1, 1]), [255] * 4)
        self.assertEqual(summary([]), [0] * 4)

    def test_invalid_input(self):
        for jobs in ([-1], [0], [1.5], [True], [256], [1] * 25):
            with self.assertRaises(ValueError):
                balance.compare(jobs)
        for mask in (-1, 4, True):
            with self.assertRaises(ValueError):
                balance.loads([1, 2], mask)
        with self.assertRaises(ValueError):
            balance.survey(0, 42)

    def test_reproducible_survey(self):
        row = balance.survey(100, 42)
        self.assertEqual(row, balance.survey(100, 42))
        for name in ("lpt", "repair"):
            self.assertLessEqual(row[name + "_certified"], row["bound_attainable"])
            self.assertLessEqual(row[name + "_certified"], row[name + "_optimal"])
        self.assertLessEqual(row["lpt_certified"], row["repair_certified"])
