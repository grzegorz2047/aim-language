"""Short, deterministic checks of the unknown-field experiment outside AIM syntax."""
from itertools import product
import unittest

import numpy as np

from examples.roadmap10.progi import Interval, MealProgram, report, thresholds


class ThresholdTests(unittest.TestCase):
    def test_tie_with_a_shared_optimum(self):
        self.assertEqual(thresholds([{0, 1}, {1}]), ("SURE", (Interval(0, 1, 1),)))
        self.assertEqual(thresholds([{0, 1}, {0, 1}]), ("SURE", (Interval(0, 1, 0),)))

    def test_no_candidate_is_a_result_but_empty_domain_is_an_error(self):
        self.assertEqual(thresholds([set(), set()], 15), ("INFEASIBLE", (Interval(15, 16, None),)))
        with self.assertRaises(ValueError):
            thresholds([])

    def test_split_includes_no_answer(self):
        self.assertEqual(thresholds([set()] * 5 + [{3}, {2, 3}], 15),
                         ("SPLIT", (Interval(15, 19, None), Interval(20, 21, 3))))

    def test_return_to_first_choice_still_needs_three_ranges(self):
        status, parts = thresholds([{1}] * 25 + [{2}] * 20 + [{1}], 15)
        self.assertEqual(status, "ASK")
        self.assertEqual(parts, (Interval(15, 39, 1), Interval(40, 59, 2), Interval(60, 60, 1)))

    def test_exact_minimum_against_all_answer_sequences(self):
        # A run of equal answers forms one interval. Enumerate every possible
        # tie resolution, independently of the left-to-right intersection rule.
        for sets in product([set(), {0}, {1}, {0, 1}], repeat=5):
            answers = [s or {None} for s in sets]
            count = min(1 + sum(a != b for a, b in zip(path, path[1:]))
                        for path in product(*answers))
            status, parts = thresholds(sets)
            self.assertEqual(len(parts), count, sets)
            self.assertEqual([x for part in parts for x in range(part.low, part.high+1)], list(range(5)))
            for part in parts:
                for i in range(part.low, part.high+1):
                    self.assertIn(part.choice, answers[i])
            if count > 1:
                self.assertEqual(status, "SPLIT" if count == 2 else "ASK")


class MealTests(unittest.TestCase):
    def test_oven_and_minutes_with_an_actual_tie_in_the_program(self):
        program = MealProgram()
        row = np.zeros(36, np.uint8)
        row[:4] = [50, 2, 60, 1]
        row[4:12] = [10, 10, 20, 130, 130, 130, 130, 130]
        row[12:15] = [45, 10, 60]
        row[22] = 1  # Only the third affordable meal needs an oven.
        row[28:] = [3, 3, 5, 6, 6, 6, 6, 6]  # 2 × 130 must not wrap to 4.
        table = program.outcomes(row)
        self.assertEqual(table["oven"], [{0, 1}, {2}])
        self.assertEqual(table["minutes"][29:31], [{1}, {0, 1}])
        self.assertEqual(thresholds(table["minutes"], 15),
                         ("SPLIT", (Interval(15, 59, 1), Interval(60, 120, 2))))
        self.assertEqual(len(table["oba"]), 212)
        row[3] = 0
        self.assertEqual(thresholds(program.outcomes(row)["minutes"], 15),
                         ("SURE", (Interval(15, 120, 1),)))
        row[2] = 14
        with self.assertRaises(ValueError):
            program.outcomes(row)

    def test_seed_1011_prefix(self):
        result = report(count=10)
        self.assertEqual(result["seed"], 1011)
        self.assertEqual(result["minutes"]["parts"], {1: 1, 2: 7, 3: 2})
        self.assertEqual(result["minutes"]["errors"], 201)
        self.assertEqual(result["minutes"]["values"], 1060)
        self.assertEqual(result["oven"]["parts"], {1: 5, 2: 5})
        self.assertEqual(result["oba"]["ASK"], 10)
        with self.assertRaises(ValueError):
            report(count=0)


if __name__ == "__main__":
    unittest.main()
