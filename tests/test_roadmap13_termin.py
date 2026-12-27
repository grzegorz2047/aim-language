from itertools import permutations
import unittest

import numpy as np

from examples.roadmap13 import termin as t


class Deadline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eta = t.table()
        cls.report = t.report(cls.eta)

    def test_both_formats_on_all_order_hypothesis_pairs(self):
        self.assertEqual(self.eta.shape, (2916, 342))
        self.assertEqual(self.eta.max(), 165)
        np.testing.assert_array_equal(self.eta, t.H @ t.X.T)

    def test_permutations_and_idempotence(self):
        expected = self.eta[(t.H[:, :3] == (2, 3, 4)).all(1)]
        for events in permutations(t.EVENTS):
            alive = t.agree(self.eta, events)
            np.testing.assert_array_equal(alive, expected)
            self.assertEqual(t.choose(alive), (1, 1, 1))
        np.testing.assert_array_equal(t.agree(self.eta, t.EVENTS * 2), expected)

    def test_deadline_is_inclusive_and_closed_by_next_measurement(self):
        case = self.report["cases"]
        self.assertEqual(self.report["interval"], [9, 12])
        self.assertEqual(self.report["observed"], 10)
        self.assertIn(dict(order=(1, 3, 1), interval=[15, 18]), self.report["undecided"])
        for name, result in (("first", (4, 46, 290, 6)), ("fifth", (1, 49, 293, 0))):
            self.assertEqual(tuple(case[name][k] for k in ("remaining", "yes", "no", "unknown")), result)
            self.assertEqual(case[name]["false_yes"] + case[name]["false_no"], 0)
        final = t.agree(self.eta, (*t.EVENTS, (1, 1, 1, 10)))
        self.assertIsNone(t.choose(final))
        self.assertEqual(final[0, t.INDEX[2, 2, 1]], 15)

    def test_false_promises_without_conflict_and_contradiction(self):
        for name in ("wrong_label", "missing_feature"):
            self.assertEqual(self.report["cases"][name]["false_yes"], 3)
            self.assertFalse(self.report["cases"][name]["conflict"])
        for values in ((9, 10), (10, 9)):
            events = (*t.EVENTS, *((1, 1, 1, v) for v in values))
            alive = t.agree(self.eta, events)
            self.assertEqual(len(alive), 0)
            self.assertIsNone(t.choose(alive))
        self.assertTrue(self.report["cases"]["conflict"]["conflict"])
        self.assertEqual(self.report["cases"]["conflict"]["unknown"], 342)

    def test_random_pairs_exclude_own_measurements(self):
        race = self.report["random"]
        self.assertEqual(race["trials"], 200 * 338)
        for k, expected in (("agree", (0, 0, 88)), ("least_squares_3", (584, 450, 0)),
                            ("least_squares_4", (38, 4, 0))):
            self.assertEqual(tuple(race["totals"][k][s] for s in ("false_yes", "false_no", "unknown")),
                             expected)

    def test_invalid_from_host(self):
        for event in ((0, 0, 0, 1), (7, 0, 0, 5), (1, 1, 1, 0), (6, 6, 6, 166), (1, 1, 1, True)):
            with self.assertRaises(ValueError):
                t.agree(self.eta, [event])

    def test_clock_error_and_underestimated_bound(self):
        trial = self.report["clock"]
        self.assertEqual(trial["next_when_all_noisy"], (6, 1, 1))
        for name, counts in [("all_noisy", (12, 38, 0)), ("read_9", (6, 35, 0)),
                             ("read_8", (3, 22, 3)), ("read_10", (8, 31, 0))]:
            row = trial["cases"][name]
            self.assertEqual((row["remaining"], row["unknown"], row["false_yes"]), counts)
            self.assertFalse(row["conflict"])
            self.assertEqual(row["false_no"], 0)

    def test_clock_reads_one_total_for_a_batch(self):
        trial = self.report["clock"]
        self.assertEqual(trial["repeats"], 2)
        for key, n in [("last_noisy", 3), ("series_19", 2), ("series_20", 1), ("series_21", 2)]:
            row = trial["cases"][key]
            self.assertEqual(row["remaining"], n)
            self.assertEqual(row["false_yes"] + row["false_no"], 0)
        base = t.agree(self.eta, t.EVENTS)
        one = t.agree(base, [(1, 1, 1, 10)], tolerance=1)
        np.testing.assert_array_equal(t.agree(one, [(1, 1, 1, 10)], tolerance=1), one)
        # Zmienność procesu może rosnąć z liczbą zadań i usunąć całą korzyść.
        np.testing.assert_array_equal(t.agree(one, [(1, 1, 1, 20)], tolerance=2, repeats=2), one)
        # Dwa odrębne zamówienia, z dodatkiem za komplet za każdym razem.
        self.assertEqual(t.measured((1, 1, 1)) * 2, 20)
        self.assertEqual(t.measured((2, 2, 2)), 19)
        high = t.agree(self.eta, [(6, 6, 6, 165 * 16)], repeats=16)
        self.assertEqual(len(high), 1)
        for bad in (-1, 166, True, 1.0, None):
            with self.assertRaises(ValueError):
                t.agree(self.eta, [], tolerance=bad)
        for bad in (0, 17, True, 2.0, None):
            with self.assertRaises(ValueError):
                t.agree(self.eta, [], repeats=bad)

    def test_only_one_of_ten_three_item_baskets_resolves_the_deadline(self):
        alive = t.agree(self.eta, t.EVENTS)
        options = [order for order in t.ORDERS if sum(order) == 3]
        self.assertEqual(len(options), 10)
        decisive = [o for o in options if len(t.agree(alive, [(*o, t.measured(o))])) == 1]
        self.assertEqual(decisive, [t.choose(alive)])
