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
