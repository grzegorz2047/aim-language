"""Deterministic checks for the standalone agree experiment."""
import unittest

import numpy as np

from examples.roadmap12.agree import Trial, agree, rules, simulate


class AgreeTests(unittest.TestCase):
    def test_domain_and_exact_rule(self):
        table = rules()
        self.assertEqual(table.shape, (4914, 288))
        stream = list(range(288)) * 2
        trial = simulate(table, table[100], stream, seed=3, audit=0, noise=0)
        self.assertEqual(trial, Trial(trial.questions, 0, 0, False))
        self.assertTrue(0 < trial.questions < 288)

    def test_disagreement_and_empty_population_ask(self):
        for votes, expected in [([], None), ([True, False], None),
                                ([False, False], False), ([True], True)]:
            self.assertIs(agree(np.array(votes)), expected)

    def test_an_audit_can_expose_an_unrepresentable_rule(self):
        # Both candidates give items 0 and 1 the same label. The truth separates them.
        table = np.array([[0, 0, 1], [1, 1, 1]], dtype=bool)
        truth = [False, True, True]
        stream = [0, 1, 2, 1]
        for audit, expected in [(None, Trial(3, 0, 0, False)),
                                (0, Trial(1, 2, 0, False)),
                                (1, Trial(3, 0, 0, True))]:
            self.assertEqual(simulate(table, truth, stream, seed=0, audit=audit, noise=0),
                             expected)


if __name__ == "__main__":
    unittest.main()
