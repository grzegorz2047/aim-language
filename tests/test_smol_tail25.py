"""Analytic checks for the offline rare-event audit."""

from contextlib import redirect_stderr
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.qwen4 import smol_tail as tail


class TailTests(unittest.TestCase):
    def test_exact_zero_count_bound_in_probability_units(self):
        for n in (1, 55, 102, 330):
            for alpha in (.05, .01, .5):
                p = tail.zero_upper(n, alpha)
                self.assertAlmostEqual((1-p)**n, alpha, places=13)
        self.assertAlmostEqual(tail.zero_upper(330), .00903689616010681)
        self.assertAlmostEqual(tail.zero_upper(55), .05301105495125377)
        self.assertGreater(tail.zero_upper(10**18), 0)

    def test_no_empty_fractional_or_ambiguous_units(self):
        for n in (0, -1, True, 55.0, None):
            with self.subTest(n=n), self.assertRaises(ValueError):
                tail.zero_upper(n)
        for alpha in (0, 1, -.1, 2, True, None, "0.05", math.nan, math.inf):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                tail.zero_upper(55, alpha)

    def test_event_draws_are_per_independent_unit(self):
        reports = tail.audit()["scenarios"]
        self.assertEqual(len(reports), 4)
        for case in reports:
            p = case["event_probability"]
            a, b, clustered = case["samples"]
            self.assertEqual([r["processes"] for r in case["samples"]], [102, 330, 330])
            self.assertEqual([r["independent_units"] for r in case["samples"]], [102, 330, 55])
            for row, n in zip((a, b, clustered), (102, 330, 55)):
                self.assertAlmostEqual(row["probability_no_event"], (1-p)**n)
                self.assertAlmostEqual(row["zero_upper95"], 1-.05**(1/n))
            self.assertGreater(clustered["probability_no_event"], b["probability_no_event"])
            self.assertGreater(clustered["zero_upper95"], a["zero_upper95"])

    def test_mean_includes_ordinary_loss_and_absolute_event_cost(self):
        small, combined, one, two = tail.audit()["scenarios"]
        self.assertAlmostEqual(small["geometric_cost_ratio"], 1.9**.016)
        self.assertAlmostEqual(combined["geometric_cost_ratio"], 1.009**.998 * 2.1**.002)
        self.assertAlmostEqual(combined["geometric_loss_percent"], 1.04802335165033)
        self.assertAlmostEqual(combined["samples"][1]["probability_no_2x_flag"], .516509869944622)
        self.assertAlmostEqual(one["geometric_cost_ratio"], 3**.01)
        self.assertAlmostEqual(two["geometric_cost_ratio"], 3**.02)
        for report in (small, combined, one, two):
            self.assertGreater(report["geometric_cost_ratio"], 1.01)
            for row in report["samples"]:
                expected = 1 if report is small else row["probability_no_event"]
                self.assertEqual(row["probability_no_2x_flag"], expected)

    def test_subthreshold_stalls_can_pass_even_when_observed(self):
        example = tail.audit()["subthreshold_example"]
        zero, one, two = example["examples"]
        p, q = .016, .984
        self.assertAlmostEqual(zero["probability"], q**330)
        self.assertAlmostEqual(one["probability"], 330*p*q**329)
        # Exclude two hits in one group from the binomial two-hit mass.
        self.assertAlmostEqual(two["probability"], (math.comb(330, 2)-55*math.comb(6, 2))*p*p*q**328)
        self.assertAlmostEqual(one["nominal_upper_ratio"], 1.00521365929342)
        self.assertAlmostEqual(two["nominal_upper_ratio"], 1.00848641884911)
        self.assertTrue(all(r["within_margin_and_no_flag"] for r in (zero, one, two)))
        self.assertAlmostEqual(example["false_pass_probability_at_least"], .100032850548345)

    def test_atomic_output_is_diagnostic_only(self):
        with TemporaryDirectory() as folder, redirect_stderr(StringIO()):
            path = Path(folder) / "tail.json"
            args = ["--output", str(path)]
            self.assertEqual(tail.main(args), 0)
            saved = path.read_bytes()
            report = json.loads(saved)
            self.assertEqual(report, tail.audit())
            self.assertFalse(report["optimization_accepted"])
            self.assertNotIn("decision", report)
            self.assertEqual(tail.main(args), 2)
            self.assertEqual(path.read_bytes(), saved)
