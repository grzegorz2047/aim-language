"""Synthetic balanced schedules and process-level paired log diagnostics."""

from itertools import permutations
import json
import math
import unittest

from tools.qwen4 import smol_quick_stats as quick


def series():
    return [[{arm: dict.fromkeys(quick.ENDPOINTS, 100) for arm in ("A", "A2", "C")}
             for _ in range(12)] for _ in range(6)]


class QuickStatsTests(unittest.TestCase):
    def test_schedule_balances_all_orders_and_is_reproducible(self):
        order = quick.schedule()
        self.assertEqual(quick.SEED, 250607)
        self.assertEqual(order, quick.schedule())
        self.assertEqual(len(order), 6)
        all_orders = list(permutations(("A", "A2", "C")))
        self.assertCountEqual([tuple(p["creation"]) for p in order], all_orders)
        for p in order:
            self.assertEqual(set(p), {"creation", "rounds"})
            self.assertEqual(len(p["rounds"]), 12)
            for pack in (p["rounds"][:6], p["rounds"][6:]):
                self.assertCountEqual(map(tuple, pack), all_orders)
        self.assertGreater(len({str(p["rounds"]) for p in order}), 1)
        order[0]["rounds"][0].clear()
        self.assertNotEqual(order, quick.schedule())

    def test_geomeans_over_all_paired_rounds_and_no_automatic_pass(self):
        data = series()
        for process in data:
            for i, row in enumerate(process):
                row["C"].update(ttft_ns=50 if i < 6 else 200, decode_tokens_s=125)
        result = quick.analyse(data)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertTrue(result["diagnostic_only"] and result["controls_consistent"])
        self.assertEqual(result["controls_shifted"], [])
        self.assertFalse(result["optimization_accepted"])
        self.assertEqual((result["process_count"], result["paired_rounds"]), (6, 72))
        self.assertAlmostEqual(result["geomeans"]["C"]["ttft_ns"], 100)
        self.assertAlmostEqual(result["geomeans"]["C"]["decode_tokens_s"], 125)
        self.assertEqual(set(result["comparisons"]), {"A_vs_A2", "A2_vs_A", "C_vs_A", "C_vs_A2"})
        for name in ("C_vs_A", "C_vs_A2"):
            cells = result["comparisons"][name]
            self.assertEqual(set(cells), {"ttft_ns", "elapsed_ns", "decode_tokens_s",
                                          "p50_step_ns", "p95_step_ns"})
            self.assertAlmostEqual(cells["decode_tokens_s"]["mean_loss_percent"], -25)
            self.assertAlmostEqual(cells["decode_tokens_s"]["worst_cost_ratio"], .8)
            times = cells["ttft_ns"]
            self.assertEqual(times["rounds_over_limit"], 36)
            self.assertEqual(times["processes_over_limit"], 0)
            self.assertEqual(times["at_least_double"], 36)
            self.assertEqual((times["worst_process"], times["worst_round"]), (1, 7))
            self.assertAlmostEqual(times["upper_loss_percent"], 0)

    def test_one_based_worst_pair_and_per_process_losses_in_both_controls(self):
        data = series()
        data[3][8]["A2"]["decode_tokens_s"] = 50
        data[0][11]["A2"]["decode_tokens_s"] = 200
        data[5][11]["C"]["ttft_ns"] = 130
        result = quick.analyse(data)
        pairs = result["comparisons"]
        for pair, location in (("A2_vs_A", (4, 9)), ("A_vs_A2", (1, 12))):
            cell = pairs[pair]["decode_tokens_s"]
            self.assertEqual((cell["worst_process"], cell["worst_round"]), location)
            self.assertEqual(cell["worst_cost_ratio"], 2)
            losses = cell["process_loss_percent"]
            self.assertEqual(len(losses), 6)
            self.assertAlmostEqual(losses[location[0]-1], 100*(1-.5**(1/12)))
            self.assertAlmostEqual(min(losses), 100*(1-2**(1/12)))
        times = pairs["C_vs_A"]["ttft_ns"]
        self.assertEqual((times["worst_process"], times["worst_round"]), (6, 12))
        self.assertEqual(times["worst_cost_ratio"], 1.3)
        self.assertAlmostEqual(times["process_loss_percent"][-1], 100*(1.3**(1/12)-1))

    def test_same_72_values_different_uncertainty_by_process(self):
        clustered, balanced = series(), series()
        for i in range(6):
            for j in range(12):
                clustered[i][j]["C"]["elapsed_ns"] = 100*math.exp(.03 if i < 3 else -.03)
                balanced[i][j]["C"]["elapsed_ns"] = 100*math.exp(.03 if j < 6 else -.03)
        result = quick.analyse(clustered)
        cell = result["comparisons"]["C_vs_A"]["elapsed_ns"]
        half = 2.015048373333*.03/math.sqrt(5)
        self.assertEqual(cell["log_bounds"]["degrees_of_freedom"], 5)
        self.assertEqual(len(cell["log_bounds"]["process_means"]), 6)
        self.assertAlmostEqual(cell["lower_loss_percent"], 100*math.expm1(-half))
        self.assertAlmostEqual(cell["upper_loss_percent"], 100*math.expm1(half))
        self.assertEqual(cell["processes_over_limit"], 3)
        self.assertIn(["C_vs_A2", "elapsed_ns"], result["candidate_uncertain"])
        other = quick.analyse(balanced)["comparisons"]["C_vs_A"]["elapsed_ns"]
        self.assertAlmostEqual(cell["mean_loss_percent"], other["mean_loss_percent"])
        self.assertAlmostEqual(other["upper_loss_percent"], 0)
        self.assertEqual(other["state"], "inside")

    def test_inclusive_one_percent_limit_and_both_directions(self):
        data = series()
        for process in data:
            for row in process:
                row["C"].update(ttft_ns=101, decode_tokens_s=99)
        cells = quick.analyse(data)["comparisons"]["C_vs_A"]
        for name in ("ttft_ns", "decode_tokens_s"):
            self.assertEqual(cells[name]["state"], "inside")
            self.assertAlmostEqual(cells[name]["mean_loss_percent"], 1.)
            self.assertEqual(cells[name]["rounds_over_limit"], 0)
        for process in data:
            for row in process:
                row["C"].update(ttft_ns=102, decode_tokens_s=98)
        result = quick.analyse(data)
        self.assertEqual(result["decision"], "fail")
        self.assertFalse(result["optimization_accepted"])
        self.assertCountEqual(result["candidate_outside"], [[pair, k] for pair in ("C_vs_A", "C_vs_A2")
                              for k in ("ttft_ns", "decode_tokens_s")])
        speed = result["comparisons"]["C_vs_A2"]["decode_tokens_s"]
        self.assertAlmostEqual(speed["mean_loss_percent"], 2)
        self.assertAlmostEqual(speed["worst_cost_ratio"], 100/98)
        self.assertEqual((speed["rounds_over_limit"], speed["processes_over_limit"]), (72, 6))

    def test_control_drift_and_uncertainty_are_distinct(self):
        data = series()
        for i, process in enumerate(data):
            for row in process:
                row["A2"]["p95_step_ns"] = 100*math.exp(.03 if i < 3 else -.03)
        noisy = quick.analyse(data)
        self.assertFalse(noisy["controls_consistent"])
        self.assertFalse(noisy["controls_outside"])
        self.assertFalse(noisy["controls_shifted"])
        self.assertCountEqual(noisy["controls_uncertain"], [["A_vs_A2", "p95_step_ns"],
                                                           ["A2_vs_A", "p95_step_ns"]])
        for process in data:
            for row in process:
                row["A2"].update(ttft_ns=102, decode_tokens_s=102)
        result = quick.analyse(data)
        self.assertFalse(result["controls_consistent"])
        self.assertCountEqual(result["controls_outside"], [["A2_vs_A", "ttft_ns"], ["A_vs_A2", "decode_tokens_s"]])
        self.assertCountEqual(result["controls_shifted"], ["ttft_ns", "decode_tokens_s"])
        self.assertIn(["C_vs_A2", "decode_tokens_s"], result["candidate_uncertain"])
        self.assertFalse(result["candidate_outside"])
        self.assertEqual(result["decision"], "inconclusive")

    def test_control_shift_inside_margin_suppresses_both_positive_and_negative_calls(self):
        data = series()
        for process in data:
            for row in process:
                row["A2"].update(ttft_ns=100.5, p95_step_ns=99.5)
                row["C"].update(ttft_ns=120, p95_step_ns=80)
        result = quick.analyse(data)
        self.assertEqual(result["controls_shifted"], ["ttft_ns", "p95_step_ns"])
        self.assertFalse(result["controls_consistent"])
        self.assertFalse(result["controls_outside"] or result["controls_uncertain"])
        self.assertFalse(result["candidate_outside"] or result["optimization_accepted"])
        self.assertEqual(result["decision"], "inconclusive")
        for pair in ("C_vs_A", "C_vs_A2"):
            cells = result["comparisons"][pair]
            for metric in result["controls_shifted"]:
                self.assertEqual(cells[metric]["state"], "uncertain")
                self.assertIn([pair, metric], result["candidate_uncertain"])
            self.assertEqual(cells["elapsed_ns"]["state"], "inside")
            self.assertGreater(cells["ttft_ns"]["lower_loss_percent"], 1)
            self.assertLess(cells["p95_step_ns"]["upper_loss_percent"], -1)

    def test_requires_exact_shape_and_valid_positive_numbers(self):
        changes = (lambda d: d.pop(), lambda d: d.append(d[0]), lambda d: d[0].pop(),
                   lambda d: d[-1].append(d[0][0]), lambda d: d[-1][0].pop("A2"),
                   lambda d: d[0][-1]["A"].pop("p50_step_ns"), lambda d: d[0][0]["C"].update(extra=1))
        for edit in changes:
            data = series()
            edit(data)
            with self.assertRaises(ValueError):
                quick.analyse(data)
        for value in (0, -1, True, None, "1", math.nan, math.inf, 10**500):
            data = series()
            data[0][0]["C"]["decode_tokens_s"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                quick.analyse(data)
