"""Synthetic 55-pack diagnostics, with no ONNX execution."""

import math
from statistics import stdev
import unittest

from tools.qwen4 import smol_statistics as stats


def series():
    return [{arm: dict.fromkeys(stats.ENDPOINTS, 100) for arm in ("A", "A2", "C")}
            for _ in range(330)]


class StatisticsTests(unittest.TestCase):
    def test_geometric_mean_of_five_warm_requests_only(self):
        source = dict.fromkeys(stats.ENDPOINTS, 3)
        runs = [dict(metrics=dict.fromkeys(stats.ENDPOINTS, x)) for x in (999, 888, 1, 2, 4, 8, 32)]
        result = stats.warm_metrics(source, runs)
        for key in source:
            expected = 2048**.2 if key in ("ttft_ns", "elapsed_ns", "decode_tokens_s") else 3
            self.assertAlmostEqual(result[key], expected)
            self.assertEqual(source[key], 3)
        with self.assertRaises(ValueError):
            stats.warm_metrics(source, runs[1:])

    def test_all_endpoints_both_comparators_and_no_automatic_pass(self):
        rows = series()
        for row in rows:
            row["C"].update(dict.fromkeys(stats.ENDPOINTS, 80))
            row["C"]["decode_tokens_s"] = 125
        result = stats.analyse(rows)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertFalse(result["optimization_accepted"])
        self.assertTrue(result["conditional_iid"] and result["conditional_packs"])
        comparisons = result["comparisons"]
        self.assertEqual(set(comparisons), {"A2_vs_A", "A_vs_A2", "C_vs_A", "C_vs_A2"})
        for cells in comparisons.values():
            self.assertEqual(len(cells), 13)
            self.assertTrue(all(c["state"] == "inside" for c in cells.values()))
        self.assertAlmostEqual(comparisons["C_vs_A"]["decode_tokens_s"]["mean_loss_percent"], -25)
        self.assertAlmostEqual(comparisons["C_vs_A2"]["startup_ns"]["mean_loss_percent"], -20)
        self.assertNotIn("conditional_iid", comparisons["C_vs_A"]["peak_gpu_shared_bytes"])

    def test_inclusive_one_percent_threshold_and_just_beyond(self):
        for key, threshold in (("ttft_ns", 1.01), ("decode_tokens_s", 100/99)):
            for ratio, state in ((threshold, "inside"), (math.nextafter(threshold, math.inf), "outside")):
                with self.subTest(key=key, ratio=ratio):
                    result = stats.endpoint([ratio]*330, key)
                    self.assertAlmostEqual(result["mean_loss_percent"], 1)
                    self.assertEqual(result["state"], state)

    def test_regression_and_control_drift_have_distinct_status(self):
        rows = series()
        for row in rows:
            row["C"].update(decode_tokens_s=98, startup_elapsed_ns=102)
        result = stats.analyse(rows)
        self.assertEqual(result["decision"], "fail")
        self.assertCountEqual(result["candidate_outside"], [[pair, k] for pair in ("C_vs_A", "C_vs_A2")
                              for k in ("decode_tokens_s", "startup_elapsed_ns")])
        for row in rows:
            row["A2"].update(ttft_ns=102, decode_tokens_s=102)
        result = stats.analyse(rows)
        self.assertCountEqual(result["controls_outside"],
                              [["A2_vs_A", "ttft_ns"], ["A_vs_A2", "decode_tokens_s"]])
        self.assertEqual(result["decision"], "inconclusive")
        self.assertFalse(result["conditional_iid"] or result["conditional_packs"])

    def test_55_packs_and_11_groups_keep_chronological_order(self):
        ratios = [math.exp((i//6-27)/500) for i in range(330)]
        result = stats.endpoint(ratios, "elapsed_ns")
        bounds = result["log_bounds"]
        packs = [i/500 for i in range(-27, 28)]
        groups = [i/500 for i in range(-25, 26, 5)]
        self.assertAlmostEqual(bounds["pack_upper"], 1.67356490635216*stdev(packs)/math.sqrt(55))
        self.assertAlmostEqual(bounds["group_upper"], 1.81246112281168*stdev(groups)/math.sqrt(11))
        for direction, func in (("upper", max), ("lower", min)):
            self.assertEqual(bounds[direction], func(bounds[f"{key}_{direction}"]
                                                    for key in ("pack", "group", "gls")))
        self.assertEqual(result["state"], "uncertain")

    def test_tail_allowance_and_zero_hit_independence_assumptions(self):
        result = stats.endpoint([1.009]*330, "startup_ns")
        self.assertEqual(result["state"], "inside")
        self.assertFalse(result["conditional_iid"] or result["conditional_packs"])
        for name, n in (("independent_processes", 330), ("independent_packs", 55)):
            allowance = result[name]
            p = 1-.025**(1/n)
            self.assertAlmostEqual(allowance["probability_upper"], p)
            for m in (2, 3, 5, 10):
                loss = 100*(1.009*(m/1.15)**p-1)
                self.assertAlmostEqual(allowance["sensitivity"][str(m)]["upper_loss_percent"], loss)

    def test_clusters_cross_pack_boundaries(self):
        for positions, occupied, clustered in (((0, 5), 1, True), ((5, 6), 2, True),
                                               ((5, 7), 2, True), ((5, 8), 2, False)):
            ratios = [.75]*330
            for i in positions:
                ratios[i] = 1.9
            result = stats.endpoint(ratios, "p95_step_ns")
            self.assertEqual(result["events"]["k_batch"], occupied)
            self.assertEqual(result["events"]["clustered"], clustered)
            self.assertEqual(result["conditional_iid"], not clustered)
            self.assertEqual(result["conditional_packs"], not clustered)

    def test_clusters_across_references_and_timing_metrics_count_processes(self):
        rows = series()
        for row in rows:
            row["C"].update(dict.fromkeys(stats.ENDPOINTS, 75))
            row["C"]["decode_tokens_s"] = 130
        rows[5]["C"].update(ttft_ns=116, startup_ns=117)
        rows[5]["A2"].update(ttft_ns=102, startup_ns=102)
        rows[7]["C"].update(elapsed_ns=116)
        rows[7]["A"].update(elapsed_ns=102)
        result = stats.analyse(rows)
        self.assertEqual(result["candidate_timing_events"]["positions"], [5, 7])
        self.assertTrue(result["candidate_timing_events"]["clustered"])
        self.assertTrue(result["comparisons"]["C_vs_A"]["ttft_ns"]["conditional_iid"])
        self.assertFalse(result["conditional_iid"] or result["conditional_packs"])

    def test_tail_direction_and_clipping_for_speed(self):
        result = stats.endpoint([.7]*330, "decode_tokens_s")
        self.assertAlmostEqual(result["clipped_log_bounds"]["upper"], -math.log(1.15))
        p = 1-.025**(1/330)
        cost = (3/1.15)**p / 1.15
        upper = result["independent_processes"]["sensitivity"]["3"]["upper_loss_percent"]
        self.assertAlmostEqual(upper, 100*(1-1/cost))
        for event in (1.999, 2):
            cell = stats.endpoint([event]+[.7]*329, "elapsed_ns")
            self.assertEqual(cell["conditional_iid"], event < 2)
            self.assertEqual(cell["conditional_packs"], event < 2)

    def test_no_truncation_over_forty_hits_and_inclusive_double(self):
        ratios = [1.15]*330
        for i in range(45):
            ratios[6*i] = 1.9
        ratios[-3:] = [2, 3, 3.1]
        result = stats.endpoint(ratios, "ttft_ns")
        self.assertEqual(result["events"]["k_proc"], 48)
        self.assertEqual(result["events"]["k_batch"], 46)
        self.assertEqual(result["events"]["at_least_double"], 3)
        self.assertEqual(result["events"]["above_assumed_max"], 1)
        for name, n, k in (("independent_processes", 330, 48), ("independent_packs", 55, 46)):
            p = result[name]["probability_upper"]
            self.assertAlmostEqual(sum(math.comb(n, i)*p**i*(1-p)**(n-i) for i in range(k+1)), .025)

    def test_incomplete_or_invalid_observations(self):
        for change in (lambda rows: rows.pop(), lambda rows: rows[-1].pop("A2"),
                       lambda rows: rows[0]["C"].pop("peak_gpu_shared_bytes"),
                       lambda rows: rows[0]["C"].update(ttft_ns=True),
                       lambda rows: rows[0]["A"].update(elapsed_ns=math.inf)):
            rows = series()
            change(rows)
            with self.assertRaises(ValueError):
                stats.analyse(rows)

    def test_sensitivity_does_not_override_within_pack_variance(self):
        rows = series()
        for i, row in enumerate(rows):
            row["C"].update(dict.fromkeys(stats.ENDPOINTS, 75))
            row["C"].update(decode_tokens_s=130, elapsed_ns=100*math.exp(.097 if i%2 else -.103))
        result = stats.analyse(rows)
        alternative = result["sensitivity_without_gls"]
        self.assertTrue(alternative["conditional_iid"])
        self.assertFalse(result["conditional_iid"])
        self.assertFalse(result["optimization_accepted"] or alternative["optimization_accepted"])
        self.assertEqual([(c["pair"], c["metric"]) for c in alternative["changed_cells"]],
                         [("C_vs_A", "elapsed_ns"), ("C_vs_A2", "elapsed_ns")])
