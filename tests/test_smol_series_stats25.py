"""Synthetic evidence for split timing and GPU sampling series."""

import json
import math
from statistics import stdev
import unittest

from tools.qwen4 import smol_series_stats as series
from tools.qwen4 import smol_statistics as stats


PEAK = "peak_gpu_shared_bytes"


def timing():
    rows = []
    for _ in range(330):
        row = {arm: dict.fromkeys(series.TIMING_ENDPOINTS, 100) for arm in stats.ARMS}
        row["C"].update(dict.fromkeys(series.TIMING_ENDPOINTS, 75), decode_tokens_s=130)
        rows.append(row)
    return rows


def peaks():
    return [{"A": {PEAK: 100}, "A2": {PEAK: 100}, "C": {PEAK: 75}} for _ in range(24)]


class SeriesStatisticsTests(unittest.TestCase):
    def test_exact_endpoint_partition_and_no_automatic_acceptance(self):
        self.assertEqual((series.TIMING_TOTAL, series.PEAK_TOTAL), (330, 24))
        self.assertEqual(series.PEAK_ENDPOINTS, (PEAK,))
        self.assertEqual(set(series.TIMING_ENDPOINTS), set(stats.ENDPOINTS)-{PEAK})
        result = series.analyse(timing(), peaks())
        json.dumps(result, allow_nan=False)
        for section in (result, result["timing"], result["peak"], result["sensitivity_without_gls"]):
            self.assertFalse(section["optimization_accepted"])
            self.assertEqual(section["decision"], "inconclusive")
            self.assertTrue(section["controls_consistent"])
        for name, keys in (("timing", series.TIMING_ENDPOINTS), ("peak", (PEAK,))):
            cells = result[name]["comparisons"]
            self.assertEqual(set(cells), {"A2_vs_A", "A_vs_A2", "C_vs_A", "C_vs_A2"})
            for pair in cells.values():
                self.assertEqual(set(pair), set(keys))
        self.assertTrue(result["conditional_iid"] and result["conditional_packs"])
        cells = result["timing"]["comparisons"]["C_vs_A"]
        self.assertAlmostEqual(cells["decode_tokens_s"]["mean_loss_percent"], -30)
        self.assertEqual(cells["elapsed_ns"]["independent_processes"]["units"], 330)
        self.assertEqual(cells["elapsed_ns"]["independent_packs"]["units"], 55)
        self.assertNotIn("independent_packs", cells["gpu_shared_bytes"])
        self.assertNotIn("candidate_timing_events", result["peak"])

    def test_wrong_sizes_mixed_series_and_malformed_input(self):
        for rows, fn, missing, extra in ((timing(), series.analyse_timing, "gpu_shared_bytes", PEAK),
                                         (peaks(), series.analyse_peak, PEAK, "ttft_ns")):
            for invalid in (rows[:-1], rows+[rows[-1]], None, [None]+rows[1:]):
                with self.assertRaises(ValueError):
                    fn(invalid)
            for fields in ({"A2": {}}, {"C": {**rows[0]["C"], extra: 1}},
                           {"C": {k: v for k, v in rows[0]["C"].items() if k != missing}},
                           {"A": None}, {"invalid": {}}):
                with self.assertRaises(ValueError):
                    fn([{**rows[0], **fields}]+rows[1:])
            for bad in (False, math.inf, math.nan, -1, 0, "1"):
                rows[0]["A"][missing] = bad
                with self.assertRaises(ValueError):
                    fn(rows)
        with self.assertRaises(ValueError):
            series.analyse_timing(timing(), include_gls=0)

    def test_four_chronological_pack_means_not_24_independent_observations(self):
        rows = peaks()
        values = [-.06, -.02, .02, .06]
        for i, row in enumerate(rows):
            row["C"][PEAK] = 100*math.exp(values[i//6] + (.2 if i%2 else -.2))
        result = series.analyse_peak(rows)
        cell = result["comparisons"]["C_vs_A"][PEAK]
        bounds = cell["log_bounds"]
        self.assertEqual(bounds["degrees_of_freedom"], 3)
        for actual, expected in zip(bounds["pack_means"], values, strict=True):
            self.assertAlmostEqual(actual, expected)
        radius = 2.3533634348018264 * stdev(values) / 2
        self.assertAlmostEqual(bounds["upper"], radius)
        self.assertAlmostEqual(bounds["lower"], -radius)
        self.assertEqual(cell["state"], "uncertain")
        self.assertNotIn("independent_processes", cell)
        self.assertFalse(result["candidate_inside"])
        combined = series.analyse(timing(), rows)
        self.assertTrue(combined["timing"]["conditional_packs"])
        self.assertFalse(combined["conditional_iid"] or combined["conditional_packs"])
        self.assertEqual(combined["decision"], "inconclusive")

    def test_inclusive_limit_and_regression_against_only_one_reference(self):
        rows = peaks()
        for row in rows:
            row["C"][PEAK] = 101
        self.assertTrue(series.analyse_peak(rows)["candidate_inside"])
        for row in rows:
            row["A2"][PEAK] = 100.5
            row["C"][PEAK] = 101.2
        result = series.analyse(timing(), rows)
        self.assertEqual(result["candidate_outside"], [["C_vs_A", PEAK]])
        self.assertEqual(result["decision"], "fail")
        self.assertFalse(result["conditional_iid"] or result["conditional_packs"])

    def test_control_uncertainty_is_separate_from_confirmed_drift(self):
        rows = peaks()
        for i, row in enumerate(rows):
            row["A2"][PEAK] = 80 if (i//6)%2 else 120
            row["C"][PEAK] = 50
        result = series.analyse(timing(), rows)
        self.assertFalse(result["controls_consistent"])
        self.assertEqual(result["controls_outside"], [])
        self.assertCountEqual(result["controls_uncertain"], [["A2_vs_A", PEAK], ["A_vs_A2", PEAK]])
        self.assertTrue(result["conditional_iid"] and result["conditional_packs"])
        for row in rows:
            row["A2"][PEAK] = 102
        result = series.analyse(timing(), rows)
        self.assertEqual(result["controls_outside"], [["A2_vs_A", PEAK]])
        self.assertFalse(result["conditional_iid"] or result["conditional_packs"])
        times = timing()
        for row in times:
            row["C"]["decode_tokens_s"] = 98
        result = series.analyse(times, rows)
        self.assertEqual(result["timing"]["decision"], "fail")
        self.assertEqual(result["decision"], "inconclusive")
        self.assertFalse(result["optimization_accepted"])

    def test_selected_gls_rule_and_complementary_sensitivity(self):
        times = timing()
        for i, row in enumerate(times):
            row["C"]["elapsed_ns"] = 100*math.exp(.097 if i%2 else -.103)
        strict = series.analyse(times, peaks())
        other = series.analyse(times, peaks(), include_gls=False)
        self.assertTrue(strict["include_gls"])
        self.assertFalse(other["include_gls"])
        self.assertNotEqual(strict["rule"], other["rule"])
        self.assertFalse(strict["conditional_iid"])
        self.assertTrue(other["conditional_iid"])
        for primary, alternate, key in ((strict, other, "sensitivity_without_gls"),
                                        (other, strict, "sensitivity_with_gls")):
            for field in ("conditional_iid", "conditional_packs", "decision", "include_gls", "rule"):
                self.assertEqual(primary[key][field], alternate[field])
            self.assertCountEqual([(v["pair"], v["metric"]) for v in primary["timing"][key]["changed_cells"]],
                                  [("C_vs_A", "elapsed_ns"), ("C_vs_A2", "elapsed_ns")])
            self.assertFalse(primary["optimization_accepted"] or primary[key]["optimization_accepted"])

    def test_correlated_timing_delays_are_not_offset_by_lower_gpu_memory(self):
        times = timing()
        times[5]["C"]["ttft_ns"] = 118
        times[7]["C"]["startup_ns"] = 118
        result = series.analyse(times, peaks())
        self.assertTrue(result["timing"]["candidate_timing_events"]["clustered"])
        self.assertTrue(result["peak"]["candidate_inside"])
        self.assertFalse(result["conditional_iid"] or result["conditional_packs"])
