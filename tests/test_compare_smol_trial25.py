"""Synthetic, independent triplets. No model or GPU required."""

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.qwen4 import compare_smol_trial as trial


def blocks(n=30):
    rows = []
    for i in range(n):
        baseline = dict.fromkeys(trial.METRICS, 100)
        baseline.update(elapsed_ns=200, p95_step_ns=200, peak_pagefile_bytes=200,
                        peak_working_set_bytes=200, peak_gpu_shared_bytes=200)
        rows.append({arm: dict(run_id=f"{i}-{arm}", tokens=[3, 5], logits_sha256=["a"*64, "b"*64],
                               metrics=baseline.copy()) for arm in ("A", "A2", "C")})
    return rows


def assess(rows, n=30, seed=945):
    return trial._estimate(rows, planned_blocks=n, seed=seed)


class CompareTrialTests(unittest.TestCase):
    def test_raw_triplets_with_new_names_cannot_prove_independence_or_provenance(self):
        result = trial.evaluate(blocks(), planned_blocks=30, seed=945)
        self.assertEqual(result["decision"], "inconclusive")
        self.assertIn("verified plan", result["reason"])
        self.assertFalse(result["optimization_accepted"])

    def test_exact_cost_and_speed_limits_are_inclusive_without_activation(self):
        rows = blocks()
        for row in rows:
            row["C"]["metrics"].update(ttft_ns=101, decode_tokens_s=99)
        result = assess(rows)
        self.assertEqual(result["decision"], "pass")
        self.assertTrue(result["same_bits"])
        self.assertFalse(result["optimization_accepted"])
        self.assertEqual(result["resamples"], 10_000)
        for key in ("ttft_ns", "decode_tokens_s"):
            self.assertAlmostEqual(result["comparisons"]["C_vs_A"][key]["upper95_percent"], 1.0)

    def test_any_regressing_metric_blocks_an_unrelated_gain(self):
        for key, value in (("ttft_ns", 101.01), ("decode_tokens_s", 98.999),
                           ("peak_working_set_bytes", 202.01), ("p95_step_ns", 203)):
            rows = blocks()
            for block in rows:
                block["C"]["metrics"].update(gpu_shared_bytes=50, **{key: value})
            result = assess(rows)
            self.assertEqual(result["decision"], "fail", key)
            self.assertEqual(result["comparisons"]["C_vs_A"][key]["decision"], "fail")

    def test_geometric_ratios_and_whole_triplet_resampling(self):
        rows = blocks()
        for i, block in enumerate(rows):
            ratio = 1.2 if i % 2 else 1/1.2
            for arm in block.values():
                # Large common variation must cancel within the same triplet.
                arm["metrics"].update(elapsed_ns=200*(i+1), peak_gpu_shared_bytes=200*(i+1))
            block["C"]["metrics"].update(elapsed_ns=200*(i+1)*ratio, peak_gpu_shared_bytes=200*(i+1)*ratio)
        result = assess(rows)
        self.assertEqual(result, assess(rows))
        self.assertEqual(result["decision"], "inconclusive")
        sample = result["comparisons"]["C_vs_A"]
        self.assertEqual(sample["elapsed_ns"], sample["peak_gpu_shared_bytes"])
        self.assertAlmostEqual(sample["elapsed_ns"]["loss_percent"], 0)
        self.assertLess(sample["elapsed_ns"]["lower95_percent"], 1)
        self.assertGreater(sample["elapsed_ns"]["upper95_percent"], 1)
        self.assertAlmostEqual(result["comparisons"]["A_vs_A2"]["elapsed_ns"]["upper95_percent"], 0)

    def test_both_originals_must_agree_and_both_comparisons_must_pass(self):
        rows = blocks()
        for block in rows:
            block["A2"]["metrics"]["ttft_ns"] = 98
            block["C"]["metrics"]["ttft_ns"] = 60
        self.assertEqual(assess(rows)["decision"], "inconclusive")
        for block in rows:
            block["A2"]["metrics"]["ttft_ns"] = 99.5
            block["C"]["metrics"]["ttft_ns"] = 101
        result = assess(rows)
        self.assertEqual(result["decision"], "fail")
        self.assertEqual(result["comparisons"]["C_vs_A"]["ttft_ns"]["decision"], "pass")
        self.assertEqual(result["comparisons"]["C_vs_A2"]["ttft_ns"]["decision"], "fail")

    def test_drift_beats_incomplete_plan_missing_metrics_and_bad_control(self):
        for arm, key, wrong in (("C", "tokens", 4), ("A2", "logits_sha256", "d"*64)):
            rows = blocks(2)
            del rows[0]["A2"]
            rows[1][arm][key][1] = wrong
            rows[1]["A"]["metrics"] = {}
            result = assess(rows)
            self.assertEqual(result["decision"], "fail")
            self.assertFalse(result["same_bits"])
            self.assertIn(key, result["reason"])

    def test_missing_and_reused_controls_and_incomplete_plan_cannot_pass(self):
        for rows, n, seed in (([], 0, 0), (None, 30, 0), (blocks(29), 29, 0), (blocks(29), 30, 0),
                              (blocks(31), 30, 0), (blocks(), True, 0), (blocks(), 30, -1),
                              (blocks(), 30, True), (blocks(1)*30, 30, 0)):
            self.assertEqual(assess(rows, n, seed)["decision"], "inconclusive")
        for k in ("metrics", "tokens", "logits_sha256", "run_id"):
            rows = blocks()
            del rows[3]["A2"][k]
            self.assertEqual(assess(rows)["decision"], "inconclusive")
        rows = blocks()
        del rows[-1]["A2"]
        self.assertEqual(assess(rows)["decision"], "inconclusive")

    def test_missing_or_malformed_counter_is_never_zero_or_an_omitted_endpoint(self):
        for bad in (None, -1, 0, "100", True, float("nan"), float("inf"), 10**400):
            rows = blocks()
            rows[10]["A2"]["metrics"]["peak_gpu_shared_bytes"] = bad
            self.assertEqual(assess(rows)["decision"], "inconclusive")
        rows = blocks()
        del rows[3]["C"]["metrics"]["peak_gpu_shared_bytes"]
        self.assertEqual(assess(rows)["decision"], "inconclusive")
        rows = blocks()
        rows[-1]["A"]["metrics"]["p50_step_ns"] = 300
        self.assertEqual(assess(rows)["decision"], "inconclusive")

    def test_malformed_predictions_are_inconclusive(self):
        for key, values in (("tokens", []), ("tokens", [3]), ("tokens", [True, 5]),
                            ("tokens", [49152, 5]), ("logits_sha256", ["x"*64, "b"*64])):
            rows = blocks()
            rows[-1]["C"][key] = values
            self.assertEqual(assess(rows)["decision"], "inconclusive")

    def test_native_trace_and_prompt_are_checked_when_present(self):
        rows = blocks()
        for block in rows:
            for row in block.values():
                row.update(step_ns=[1000, 100, 200], prompt_ids=[1, 2])
                row["tokens"].append(7)
                row["logits_sha256"].append("c"*64)
                row["metrics"].update(ttft_ns=1000, elapsed_ns=1300, p50_step_ns=150, p95_step_ns=200,
                                      decode_tokens_s=2e9/300)
        self.assertEqual(assess(rows)["decision"], "pass")
        probe = rows[-1]["C"]
        for key in ("ttft_ns", "elapsed_ns", "p50_step_ns", "p95_step_ns", "decode_tokens_s"):
            prev = probe["metrics"][key]
            probe["metrics"][key] += 1
            self.assertEqual(assess(rows)["decision"], "inconclusive", key)
            probe["metrics"][key] = prev
        for key, bad in (("step_ns", [1000, 100, True]), ("prompt_ids", [True, 2]),
                         ("prompt_ids", [1, 3]), ("complete", False)):
            previous = probe.get(key)
            probe[key] = bad
            self.assertEqual(assess(rows)["decision"], "inconclusive", key)
            probe[key] = previous
        del probe["complete"], probe["step_ns"]
        self.assertEqual(assess(rows)["decision"], "inconclusive")

    def test_cli_writes_atomic_report_without_overwriting(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()):
            source, out = Path(tmp)/"trial.json", Path(tmp)/"out.json"
            args = [str(source), "--output", str(out)]
            source.write_text(json.dumps(dict(blocks=[], planned_blocks=30, seed=1)), encoding="utf8")
            self.assertEqual(trial.main(args), 2)
            data = out.read_bytes()
            self.assertEqual(json.loads(data)["decision"], "inconclusive")
            rows = blocks(1)
            rows[0]["C"]["tokens"][0] = 4
            source.write_text(json.dumps(dict(blocks=rows, planned_blocks=30, seed=1)), encoding="utf8")
            self.assertEqual(trial.main(args), 2)
            self.assertEqual(out.read_bytes(), data)
            out.unlink()
            self.assertEqual(trial.main(args), 1)
            self.assertEqual(json.loads(out.read_bytes())["decision"], "fail")
