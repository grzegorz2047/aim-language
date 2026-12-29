"""Descriptive analysis never counts the warmup or issues a verdict."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.qwen4 import summarize_smol_series as summary


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.result = dict(phase="memory", complete=True, same_bits=True, length=32,
                           plan_sha256="b"*64, record_sha256=list(range(72)), smoke=False)
        self.receipts = []
        for i in range(72):
            arm = ("A", "A2", "C")[i % 3]
            c = arm == "C"
            runs = [dict(metrics=dict(ttft_ns=(5 if c else 10) if j==0 else t,
                                      elapsed_ns=2*t, decode_tokens_s=97 if c else 100,
                                      p50_step_ns=t, p95_step_ns=t+1))
                    for j, t in enumerate([99, 999, 2, 4, 8, 16, 32])]
            self.receipts.append((dict(runs=runs), dict(arm=arm), i))
        self.enterContext(patch.object(summary.series, "_read_plan", return_value={}))
        self.enterContext(patch.object(summary.series.pilot, "_records", return_value=self.receipts))

    def capture(self):
        raw = json.dumps(self.result).encode("utf-8")
        (self.root/"result.json").write_bytes(raw)
        with patch.object(summary.series, "review", return_value=self.result):
            return summary.summarize(self.root, sha256(raw).hexdigest())

    def test_only_checked_processes_and_descriptive_direction(self):
        r = self.capture()
        self.assertTrue(r["diagnostic_only"] and r["sampled_during_inference"])
        self.assertFalse(r["optimization_accepted"])
        self.assertEqual(r["decision"], "inconclusive")
        m = r["metrics"]
        self.assertEqual(len(m), 7)
        self.assertAlmostEqual(m["ttft_ns"]["geometric_means"]["C"], 8)
        self.assertAlmostEqual(m["p95_step_ns"]["geometric_means"]["C"], 9)
        for key, pct, worse in (("startup_ns", -50, 0), ("decode_tokens_s", -3, 24)):
            pair = m[key]["comparisons"]["C_vs_A2"]
            self.assertAlmostEqual(pair["change_percent"], pct)
            self.assertEqual(pair["triplets_worse_by_over_one_percent"], worse)
            self.assertEqual(len(pair["pack_changes_percent"]), 4)
            for value in pair["pack_changes_percent"]:
                self.assertAlmostEqual(value, pct)

    def test_rejects_smoke_timing_incomplete_wrong_digest_and_changed_receipts(self):
        for key, bad in (("phase", "timing"), ("complete", False), ("smoke", True), ("same_bits", False)):
            with self.subTest(key=key), patch.dict(self.result, {key: bad}), self.assertRaises(ValueError):
                self.capture()
        with self.assertRaisesRegex(ValueError, "digest"):
            summary.summarize(self.root, "0"*64)
        self.receipts.reverse()
        with self.assertRaisesRegex(ValueError, "receipts"):
            self.capture()
