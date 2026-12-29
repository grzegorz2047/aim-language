"""Offline PDH sensitivity checks with synthetic process and pilot receipts."""

from contextlib import redirect_stderr
from io import StringIO
import json
import unittest
from unittest.mock import patch

from tests.test_bench_smol_pilot25 import SyntheticPilot
from tools.qwen4 import audit_smol_sampling as audit


def peaks(*values):
    return audit._peaks([dict(bytes=v) for v in values])


class SampleTests(unittest.TestCase):
    def test_offsets_include_unavailable_first_read_and_threshold_is_inclusive(self):
        row = peaks(None, 100, 99, 10, 100, 27)
        self.assertEqual((row["sample_count"], row["valid_samples"]), (6, 5))
        self.assertEqual((row["peak_samples"], row["near_peak_samples"]), (2, 3))
        self.assertIsNone(row["rise_to_first_peak_bytes"])
        self.assertEqual(row["drop_after_first_peak_bytes"], 1)
        self.assertEqual(peaks(0, 80, 100)["rise_to_first_peak_bytes"], 20)
        self.assertIsNone(peaks(0, 80, 100)["drop_after_first_peak_bytes"])
        actual = {(s["stride"], s["offset"]): s["peak_bytes"] for s in row["subsamples"]}
        self.assertEqual(actual, {(2, 0): 100, (2, 1): 100, (3, 0): 10, (3, 1): 100, (3, 2): 99})
        arm = audit._arm([row, peaks(10, 10, 10, 10, 10, 10)])
        self.assertEqual(arm["single_sample_peaks"], 0)
        self.assertEqual(arm["near_peak_samples"], 9)
        first, _, third = arm["subsamples"][2:]
        self.assertEqual(first["median_drop_percent"], 45)
        self.assertEqual(first["below_99_percent"], 1)
        self.assertEqual(third["lower_peaks"], 1)
        self.assertEqual(third["below_99_percent"], 0)

    def test_missing_phase_is_not_a_zero_or_imputed_from_other_slots(self):
        absent = peaks(None, 12, 14)
        zero = peaks(0, 12, 14)
        self.assertIsNone(absent["subsamples"][2]["peak_bytes"])
        self.assertIsNone(absent["subsamples"][2]["drop_percent"])
        self.assertEqual(zero["subsamples"][2]["drop_percent"], 100)
        summary = audit._arm([absent, zero])["subsamples"][2]
        self.assertEqual(summary["missing_processes"], 1)
        self.assertEqual(summary["lower_peaks"], 1)
        self.assertIsNone(summary["median_peak_bytes"])
        self.assertIsNone(summary["median_drop_percent"])
        for values in ((), (None,), (None, 0)):
            with self.assertRaises(ValueError):
                peaks(*values)


class AuditTests(SyntheticPilot):
    def setUp(self):
        super().setUp()
        self.simulate()
        self.output = self.directory.parent / "audit.json"
        self.args = ["--directory", str(self.directory), "--plan-sha256", self.digest,
                     "--output", str(self.output)]

    def test_offline_cli_all_arms_without_mutating_the_trial(self):
        before = {p: p.read_bytes() for p in self.directory.iterdir()}
        with patch.object(audit.pilot, "_child", side_effect=AssertionError("unexpected worker")):
            self.assertEqual(audit.main(self.args), 0)
        self.assertEqual(before, {p: p.read_bytes() for p in self.directory.iterdir()})
        data = json.loads(self.output.read_bytes())
        self.assertTrue(data["complete"])
        self.assertFalse(data["optimization_accepted"])
        self.assertEqual(data["plan_sha256"], self.digest)
        self.assertEqual(data["single_sample_peaks"], 3)
        self.assertEqual(set(data["arms"]), {"A", "A2", "C"})
        for row in data["processes"]:
            stats = data["arms"][row["arm"]]
            self.assertEqual((stats["single_sample_peaks"], stats["single_sample_near_peaks"]), (1, 1))
            self.assertEqual(row["peak_gpu_shared_bytes"], 210)
            self.assertEqual([x["peak_bytes"] for x in row["subsamples"]], [170, 210, 210, 170, 100])
            self.assertEqual([x["lower_peaks"] for x in stats["subsamples"]], [1, 0, 0, 1, 1])
            self.assertEqual(stats["subsamples"][0]["max_observed_drop_bytes"], 40)
        with redirect_stderr(StringIO()):
            self.assertEqual(audit.main(self.args), 2)
        self.assertEqual(json.loads(self.output.read_bytes()), data)

    def test_raw_digest_recheck_also_rejects_json_equivalent_changes(self):
        reviewed = audit.pilot.review(self.directory, self.digest)
        with patch.object(audit.pilot, "review", return_value=reviewed):
            for name in ("plan.json", "001.record.json", "001.json"):
                path = self.directory / name
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Digest changed"):
                    audit.audit(self.directory, self.digest)
                path.write_bytes(original)

    def test_review_failure_cannot_be_bypassed_using_existing_result_json(self):
        self.assertTrue((self.directory / "result.json").exists())
        with self.assertRaisesRegex(ValueError, "review failed"):
            audit.audit(self.directory, "0"*64)
        (self.directory / "001.record.json").write_bytes(b"{}")
        with redirect_stderr(StringIO()):
            self.assertEqual(audit.main(self.args), 2)
        self.assertFalse(self.output.exists())
