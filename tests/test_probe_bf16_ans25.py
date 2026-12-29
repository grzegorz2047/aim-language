"""Small independent AIMON fixtures. No production model or GPU is needed."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.qwen4 import probe_bf16_ans as probe


class TableTrialTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "tiny.aimon"
        self.output = self.path.with_suffix(".json")
        self.table = bytes.fromhex("0000803f00000080") * 256
        original = b"before" + self.table + b"after"
        a = probe.archive
        body = bytearray(a._PREFIX.pack(a._MAGIC, len(original)))
        self.lengths = []
        for raw in (b"before", self.table[:1024], self.table[1024:], b"after"):
            record = a._RECORD.pack(0, len(raw), len(raw)) + raw
            body += record
            self.lengths.append(len(record))
        body += sha256(original).digest()
        self.path.write_bytes(body)
        self.sample = probe._Sample(sha256(body).hexdigest(), sha256(original).hexdigest(),
                                    sha256(self.table).hexdigest(), 6, len(self.table), 2)

    def test_select_whole_records_and_charge_every_byte(self):
        report = probe._trial(self.path, self.sample)
        self.assertEqual(report["baseline_bytes"], sum(self.lengths[1:3]))
        expected = 2 * (len(probe.bf16_ans.encode(self.table[:1024])) + 9)
        self.assertEqual(report["candidate_bytes"], expected)
        self.assertEqual(report["table_sha256"], report["restored_sha256"])
        self.assertTrue(report["exact"])
        self.assertFalse(report["optimization_accepted"])
        self.assertEqual([x["offset"] for x in report["blocks"]], [6, 1030])

    def test_threshold_uses_total_bytes_without_rounding_or_fallback(self):
        for size in (982, 983, 1024):
            with patch.object(probe.bf16_ans, "encode", return_value=bytes(size)), \
                    patch.object(probe.bf16_ans, "decode", return_value=self.table[:1024]):
                report = probe._trial(self.path, self.sample)
            self.assertEqual(report["meets_target"], size == 982)
            self.assertEqual(report["candidate_bytes"], 2*(9+size))

    def test_wrong_range_or_unverified_data_refused(self):
        for key, value in (("offset", 7), ("length", 2047), ("blocks", 1), ("archive_sha256", "0"*64),
                           ("model_sha256", "0"*64), ("table_sha256", "0"*64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe._trial(self.path, replace(self.sample, **{key: value}))
        data = self.path.read_bytes()
        for bad in (data[:-1], data+b"x", data[:32]):
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                probe._trial(self.path, self.sample)

    def test_no_report_on_mismatch_and_no_overwrite(self):
        args = [str(self.path), "--output", str(self.output)]
        with patch.object(probe, "_SMOL", self.sample), redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            with patch.object(probe.bf16_ans, "decode", side_effect=[self.table[:1024], bytes(1024)]):
                self.assertEqual(probe.main(args), 2)
            self.assertFalse(self.output.exists())
            self.assertEqual(probe.main(args), 0)
            first = self.output.read_bytes()
            self.assertTrue(json.loads(first)["exact"])
            self.assertEqual(probe.main(args), 2)
            self.assertEqual(self.output.read_bytes(), first)
