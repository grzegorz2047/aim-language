"""Positive and negative controls for exact cross-expert representations."""

from hashlib import sha256
import unittest
from unittest.mock import patch

import numpy as np

from tools.qwen4 import probe_shared as probe


class ProbeTests(unittest.TestCase):
    def test_exact_duplicates_and_partial_matches_are_distinct(self):
        rows = [b"aabbcc", b"aaccbb", b"aabbcc"]
        values = probe.coincidence(rows, 2)
        self.assertEqual(values["blocks"], 9)
        self.assertEqual(values["repeated_blocks"], 6)
        self.assertEqual(values["repeated_rows"], 1)
        self.assertEqual(values["vs_base_blocks"], 4)
        self.assertEqual(values["vs_base_bytes"], 8)
        self.assertEqual(values["compared_bytes"], 12)
        self.assertCountEqual([probe.permuted(rows[0], 2)[i:i+2] for i in range(0, 6, 2)],
                              [b"aa", b"bb", b"cc"])
        for bad in ([], [b""], [b"aa"], [b"aabb", b"aab"]):
            with self.assertRaises(ValueError):
                probe.coincidence(bad, 2)

    def test_two_percent_changes_need_real_base_and_correct_alignment(self):
        base = np.random.default_rng(59).integers(0, 256, size=144*4096, dtype=np.uint8)
        changed = base.copy()
        changed[::50] ^= 11
        rows = [base.tobytes(), changed.tobytes()]
        result = probe.describe(rows, 12)
        self.assertEqual(result["best"], "xor")
        self.assertLess(result["corrections_bytes"] * 8, result["shuffled_corrections_bytes"])
        self.assertLess(result["best_bytes"], .6 * result["source_bytes"])
        self.assertGreater(result["best_bytes"], .98 * len(rows[0]))
        self.assertGreater(result["stored_bytes"]["xor"], result["payload_bytes"]["xor"])
        report = probe.summarize([result, result])
        self.assertEqual(report["matrices"], 4)
        self.assertEqual(report["best_bytes"], 2 * result["best_bytes"])
        self.assertGreater(result["random_read_bytes"], result["best_bytes"])
        self.assertLess(report["random_read_bytes"], report["cold_full_group_bytes"])
        self.assertEqual(report["xor_better_than_zstd"], 2)
        self.assertEqual(report["matches"]["vs_base_bytes"],
                         2 * int(np.count_nonzero(base == changed)))

    def test_unrelated_experts_have_no_synthetic_xor_advantage(self):
        rng = np.random.default_rng(2026)
        for typ in (12, 13, 14):
            rows = [rng.bytes(4096 * probe.WIDTH[typ]) for _ in range(2)]
            result = probe.describe(rows, typ)
            self.assertEqual(result["best"], "raw")
            self.assertEqual(result["matches"]["repeated_blocks"], 0)
            self.assertGreater(result["corrections_bytes"], .98 * len(rows[0]))

    def test_corruption_stops_measurement(self):
        with patch.object(probe, "decode_group", return_value=[b""]):
            with self.assertRaisesRegex(ValueError, "Inexact"):
                probe.describe([bytes(4096*144)], 12)
        with self.assertRaises(ValueError):
            probe.describe([bytes(4096*144)], 13)

    def test_ids_are_sorted_and_verified_even_if_reader_returns_bad_data(self):
        record = {"digests": [["t", 3, sha256(b"3").hexdigest()], ["t", 2, sha256(b"2").hexdigest()]]}
        tensor = type("Tensor", (), {"typ": 12})()
        with patch.object(probe, "projection", side_effect=lambda t, i: (i, 1)):
            def read(shard, offset, length):
                return str(offset).encode()
            self.assertEqual(list(probe.group_rows(record, {"t": tensor}, read)),
                             [("t", 12, [2, 3], [b"2", b"3"])])
            with self.assertRaisesRegex(ValueError, "Wrong GGUF"):
                list(probe.group_rows(record, {"t": tensor}, lambda *args: b"0"))
            record["digests"].append(record["digests"][0])
            with self.assertRaisesRegex(ValueError, "Repeated"):
                list(probe.group_rows(record, {"t": tensor}, read))
