import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools.qwen4 import probe_subspaces as probe


def layer(i):
    rng = np.random.default_rng(i)
    up = rng.normal(size=(300, 80)).astype("f4")
    return probe.sample(dict(up=up, down=-up.T), i)


class ProbeTests(unittest.TestCase):
    def test_alignment_and_pool(self):
        members = [layer(i) for i in range(7)]
        base = probe.pool(members)
        np.testing.assert_array_equal(base["down"], -base["up"])
        for j in range(128):
            np.testing.assert_array_equal(base["up"][2*j], members[j % 7]["up"][2*(j // 7)])
        with self.assertRaises(ValueError):
            probe.sample(dict(up=base["up"], down=base["down"]), 0)

    def test_same_test_without_leakage(self):
        pairs = list(probe.dense_pairs([layer(i) for i in range(6)]))
        self.assertEqual(len(pairs), 10)
        for i, mode, ids, target, a, b in pairs:
            self.assertEqual(i, target)
            self.assertEqual(abs(ids[0] - target), 1 if mode == "near" else 3)
        first, distant = map(probe.compare, pairs[:2])
        for role, m in first["roles"].items():
            self.assertEqual(m["target_sha256"], distant["roles"][role]["target_sha256"])
            self.assertAlmostEqual(m["base_energy"], m["sweep"]["16"]["base"])
            self.assertEqual(m["test_rows"], 128)
            self.assertTrue(m["storage"]["exact"])
        old = first["roles"]["up"]
        pairs[0][4]["up"][1::2] *= 32
        self.assertEqual(probe.compare(pairs[0])["roles"]["up"], old)
        pairs[0][5]["up"][1::2] *= -1
        changed = probe.compare(pairs[0])["roles"]["up"]
        self.assertEqual(changed["basis_sha256"], old["basis_sha256"])
        self.assertNotEqual(changed["target_sha256"], old["target_sha256"])

    def test_summary_sums_before_threshold(self):
        def row(cost):
            return dict(mode="near", roles={"up": dict(storage=dict(reference_bytes=90,
                        candidate_bytes=cost, basis_bytes=10)), "down": dict(storage=dict(
                        reference_bytes=10, candidate_bytes=10, basis_bytes=2))})
        rows = [row(89), row(91)]
        first = probe.summarize(rows)["near"]
        self.assertEqual(first["basis_bytes"], 24)
        self.assertEqual(first["layers_saving_one_percent"], 1)
        self.assertFalse(first["majority_saves_one_percent"])
        self.assertTrue(probe.summarize(rows + [row(88)])["near"]["majority_saves_one_percent"])

    def test_cli_mismatch_and_unstable_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            bad = Path(tmp) / "wrong.onnx"
            bad.write_bytes(b"invalid model")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                probe.load_dense("smol", bad)
            args = ["smol", str(bad), "--output", str(out), "--gpu"]
            with patch.object(probe, "load_dense", return_value=[layer(i) for i in range(4)]), \
                 patch("tools.qwen4.probe_subspace_gpu.gpu_control", return_value={"exact_verified": False}):
                self.assertEqual(probe.main(args), 1)
                result = json.loads(out.read_text("utf8"))
                self.assertFalse(result["optimization_accepted"])
                self.assertEqual(result["summary"]["near"]["gpu_checked"], 6)
                self.assertEqual(result["summary"]["far"]["gpu_checked"], 0)
                self.assertEqual(probe.main(args), 2)
                self.assertEqual(json.loads(out.read_text("utf8")), result)


if __name__ == "__main__":
    unittest.main()
