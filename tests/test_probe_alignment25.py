"""Small offline checks for the expert alignment experiment."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_shared_gpu25 import source, tiny_projection
from tools.qwen4 import probe_alignment as probe


def fixture():
    rng = np.random.default_rng(2026)
    hidden, width = 8, 512
    arrays = dict(gate=rng.standard_normal((hidden, width), dtype="f4"),
                  up=rng.standard_normal((hidden, width), dtype="f4"),
                  down=rng.standard_normal((width, hidden), dtype="f4"))
    rows = {k: [] for k in arrays}
    for _ in range(8):
        order = rng.permutation(hidden)
        for k, a in arrays.items():
            rows[k].append((a[:, order] if k == "down" else a[order]).tobytes())
    parts = {k: dict(shape=a.shape, typ=12) for k, a in arrays.items()}
    return rows, parts, [17, 3, 5, 6, 8, 11, 12, 4]


def unpack(data, part):
    return np.frombuffer(data, np.float32).reshape(part["shape"])


class AlignmentProbe(unittest.TestCase):
    def setUp(self):
        for stub in (patch.object(probe.expert, "ggml_matrix", side_effect=lambda _, d, p: unpack(d, p)),
                     patch.object(probe.expert, "dequantize", side_effect=unpack)):
            stub.start()
            self.addCleanup(stub.stop)

    def test_equal_block_splits_and_no_coordinate_overlap(self):
        for width, n in [(24, 1), (12, 3), (2048, 256), (2048, 1024)]:
            indices = probe.split_order(width, n)
            np.testing.assert_array_equal(np.sort(indices), np.arange(width))
            self.assertTrue(((indices[::2] // n) % 2 == 0).all())
            self.assertTrue(((indices[1::2] // n) % 2 == 1).all())
        for size in (0, 3, 8):
            with self.assertRaises(ValueError):
                probe.split_order(8, size)

    def test_pure_permutation_roundtrip_and_storage_cost(self):
        data = fixture()
        measured = []
        def check(original, restored, order, signs):
            measured.append(order)
            for role in original:
                self.assertEqual(original[role].tobytes(), restored[role].tobytes())
            return {}
        with patch.object(probe, "source", return_value=data):
            layer = probe.layer_report(None, 0, None, check)
        self.assertEqual(len(measured), 1)
        self.assertEqual(layer["base"], 17)
        self.assertEqual(layer["pairs"][0]["expert"], 3)
        self.assertIn("cross_checks", layer["pairs"][0])
        self.assertNotIn("cross_checks", layer["pairs"][1])
        self.assertIn("gpu", layer["pairs"][0])
        self.assertNotIn("gpu", layer["pairs"][1])
        for pair in layer["pairs"]:
            for name in ("primary", "blocked"):
                self.assertEqual(pair[name]["exact"]["all"], 8)
                self.assertAlmostEqual(pair[name]["test"]["mean"], 1.)
            self.assertEqual(pair["corrections"]["up"]["changed_rows"], 0)
        s = probe.summary([layer])
        self.assertEqual(s["primary"]["neurons"], 56)
        self.assertLess(s["delta_bytes"], s["group_bytes"])
        self.assertLess(s["delta_bytes"], s["identity_bytes"])
        self.assertEqual(s["map_bytes"], 2 * 7 * 8)
        self.assertEqual(s["delta_bytes"], sum(layer["base_and_down"].values()) + sum(
            c["total_bytes"] for p in layer["pairs"] for c in p["corrections"].values()))

    def test_neuron_selection_uses_train_only(self):
        def fake_align(base, target):
            n = fake_align.i
            fake_align.i += 1
            return None, None, {"top": dict(train=-abs(n-2), test=n, target=0, base=0)}
        fake_align.i = 0
        with (patch.object(probe, "source", return_value=fixture()),
              patch.object(probe, "align", side_effect=fake_align),
              patch("tools.qwen4.probe_neuron_gpu.neuron_control", return_value={}) as gpu):
            layer = probe.neuron_report(None, 0, None, 0, Path("."))
        self.assertEqual(gpu.call_count, 1)
        self.assertEqual(layer["expert"], 6)
        self.assertEqual(layer["top"]["test"], 2)

    def test_verify_every_routed_expert(self):
        trace = source()
        with patch.object(probe, "projection", tiny_projection):
            rows, _, ids = probe.source(trace, 0)
            self.assertEqual(len(rows["gate"]), 8)
            trace.digests["blk.0.ffn_gate_exps.weight", ids[-1]] = "0"*64
            with self.assertRaisesRegex(ValueError, "Original bytes"):
                probe.source(trace, 0)

    def test_interrupted_run_retains_completed_layers(self):
        with (TemporaryDirectory() as tmp, redirect_stderr(StringIO()), redirect_stdout(StringIO()),
              patch.object(probe, "_inputs", return_value=(None, None)),
              patch.object(probe, "layer_report", side_effect=[{"layer": 2}, ValueError("Bad bits")])):
            path = Path(tmp) / "report.json"
            code = probe.main([str(Path(tmp)/"source"), "--layers", "2", "7", "--output", str(path)])
            result = json.loads(path.read_bytes())
        self.assertEqual(code, 2)
        self.assertFalse(result["complete"])
        self.assertEqual(result["layers"], [{"layer": 2}])
        self.assertFalse(result["optimization_accepted"])
        self.assertNotIn("summary", result)

    def test_deny_ambiguous_measurements(self):
        for options in (["--gpu", "--workers", "2"], ["--layers", "2", "2"],
                        ["--neurons", "--gpu"], ["--layers", "40"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                probe.main(["source", "--output", "report.json", *options])
