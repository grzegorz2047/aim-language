"""Inspect tiny in-memory MatMul controls without creating a runtime session."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import onnx

from tools.qwen4 import probe_down_order as probe


class DownOrder(unittest.TestCase):
    def setUp(self):
        self.perm = np.array([3, 5, 0, 4, 1, 2], "i4")
        self.w = np.arange(30, dtype="f4").reshape(6, 5).T / 31
        self.seen = []

    def evaluate(self, blob, feeds, device, directory, *, output_shape):
        self.assertEqual((device, directory, output_shape), (2, "profiles", (5, 1)))
        graph = onnx.ModelProto.FromString(blob).graph
        node, = graph.node
        self.assertEqual((node.op_type, list(node.input)), ("MatMul", ["w", "x"]))
        weight, = graph.initializer
        w = onnx.numpy_helper.to_array(weight)
        self.assertEqual(w.dtype, np.float32)
        self.assertEqual([port.name for port in graph.input], ["x"])
        h = np.stack([feed["x"] for feed in feeds])
        self.assertEqual(h.shape, (8, 6, 1))
        self.seen.append((w, h[:, :, 0]))
        return np.stack([w @ x for x in h]), ["synthetic"]

    def test_only_coordinates_of_the_reduction_are_permuted(self):
        with patch.object(probe.dml, "evaluate_graph", self.evaluate):
            report = probe.down_control({"down": self.w}, self.perm, 2, "profiles")
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(len(self.seen), 10)
        self.assertTrue(report["integer_exact"] and report["reference_stable"])
        self.assertFalse(report["optimization_accepted"])
        self.assertEqual(report["shape"], [5, 6])
        self.assertEqual(report["samples"], 8)
        np.testing.assert_array_equal(self.seen[0][0], self.w)
        expected = [np.arange(6), np.arange(6), np.argsort(self.perm), np.arange(6)[::-1],
                    np.random.default_rng(probe.expert.SEED).permutation(6)]
        for start, key in ((0, "real"), (5, "integer")):
            w, x = self.seen[start]
            group = report[key]
            self.assertEqual(list(group), ["original", "identity", "aligned", "reversed", "random"])
            self.assertEqual(group["original"], group["identity"])
            for i, (row, order) in enumerate(zip(group.values(), expected, strict=True)):
                a, h = self.seen[start + i]
                np.testing.assert_array_equal(a, w[:, order])
                np.testing.assert_array_equal(h, x[:, order])
                self.assertEqual(row["compared"], 40)
                self.assertEqual(row["kernels"], ["synthetic"])
                if key == "integer":
                    self.assertEqual((row["different"], row["vs_int32"]), (0, 0))
                    for values in (a, h):
                        self.assertTrue(np.all(abs(values) <= 8))
                        np.testing.assert_array_equal(values, values.astype("i4"))
                else:
                    self.assertLess(row["vs_fp64"]["max_abs"], 1e-6)

    def test_independent_repeat_and_int32_can_detect_different_failures(self):
        def faulty(*args, **kwargs):
            y, kernels = self.evaluate(*args, **kwargs)
            if len(self.seen) == 2 or len(self.seen) > 5:
                y[0, 0, 0] += 1
            return y, kernels

        with patch.object(probe.dml, "evaluate_graph", faulty):
            report = probe.down_control({"down": self.w}, self.perm, 2, "profiles")
        self.assertFalse(report["reference_stable"])
        self.assertFalse(report["integer_exact"])
        self.assertEqual(report["real"]["identity"]["different"], 1)
        for row in report["integer"].values():
            self.assertEqual(row["different"], 0)
            self.assertEqual(row["vs_int32"], 1)

    def test_bad_shape_permutation_and_nonfinite_data_do_not_run(self):
        invalid = [self.perm[:-1], np.zeros(6, "i4"), self.perm + 1,
                   self.perm.astype("f4"), self.perm[:, None]]
        with patch.object(probe.dml, "evaluate_graph") as session:
            for perm in invalid:
                with self.assertRaises(ValueError):
                    probe.down_control({"down": self.w}, perm, 2, "profiles")
            for bad in (None, self.w[:, 0], self.w.astype("f8"), np.full_like(self.w, np.inf),
                        np.zeros((1, (1 << 18) + 1), "f4")):
                with self.assertRaises(ValueError):
                    probe.down_control({"down": bad}, self.perm, 2, "profiles")
            session.assert_not_called()
