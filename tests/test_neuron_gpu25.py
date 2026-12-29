"""Synthetic graph inspections and pooled metrics. No GPU or model."""

from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import onnx

from tools.qwen4 import probe_neuron_gpu as probe


def matrices():
    return dict(gate=np.full((3, 2048), np.nan, "f4"), up=np.full((3, 2048), np.nan, "f4"),
                down=np.full((2048, 3), np.nan, "f4"))


class NeuronTests(unittest.TestCase):
    def setUp(self):
        self.base, self.target = matrices(), matrices()
        self.top = {"base": np.int64(2), "target": 1}
        # Only selected odd coordinates have finite values. Matched has the
        # opposite signs on both up/down. Control flips only down.
        for weights, i, up, down in ((self.target, 1, 1, 1), (self.base, 2, -1, -1),
                                      (self.base, 0, 1, -1)):
            weights["gate"][i, 1::2] = .125
            weights["up"][i, 1::2] = .25 * up
            weights["down"][1::2, i] = np.linspace(.1, .2, 1024) * down

    def invoke(self):
        return probe.neuron_control(self.base, self.target, self.top, 3, Path("."))

    def test_selected_neuron_and_wrapped_control_embedded_without_sign_changes(self):
        outputs = []
        expected = [(self.target, 1), (self.base, 2), (self.base, 0)]
        x = np.random.default_rng(probe.expert.SEED).uniform(-.25, .25, (256, 1024)).astype("f4").T.copy()

        def profile(config, samples, directory):
            blob, constants, device = config
            self.assertEqual((constants, device, directory), (None, 3, Path(".")))
            self.assertEqual(samples.shape, (1, 1024, 256))
            np.testing.assert_array_equal(samples[0], x)
            graph = onnx.ModelProto.FromString(blob).graph
            self.assertEqual([p.name for p in graph.input], ["x"])
            for p in (*graph.input, *graph.output):
                self.assertEqual([d.dim_value for d in p.type.tensor_type.shape.dim], [1024, 256])
            self.assertEqual([n.op_type for n in graph.node], ["MatMul", "MatMul", "Sigmoid", "Mul", "Mul", "MatMul"])
            w = {t.name: onnx.numpy_helper.to_array(t) for t in graph.initializer}
            original, i = expected[len(outputs)]
            for key in ("gate", "up"):
                np.testing.assert_array_equal(w[key], original[key][i:i+1, 1::2])
            np.testing.assert_array_equal(w["down"], original["down"][1::2, i:i+1])
            gate = w["gate"] @ x
            h = (gate / (1 + np.exp(-gate))) * (w["up"] @ x)
            out = (w["down"] @ h)[None]
            outputs.append(out)
            return out, ["embedded"]

        with patch.object(probe.bound, "profile", profile):
            report = self.invoke()
        json.dumps(report, allow_nan=False)
        self.assertFalse(report["optimization_accepted"])
        self.assertEqual(report["inputs_sha256"], sha256(x).hexdigest())
        self.assertEqual(report["control"]["index"], 0)
        self.assertEqual(report["matched"]["index"], 2)
        for key, out in zip(("target", "matched", "control"), outputs, strict=True):
            self.assertEqual(report[key]["sha256"], sha256(out).hexdigest())
        self.assertEqual(report["matched"]["compared"], 256 * 1024)
        self.assertEqual(report["matched"]["different"], 0)
        self.assertAlmostEqual(report["matched"]["cosine"], 1.)
        self.assertAlmostEqual(report["control"]["cosine"], -1.)
        self.assertAlmostEqual(report["control"]["relative_l2"], 2.)
        self.assertEqual(report["control"]["different_bits"], 256 * 1024)

    def test_metrics_pool_across_samples_and_preserve_signed_zero(self):
        target = np.array([[3., 0.], [0., 4.]], "f4")
        candidate = np.array([[0., -0.], [0., 4.]], "f4")
        row = probe._metrics(target, candidate)
        self.assertAlmostEqual(row["cosine"], .8)
        self.assertAlmostEqual(row["relative_l2"], .6)
        self.assertEqual(row["different"], 2)
        self.assertEqual(row["different_bits"], 3)  # two bits in 3.0f plus one sign bit
        zero = np.zeros_like(target)
        self.assertIsNone(probe._metrics(zero, target)["relative_l2"])
        self.assertIsNone(probe._metrics(target, zero)["cosine"])
        self.assertEqual(probe._metrics(target, zero)["relative_l2"], 1.)

    def test_invalid_selection_or_input_stops_before_gpu(self):
        with patch.object(probe.bound, "profile") as profile:
            for index in (-1, 3, 1.0, False, 1):  # unselected neuron 1 contains NaNs
                self.top["base"] = index
                with self.subTest(index=index), self.assertRaises(ValueError):
                    self.invoke()
            self.top["base"] = 2
            self.target["gate"] = self.target["gate"][:, :1024]
            with self.assertRaises(ValueError):
                self.invoke()
            profile.assert_not_called()

    def test_rejects_bad_profile_data(self):
        for out in (np.zeros((1, 256, 1024), "f4"), np.zeros((1, 1024, 256), "f8"),
                    np.full((1, 1024, 256), np.inf, "f4")):
            with patch.object(probe.bound, "profile", return_value=(out, [])), self.assertRaises(ValueError):
                self.invoke()
