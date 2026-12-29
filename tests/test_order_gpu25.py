"""Synthetic controls for target neuron order. No GPU or model weights."""

from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import onnx

from tools.qwen4 import probe_order_gpu as probe


class OrderTests(unittest.TestCase):
    def setUp(self):
        a = np.arange(12, dtype="f4").reshape(3, 4)
        self.original = dict(gate=a, up=a + 10, down=(a + 20).T.copy())
        self.restored = {k: v.copy() for k, v in self.original.items()}
        self.perm = np.array([2, 0, 1], "u2")
        self.signs = np.array([-1, 1, -1], "i1")
        self.directory = Path(".")

    def invoke(self):
        return probe.compare_order(self.original, self.restored, self.perm, self.signs, 3, self.directory)

    def test_graphs_use_inverse_indices_and_signs_in_target_coordinates(self):
        ref = np.zeros((16, 4, 1), "f4")
        plain, signed = ref.copy(), ref.copy()
        plain[7, 0, 0] = signed[7, 0, 0] = -.125
        signed[3, 1, 0] = -0.
        digest = sha256(ref).hexdigest()
        stats = dict(status="inconclusive", different=0, candidate_sha256=digest, reference_sha256=digest)
        outputs = [(ref, ["embedded"]), (plain, ["plain"]), (signed, ["signed"])]
        with (patch.object(probe.bound, "compare", return_value=stats) as compare,
              patch.object(probe.bound, "profile", side_effect=outputs) as profile):
            result = self.invoke()
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["restored_exact"] and result["reference_stable"])
        self.assertFalse(result["optimization_accepted"])
        self.assertEqual((result["moved"], result["negative_signs"]), (3, 2))
        self.assertEqual(result["permutation_only"]["different"], 1)
        self.assertEqual(result["reordered"]["different"], 2)
        self.assertEqual(result["reordered"]["different_vs_permutation_only"], 1)
        self.assertEqual(result["reordered"]["max_abs"], .125)
        self.assertFalse(result["reordered"]["matches_original"])
        configs, samples, directory = compare.call_args.args
        self.assertEqual(samples.shape, (16, 4, 1))
        self.assertEqual(samples.dtype, np.float32)
        self.assertTrue(np.any(samples))
        self.assertEqual(directory, self.directory)
        self.assertIsNone(configs[0][1])
        self.assertEqual(configs[1][2], 3)
        external = onnx.ModelProto.FromString(configs[1][0]).graph
        self.assertTrue(all(t.data_location == onnx.TensorProto.EXTERNAL for t in external.initializer))
        self.assertEqual([p.name for p in external.input], ["x"])
        for role, original in self.original.items():
            np.testing.assert_array_equal(configs[1][1][role], original)

        self.assertEqual(profile.call_count, 3)
        self.assertEqual(profile.call_args_list[0].args[0][0], configs[0][0])
        for i, call in enumerate(profile.call_args_list):
            (blob, constants, device), inputs, folder = call.args
            self.assertEqual((constants, device, folder), (None, 3, directory))
            self.assertIs(inputs, samples)
            graph = onnx.ModelProto.FromString(blob).graph
            found = {t.name: onnx.numpy_helper.to_array(t) for t in graph.initializer}
            for role, original in self.original.items():
                target = original.T if role == "down" else original
                expected = target.copy()
                if i:
                    for j, slot in enumerate(self.perm):
                        sign = self.signs[j] if i == 2 and role != "gate" else 1
                        expected[slot] = target[j] * sign
                matrix = expected.T if role == "down" else expected
                np.testing.assert_array_equal(found[role].view("u4"), matrix.view("u4"))
                np.testing.assert_array_equal(self.restored[role], original)

    def test_one_changed_weight_bit_rejects_all_gpu_work(self):
        with patch.object(probe.bound, "compare") as compare, patch.object(probe.bound, "profile") as profile:
            for role in self.restored:
                w = self.restored[role].view("u4")
                w[0, 0] ^= 0x80000000  # Includes +0 to -0 in gate.
                with self.subTest(role=role), self.assertRaisesRegex(ValueError, role):
                    self.invoke()
                w[0, 0] ^= 0x80000000
            compare.assert_not_called()
            profile.assert_not_called()

    def test_bad_geometry_permutation_or_sign_never_reaches_directml(self):
        with patch.object(probe.bound, "compare") as compare:
            for perm, signs in [([1, 1, 0], [1]*3), ([2, -1, 0], [1]*3), ([3, 0, 1], [1]*3),
                                ([2., 0., 1.], [1]*3), ([1, 0], [1, 1]), ([1, 2, 0], [1, 0, 1]),
                                ([1, 2, 0], [1, 1, np.nan]), ([1, 2, 0], [[1], [1], [1]])]:
                self.perm, self.signs = perm, signs
                with self.subTest(perm=perm, signs=signs), self.assertRaises(ValueError):
                    self.invoke()
            self.perm, self.signs = range(3), [1]*3
            self.original["down"] = self.original["down"].T
            with self.assertRaises(ValueError):
                self.invoke()
            compare.assert_not_called()

    def test_unstable_reference_prevents_a_conclusion_about_order(self):
        repeated = np.zeros((16, 4, 1), "f4")
        stats = dict(status="no_warm_regression", different=0,
                     reference_sha256="0"*64, candidate_sha256="0"*64)
        with (patch.object(probe.bound, "compare", return_value=stats),
              patch.object(probe.bound, "profile", return_value=(repeated, ["kernel"]))):
            result = self.invoke()
        self.assertFalse(result["reference_stable"])
        self.assertFalse(result["restored_exact"])
        for key in ("permutation_only", "reordered"):
            self.assertIsNone(result[key]["matches_original"])
            self.assertEqual(result[key]["reference_sha256"], sha256(repeated).hexdigest())

    def test_negative_signs_cannot_hide_a_late_ram_failure(self):
        ref = np.zeros((16, 4, 1), "f4")
        digest = sha256(ref).hexdigest()
        stats = dict(status="unstable", first_failure=dict(session=1), different=0,
                     reference_sha256=digest, candidate_sha256=digest)
        with (patch.object(probe.bound, "compare", return_value=stats),
              patch.object(probe.bound, "profile", return_value=(ref, ["kernel"]))):
            result = self.invoke()
        self.assertTrue(result["reference_stable"])
        self.assertFalse(result["restored_exact"])
        self.assertTrue(result["reordered"]["matches_original"])
