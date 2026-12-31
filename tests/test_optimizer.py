from pathlib import Path
import unittest

import numpy as np
from safetensors.numpy import load, save

from aim_lang.core.compiler import compile_source
from aim_lang.core.optimizer import optimize
from aim_lang.core.runtime import infer


CONTROL = ("W", "b", "V")


def synthetic(count):
    return {
        "h0": np.ones(1, np.float32),
        "W": np.zeros((10, count), np.float32),
        "b": np.zeros(count, np.float32),
        "V": np.zeros((count, 12), np.float32),
    }


def traced(weights, data):
    trace = []
    def record(step, cursor, h, byte, advance, halt):
        trace.append((step, cursor, h.tobytes(), byte, advance, halt))

    return infer(weights, data, trace=record), trace


class OptimizerTests(unittest.TestCase):
    def compact(self, weights):
        original = {key: value.copy() for key, value in weights.items()}
        packed = optimize(weights)
        again = optimize(packed)
        self.assertEqual(packed.keys(), original.keys())
        self.assertEqual(again.keys(), packed.keys())
        for key in original:
            np.testing.assert_array_equal(weights[key], original[key], strict=True)
            np.testing.assert_array_equal(again[key], packed[key], strict=True)
            if key not in CONTROL:
                np.testing.assert_array_equal(packed[key], original[key], strict=True)
        return packed

    def check_program(self, source, data, expected, base_dir="."):
        weights = compile_source(source, base_dir=base_dir)
        packed = self.compact(weights)
        blob = save(packed)
        self.assertLess(len(blob), len(save(weights)))
        restored = load(blob)
        for key in CONTROL:
            restored[key] = restored[key].astype(np.float32)
        baseline = traced(weights, data)
        self.assertEqual(baseline[0], expected)
        self.assertEqual(traced(restored, data), baseline)
        return weights, packed

    def test_dead_units_duplicates_and_positive_constant(self):
        weights = synthetic(7)
        weights["W"][0] = [1, 0, 1, 0, 0, 1, 1]
        weights["b"][:] = [0, 0, 0, -1, 2, 1, 2]
        weights["V"][:, 0] = [100, 2, 100, 3, 5, 6, 0]
        packed = self.compact(weights)
        np.testing.assert_array_equal(packed["W"][0], [1, 0, 1])
        np.testing.assert_array_equal(packed["b"], [0, 2, 1])
        np.testing.assert_array_equal(packed["V"][:, 0], [200, 5, 6])
        self.assertEqual(packed["V"].dtype, np.int16)

    def test_cancellation_keeps_a_nonempty_layer(self):
        weights = synthetic(2)
        weights["W"][0] = 1
        weights["V"][:, 0] = [1, -1]
        packed = self.compact(weights)
        self.assertEqual(packed["W"].shape, (10, 1))
        self.assertEqual(packed["b"].shape, (1,))
        self.assertEqual(packed["V"].shape, (1, 12))
        self.assertFalse(packed["V"].any())

    def test_exact_packing_boundaries_per_tensor(self):
        weights = synthetic(2)
        weights["W"][0] = [-128, 127]
        weights["b"][:] = [-32768, 32767]
        for row in ((-32769, 32768), (0.25, -0.5)):
            weights["V"][:, 0] = row
            packed = self.compact(weights)
            for key, dtype in zip(CONTROL, (np.int8, np.int16, np.float32), strict=True):
                self.assertEqual(packed[key].dtype, dtype)
                np.testing.assert_array_equal(packed[key].astype(np.float32), weights[key])

    def test_unsafe_duplicate_sums_are_not_reassociated(self):
        weights = synthetic(2)
        weights["W"][0] = 1
        for row in ((0.1, 0.2), (2**24, 1)):
            weights["V"][:, 0] = row
            packed = self.compact(weights)
            np.testing.assert_array_equal(packed["V"], weights["V"])

    def test_large_manual_bias_is_not_reassociated(self):
        weights = synthetic(3)
        weights["b"][:] = [2**24, 1, 2**24]
        weights["V"][:, 1] = [1, 1, -1]
        weights["V"][1, [9, 11]] = 1
        packed = self.compact(weights)
        self.assertEqual(infer(packed), infer(weights))

    def test_real_gate_merge_reduces_size_without_changing_trace(self):
        weights, packed = self.check_program("""
            let on = true
            for b in input { on = !on if on { print b } }
        """, bytes(range(32)), bytes(range(1, 32, 2)))
        self.assertLess(packed["b"].size, weights["b"].size)
        self.assertTrue(all(packed[key].dtype == np.int8 for key in CONTROL))
        self.assertLess(sum(a.nbytes for a in packed.values()) * 3,
                        sum(a.nbytes for a in weights.values()))

    def test_large_loop_limits_and_array_operations(self):
        for limit, dtype in ((256, np.int16), (65535, np.float32)):
            source = f"""
                let a: [u8; 2] = [255, 7]
                let i: u8 = 0
                while i < 2 limit {limit} {{
                    a[i] = wrap(a[i] + 1)
                    print a[i]
                    i = wrap(i + 1)
                }}
            """
            with self.subTest(limit=limit):
                _, packed = self.check_program(source, b"", b"08")
                self.assertEqual(packed["W"].dtype, dtype)
                self.assertEqual(packed["b"].dtype, dtype)
                self.assertEqual(packed["V"].dtype, np.int8)

    def test_classifier_parameters_and_ensemble_routing_are_unchanged(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        self.check_program("""
            model neural from "models/color.onnx"
            model linear from "models/color_alt.safetensors"
            ensemble colors = [neural, linear]
            let (id, score) = colors(255, 0, 0)
            print id
        """, b"", b"2", examples)
