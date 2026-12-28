"""Kontrole zgodności na granicach działań i po optymalizacji ONNX Runtime."""
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import numpy as np
from onnx import TensorProto, helper, numpy_helper

import aim_net_verify as verify


def graph(ops=("Identity",), *, prefix="", shape=(1, 2), dtype=TensorProto.FLOAT, bias=None):
    def info(name):
        return helper.make_tensor_value_info(name, dtype, shape)

    start = current = prefix + "x"
    nodes, weights = [], []
    for i, op in enumerate(ops):
        args = [current]
        if op in ("Add", "Mul"):
            weights.append(numpy_helper.from_array(np.asarray(bias, np.float32), "bias"))
            args.append("bias")
        current = prefix + "out" + str(i)
        nodes.append(helper.make_node(op, args, [current]))
    body = helper.make_graph(nodes, "probe", [info(start)], [info(current)], weights)
    return helper.make_model(body, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])


class CompareTests(unittest.TestCase):
    def test_named_outputs_frozen_models_deterministic_json(self):
        a = graph(("Relu", "Abs"))
        b = graph(("Relu", "Abs"), prefix="aim_")
        original = [m.SerializeToString() for m in (a, b)]
        result = verify.compare(a, b)
        self.assertEqual(original, [m.SerializeToString() for m in (a, b)])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), verify.compare(a, b))
        self.assertTrue(result["exact"])
        self.assertTrue(result["within_tolerance"])
        self.assertFalse(result["constant_reference"])
        self.assertIsNone(result["first_mismatch"])
        self.assertEqual(result["cases"], 16)
        self.assertEqual(result["user_cases"], 0)
        self.assertEqual(result["layers"][0]["candidate"], "aim_out0")
        self.assertEqual(result["final"]["mismatches"], 0)

    def test_wrong_hidden_layer_with_identical_output(self):
        a = graph(("Identity", "Abs"))
        b = graph(("Neg", "Abs"))
        cases = np.array([[[0., -3.]], [[8., 7.]]], np.float32)
        result = verify.compare(a, b, cases)
        self.assertFalse(result["exact"])
        self.assertFalse(result["within_tolerance"])
        self.assertTrue(result["final"]["exact"])
        self.assertFalse(result["layers"][0]["exact"])
        self.assertTrue(result["layers"][1]["exact"])
        self.assertEqual(result["class_mismatches"], 0)
        self.assertEqual(result["user_cases"], len(cases))
        self.assertEqual(result["cases"], 18)
        first = result["first_mismatch"]
        self.assertEqual(first["source"], "user")
        self.assertEqual(first["source_index"], 0)
        self.assertEqual(first["layer"], 0)
        self.assertEqual(first["position"], [0, 0])  # +0.0 i -0.0
        self.assertEqual(first["input_sha256"], sha256(cases[0].tobytes()).hexdigest())

    def test_final_exercised_independently_of_trace(self):
        # Celowo poprawny ślad, odmienny wynik w normalnej sesji.
        original = graph()
        prepared = verify._trace(original)
        with patch.object(verify, "_trace", return_value=prepared):
            result = verify.compare(original, graph(("Neg",)))
        self.assertTrue(result["layers"][0]["exact"])
        self.assertFalse(result["final"]["exact"])
        self.assertEqual(result["first_mismatch"]["stage"], "final")
        self.assertEqual(result["first_mismatch"]["source"], "generated")
        self.assertIsNone(result["first_mismatch"]["layer"])
        self.assertGreater(result["class_mismatches"], 0)

    def test_tolerance_is_separate_and_elementwise(self):
        a = graph(("Add",), bias=[1e9, 0])
        near = graph(("Add",), bias=[1e9, 5e-7])
        bad = graph(("Add",), bias=[1e9, 5e-4])
        result = verify.compare(a, near)
        self.assertFalse(result["exact"])
        self.assertTrue(result["within_tolerance"])
        self.assertEqual(result["first_mismatch"]["position"], [0, 1])
        self.assertFalse(verify.compare(a, bad)["within_tolerance"])

    def test_argmax_ties_first_even_within_tolerance(self):
        result = verify.compare(graph(), graph(("Add",), bias=[0, 5e-7]))
        self.assertTrue(result["classes_checked"])
        self.assertTrue(result["within_tolerance"])
        self.assertGreater(result["class_mismatches"], 0)

    def test_constant_reference_is_inconclusive_even_if_exact(self):
        model = graph(("Mul",), bias=[0, 0])
        result = verify.compare(model, model)
        self.assertTrue(result["exact"])
        self.assertTrue(result["constant_reference"])

    def test_scalar_and_integral_inputs(self):
        for dtype in (TensorProto.FLOAT, TensorProto.INT64, TensorProto.INT8,
                      TensorProto.UINT8, TensorProto.BOOL):
            with self.subTest(dtype=dtype):
                model = graph(shape=(), dtype=dtype)
                result = verify.compare(model, model)
                self.assertTrue(result["exact"])
                self.assertFalse(result["constant_reference"])
                self.assertFalse(result["classes_checked"])

    def test_nonfinite_inputs_and_outputs_rejected(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                cases = np.array([[[1, value]]], np.float32)
                with self.assertRaisesRegex(ValueError, "wejściu"):
                    verify.compare(graph(), graph(), cases)
                bad = graph(("Add",), bias=[0, value])
                with self.assertRaisesRegex(ValueError, "NaN"):
                    verify.compare(bad, bad)

    def test_mismatched_cases_or_networks(self):
        for cases in (np.empty((0, 1, 2), np.float32), np.zeros((2, 1, 2), np.float64),
                      np.zeros((2, 2), np.float32), [[1.0, 2.0]]):
            with self.assertRaisesRegex(ValueError, "tablicę"):
                verify.compare(graph(), graph(), cases)
        for model in (graph(shape=(2, 1)), graph(dtype=TensorProto.INT64),
                      graph(("Identity", "Identity")), graph(shape=(None, 2))):
            with self.assertRaises(ValueError):
                verify.compare(graph(), model)


if __name__ == "__main__":
    unittest.main()
