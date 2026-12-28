"""Kontrole zgodności na granicach działań i po optymalizacji ONNX Runtime."""
from copy import deepcopy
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


class StructureTests(unittest.TestCase):
    def test_change_names_and_storage_without_changing_program(self):
        a = graph(("Gemm",))
        a.graph.node[0].input.extend(["kernel", "bias"])
        a.graph.node[0].attribute.extend([
            helper.make_attribute("transB", 1), helper.make_attribute("alpha", -0.0),
        ])
        a.graph.initializer.extend([
            helper.make_tensor("kernel", TensorProto.FLOAT, [2, 2], [1, 0, 0, 1]),
            helper.make_tensor("bias", TensorProto.FLOAT, [2], [0, 1]),
            helper.make_tensor("unused", TensorProto.FLOAT, [1], [1]),
        ])
        b = graph(("Gemm",), prefix="renamed_")
        b.graph.node[0].input.extend(["w", "b"])
        b.graph.node[0].attribute.extend(reversed(a.graph.node[0].attribute))
        b.graph.initializer.extend([
            numpy_helper.from_array(np.array([0, 1], np.float32), "b"),
            numpy_helper.from_array(np.eye(2, dtype=np.float32), "w"),
        ])
        saved = [m.SerializeToString() for m in (a, b)]
        result = verify.structure(a, b)
        self.assertEqual(result, {"exact": True, "first_mismatch": None, "layers": [True]})
        self.assertEqual(saved, [m.SerializeToString() for m in (a, b)])
        b.graph.node[0].attribute[0].f = 0.0
        self.assertEqual(verify.structure(a, b)["first_mismatch"]["reason"], "attributes")

    def test_constant_name_ignored_but_all_value_bits_checked(self):
        a = graph(("Add",), bias=[0, 1])
        a.graph.node.insert(0, helper.make_node("Constant", [], ["bias"],
                                                value=a.graph.initializer[0]))
        a.graph.ClearField("initializer")
        b = deepcopy(a)
        value = b.graph.node[0].attribute[0].t
        value.name = "renamed"
        self.assertTrue(verify.structure(a, b)["exact"])
        value.raw_data = np.array([-0., 1], dtype=np.float32).tobytes()
        self.assertEqual(verify.structure(a, b)["layers"], [False, True])

    def test_sharing_weights_and_order_of_arguments(self):
        a = graph(("Add", "Identity"), bias=[1, 0])
        a.graph.node[1].op_type = "Mul"
        a.graph.node[1].input.append("bias")
        b = deepcopy(a)
        b.graph.initializer[0].raw_data = np.array([1, -0.], dtype=np.float32).tobytes()
        self.assertEqual(verify.structure(a, b)["layers"], [False, False])
        b = deepcopy(a)
        b.graph.initializer.append(a.graph.initializer[0])
        b.graph.initializer[1].name = "copy"
        b.graph.node[1].input[1] = "copy"
        for left, right in ((a, b), (b, a)):
            result = verify.structure(left, right)
            self.assertFalse(result["exact"])
            self.assertEqual(result["layers"], [True, False])
            self.assertEqual(result["first_mismatch"]["layer"], 1)
        b = deepcopy(a)
        b.graph.node[0].input[:] = ["bias", "x"]
        self.assertEqual(verify.structure(a, b)["first_mismatch"]["reason"], "connections")

    def test_shape_and_type_of_weights_with_identical_bytes(self):
        a = graph(("Add",), bias=[1, 0])
        for kind in ("shape", "dtype"):
            b = deepcopy(a)
            weight = b.graph.initializer[0]
            if kind == "shape":
                weight.dims[:] = [1, 2]
            else:
                weight.data_type = TensorProto.INT32
            self.assertEqual(verify.structure(a, b)["first_mismatch"]["reason"], "weights")

    def test_versions_ports_and_operations(self):
        a = graph()
        for field in ("ir", "opset", "input", "output"):
            b = deepcopy(a)
            if field == "ir":
                b.ir_version += 1
            elif field == "opset":
                b.opset_import[0].version += 1
            else:
                getattr(b.graph, field)[0].type.tensor_type.elem_type = TensorProto.INT32
            self.assertFalse(verify.structure(a, b)["exact"], field)
        self.assertEqual(verify.structure(a, graph(("Neg",)))["layers"], [False])
        self.assertEqual(verify.structure(a, graph(("Identity", "Relu")))["layers"], [True, False])


class CompareTests(unittest.TestCase):
    def test_domain_alias_normalized_only_in_structural_check_and_trace(self):
        a = graph(("Relu",))
        b = deepcopy(a)
        a.opset_import[0].domain = a.graph.node[0].domain = "ai.onnx"
        original = a.SerializeToString()
        self.assertTrue(verify.structure(a, b)["exact"])
        self.assertTrue(verify.compare(a, b)["exact"])
        self.assertEqual(a.SerializeToString(), original)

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

    def test_checked_classes_with_no_mismatches_report_zero(self):
        cases = np.array([[[1, 2]], [[3, 0]]], np.float32)
        result = verify.compare(graph(), graph(("Mul",), bias=[2, 2]), cases, auto=False)
        self.assertFalse(result["exact"])
        self.assertTrue(result["classes_checked"])
        self.assertEqual(result["class_mismatches"], 0)

    def test_matrix_has_no_single_class_axis(self):
        result = verify.compare(graph(shape=(2, 3)), graph(("Neg",), shape=(2, 3)))
        self.assertFalse(result["exact"])
        self.assertFalse(result["classes_checked"])
        self.assertIsNone(json.loads(json.dumps(result, allow_nan=False))["class_mismatches"])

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
                self.assertIsNone(result["class_mismatches"])

    def test_nonfinite_inputs_and_outputs_rejected(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                cases = np.array([[[1, value]]], np.float32)
                with self.assertRaisesRegex(ValueError, "wejściu"):
                    verify.compare(graph(), graph(), cases)
                bad = graph(("Add",), bias=[0, value])
                with self.assertRaisesRegex(ValueError, "NaN"):
                    verify.compare(bad, bad)

    def test_nonfinite_candidate_is_a_json_safe_mismatch(self):
        for op, value, label in (("Sqrt", -1, "NaN"), ("Log", 0, "-Infinity"),
                                 ("Exp", 100, "Infinity")):
            for ops in ((op,), (op, "Identity")):
                with self.subTest(op=op, layers=len(ops)):
                    cases = np.array([[[value, 1]]], dtype=np.float32)
                    result = verify.compare(graph(), graph(ops), cases, auto=False)
                    self.assertFalse(result["exact"])
                    self.assertFalse(result["within_tolerance"])
                    self.assertFalse(result["final"]["exact"])
                    self.assertEqual(result["first_mismatch"]["candidate"], label)
                    self.assertEqual(result["first_mismatch"]["stage"],
                                     "layer" if len(ops) == 1 else "final")
                    self.assertEqual(result["layers_compared"], len(ops) == 1)
                    json.dumps(result, allow_nan=False)

    def test_final_compared_even_when_layers_do_not_align(self):
        a = graph(("Identity", "Identity"))
        casts = graph(("Cast", "Cast"))
        for node, dtype in zip(casts.graph.node, (TensorProto.DOUBLE, TensorProto.FLOAT)):
            node.attribute.append(helper.make_attribute("to", dtype))
        for b in (graph(), graph(("Transpose", "Transpose")), casts):
            self.assertFalse(verify.structure(a, b)["exact"])
            result = verify.compare(a, b)
            self.assertFalse(result["layers_compared"])
            self.assertEqual(result["layers"], [])
            self.assertTrue(result["final"]["exact"])
            self.assertEqual(result["cases"], 16)
        result = verify.compare(a, graph(("Neg",)))
        self.assertFalse(result["final"]["exact"])
        self.assertEqual(result["first_mismatch"]["stage"], "final")
        # Nawet w trybie porównania samych wyjść nie wolno pominąć błędu wzorca.
        with self.assertRaisesRegex(ValueError, "wzorcu"):
            verify.compare(graph(("Exp", "Sigmoid")), graph())

    def test_user_cases_alone_exclude_probes_outside_domain(self):
        model = graph(("Sqrt",))
        cases = np.array([[[4, 9]], [[16, 25]]], dtype=np.float32)
        result = verify.compare(model, model, cases, auto=False)
        self.assertTrue(result["exact"])
        self.assertTrue(result["layers_compared"])
        self.assertEqual(result["cases"], 2)
        self.assertEqual(result["generated_cases"], 0)
        with self.assertRaisesRegex(ValueError, "podać dane"):
            verify.compare(model, model, auto=False)
        with self.assertRaisesRegex(ValueError, "wzorcu"):
            verify.compare(model, model, cases, auto=True)

    def test_mismatched_cases_or_networks(self):
        for cases in (np.empty((0, 1, 2), np.float32), np.zeros((2, 1, 2), np.float64),
                      np.zeros((2, 2), np.float32), [[1.0, 2.0]]):
            with self.assertRaisesRegex(ValueError, "tablicę"):
                verify.compare(graph(), graph(), cases)
        for model in (graph(shape=(2, 1)), graph(dtype=TensorProto.INT64), graph(shape=(None, 2))):
            with self.assertRaises(ValueError):
                verify.compare(graph(), model)


if __name__ == "__main__":
    unittest.main()
