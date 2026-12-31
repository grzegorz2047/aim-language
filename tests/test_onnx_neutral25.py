"""Regresje fuzji Div i Mul po uproszczeniu grafu przez ONNX Runtime."""
import unittest

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as n
import onnxruntime as ort

from aim_lang.core.onnx_safety import protect_division
from tests.test_onnx_safety import quotient


class NeutralDivisionTests(unittest.TestCase):
    def check_graph(self, model, dtype, *, factor=6):
        onnx.checker.check_model(model, full_check=True)
        self.assertEqual(protect_division(model), 1)
        onnx.checker.check_model(model, full_check=True)
        raw = model.SerializeToString()
        self.assertEqual(protect_division(model), 0)
        self.assertEqual(model.SerializeToString(), raw)
        feed = dict(x=np.array([[1], [2], [-1], [-2], [3]], dtype), y=np.full((5, 1), 6, dtype))
        for level in (ort.GraphOptimizationLevel.ORT_DISABLE_ALL, ort.GraphOptimizationLevel.ORT_ENABLE_ALL):
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.graph_optimization_level = level
            session = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
            self.assertEqual(session.run(None, feed)[0].tolist(), [[factor], [0], [-factor], [0], [0]])

    def test_inverse_transposes_before_product(self):
        for dtype in (np.int32, np.int64):
            with self.subTest(dtype=dtype):
                model = quotient(dtype)
                nodes = model.graph.node
                nodes.insert(1, h.make_node("Transpose", ["q"], ["t"], perm=[1, 0]))
                nodes.insert(2, h.make_node("Transpose", ["t"], ["u"], perm=[1, 0]))
                nodes[-1].input[0] = "u"
                self.check_graph(model, dtype)

    def test_quotient_as_graph_output_is_protected_once(self):
        for dtype in (np.int32, np.int64):
            with self.subTest(dtype=dtype):
                model = quotient(dtype)
                del model.graph.node[-1]
                model.graph.output[0].name = "q"
                self.check_graph(model, dtype, factor=1)
                self.assertEqual(model.graph.output[0].name, "q")

    def test_neutral_chains_in_both_orders(self):
        for dtype in (np.int32, np.int64):
            for reverse in (False, True):
                with self.subTest(dtype=dtype, reverse=reverse):
                    model = quotient(dtype)
                    graph = model.graph
                    graph.initializer.append(n.from_array(np.array(0, dtype), "zero"))
                    chain = [("Add", "zero"), ("Mul", "one"), ("Sub", "zero"), ("Div", "one")]
                    source = "q"
                    for i, (op, arg) in enumerate(reversed(chain) if reverse else chain, 1):
                        inputs = [arg, source] if op == "Add" else [source, arg]
                        graph.node.insert(i, h.make_node(op, inputs, [f"q{i}"]))
                        source = f"q{i}"
                    graph.node[-1].input[:] = ["y", source] if reverse else [source, "y"]
                    self.check_graph(model, dtype)

    def test_cast_makes_one(self):
        for dtype, value in ((np.int32, np.float32(1.75)), (np.int64, np.float32(1.75)),
                             (np.int32, np.int64(2**32 + 1))):
            with self.subTest(dtype=dtype, value=value):
                model = quotient(dtype)
                graph = model.graph
                graph.initializer[0].CopyFrom(n.from_array(np.array(value), "raw"))
                kind = graph.input[0].type.tensor_type.elem_type
                graph.node.insert(0, h.make_node("Cast", ["raw"], ["one"], to=kind))
                self.check_graph(model, dtype)

    def test_slice_to_end(self):
        for dtype in (np.int32, np.int64):
            with self.subTest(dtype=dtype):
                model = quotient(dtype)
                graph = model.graph
                graph.initializer.extend(n.from_array(np.array([value], np.int64), name)
                                         for name, value in (("start", 0), ("end", np.iinfo(np.int64).max)))
                graph.node.insert(1, h.make_node("Slice", ["q", "start", "end"], ["all"]))
                graph.node[-1].input[0] = "all"
                self.check_graph(model, dtype)

    def test_guard_does_not_shadow_names(self):
        model = quotient(np.int32)
        graph = model.graph
        graph.initializer[0].name = "q.low"
        graph.node[0].input[:] = ["q.low", "q.quotient"]
        graph.node.insert(0, h.make_node("Identity", ["x"], ["q.quotient"]))
        self.check_graph(model, np.int32)

    def test_folding_if_exposes_division_across_branch_boundary(self):
        for dtype in (np.int32, np.int64):
            for index in (0, 1):
                with self.subTest(dtype=dtype, inside=("Div", "Mul")[index]):
                    model = quotient(dtype)
                    graph = model.graph
                    graph.initializer.append(n.from_array(np.array(True), "flag"))
                    kind = graph.input[0].type.tensor_type.elem_type
                    node = graph.node[index]
                    target, node.output[0] = node.output[0], "inside"
                    yes = h.make_graph([node], "yes", [], [h.make_tensor_value_info("inside", kind, ["B", 1])])
                    no = h.make_graph([h.make_node("Identity", ["y"], ["other"])], "no", [],
                                      [h.make_tensor_value_info("other", kind, ["B", 1])])
                    node.CopyFrom(h.make_node("If", ["flag"], [target], then_branch=yes, else_branch=no))
                    self.check_graph(model, dtype)
