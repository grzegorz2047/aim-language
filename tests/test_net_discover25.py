"""Odkrywanie funkcji z połączeń grafu, bez zależności od konkretnego modelu."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from aim_lang.net.syntax import Port, Step, format_net, parse_net
from aim_lang.net.build import validate_model
from aim_lang.net.convert import reference, translate
from aim_lang.net.discover import _suggestion
from aim_lang.net.verify import compare, structure


ROOT = Path(__file__).resolve().parents[1]
node = helper.make_node


def graph(nodes, weights=(), shape=(2, 2)):
    x, y = [helper.make_tensor_value_info(n, TensorProto.FLOAT, shape) for n in ("x", "y")]
    model = helper.make_model(helper.make_graph(nodes, "demo", [x], [y], list(weights)),
                              ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    return validate_model(model)


def branches(prefix="a", scale=1):
    nodes, weights, ends = [], [], []
    for i in range(4):
        x, w, a, b = [prefix + str(i) + tail for tail in ("_wynik", "_w", "_m", "_s")]
        weights.append(numpy_helper.from_array(np.eye(2, dtype="f") * (i + 1) * scale, w))
        nodes.extend([node("MatMul", ["x", w], [a]), node("Sigmoid", [a], [b]),
                      node("Mul", [a, b], [x])])
        ends.append(x)
    return graph(nodes + [node("Max", ends, ["y"])], weights)


class StructureNames(unittest.TestCase):
    def report(self, model):
        source, _, _, info = translate(model, "demo")
        fn, = info["discovery"]["functions"]
        self.assertIn(f"fn {fn['name']}(", source)
        if "suggested_name" in fn:
            self.assertEqual(fn["suggestion_source"], "structure")
            self.assertNotIn(fn["suggested_name"], source)
        else:
            self.assertNotIn("suggestion_source", fn)
        return fn

    def test_silu_uses_the_same_product_in_both_paths_and_either_mul_order(self):
        for reverse, wrong in ((False, False), (True, False), (False, True)):
            model = branches(prefix="arbitrary")
            for step in model.graph.node:
                if step.op_type == "Mul" and reverse:
                    step.input[:] = list(reversed(step.input))
                if step.op_type == "Sigmoid" and wrong:
                    step.input[0] = "x"
            fn = self.report(validate_model(model))
            self.assertEqual(fn["name"], "matmul_sigmoid_mul")
            self.assertEqual(fn.get("suggested_name"), None if wrong else "matmul_silu")

    def test_silu_without_projection_requires_the_same_input(self):
        for reverse, wrong in ((False, False), (True, False), (False, True)):
            nodes = []
            for p in ("a", "b"):
                pair = [p if wrong else "x", p]
                nodes.extend([node("Sigmoid", ["x"], [p]),
                              node("Mul", pair[::-1] if reverse else pair, [p+"f"])])
            fn = self.report(graph(nodes + [node("Max", ["af", "bf"], ["y"])]))
            self.assertEqual(fn.get("suggested_name"), None if wrong else "silu")

    def test_swiglu_connects_the_activated_gate_to_the_other_projection(self):
        weights = [numpy_helper.from_array(np.ones(shape, dtype="f"), w)
                   for w, shape in (("wg", (2, 3)), ("wu", (2, 3)), ("wd", (3, 2)))]
        for early, wrong in ((False, False), (True, False), (True, True)):
            nodes = []
            for p in ("a", "b"):
                g, u, s, h, v = [p+k for k in "gushv"]
                up = node("MatMul", ["x", "wu"], [u])
                gate = [node("MatMul", ["x", "wg"], [g]), node("Sigmoid", [g], [s]),
                        node("Mul", [s, u if wrong else g], [h])]
                nodes.extend([up, *gate] if early else [*gate, up])
                nodes.extend([node("Mul", [u, h], [v]), node("MatMul", [v, "wd"], [p+"f"])])
            fn = self.report(graph(nodes + [node("Max", ["af", "bf"], ["y"])], weights, (1, 2, 2)))
            self.assertEqual(fn.get("suggested_name"), None if wrong else "swiglu_mlp")

    def test_stable_softmax_requires_ordered_subtraction_and_division_and_same_axis(self):
        for error in (None, "sub", "div", "axis"):
            axis = numpy_helper.from_array(np.array([0 if error == "axis" else -1], dtype="i8"), "axis")
            nodes = []
            for p in ("a", "b"):
                m, s, e, t = [p+k for k in "mset"]
                nodes.extend([node("ReduceMax", ["x"], [m], axes=[-1]),
                              node("Sub", [m, "x"] if error == "sub" else ["x", m], [s]),
                              node("Exp", [s], [e]), node("ReduceSum", [e, "axis"], [t]),
                              node("Div", [t, e] if error == "div" else [e, t], [p+"f"])])
            fn = self.report(graph(nodes + [node("Max", ["af", "bf"], ["y"])], [axis], (2, 3)))
            self.assertEqual(fn.get("suggested_name"), None if error else "stable_softmax")

    def test_affine_requires_fixed_weight_and_channel_bias_in_every_call(self):
        def example(dynamic=False, bias=(2,), beta=1.):
            weights = [numpy_helper.from_array(np.eye(2, dtype="f"), "w"),
                       numpy_helper.from_array(np.ones(bias, dtype="f"), "bias")]
            return graph([node("Gemm", ["x", "w", "bias"], ["a"], transB=1, beta=beta),
                          node("Relu", ["a"], ["b"]),
                          node("Gemm", ["x", "b" if dynamic else "w", "bias"], ["c"], transB=1, beta=beta),
                          node("Relu", ["c"], ["d"]), node("Add", ["b", "d"], ["y"])], weights)

        regular = self.report(example())
        self.assertEqual(regular["name"], "gemm_relu")
        self.assertEqual(regular["suggested_name"], "affine_relu")
        self.assertEqual(self.report(example(bias=(1, 2)))["suggested_name"], "affine_relu")
        dynamic = self.report(example(dynamic=True))
        self.assertEqual(regular["signature"], dynamic["signature"])
        for fn in (dynamic, self.report(example(bias=(2, 2))), self.report(example(beta=0.))):
            self.assertNotIn("suggested_name", fn)

    def test_suggestion_does_not_change_signature_or_emitted_program(self):
        model = branches()
        named = translate(model, "demo")
        with patch("aim_lang.net.discover._suggestion", return_value=None):
            plain = translate(model, "demo")
        self.assertEqual(named[:3], plain[:3])
        fn, = named[3]["discovery"]["functions"]
        self.assertEqual(fn.pop("suggested_name"), "matmul_silu")
        self.assertEqual(fn.pop("suggestion_source"), "structure")
        self.assertEqual(named[3], plain[3])

    def test_reject_foreign_domain_and_inconsistent_ports(self):
        foreign = branches()
        foreign.graph.node[0].domain = "vendor"
        with self.assertRaisesRegex(ValueError, "operator"):
            validate_model(foreign)
        body = (Step("a", "matmul", ("x", "w"), {}), Step("b", "sigmoid", ("a",), {}),
                Step("y", "mul", ("a", "b"), {}))
        ports = {n: Port(n, "f32", (2, 2)) for n in "xwaby"}
        self.assertIsNone(_suggestion(body, {}, {"w"}))
        self.assertIsNone(_suggestion(body[1:], {"a": ports["a"]}, set()))
        for port in (Port("b", "f32", (1, 2)), Port("w", "f64", (2, 2)), Port("x", "f32", (2, 3))):
            self.assertIsNone(_suggestion(body, {**ports, port.name: port}, {"w"}))


class Discovery(unittest.TestCase):
    def checked(self, model, name="demo"):
        text, assets, rebuilt, info = translate(model, name)
        net = parse_net(text)
        self.assertEqual(format_net(net), text)
        self.assertTrue(structure(model, rebuilt)["exact"])
        self.assertEqual([info["names"][s.output[0]] for s in model.graph.node],
                         [s.output[0] for s in rebuilt.graph.node])
        self.assertEqual(info["discovery"]["source_bytes"], len(text.encode()))
        self.assertEqual(info["discovery"]["expanded_steps"], len(model.graph.node))
        self.assertEqual(info["discovery"]["net_steps"], len(net.steps))
        flat, flat_assets, flat_model, plain = translate(model, name, flat=True)
        self.assertFalse(plain["discovery"]["enabled"])
        self.assertEqual(info["discovery"]["flat_bytes"], len(flat.encode()))
        encoding = info["weight_encoding"]
        self.assertEqual(encoding["flat_program_bytes"], len(flat.encode()) + sum(map(len, flat_assets.values())))
        self.assertEqual(encoding["stored_program_bytes"], len(text.encode()) + sum(map(len, assets.values())))
        self.assertEqual(encoding["saved_bytes"], sum(map(len, flat_assets.values()))
                         - sum(map(len, assets.values())) - encoding["source_extra_bytes"])
        if net.recipes:
            self.assertTrue(structure(flat_model, rebuilt)["exact"])
            self.assertEqual([(t.name, t.raw_data) for t in flat_model.graph.initializer],
                             [(t.name, t.raw_data) for t in rebuilt.graph.initializer])
            self.assertLess(len(assets[net.weights_file]), len(flat_assets[net.weights_file]))
        else:
            self.assertEqual(flat_assets, assets)
        self.assertEqual(plain["memory"], info["memory"])
        self.assertEqual(len(parse_net(flat).functions), 0)
        return net, info["discovery"]["functions"]

    def test_parameterized_fanout_ignores_names_and_weight_values(self):
        signatures = []
        for prefix, scale in (("x", 1), ("net::/", 2)):
            model = branches(prefix, scale)
            net, fns = self.checked(model, "matmul_sigmoid_mul")
            self.assertEqual(len(net.functions), 1)
            self.assertEqual(fns[0]["operators"], ["matmul", "sigmoid", "mul"])
            self.assertEqual(fns[0]["start_steps"], [1, 4, 7, 10])
            self.assertEqual(len(net.functions[0].inputs), 2)
            self.assertNotEqual(net.functions[0].name, net.name)
            self.assertEqual(len({s.args[1] for s in net.steps[:4]}), 4)
            signatures.append(fns[0]["signature"])
            proof = compare(model, translate(model, "demo")[2])
            self.assertTrue(proof["layers_compared"] and proof["exact"])
            self.assertFalse(proof["constant_reference"])
        self.assertEqual(*signatures)

    def test_two_repository_graphs_have_the_same_function(self):
        signatures = []
        for file in ("lab2/fields.batch4.onnx", "roadmap/fields-4.onnx"):
            original, inferred, _ = reference(ROOT / "examples" / file)
            net, fns = self.checked(inferred)
            self.assertEqual(len(net.functions), 1)
            self.assertEqual(fns[0]["operators"], ["gemm", "relu"])
            self.assertEqual(fns[0]["suggested_name"], "affine_relu")
            self.assertEqual(fns[0]["suggestion_source"], "structure")
            self.assertEqual(fns[0]["calls"], 4)
            signatures.append(fns[0]["signature"])
            self.assertTrue(compare(original, translate(inferred, "demo")[2])["exact"])
        self.assertEqual(*signatures)

    def test_never_hide_a_value_used_after_a_call(self):
        nodes = [node("Neg", ["x"], ["a"]), node("Abs", ["a"], ["b"]),
                 node("Neg", ["x"], ["c"]), node("Abs", ["c"], ["d"]),
                 node("Max", ["a", "b", "d"], ["y"])]
        self.assertFalse(self.checked(graph(nodes))[1])

    def test_long_chain_uses_primitive_period(self):
        x, nodes = "x", []
        for i, op in enumerate(["Relu", "Tanh", "Neg"] * 60):
            y = "y" if i == 179 else f"v{i}"
            nodes.append(node(op, [x], [y]))
            x = y
        _, fns = self.checked(graph(nodes))
        self.assertEqual(len(fns), 1)
        self.assertEqual(fns[0]["operators"], ["relu", "tanh", "neg"])
        self.assertEqual(fns[0]["calls"], 60)

    def test_hybrid_consumer_requires_exposed_intermediate(self):
        nodes = [node("Neg", ["x"], ["a"]), node("Abs", ["a"], ["b"]),
                 node("Neg", ["x"], ["c"]), node("Abs", ["c"], ["d"]),
                 node("MaxPool", ["a"], ["e"], kernel_shape=[1]),
                 node("Max", ["b", "d", "e"], ["y"])]
        net, fns = self.checked(graph(nodes, shape=(1, 1, 4)))
        self.assertEqual(len(net.graphs), 1)
        self.assertFalse(fns)

    def test_same_opcodes_can_have_different_connections_or_parameter_aliases(self):
        for other in (["x", "c"], ["c", "c"]):
            nodes = [node("Neg", ["x"], ["a"]), node("Sub", ["a", "x"], ["b"]),
                     node("Neg", ["x"], ["c"]), node("Sub", other, ["d"]),
                     node("Add", ["b", "d"], ["y"])]
            self.assertFalse(self.checked(graph(nodes))[1])

    def test_never_merge_different_attributes_or_shapes(self):
        nodes = [node("LeakyRelu", ["x"], ["a"], alpha=0.0), node("Abs", ["a"], ["b"]),
                 node("LeakyRelu", ["x"], ["c"], alpha=-0.0), node("Abs", ["c"], ["d"]),
                 node("Add", ["b", "d"], ["y"])]
        self.assertFalse(self.checked(graph(nodes))[1])
        with patch("aim_lang.net.discover.hash", return_value=0, create=True):
            self.assertFalse(self.checked(graph(nodes))[1])
            self.assertEqual(self.checked(branches())[1][0]["calls"], 4)
        nodes = [node("Neg", ["x"], ["a"]), node("Abs", ["a"], ["b"]),
                 node("ReduceMean", ["x"], ["m"], axes=[0]),
                 node("Neg", ["m"], ["c"]), node("Abs", ["c"], ["d"]),
                 node("Add", ["b", "d"], ["y"])]
        self.assertFalse(self.checked(graph(nodes))[1])

    def test_hybrid_boundaries_remain_in_place(self):
        nodes = []
        for i in "ab":
            nodes.extend([node("MaxPool", ["x"], [i], kernel_shape=[1]),
                          node("Neg", [i], [i+"1"]), node("Abs", [i+"1"], [i+"2"])])
        nodes.append(node("Add", ["a2", "b2"], ["y"]))
        model = graph(nodes, shape=(1, 1, 4))
        net, fns = self.checked(model)
        self.assertEqual(len(net.graphs), 2)
        self.assertEqual(fns[0]["start_steps"], [2, 5])
        with self.assertRaisesRegex(ValueError, "strict"):
            translate(model, "test", strict=True)

    def test_unknown_combination_and_distinct_constants(self):
        nodes = []
        for i in (1, 2):
            a, b, c, d = [str(i) + s for s in "abcd"]
            value = numpy_helper.from_array(np.array(i, dtype=np.float32))
            nodes.extend([node("Constant", [], [a], value=value), node("Sub", ["x", a], [b]),
                          node("Tanh", [b], [c]), node("Mul", [b, c], [d])])
        nodes.append(node("Sub", ["1d", "2d"], ["y"]))
        model = graph(nodes)
        net, fns = self.checked(model)
        self.assertEqual(fns[0]["operators"], ["constant", "sub", "tanh", "mul"])
        self.assertEqual(len(net.weights), 2)
        self.assertTrue(compare(model, translate(model, "demo")[2])["exact"])
