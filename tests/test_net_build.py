"""Sprawdzenie granic między kodem AIM, wagami i zachowanym grafem."""

import hashlib
import unittest
from dataclasses import replace

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T, helper, numpy_helper
from safetensors.numpy import save

from aim_lang.net.syntax import Graph, Net, Port, Step, parse_net
from aim_lang.net.build import build_net, validate_model


def digest(data):
    return hashlib.sha256(data).hexdigest()


def model(nodes, inputs, output, weights=()):
    return helper.make_model(
        helper.make_graph(nodes, "test", inputs, [output], list(weights)),
        ir_version=8, opset_imports=[helper.make_opsetid("", 17)],
    )


def run(network, x):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(network.SerializeToString(), options,
                                   providers=["CPUExecutionProvider"])
    return session.run(None, {"x": np.array(x, dtype=np.float32)})[0]


class NetBuildTests(unittest.TestCase):
    def test_unused_weight_is_rejected(self):
        blob = save({"w": np.zeros(2, dtype=np.float32)})
        net = parse_net(f"""
            opset 17 ir 8
            weights "w.safetensors" sha256 "{digest(blob)}"
            weight w: [f32; 2]
            net demo(x: [f32; 2]) -> [f32; 2] {{
                let y = relu(x)
                return y
            }}
        """)
        with self.assertRaisesRegex(ValueError, "Nieużywana waga"):
            build_net(net, {"w.safetensors": blob})

    def test_constant_and_shared_weight(self):
        blob = save({"w": np.array([3, -1], dtype=np.float32)})
        net = parse_net(f"""
            opset 17 ir 8
            weights "w.safetensors" sha256 "{digest(blob)}"
            weight w: [f32; 2]
            net demo(x: [f32; 2]) -> [f32; 2] {{
                let c = constant(w)
                let a = x * c
                let y = a + w
                return y
            }}
        """)
        result = build_net(net, {"w.safetensors": blob})
        onnx.checker.check_model(result)
        self.assertIn(b"AIM.net/23", result.SerializeToString()[:32])
        self.assertEqual([n.op_type for n in result.graph.node], ["Constant", "Mul", "Add"])
        self.assertEqual([t.name for t in result.graph.initializer], ["w"])
        np.testing.assert_array_equal(run(result, [2, 1]), [9, -2])
        only_c = replace(net, steps=net.steps[:2], outputs=(Port("a", "f32", (2,)),))
        self.assertFalse(build_net(only_c, {"w.safetensors": blob}).graph.initializer)

    def test_digest_and_weight_contract(self):
        blob = save({"w": np.ones((3, 2), dtype=np.float32)})
        net = parse_net(f"""
            opset 17 ir 8
            weights "w.safetensors" sha256 "{digest(blob)}"
            weight w: [f32; 3, 2]
            net demo(x: [f32; 1, 2]) -> [f32; 1, 3] {{
                let y = gemm(x, w, transB=1)
                return y
            }}
        """)
        data = {"w.safetensors": blob}
        np.testing.assert_array_equal(run(build_net(net, data), [[2, -1]]), [[1, 1, 1]])
        for bad in ({}, {"w.safetensors": blob + b"!"}):
            with self.assertRaises(ValueError):
                build_net(net, bad)
        for w in [Port("w", "f64", (3, 2)), Port("w", "f32", (2, 3)), Port("a", "f32", (3, 2))]:
            with self.assertRaises(ValueError):
                build_net(replace(net, weights=(w,)), data)
        with self.assertRaises(ValueError):
            build_net(replace(net, input=Port("x", "f32", (1, 5))), data)
        with self.assertRaises(ValueError):
            build_net(replace(net, outputs=(Port("y", "f32", (1, 2)),)), data)

    def test_graph_boundary_and_inlining(self):
        shape = (1, 1, 2, 2)
        inp = helper.make_tensor_value_info("a", T.FLOAT, shape)
        out = helper.make_tensor_value_info("b", T.FLOAT, (1, 1, 1, 1))
        pooled = model([helper.make_node("MaxPool", ["a"], ["b"], kernel_shape=[2, 2])],
                       [inp], out)
        blob = pooled.SerializeToString()
        data = {"part.onnx": blob}
        arg = Port("x", "f32", shape)
        result = Port("y", "f32", (1, 1, 1, 1))
        graph = Graph("pool", (arg,), result, "part.onnx", digest(blob))
        net = Net("demo", arg, (result,), 17, 8, None, None, (), (graph,), (
            Step("h", "pool", ("x",), {}), Step("y", "relu", ("h",), {}),
        ))
        compiled = build_net(net, data)
        self.assertEqual(list(compiled.graph.node[0].input), ["x"])
        self.assertEqual(list(compiled.graph.node[0].output), ["h"])
        self.assertEqual(run(compiled, [[[[1, 5], [-2, 4]]]]).item(), 5)
        for bad in (replace(net, opset=16), replace(net, ir_version=9),
                    replace(net, input=replace(arg, shape=(1, 1, 2, 3))),
                    replace(net, graphs=(replace(graph, inputs=(result,)),)),
                    replace(net, graphs=(replace(graph, output=arg),))):
            with self.assertRaises(ValueError):
                build_net(bad, data)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            build_net(net, {"part.onnx": blob + b"!"})
        pooled.graph.node.append(helper.make_node("Relu", ["b"], ["c"]))
        blob = pooled.SerializeToString()
        with self.assertRaises(ValueError):
            build_net(replace(net, graphs=(replace(graph, sha256=digest(blob)),)),
                      {"part.onnx": blob})

    def test_refuse_dynamic_shape_hidden_by_declared_output(self):
        x = helper.make_tensor_value_info("x", T.FLOAT, [1, 2])
        sizes = helper.make_tensor_value_info("sizes", T.INT64, [1])
        y = helper.make_tensor_value_info("y", T.FLOAT, [2])
        reference = model([helper.make_node("Reshape", ["x", "sizes"], ["y"])], [x, sizes], y)
        with self.assertRaises(ValueError):
            validate_model(reference)

    def test_validate_conv_channels_independently_of_output_shape(self):
        x = helper.make_tensor_value_info("x", T.FLOAT, [1, 2, 4, 4])
        filt = helper.make_tensor_value_info("k", T.FLOAT, [2, 1, 3, 3])
        y = helper.make_tensor_value_info("y", T.FLOAT, [1, 2, 2, 2])
        conv = helper.make_node("Conv", ["x", "k"], ["y"])
        with self.assertRaisesRegex(ValueError, "Conv"):
            validate_model(model([conv], [x, filt], y))
        conv.attribute.append(helper.make_attribute("group", 2))
        validate_model(model([conv], [x, filt], y))

    def test_refuse_untrusted_or_disconnected_nodes(self):
        x = helper.make_tensor_value_info("x", T.FLOAT, [1])
        y = helper.make_tensor_value_info("y", T.FLOAT, [1])
        relu = helper.make_node("Relu", ["x"], ["y"])
        for nodes in (
            [helper.make_node("RandomNormalLike", ["x"], ["y"])],
            [helper.make_node("Relu", ["x"], ["y"], domain="custom")],
            [helper.make_node("BatchNormalization", ["x"], ["y"], training_mode=1)],
            [helper.make_node("Identity", ["x"], ["unused"]), relu],
        ):
            with self.assertRaises(ValueError):
                validate_model(model(nodes, [x], y))
        tensor = numpy_helper.from_array(np.ones(1, dtype=np.float32))
        onnx.external_data_helper.set_external_data(tensor, location="weights.data")
        tensor.ClearField("raw_data")
        node = helper.make_node("Constant", [], ["y"], value=tensor)
        with self.assertRaisesRegex(ValueError, "zewnętrznych"):
            validate_model(model([node], [x], y))

    def test_unknown_operator_bad_arity_and_reserved_attributes(self):
        for expression in ("unknown(x)", "add(x)", "relu(x, name=1)", "relu(x, alpha=1.5)"):
            net = parse_net(f"""
                opset 17 ir 8
                net test(x: [f32; 2]) -> [f32; 2] {{
                    let y = {expression}
                    return y
                }}
            """)
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                build_net(net, {})
