import unittest
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T
from onnx.helper import make_graph, make_model, make_node as op, make_opsetid
from onnx.helper import make_tensor_value_info as port
from onnx.numpy_helper import from_array
from safetensors.numpy import load, save

from aim_lang.core.model_onnx import read_onnx


W = np.array([[1., -2., 3.], [-0.5, 0., 1.]], dtype=np.float32)
B = np.array([0.25, 2., -1.], dtype=np.float32)


def model(nodes, constants, inputs=(1, 2), outputs=(1, 3)):
    graph = make_graph(
        nodes, "classifier", [port("x", T.FLOAT, inputs)], [port("y", T.FLOAT, outputs)],
        initializer=[from_array(array, name) for name, array in constants.items()],
    )
    return make_model(graph, opset_imports=[make_opsetid("", 17)], ir_version=8)


def linear(**attrs):
    return model([op("Gemm", ["x", "w", "b"], ["y"], **attrs)], {"w": W, "b": B})


class OnnxImportTests(unittest.TestCase):
    def check(self, source, expected):
        blob = source.SerializeToString()
        layers = read_onnx(blob)
        self.assertEqual(len(layers), len(expected))
        for (weight, bias), (w, b) in zip(layers, expected):
            np.testing.assert_array_equal(weight, w, strict=True)
            np.testing.assert_array_equal(bias, b, strict=True)
            saved = load(save({"weight": weight, "bias": bias}))
            np.testing.assert_array_equal(saved["weight"], w, strict=True)
            np.testing.assert_array_equal(saved["bias"], b, strict=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(blob, options, providers=["CPUExecutionProvider"])
        for sample in ([0, 0], [1, -3], [-2, 1], [4, 2.5]):
            x = np.asarray([sample], dtype=np.float32)
            logits, = session.run(None, {"x": x})
            for i, (weight, bias) in enumerate(layers):
                if i:
                    x = np.maximum(0, x)
                x = x @ weight.T + bias
            np.testing.assert_allclose(x, logits, rtol=1e-6, atol=1e-6)

    def test_gemm_and_default_attributes(self):
        self.check(linear(), [(W.T, B)])
        self.check(linear(alpha=1., beta=1., transA=0, transB=0), [(W.T, B)])

    def test_dynamic_batch_and_hidden_relu(self):
        source = model([
            op("Gemm", ["x", "w", "b"], ["z"], transB=1),
            op("Relu", ["z"], ["a"]),
            op("MatMul", ["a", "v"], ["p"]),
            op("Add", ["c", "p"], ["y"]),
        ], {"w": W.T, "b": B[None, :], "v": W.T, "c": B[:2]}, ("N", 2), ("N", 2))
        self.check(source, [(W.T, B), (W, B[:2])])

    def test_optional_bias(self):
        for kind, args in [("Gemm", ["x", "w"]), ("Gemm", ["x", "w", ""]),
                           ("MatMul", ["x", "w"])]:
            with self.subTest(kind=kind, args=args):
                self.check(model([op(kind, args, ["y"])], {"w": W}), [(W.T, np.zeros_like(B))])
        self.check(model([
            op("MatMul", ["x", "w"], ["z"]),
            op("Add", ["z", "b"], ["y"]),
        ], {"w": W, "b": B[None, :]}), [(W.T, B)])

    def reject(self, source):
        with self.assertRaises(ValueError):
            read_onnx(source.SerializeToString())

    def test_external_data_is_never_loaded(self):
        source = linear()
        tensor = source.graph.initializer[0]
        onnx.external_data_helper.set_external_data(tensor, "weights.bin")
        tensor.ClearField("raw_data")
        with patch("onnx.numpy_helper.to_array", side_effect=AssertionError):
            for location in (T.EXTERNAL, T.DEFAULT):
                tensor.data_location = location
                with self.assertRaisesRegex(ValueError, "Zewnętrzne"):
                    read_onnx(source.SerializeToString())

    def test_invalid_data_and_ports(self):
        with self.assertRaises(ValueError):
            read_onnx(b"not an ONNX file")
        for dims in [(2,), (1, 2, 1), (2, 2), (1, "N"), (1, 3)]:
            self.reject(model([op("MatMul", ["x", "w"], ["y"])], {"w": W}, inputs=dims))
        source = linear()
        source.graph.output[0].type.tensor_type.elem_type = T.DOUBLE
        self.reject(source)
        source = linear()
        source.graph.initializer[0].float_data.append(1.)
        self.reject(source)
        for field in ("input", "output", "initializer"):
            source = linear()
            items = getattr(source.graph, field)
            items.append(items[0])
            self.reject(source)
        for weights, bias in [(W.astype(np.float64), B), (W, B[:2]), (W, B[:, None])]:
            self.reject(model([op("Gemm", ["x", "w", "b"], ["y"])], {"w": weights, "b": bias}))

    def test_unsupported_operators_and_attributes(self):
        for attrs in [dict(alpha=0.5), dict(beta=2.), dict(transA=1), dict(transB=2),
                      dict(transB=0.), dict(other=0), dict(domain="custom")]:
            self.reject(linear(**attrs))
        source = linear()
        source.opset_import.append(make_opsetid("custom", 1))
        self.reject(source)
        self.reject(model([op("MatMul", ["x", "w"], ["y"], transB=0)], {"w": W}))
        for kind in ("Relu", "Softmax", "Sigmoid", "Identity"):
            self.reject(model([
                op("MatMul", ["x", "w"], ["z"]), op(kind, ["z"], ["y"]),
            ], {"w": W}))

    def test_non_sequential_graphs(self):
        for tail in [
            [op("MatMul", ["x", "w"], ["y"])],
            [op("MatMul", ["z", "v"], ["y"])],
            [op("Add", ["z", "z"], ["y"])],
            [op("Relu", ["z"], ["x"]), op("MatMul", ["x", "w"], ["y"])],
            [op("Relu", ["z"], ["a"]), op("Relu", ["a"], ["b"]), op("MatMul", ["b", "v"], ["y"])],
        ]:
            self.reject(model([op("MatMul", ["x", "w"], ["z"]), *tail],
                              {"w": W, "v": np.eye(3, dtype=np.float32)}))
