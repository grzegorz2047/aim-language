"""Próby konwertera na małych, niezależnie zbudowanych grafach ONNX."""

from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import load

from aim_lang.net.syntax import parse_net
from aim_lang.net.build import build_net
from aim_lang.net.convert import reference, translate


def model(nodes, tensors=(), shape=(2, 2), names=("x", "y")):
    x, y = [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name in names]
    graph = helper.make_graph(nodes, "model", [x], [y], list(tensors))
    return helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])


def run(model, x):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    y, = session.run(None, {session.get_inputs()[0].name: x})
    return y


def external(name, offset, length, location="dane.bin"):
    tensor = TensorProto(name=name, data_type=TensorProto.FLOAT, dims=[2, 2],
                         data_location=TensorProto.EXTERNAL)
    for key, value in (("location", location), ("offset", offset), ("length", length)):
        tensor.external_data.add(key=key, value=str(value))
    return tensor


class NetConvertTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "model.onnx"
        self.x = np.array([[2, -3], [4, -5]], dtype=np.float32)
        self.w = np.array([[1, 2], [3, 4]], dtype=np.float32)

    def read(self, source):
        self.path.write_bytes(source.SerializeToString())
        return reference(self.path)

    def test_one_weight_for_two_operations_and_colliding_names(self):
        original, inferred, _ = self.read(model([
            helper.make_node("MatMul", ["net", "a/B"], ["a.B"]),
            helper.make_node("Add", ["a.B", "a/B"], ["return"]),
        ], [numpy_helper.from_array(self.w, "a/B")], names=("net", "return")))
        text, blobs, compiled, info = translate(inferred, "relu", strict=True)
        net = parse_net(text)
        self.assertIn(" @ ", text)
        self.assertIn(" + ", text)
        self.assertEqual(info["mode"], "net")
        self.assertEqual(info["weights_bytes"], self.w.nbytes)
        self.assertEqual(info["native_weights_bytes"], self.w.nbytes)
        self.assertCountEqual(info["names"], ["net", "a/B", "a.B", "return"])
        self.assertEqual(len(set(info["names"].values())), 4)
        weight, = net.weights
        self.assertEqual(weight.name, info["names"]["a/B"])
        self.assertEqual([step.args[1] for step in net.steps], [weight.name] * 2)
        self.assertEqual(list(load(blobs[net.weights_file])), [weight.name])
        expected = self.x @ self.w + self.w
        np.testing.assert_array_equal(run(original, self.x), expected)
        np.testing.assert_array_equal(run(compiled, self.x), expected)

    def test_ports_keep_names_of_operators_types_and_the_net(self):
        for names in (("input", "softmax"), ("relu", "f32"), ("tanh", "wynik"), ("fn", "affine_relu"),
                      ("vector_f32", "relu_tanh"), ("_x_", "out_"), ("x", "a" * 90)):
            with self.subTest(names=names):
                original, inferred, _ = self.read(model([
                    helper.make_node("Relu", [names[0]], ["a.b"]),
                    helper.make_node("Tanh", ["a.b"], ["a/b"]),
                    helper.make_node("Relu", ["a/b"], ["wynik."]),
                    helper.make_node("Tanh", ["wynik."], [names[1]]),
                ], names=names))
                text, blobs, compiled, info = translate(inferred, "wynik")
                self.assertIn("\nfn ", text)
                self.assertEqual((compiled.graph.input[0].name, compiled.graph.output[0].name), names)
                self.assertEqual([info["names"][name] for name in names], list(names))
                again = build_net(parse_net(text), blobs)
                self.assertEqual(again.SerializeToString(), compiled.SerializeToString())
                np.testing.assert_array_equal(run(compiled, self.x), run(original, self.x))

    def test_ports_outside_the_syntax_get_unique_names(self):
        for names, expected in ((("a.b", "a/b"), ("a_b", "a_b_2")), (("net", "return"), ("x", "v2")),
                                (("wejście", "ż"), ("wej_cie", "v2")), (("a_b", "a.b"), ("a_b", "a_b_2")),
                                (("a.b", "a_b"), ("a_b_2", "a_b")), (("net", "x"), ("x_2", "x"))):
            with self.subTest(names=names):
                _, inferred, _ = self.read(model([helper.make_node("Relu", [names[0]], ["a:b"]),
                                                  helper.make_node("Tanh", ["a:b"], [names[1]])], names=names))
                _, _, compiled, info = translate(inferred, "model")
                self.assertEqual((compiled.graph.input[0].name, compiled.graph.output[0].name), expected)
                self.assertEqual(len(set(info["names"].values())), 3)

    def test_constant_preserves_scalar_and_reuse(self):
        half = numpy_helper.from_array(np.array(0.5, dtype=np.float32))
        _, inferred, _ = self.read(model([
            helper.make_node("Constant", [], ["constant_1"], value=half),
            helper.make_node("Mul", ["x", "constant_1"], ["h"]),
            helper.make_node("Add", ["h", "constant_1"], ["y"]),
        ]))
        text, blobs, compiled, info = translate(inferred, "skala")
        net = parse_net(text)
        self.assertEqual(net.weights[0].shape, ())
        self.assertEqual(net.steps[0].op, "constant")
        self.assertNotEqual(net.steps[0].output, net.weights[0].name)
        self.assertEqual(load(blobs[net.weights_file])[net.weights[0].name].shape, ())
        self.assertEqual(info["native_weights_bytes"], 4)
        np.testing.assert_array_equal(run(compiled, self.x), self.x * 0.5 + 0.5)

    def test_two_external_weights_in_one_file(self):
        sidecar = self.path.with_name("dane.bin")
        data = b"head" + self.w.tobytes() + self.x.tobytes() + b"tail"
        sidecar.write_bytes(data)
        original, inferred, info = self.read(model([
            helper.make_node("MatMul", ["x", "w"], ["h"]),
            helper.make_node("Add", ["h", "b"], ["y"]),
        ], [external("w", 4, 16), external("b", 20, 16)]))
        self.assertEqual(info["external"], {sidecar.name: sha256(data).hexdigest()})
        self.assertEqual(info["sha256"], sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(info["bytes"], self.path.stat().st_size + len(data))
        self.path.unlink()
        sidecar.unlink()
        text, blobs, _, _ = translate(inferred, "sieć v1.2")
        rebuilt = build_net(parse_net(text), blobs)
        expected = self.x @ self.w + self.x
        np.testing.assert_array_equal(run(original, self.x), expected)
        np.testing.assert_array_equal(run(rebuilt, self.x), expected)

    def test_external_rejects_bad_ranges_paths_and_ambiguous_storage(self):
        self.path.with_name("dane.bin").write_bytes(self.w.tobytes())
        duplicate = external("w", 0, 16)
        duplicate.external_data.add(key="length", value="16")
        mixed = external("w", 0, 16)
        mixed.raw_data = self.w.tobytes()
        for weight in [
            duplicate, mixed, external("w", 0, 0), external("w", -1, 16),
            external("w", 1, 16), external("w", 0, 12), external("w", "1.5", 16),
            external("w", 0, 16, "../dane.bin"), external("w", 0, 16, r"a\dane.bin"),
            external("w", 0, 16, "C:dane.bin"), external("w", 0, 16, "/dane.bin"),
        ]:
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                self.read(model([helper.make_node("Add", ["x", "w"], ["y"])], [weight]))

    def test_only_dense_initializers_may_read_external_files(self):
        # Nie ma pliku dane.bin. Odrzucenie tych postaci nie powinno go otwierać.
        weight = external("w", 0, 16)
        add = helper.make_node("Add", ["x", "w"], ["y"])
        constant = helper.make_node("Constant", [], ["w"], value=weight)
        sparse = model([add])
        indices = numpy_helper.from_array(np.arange(4, dtype=np.int64))
        weight.dims[:] = [4]
        sparse.graph.sparse_initializer.append(helper.make_sparse_tensor(weight, indices, [2, 2]))
        for source in (model([constant, add]), sparse):
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.read(source)

    def test_input_and_output_cannot_be_silently_discarded(self):
        extra = helper.make_tensor_value_info("extra", TensorProto.FLOAT, [2, 2])
        source = model([helper.make_node("Relu", ["x"], ["y"])])
        source.graph.input.append(extra)
        with self.assertRaisesRegex(ValueError, "wejścia"):
            self.read(source)
        source = model([helper.make_node("Relu", ["x"], ["y"]), helper.make_node("Neg", ["x"], ["extra"])])
        source.graph.output.append(extra)
        self.assertEqual([v.name for v in translate(self.read(source)[1], "n")[2].graph.output], ["y", "extra"])

    def test_shared_weight_across_fragment_boundary(self):
        shape = (1, 1, 2, 2)
        kernel = numpy_helper.from_array(np.full((1, 1, 1, 1), 2, dtype=np.float32), "w")
        _, inferred, _ = self.read(model([
            helper.make_node("Conv", ["x", "w"], ["h"]),
            helper.make_node("Add", ["h", "w"], ["y"]),
        ], [kernel], shape))
        with self.assertRaisesRegex(ValueError, "Conv"):
            translate(inferred, "splot", strict=True)
        text, blobs, compiled, info = translate(inferred, "splot")
        self.assertEqual(info["mode"], "hybrid")
        self.assertEqual((info["native_ops"], info["total_ops"]), (1, 2))
        for key in ("weights_bytes", "shared_weights_bytes", "native_weights_bytes"):
            self.assertEqual(info[key], 4)
        part, = info["fragments"]
        self.assertEqual(part["operator"], "Conv")
        self.assertEqual(part["sha256"], sha256(blobs[part["file"]]).hexdigest())
        fragment = onnx.load_model_from_string(blobs[part["file"]]).graph
        self.assertEqual([node.op_type for node in fragment.node], ["Conv"])
        self.assertFalse(fragment.initializer)
        self.assertIn(part["file"], text)
        x = self.x.reshape(shape)
        np.testing.assert_array_equal(run(compiled, x), x * 2 + 2)

    def test_fragments_are_numbered_within_their_kind(self):
        weights = [numpy_helper.from_array(np.ones((1, 1, 1, 1), np.float32), f"conv{i}.weight") for i in (1, 2)]
        source = model([
            helper.make_node("Relu", ["x"], ["r"]),
            helper.make_node("Conv", ["r", "conv1.weight"], ["/conv1/Conv_output_0"]),
            helper.make_node("GlobalMaxPool", ["/conv1/Conv_output_0"], ["p"]),
            helper.make_node("Conv", ["p", "conv2.weight"], ["y"]),
        ], weights, shape=(1, 1, 2, 2))
        source.graph.output[0].type.tensor_type.shape.dim[2].dim_value = 1
        source.graph.output[0].type.tensor_type.shape.dim[3].dim_value = 1
        _, inferred, _ = self.read(source)
        text, blobs, _, info = translate(inferred, "siec")
        self.assertIn("let conv1_Conv_output_0 = conv1(r, conv1_weight)", text)
        self.assertIn("let y = conv2(p, conv2_weight)", text)
        self.assertEqual([(f["step"], f["file"]) for f in info["fragments"]], [
            (2, "siec.conv1.onnx"), (3, "siec.globalmaxpool1.onnx"), (4, "siec.conv2.onnx")])
        self.assertLessEqual({f["file"] for f in info["fragments"]}, blobs.keys())
        # Nazwa z modelu ma pierwszeństwo, fragment dostaje wolną.
        source.graph.node[0].output[0] = source.graph.node[1].input[0] = "conv1"
        _, inferred, _ = self.read(source)
        net = parse_net(translate(inferred, "siec")[0])
        self.assertEqual(net.graphs[0].name, "conv1_2")

    def test_constant_used_only_by_fragment(self):
        shape = (1, 1, 2, 2)
        kernel = numpy_helper.from_array(np.full((1, 1, 1, 1), 2, dtype=np.float32))
        _, inferred, _ = self.read(model([
            helper.make_node("Constant", [], ["w"], value=kernel),
            helper.make_node("Identity", ["w"], ["filter"]),
            helper.make_node("Conv", ["x", "filter"], ["h"]),
            helper.make_node("Relu", ["h"], ["y"]),
        ], shape=shape))
        text, _, compiled, info = translate(inferred, "splot")
        self.assertEqual(len(parse_net(text).steps), 4)
        self.assertEqual(info["fragments"][0]["step"], 3)
        self.assertEqual((info["native_ops"], info["total_ops"], info["auxiliary_ops"]), (1, 2, 2))
        self.assertEqual(info["weights_bytes"], 4)
        self.assertEqual(info["native_weights_bytes"], 0)
        self.assertEqual(info["shared_weights_bytes"], 0)
        x = self.x.reshape(shape)
        np.testing.assert_array_equal(run(compiled, x), np.maximum(x * 2, 0))

    def test_follow_filter_through_layout_changes_but_count_shape_and_axes_in_net(self):
        shape = (1, 1, 2, 2)
        x = self.x.reshape(shape)
        weights = [
            numpy_helper.from_array(np.array([2], dtype=np.float32), "w"),
            numpy_helper.from_array(np.array([1, 1, 1, 1], dtype=np.int64), "dims"),
            numpy_helper.from_array(np.array([0], dtype=np.int64), "drop"),
            numpy_helper.from_array(np.array([0, 2, 3], dtype=np.int64), "insert"),
        ]
        # Sprawdź również rozgałęzienia przed zmianą układu oraz po niej.
        for shared in (None, "w", "filter"):
            last = (helper.make_node("Add", ["h", shared], ["y"]) if shared
                    else helper.make_node("Relu", ["h"], ["y"]))
            _, inferred, _ = self.read(model([
                helper.make_node("Identity", ["w"], ["a"]),
                helper.make_node("Reshape", ["a", "dims"], ["b"]),
                helper.make_node("Transpose", ["b"], ["c"]),
                helper.make_node("Flatten", ["c"], ["d"]),
                helper.make_node("Squeeze", ["d", "drop"], ["e"]),
                helper.make_node("Unsqueeze", ["e", "insert"], ["filter"]),
                helper.make_node("Conv", ["x", "filter"], ["h"]),
                last,
            ], weights, shape))
            with self.subTest(shared=shared):
                _, _, compiled, info = translate(inferred, "splot")
                self.assertEqual(info["weights_bytes"], 68)
                self.assertEqual(info["native_weights_bytes"], 68 if shared else 64)
                self.assertEqual(info["shared_weights_bytes"], 4 if shared else 0)
                self.assertEqual((info["native_ops"], info["total_ops"]), (6, 7))
                self.assertEqual(info["auxiliary_ops"], 1)
                expected = x * 2 + 2 if shared else np.maximum(x * 2, 0)
                np.testing.assert_array_equal(run(compiled, x), expected)

    def test_concat_forwards_both_filters_and_only_one_is_shared(self):
        shape = (1, 1, 2, 2)
        a = numpy_helper.from_array(np.full((1, 1, 1, 1), 2, dtype=np.float32), "a")
        b = numpy_helper.from_array(np.full((1, 1, 1, 1), 3, dtype=np.float32), "b")
        original, inferred, _ = self.read(model([
            helper.make_node("Concat", ["a", "b"], ["w"], axis=3),
            helper.make_node("Conv", ["x", "w"], ["h"], pads=[0, 0, 0, 1]),
            helper.make_node("Add", ["h", "a"], ["y"]),
        ], [a, b], shape))
        _, _, compiled, info = translate(inferred, "splot")
        self.assertEqual(info["weights_bytes"], 8)
        self.assertEqual(info["native_weights_bytes"], 4)
        self.assertEqual(info["shared_weights_bytes"], 4)
        x = self.x.reshape(shape)
        np.testing.assert_array_equal(run(compiled, x), run(original, x))

    def test_fragment_only_is_not_conversion_even_with_identity_or_constant(self):
        kernel = numpy_helper.from_array(np.ones((1, 1, 1, 1), dtype=np.float32), "w")
        for op in (None, "Identity", "Constant"):
            prefix = []
            if op == "Identity":
                prefix.append(helper.make_node("Identity", ["x"], ["h"]))
            if op == "Constant":
                prefix.append(helper.make_node("Constant", [], ["w"], value=kernel))
            conv = helper.make_node("Conv", ["h" if op == "Identity" else "x", "w"], ["y"])
            weights = [] if op == "Constant" else [kernel]
            _, inferred, _ = self.read(model([*prefix, conv], weights, (1, 1, 2, 2)))
            with self.subTest(op=op), self.assertRaises(ValueError):
                translate(inferred, "splot")
