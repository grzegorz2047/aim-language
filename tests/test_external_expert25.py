"""CPU checks for external, memory-backed Qwen4 expert constants."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import onnx
import onnxruntime as ort

from tools.qwen4 import external_expert as external
from tools.qwen4 import probe_expert_gpu as probe


def options():
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    return opt


def cpu(blob, opt):
    return ort.InferenceSession(blob, opt, providers=["CPUExecutionProvider"],
                                read_config_from_model=False, enable_fallback=False)


class ExternalExpertTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(25)
        # Deliberately different from the ONNX initializer order.
        self.weights = {name: self.rng.standard_normal(shape, dtype=np.float32)
                        for name, shape in (("down", (32, 16)), ("gate", (16, 32)), ("up", (16, 32)))}

    def test_graph_keeps_interface_and_nodes_without_serializing_weights(self):
        embedded = probe.graph(self.weights, True)
        with patch.object(onnx.numpy_helper, "from_array", side_effect=AssertionError("embedded weights")):
            header = external.external_graph(self.weights)
        self.assertLess(len(header), len(embedded) // 4)
        actual = onnx.ModelProto.FromString(header)
        expected = onnx.ModelProto.FromString(embedded)
        self.assertEqual([t.name for t in actual.graph.initializer], ["gate", "up", "down"])
        for t in actual.graph.initializer:
            a = self.weights[t.name]
            self.assertEqual(t.data_location, onnx.TensorProto.EXTERNAL)
            self.assertEqual(t.data_type, onnx.TensorProto.FLOAT)
            self.assertEqual(tuple(t.dims), a.shape)
            self.assertFalse(t.HasField("raw_data") or t.float_data)
            fields = {item.key: item.value for item in t.external_data}
            self.assertTrue(fields["location"])
            self.assertEqual(int(fields["length"]), a.nbytes)
        del actual.graph.initializer[:]
        del expected.graph.initializer[:]
        self.assertEqual(actual, expected)

    def test_named_cpu_constants_share_numpy_storage_and_match_embedded_bits(self):
        expected = cpu(probe.graph(self.weights, True), options())
        opt = options()
        arrays, values = external.bind(opt, self.weights)
        for name, a, value in zip(("gate", "up", "down"), arrays, values, strict=True):
            self.assertIs(a, self.weights[name])
            self.assertEqual(value.data_ptr(), a.ctypes.data)
        actual = cpu(external.external_graph(self.weights), opt)
        self.assertEqual([p.name for p in actual.get_inputs()], ["x"])
        self.assertEqual(actual.get_overridable_initializers(), [])
        self.assertEqual([p.name for p in actual.get_outputs()], ["output"])
        for _ in range(8):
            feed = {"x": self.rng.standard_normal((32, 1), dtype=np.float32)}
            y, = actual.run(None, feed)
            ref, = expected.run(None, feed)
            self.assertTrue(probe._equal(y, ref))

    def test_rejects_bad_names_shapes_and_storage_before_binding(self):
        w = self.weights
        bad = [
            {"gate": w["gate"], "up": w["up"]},
            dict(w, extra=w["gate"]),
            dict(w, up=w["up"].astype(np.float16)),
            dict(w, gate=w["gate"][:, ::-1]),
            dict(w, down=w["down"].reshape(-1)),
            dict(w, up=w["up"][:0]),
            dict(w, up=w["up"][:-1]),
            dict(w, down=w["up"]),
        ]
        for i, weights in enumerate(bad):
            opt = Mock()
            with self.subTest(case=i):
                with self.assertRaises(ValueError):
                    external.external_graph(weights)
                with self.assertRaises(ValueError):
                    external.bind(opt, weights)
                opt.add_external_initializers.assert_not_called()

    def test_does_not_remove_unexpected_input_ports(self):
        for field in ("name", "shape"):
            m = onnx.ModelProto.FromString(probe.graph(self.weights, False))
            if field == "name":
                m.graph.input[1].name = "other"
            else:
                m.graph.input[1].type.tensor_type.shape.dim[0].dim_value += 1
            with self.subTest(field=field), patch.object(external, "graph", return_value=m.SerializeToString()), \
                    self.assertRaisesRegex(ValueError, "Unexpected expert"):
                external.external_graph(self.weights)
