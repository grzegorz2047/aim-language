"""Small offline fixtures for the pinned Hugging Face FFN layouts."""

from io import BufferedReader, FileIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from onnx import helper, numpy_helper, TensorProto as T
from safetensors.numpy import save_file

from tools.qwen4.dense_hf import PythiaSafe, SmolONNX


def weights(layer):
    a = (np.arange(12, dtype=np.float32) + layer * 50).reshape(4, 3)
    a[0, 0] = -0.
    return dict(gate=a, up=a+16, down=a.T.copy()+32)


def model(layers=(3, 0)):
    tensors, inputs, outputs, nodes = [], [], [], []
    for layer in layers:
        for role, value in weights(layer).items():
            name = f"model.layers.{layer}.mlp.{role}_proj.MatMul.weight"
            x, y = f"x{len(tensors)}", f"y{len(tensors)}"
            dtype = np.float16 if role == "down" else np.float32
            t = numpy_helper.from_array(value.T.astype(dtype), name)
            tensors.append(t)
            inputs.append(helper.make_tensor_value_info(x, t.data_type, [1, value.shape[1]]))
            outputs.append(helper.make_tensor_value_info(y, t.data_type, [1, value.shape[0]]))
            nodes.append(helper.make_node("MatMul", [x, name], [y]))
    return helper.make_model(helper.make_graph(nodes, "tiny", inputs, outputs, tensors))


def pythia():
    source = {}
    for layer in (3, 0):
        for role, suffix in (("up", "dense_h_to_4h"), ("down", "dense_4h_to_h")):
            name = f"gpt_neox.layers.{layer}.mlp.{suffix}"
            a = weights(layer)[role]
            source[name + ".weight"] = a.astype("f2")
            source[name + ".bias"] = np.ones(a.shape[0], "f2")
    return source


class DenseReaders(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.onnx = Path(tmp.name) / "model.onnx"
        self.safe = Path(tmp.name) / "model.safetensors"

    def test_native_fp32_orientation_and_independent_reads(self):
        self.onnx.write_bytes(model().SerializeToString())
        save_file(pythia(), str(self.safe))
        for reader in (SmolONNX(self.onnx), PythiaSafe(self.safe)):
            self.assertEqual(reader.layers, [0, 3])
            for layer in reader.layers:
                expected = weights(layer)
                if isinstance(reader, PythiaSafe):
                    del expected["gate"]
                result = reader.read(layer)
                self.assertEqual(result.keys(), expected.keys())
                for role, value in result.items():
                    self.assertTrue(value.flags.c_contiguous)
                    self.assertEqual(value.dtype, np.float32)
                    np.testing.assert_array_equal(value.view("u4"), expected[role].view("u4"))
                result["up"][:] = 0
                np.testing.assert_array_equal(reader.read(layer)["up"], expected["up"])
            for index in (1, -1, True):
                with self.assertRaises(ValueError):
                    reader.read(index)

    def test_onnx_skips_raw_bytes_until_the_requested_layer(self):
        fixture = model()
        blob = fixture.SerializeToString()
        self.onnx.write_bytes(blob)
        spans = []
        for t in fixture.graph.initializer:
            start = blob.index(t.raw_data)
            spans.append((start, start + len(t.raw_data)))
        reads = []

        class Reader(BufferedReader):
            def read(self, n=-1):
                reads.append((self.tell(), self.tell() + n))
                return super().read(n)

        with patch.object(Path, "open", lambda path, mode: Reader(FileIO(path, mode))):
            reader = SmolONNX(self.onnx)
            for a, b in reads:
                self.assertGreater(b, a)
                self.assertTrue(all(b <= start or a >= end for start, end in spans))
            reads.clear()
            reader.read(0)
            self.assertEqual(reads, spans[3:])

    def test_invalid_onnx_matrices_or_uses(self):
        def external(t):
            t.ClearField("raw_data")
            t.data_location = T.EXTERNAL
            t.external_data.add(key="location", value="never-open.bin")

        for edit in (lambda g: g.initializer.pop(), lambda g: g.initializer.append(g.initializer[0]),
                     lambda g: g.initializer[0].dims.reverse(), lambda g: g.node[0].input.reverse(),
                     lambda g: setattr(g.initializer[0], "data_type", T.INT32),
                     lambda g: setattr(g.initializer[0], "raw_data", b"short"),
                     lambda g: external(g.initializer[0])):
            fixture = model()
            edit(fixture.graph)
            self.onnx.write_bytes(fixture.SerializeToString())
            with self.assertRaises(ValueError):
                SmolONNX(self.onnx)

    def test_bad_onnx_wire_data(self):
        for broken in (b"", b"\x3a\x05\x01", b"\x3a\x01\x00", b"\x80" * 11,
                       model().SerializeToString()[:-1]):
            self.onnx.write_bytes(broken)
            with self.assertRaises(ValueError):
                SmolONNX(self.onnx)

    def test_pythia_requires_complete_compatible_pairs(self):
        key = "gpt_neox.layers.0.mlp.dense_h_to_4h.weight"
        for bad in (None, np.zeros(3, "f2"), np.zeros((3, 4), "f2"), np.zeros((4, 3), "i4")):
            source = pythia()
            if bad is None:
                del source[key]
            else:
                source[key] = bad
            save_file(source, str(self.safe))
            with self.assertRaises(ValueError):
                PythiaSafe(self.safe)

    def test_nonfinite_data_and_mutated_files(self):
        fixture = model()
        t = fixture.graph.initializer[0]
        t.raw_data = np.float32(np.nan).tobytes() + t.raw_data[4:]
        self.onnx.write_bytes(fixture.SerializeToString())
        source = pythia()
        source["gpt_neox.layers.3.mlp.dense_h_to_4h.weight"][0, 0] = np.inf
        save_file(source, str(self.safe))
        for reader in (SmolONNX(self.onnx), PythiaSafe(self.safe)):
            reader.read(0)
            with self.assertRaisesRegex(ValueError, "Invalid"):
                reader.read(3)
            reader.path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                reader.read(0)
