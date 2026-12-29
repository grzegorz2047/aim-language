"""Synthetic compact ONNX graphs and indexed AIMON reads. No model evaluation."""

from hashlib import sha256
from io import BufferedReader, BytesIO, FileIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from onnx import helper, numpy_helper, TensorProto as T

from tools.qwen4 import compact_smol as compact, inline_pack


def fixture():
    embedding = np.arange(128, dtype="f4").reshape(16, 8)
    embedding[0, 0] = -0.
    weights = np.arange(64, dtype="f4").reshape(8, 8) * -.5
    names = ("model.embed_tokens.weight", "model.layers.0.proj.MatMul.weight")
    tables = [numpy_helper.from_array(embedding, names[0]),
              numpy_helper.from_array(np.ones(8, "f4"), "bias"),
              numpy_helper.from_array(weights, names[1]),
              numpy_helper.from_array(np.eye(8, dtype="f4"), "keep.weight")]
    for t in tables:
        t.data_location = T.DEFAULT  # Tensor metadata follows raw_data on the wire.
    nodes = [helper.make_node("Gather", [names[0], "ids"], ["embedded"], axis=0),
             helper.make_node("MatMul", ["embedded", names[1]], ["tmp"]),
             helper.make_node("Add", ["tmp", "bias"], ["out"])]
    port = helper.make_tensor_value_info
    g = helper.make_graph(nodes, "tiny", [port("ids", T.INT64, ["n"])],
                          [port("out", T.FLOAT, ["n", 8])], tables)
    g.doc_string = "graph metadata"
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 14),
                                                helper.make_opsetid("com.microsoft", 1)], ir_version=9)
    model.producer_name = "synthetic"
    model.metadata_props.add(key="retain", value="metadata")
    return model, dict(zip(names, (embedding, weights)))


class CompactSmolTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.onnx = Path(temp.name) / "tiny.onnx"
        self.archive = self.onnx.with_suffix(".aimon")
        self.fixture, self.matrices = fixture()
        self.raw = self.fixture.SerializeToString()
        self.digest = sha256(self.raw).hexdigest()
        self.onnx.write_bytes(self.raw)

    def verify_skeleton(self, model):
        expected, _ = fixture()
        del expected.graph.initializer[2]
        del expected.graph.initializer[0]
        self.assertEqual(model.SerializeToString(), expected.SerializeToString())

    def test_strip_only_named_tables_without_reading_their_raw_bytes(self):
        reads = []

        class Reader(BufferedReader):
            def read(self, n=-1):
                reads.append((self.tell(), self.tell()+n))
                return super().read(n)

        with patch.object(Path, "open", lambda path, mode: Reader(FileIO(path, mode))):
            model, spans = compact.split_model(self.onnx)
        self.verify_skeleton(model)
        self.assertEqual(list(spans), list(self.matrices))
        for name, (shape, offset, size) in spans.items():
            expected = self.matrices[name]
            self.assertEqual(shape, expected.shape)
            self.assertEqual(self.raw[offset:offset+size], expected.tobytes())
            self.assertTrue(all(b >= a and (b <= offset or a >= offset+size) for a, b in reads))

    def test_archive_reconstructs_one_matrix_across_several_records_without_source(self):
        received = {}

        def sink(name, value):
            self.assertEqual(value.dtype, np.float32)
            self.assertTrue(value.flags.c_contiguous)
            self.assertNotIn(name, received)
            received[name] = sha256(value).hexdigest()

        with patch.object(inline_pack, "_LIMIT", 64):
            with self.archive.open("wb") as stream:
                info = inline_pack.measure(self.onnx, archive=stream)
            self.onnx.unlink()
            model, proof = compact.split_archive(self.archive, self.digest, sink)
        self.verify_skeleton(model)
        self.assertEqual(list(received), list(self.matrices))
        self.assertEqual(received, {name: sha256(value).hexdigest() for name, value in self.matrices.items()})
        self.assertTrue(proof["exact"])
        self.assertEqual(proof["archive_sha256"], info["archive_sha256"])
        self.assertEqual(proof["model_bytes"], model.ByteSize())
        self.assertEqual(proof["matrices"], 2)
        self.assertEqual(proof["matrix_bytes"], 768)
        self.assertEqual(proof["max_matrix_bytes"], 512)

    def test_no_callback_before_all_checksums_and_end_of_file(self):
        out = BytesIO()
        inline_pack.measure(self.onnx, archive=out)
        data = out.getvalue()
        sink = Mock()
        for raw, expected in ((data, "0"*64), (data[:-1], self.digest), (data+b"x", self.digest),
                              (data[:-1]+bytes([data[-1] ^ 1]), self.digest)):
            self.archive.write_bytes(raw)
            with self.assertRaises(ValueError):
                compact.split_archive(self.archive, expected, sink)
            sink.assert_not_called()

    def test_index_rechecks_blocks_on_second_pass(self):
        out = BytesIO()
        inline_pack.measure(self.onnx, archive=out)
        out.seek(0)
        index = compact._IndexedArchive(out)
        inline_pack.restore(out, index, expected_sha256=self.digest, max_bytes=len(self.raw))
        start = inline_pack._PREFIX.size + inline_pack._RECORD.size
        out.seek(start)
        out.write(bytes([self.raw[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, "changed"):
            index.read(1)

    def test_malformed_matrices_and_duplicate_or_external_names_fail(self):
        def external(t):
            t.ClearField("raw_data")
            t.data_location = T.EXTERNAL
            t.external_data.add(key="location", value="never-read.bin")

        for change in (lambda t: setattr(t, "data_type", T.INT32), lambda t: t.dims.append(1),
                       lambda t: setattr(t, "raw_data", b"short"), external,
                       lambda t: setattr(t, "name", "bias")):
            model, _ = fixture()
            change(model.graph.initializer[0])
            self.onnx.write_bytes(model.SerializeToString())
            with self.assertRaises(ValueError):
                compact.split_model(self.onnx)

    def test_hard_limits_and_truncation(self):
        with patch.object(compact, "_MAX_GRAPH", 64), self.assertRaises(ValueError):
            compact.split_model(self.onnx)
        with patch.object(compact, "_MAX_MATRIX", 256), self.assertRaises(ValueError):
            compact.split_model(self.onnx)
        self.onnx.write_bytes(self.raw[:-1])
        with self.assertRaises(ValueError):
            compact.split_model(self.onnx)
