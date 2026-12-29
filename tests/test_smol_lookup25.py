"""Synthetic CPU controls of both shared FP32 lookup variants."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
import onnxruntime as ort

from tools.qwen4 import smol_lookup as lookup


TABLE, HEAD = lookup.resident.TABLE, lookup.resident.HEAD


def _fixture():
    table = np.arange(55, dtype="f4").reshape(11, 5) * 0.125
    table[0, 3] = -0.
    proj = "layer.0.proj.MatMul.weight"
    node, port = helper.make_node, helper.make_tensor_value_info
    nodes = [
        node("Gather", [TABLE, "ids"], ["rows"], axis=0),
        node("MatMul", ["rows", proj], ["hidden"]),
        node("Transpose", [TABLE], [HEAD], perm=[1, 0]),
        node("MatMul", ["hidden", HEAD], ["logits"]),
    ]
    outputs = [port("rows", T.FLOAT, ["n", "s", 5]), port("logits", T.FLOAT, ["n", "s", 11])]
    weights = [numpy_helper.from_array(table, TABLE), numpy_helper.from_array(np.eye(5, dtype="f4"), proj)]
    graph = helper.make_graph(nodes, "tiny", [port("ids", T.INT64, ["n", "s"])], outputs, weights)
    return helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 14)])


def _session(data):
    opt = ort.SessionOptions()
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    return ort.InferenceSession(data, sess_options=opt, providers=["CPUExecutionProvider"])


class Lookup(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "source.onnx"
        self.model = _fixture()
        self.raw = self.model.SerializeToString()
        self.path.write_bytes(self.raw)
        pin = patch.object(lookup.resident, "MODEL", sha256(self.raw).hexdigest())
        pin.start()
        self.addCleanup(pin.stop)

    def test_dynamic_rows_and_logits_match_including_legal_negative_ids(self):
        original = _session(self.raw)
        for mode in lookup.MODES:
            with self.subTest(mode=mode):
                output, report = self.root / f"{mode}.onnx", self.root / f"{mode}.json"
                args = [str(self.path), "--mode", mode, "--output", str(output), "--report", str(report)]
                self.assertEqual(lookup.main(args), 0)
                data = output.read_bytes()
                proof = json.loads(report.read_text(encoding="utf-8"))
                self.assertTrue(proof["weights_exact"])
                self.assertEqual(proof["matrix_count"], 2)
                self.assertEqual(proof["output_sha256"], sha256(data).hexdigest())
                self.assertEqual(proof["mode"], mode)
                self.assertEqual(proof["table_reshape"], mode == "flat")
                actual = onnx.load_model_from_string(data)
                onnx.checker.check_model(actual, full_check=True)
                self.assertEqual(actual.graph.input, self.model.graph.input)
                self.assertEqual(actual.graph.output, self.model.graph.output)
                self.assertFalse(any(t.external_data or t.data_location for t in actual.graph.initializer))
                self.assertEqual(sum(t.data_type == T.FLOAT for t in actual.graph.initializer), 2)
                table = next(t for t in actual.graph.initializer if t.name == TABLE + ".resident")
                expected = numpy_helper.to_array(self.model.graph.initializer[0])
                self.assertEqual(table.raw_data, expected.T.tobytes())
                kinds = [n.op_type for n in actual.graph.node]
                self.assertNotIn("Transpose", kinds)
                self.assertEqual("Reshape" in kinds, mode == "flat")
                self.assertEqual("GatherND" in kinds, mode == "nd")
                self.assertEqual(actual.graph.node[-1].input[1], table.name)
                session = _session(data)
                for ids in ([[0]], [[0, 10, 0], [1, 0, 3]], [[-1, -11, 0, 7]]):
                    feed = {"ids": np.array(ids, dtype="i8")}
                    ref = original.run(None, feed)
                    test = session.run(None, feed)
                    for a, b in zip(ref, test, strict=True):
                        self.assertEqual(a.shape, b.shape)
                        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertEqual(self.path.read_bytes(), self.raw)

    def test_invalid_mode_pin_and_output(self):
        out = self.root / "new.onnx"
        with self.assertRaises(ValueError):
            lookup.pack(self.path, out, "bogus")
        with self.assertRaises(ValueError):
            lookup.pack(self.path, self.path)
        with patch.object(lookup.resident, "MODEL", "0" * 64):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                lookup.pack(self.path, out, "nd")
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_unexpected_index_type_rejected_before_publication(self):
        self.model.graph.input[0].type.tensor_type.elem_type = T.INT32
        payload = self.model.SerializeToString()
        self.path.write_bytes(payload)
        with patch.object(lookup.resident, "MODEL", sha256(payload).hexdigest()):
            with self.assertRaisesRegex(ValueError, "INT64"):
                lookup.pack(self.path, self.root / "new.onnx")
        self.assertEqual(list(self.root.iterdir()), [self.path])


if __name__ == "__main__":
    unittest.main()
