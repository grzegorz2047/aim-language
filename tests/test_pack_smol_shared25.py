"""Synthetic CPU controls for the FP32 shared-table ONNX writer."""

from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
from onnx.reference import ReferenceEvaluator

from tools.qwen4 import pack_smol_shared as shared


TABLE, HEAD = shared.resident.TABLE, shared.resident.HEAD
PROJ = "model.layers.0.proj.MatMul.weight"


def _fixture():
    table = np.arange(11 * 5, dtype="<f4").reshape(11, 5)
    table[0, 3] = -0.
    weights = np.arange(25, dtype="<f4").reshape(5, 5) - 7
    port = helper.make_tensor_value_info
    node = helper.make_node
    nodes = [
        node("Gather", [TABLE, "ids"], ["embedding"], axis=0),
        node("MatMul", ["embedding", PROJ], ["z"]),
        node("Add", ["z", "bias"], ["z1"]),
        node("Transpose", [TABLE], [HEAD], perm=[1, 0]),
        node("MatMul", ["z1", HEAD], ["logits"]),
    ]
    arrays = [(table, TABLE), (np.ones(5, "f4"), "bias"), (weights, PROJ)]
    graph = helper.make_graph(nodes, "tiny", [port("ids", T.INT64, ["n", "s"])],
                              [port("logits", T.FLOAT, ["n", "s", 11])],
                              [numpy_helper.from_array(a, name) for a, name in arrays])
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 14)])
    model.metadata_props.add(key="retain", value="tiny")
    return model


class PackShared(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source.onnx"
        self.output = self.root / "new.onnx"
        self.report = self.root / "report.json"
        self.model = _fixture()
        self.raw = self.model.SerializeToString()
        self.source.write_bytes(self.raw)
        for obj, attr, value in ((shared.resident, "MODEL", sha256(self.raw).hexdigest()),
                                 (shared, "_BLOCK", 47)):
            patcher = patch.object(obj, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def cli(self, report):
        return shared.main([str(self.source), "--output", str(self.output), "--report", str(report)])

    def test_self_contained_model_and_synthetic_outputs(self):
        self.assertEqual(self.cli(self.report), 0)
        data = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertEqual(self.source.read_bytes(), self.raw)
        self.assertEqual(data["source_sha256"], sha256(self.raw).hexdigest())
        self.assertEqual(data["source_bytes"], len(self.raw))
        written = self.output.read_bytes()
        self.assertEqual(data["output_sha256"], sha256(written).hexdigest())
        self.assertEqual(data["output_bytes"], len(written))
        self.assertEqual((data["matrix_count"], data["fp32_matrix_bytes"]), (2, 4 * (55 + 25)))
        self.assertEqual(data["table_shape"], [11, 5])
        self.assertEqual(data["shared_table_shape"], [5, 11])
        self.assertTrue(data["weights_exact"])
        self.assertFalse(data["inference_tested"])

        actual = onnx.load_model_from_string(written)
        onnx.checker.check_model(actual)
        self.assertEqual(actual.metadata_props, self.model.metadata_props)
        self.assertEqual(actual.graph.input, self.model.graph.input)
        self.assertEqual(actual.graph.output, self.model.graph.output)
        tensors = {t.name: t for t in actual.graph.initializer}
        self.assertEqual(set(tensors), {"bias", PROJ + ".resident", TABLE + ".resident"})
        for t in tensors.values():
            self.assertFalse(t.external_data or t.data_location)
            self.assertEqual(t.data_type, T.FLOAT)
        table, bias, proj = self.model.graph.initializer
        self.assertEqual(tensors["bias"], bias)
        self.assertEqual(tensors[PROJ + ".resident"].raw_data, proj.raw_data)
        self.assertEqual(tensors[TABLE + ".resident"].raw_data, numpy_helper.to_array(table).T.tobytes())
        ids = {"ids": np.array([[10, 0, 10], [4, 7, 1]], dtype="i8")}
        ref = ReferenceEvaluator(self.model).run(None, ids)[0]
        result = ReferenceEvaluator(actual).run(None, ids)[0]
        self.assertEqual(ref.tobytes(), result.tobytes())

    def test_reject_corrupt_staged_weights_and_metadata(self):
        emit = shared._emit
        for part in ("metadata", "table", "projection"):
            def corrupt(src, out, spans, prefix, headers):
                emit(src, out, spans, prefix, headers)
                offsets = {"metadata": 0, "table": len(prefix) + len(headers[TABLE]) + 3,
                           "projection": out.tell() - 1}
                out.seek(offsets[part])
                data = out.read(1)
                out.seek(-1, 1)
                out.write(bytes([data[0] ^ 1]))

            with self.subTest(part=part), patch.object(shared, "_emit", corrupt):
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    shared.pack(self.source, self.output)
                self.assertEqual(list(self.root.iterdir()), [self.source])
                self.assertEqual(self.source.read_bytes(), self.raw)

    def test_source_pinning_and_no_overwrite(self):
        with patch.object(shared.resident, "MODEL", "0" * 64):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                shared.pack(self.source, self.output)
        with self.assertRaises(ValueError):
            shared.pack(self.source, self.source)
        with redirect_stderr(StringIO()):
            self.assertEqual(self.cli(self.output), 2)
            self.assertEqual(self.cli(self.source), 2)
            self.assertFalse(self.output.exists())
        self.output.write_bytes(b"existing")
        with self.assertRaises(ValueError):
            shared.pack(self.source, self.output)
        self.assertEqual(self.source.read_bytes(), self.raw)
        self.assertEqual(self.output.read_bytes(), b"existing")

    def test_second_pin_failure_aborts_publication(self):
        first = shared.resident.pin(self.source)
        with patch.object(shared.resident, "pin", side_effect=[first, ValueError("changed")]):
            with self.assertRaisesRegex(ValueError, "changed"):
                shared.pack(self.source, self.output)
        self.assertEqual(list(self.root.iterdir()), [self.source])


if __name__ == "__main__":
    unittest.main()
