"""Use a tiny synthetic model, including its tied head, KV port and residual path."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
import onnxruntime as ort

from tools.qwen4 import inline_pack, smol_body as body


PROJ = "model.layers.0.attn.q_proj.MatMul.weight"
TABLE = body.TABLE
HEAD = body.HEAD


def fixture():
    port = helper.make_tensor_value_info
    tokens = ["batch_size", "sequence_length"]
    table = np.arange(24, dtype=np.float32).reshape(6, 4)
    table[0] = [1, -0., -3, .125]
    weights = np.array([[1, 2, 0, 3], [4, 1, 2, 3], [1, 0, 2, 1], [1, 2, 3, 0]], "f4")
    initial = [numpy_helper.from_array(table, TABLE), numpy_helper.from_array(weights, PROJ),
               numpy_helper.from_array(np.ones(4, "f4"), "scale")]
    inputs = [port("input_ids", T.INT64, tokens), port("attention_mask", T.INT64, ["batch_size", "total"]),
              port("position_ids", T.INT64, tokens), port("past_key_values.0.key", T.FLOAT, [1, 3, "past", 64])]
    outputs = [port("logits", T.FLOAT, [*tokens, 6]), port("present.0.key", T.FLOAT, [1, 3, "past", 64])]
    nodes = [
        helper.make_node("Gather", [TABLE, "input_ids"], ["embedding"], axis=0),
        helper.make_node("Transpose", [TABLE], [HEAD], perm=[1, 0]),
        helper.make_node("MatMul", ["embedding", PROJ], ["projected"]),
        helper.make_node("Add", ["embedding", "projected"], ["residual"]),
        helper.make_node("Identity", ["past_key_values.0.key"], ["present.0.key"]),
        helper.make_node("LayerNormalization", ["residual", "scale"], ["norm"]),
        helper.make_node("MatMul", ["norm", HEAD], ["logits"]),
    ]
    hints = [port(HEAD, T.FLOAT, [4, 6]), port("embedding", T.FLOAT, [*tokens, 4]),
             port("norm", T.FLOAT, [*tokens, 4]), port("projected", T.FLOAT, [*tokens, 4])]
    graph = helper.make_graph(nodes, "tiny", inputs, outputs, initial, value_info=hints)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    return model, table, weights


def cpu(blob, feed, matrices=None):
    opt = ort.SessionOptions()
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    if matrices:
        opt.add_external_initializers(list(matrices), list(matrices.values()))
    s = ort.InferenceSession(blob, opt, providers=["CPUExecutionProvider"],
                             enable_fallback=False, read_config_from_model=False)
    return s.run(None, feed)


class BodyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "tiny.onnx"
        self.model, self.table, self.weights = fixture()
        raw = self.model.SerializeToString()
        self.path.write_bytes(raw)
        self.digest = sha256(raw).hexdigest()
        for module, name, value in ((body, "_VOCAB", 6), (body, "_WIDTH", 4), (body, "_PROJECTIONS", 1),
                                    (body, "_TOTAL", self.table.nbytes + self.weights.nbytes),
                                    (body, "MODEL", self.digest), (body.smol_resident, "MODEL", self.digest)):
            active = patch.object(module, name, value)
            active.start()
            self.addCleanup(active.stop)

    def test_external_projection_hidden_and_kv_match_original_on_cpu(self):
        blob, matrices, table, layout = body.build(self.path)
        graph = onnx.ModelProto.FromString(blob).graph
        self.assertEqual(graph.input[0].name, "inputs_embeds")
        self.assertEqual(graph.output[0].name, "hidden")
        self.assertEqual(graph.input[1:], self.model.graph.input[1:])
        self.assertEqual(graph.output[1:], self.model.graph.output[1:])
        for port in (graph.input[0], graph.output[0]):
            self.assertEqual(port.type.tensor_type.elem_type, T.FLOAT)
            self.assertEqual([d.dim_param or d.dim_value for d in port.type.tensor_type.shape.dim],
                             ["batch_size", "sequence_length", 4])
        self.assertEqual([n.op_type for n in graph.node], ["MatMul", "Add", "Identity", "LayerNormalization"])
        self.assertEqual([p.name for p in graph.value_info], ["projected"])
        weight, = [v for v in graph.initializer if v.data_location == T.EXTERNAL]
        self.assertEqual(weight.name, PROJ)
        self.assertEqual(list(matrices), [PROJ])
        self.assertEqual(matrices[PROJ].device_name(), "cpu")
        np.testing.assert_array_equal(matrices[PROJ].numpy(), self.weights)
        self.assertEqual(table.shape, (4, 6))
        self.assertEqual(table.dtype, np.uint16)
        self.assertTrue(table.flags.c_contiguous)
        recovered = (table.astype("u4") << 16).view("f4")
        np.testing.assert_array_equal(recovered.T.view("u4"), self.table.view("u4"))
        self.assertEqual(layout["graph_sha256"], sha256(blob).hexdigest())
        self.assertEqual(layout["table_sha256"], sha256(table).hexdigest())
        self.assertEqual(layout["resident_bytes"], table.nbytes + self.weights.nbytes)
        self.assertEqual(layout["external_bytes"], self.weights.nbytes)
        self.assertEqual(layout["source"]["sha256"], self.digest)
        self.model.graph.output.append(helper.make_tensor_value_info(
            "norm", T.FLOAT, ["batch_size", "sequence_length", 4]))
        ids = np.array([[3, 0, 5]], "i8")
        feed = {"attention_mask": np.ones((1, 4), "i8"), "position_ids": np.arange(3, dtype="i8")[None, :],
                "past_key_values.0.key": np.arange(192, dtype="f4").reshape(1, 3, 1, 64)}
        _, present, norm = cpu(self.model.SerializeToString(), dict(feed, input_ids=ids))
        hidden, kv = cpu(blob, dict(feed, inputs_embeds=recovered.T[ids]), matrices)
        np.testing.assert_array_equal(hidden.view("u4"), norm.view("u4"))
        np.testing.assert_array_equal(kv.view("u4"), present.view("u4"))

    def test_verified_archive_alone_recreates_identical_body_and_table(self):
        original = body.build(self.path)
        archive = self.path.with_suffix(".aimon")
        with archive.open("wb") as stream:
            info = inline_pack.measure(self.path, archive=stream)
        self.path.unlink()
        restored = body.build(self.path, archive=archive)
        self.assertEqual(original[0], restored[0])
        np.testing.assert_array_equal(original[1][PROJ].numpy(), restored[1][PROJ].numpy())
        np.testing.assert_array_equal(original[2], restored[2])
        self.assertEqual(restored[3]["source"]["archive_sha256"], info["archive_sha256"])
        self.assertTrue(restored[3]["source"]["exact"])
        with patch.object(body, "MODEL", "0" * 64), self.assertRaises(ValueError):
            body.build(self.path, archive=archive)

    def test_high_words_require_finite_elements_and_all_zero_low_bits(self):
        with patch.object(body, "_VOCAB", 513):
            for bad in (np.nan, np.inf, np.float32(1 + 2**-23), np.float32(2**-149)):
                raw = np.ones((513, 4), "f4")
                raw[-1, -1] = bad
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "low 16 bits"):
                    body._high16(raw)
        for bad in (self.table.T, self.table[::-1], self.table.astype("f2")):
            with self.assertRaises(ValueError):
                body._high16(bad)

    def test_pin_coverage_and_unknown_table_consumers_rejected(self):
        with patch.object(body.smol_resident, "MODEL", "0" * 64), self.assertRaisesRegex(ValueError, "SHA"):
            body.build(self.path)
        with patch.object(body, "_PROJECTIONS", 2), self.assertRaisesRegex(ValueError, "coverage"):
            body.build(self.path)
        for bad in ("axis", "other", "head"):
            stripped, _ = body.compact_smol.split_model(self.path)
            if bad == "axis":
                stripped.graph.node[0].attribute[0].i = 1
            elif bad == "other":
                stripped.graph.node.append(helper.make_node("Identity", [HEAD], ["other"]))
            else:
                del stripped.graph.node[-1]
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                body._rewrite(stripped, {PROJ: self.weights.shape})
