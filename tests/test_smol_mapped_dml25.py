"""Synthetic session image and CPU controls for the reattached ONNX table."""

import gc
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
import onnxruntime as ort

from tools.qwen4 import smol_body as body, smol_mapped as mapped, smol_mapped_dml as dml
from tools.qwen4 import smol_external_dml as external


PROJ = "model.layers.0.proj.MatMul.weight"


def _fixture():
    table = np.arange(32, dtype="f4").reshape(8, 4)
    table[0] = [1., -0., .125, -2.]
    weights = np.eye(4, dtype="f4")
    weights[1, 0] = np.nextafter(np.float32(0.5), np.float32(1.))
    p, node = helper.make_tensor_value_info, helper.make_node
    tokens = ["batch_size", "sequence_length"]
    inputs = [p("input_ids", T.INT64, tokens), p("past_key_values.0.key", T.FLOAT, [1, 3, 1, 64])]
    outputs = [p("logits", T.FLOAT, [*tokens, 8]), p("present.0.key", T.FLOAT, [1, 3, 1, 64])]
    g = helper.make_graph([
        node("Gather", [body.TABLE, "input_ids"], ["embedding"], axis=0),
        node("Transpose", [body.TABLE], [body.HEAD], perm=[1, 0]),
        node("MatMul", ["embedding", PROJ], ["z"]),
        node("Add", ["embedding", "z"], ["state"]),
        node("Identity", ["past_key_values.0.key"], ["present.0.key"]),
        node("MatMul", ["state", body.HEAD], ["logits"]),
    ], "tiny", inputs, outputs, [numpy_helper.from_array(table, body.TABLE),
                                numpy_helper.from_array(weights, PROJ)])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=9), table, weights


def _cpu(blob, values=None):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if values:
        opt.add_external_initializers(list(values), list(values.values()))
    return ort.InferenceSession(blob, opt, providers=["CPUExecutionProvider"])


class MappedDirectML(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(gc.collect)
        self.source = Path(tmp.name) / "tiny.onnx"
        self.path = self.source.with_suffix(".aimmap")
        self.model, self.table, self.weights = _fixture()
        self.raw = self.model.SerializeToString()
        self.source.write_bytes(self.raw)
        pin = sha256(self.raw).hexdigest()
        total = self.table.nbytes + self.weights.nbytes
        for p in (patch.multiple(body, _WIDTH=4, _VOCAB=8, _PROJECTIONS=1, _TOTAL=total, MODEL=pin),
                  patch.object(body.smol_resident, "MODEL", pin)):
            p.start()
            self.addCleanup(p.stop)
        self.image = mapped.pack(self.source, self.path)
        self.digest = self.image["mapped"]["sha256"]
        self.source.unlink()

    def test_graph_reuses_one_transposed_table_and_keeps_mapped_projection(self):
        loaded = mapped.load(self.path, self.digest)
        with patch.object(mapped, "load", return_value=loaded) as load:
            blob, values, layout = dml.build(self.path, self.digest)
            load.assert_called_once_with(self.path, self.digest)
        self.assertEqual(layout["image"], self.image)
        self.assertEqual(layout["graph_sha256"], sha256(blob).hexdigest())
        self.assertEqual(layout["graph_bytes"], len(blob))
        self.assertEqual(layout["table_sha256"], sha256(self.table.T.tobytes()).hexdigest())
        self.assertEqual(layout["table_bytes"], self.table.nbytes)
        self.assertEqual(layout["table_shape"], [4, 8])
        self.assertEqual(layout["resident_bytes"], self.weights.nbytes + self.table.nbytes)
        self.assertEqual(layout["external_count"], 2)
        json.dumps(layout, allow_nan=False)
        self.assertIs(values[PROJ], loaded[1][PROJ])
        self.assertIsInstance(values[PROJ].numpy(), np.memmap)
        self.assertEqual(values[PROJ].numpy().tobytes(), self.weights.tobytes())
        self.assertEqual(values[dml._TABLE].numpy().tobytes(), self.table.T.tobytes())
        self.assertEqual(set(values), {PROJ, dml._TABLE})
        model = onnx.ModelProto.FromString(blob)
        g = model.graph
        self.assertEqual(g.input, self.model.graph.input)
        self.assertEqual(g.output, self.model.graph.output)
        self.assertEqual([n.op_type for n in g.node], ["Gather", "Transpose", "MatMul", "Add", "Identity", "MatMul"])
        self.assertEqual(list(g.node[0].input), [dml._TABLE, "input_ids"])
        self.assertEqual(g.node[0].attribute[0].i, 1)
        self.assertEqual(list(g.node[1].attribute[0].ints), [1, 2, 0])
        self.assertEqual(list(g.node[-1].input), ["hidden", dml._TABLE])
        self.assertEqual([t.name for t in g.initializer], [PROJ, dml._TABLE])
        # Materialize only this tiny control for the ONNX checker.
        for tensor in g.initializer:
            self.assertEqual(tensor.data_location, T.EXTERNAL)
            self.assertFalse(tensor.raw_data)
            tensor.CopyFrom(numpy_helper.from_array(values[tensor.name].numpy(), tensor.name))
        onnx.checker.check_model(model, full_check=True)

    def test_cpu_logits_and_kv_match_for_prefill_and_decode_without_source(self):
        blob, bindings, _ = dml.build(self.path, self.digest)
        original = _cpu(self.raw)
        actual = _cpu(blob, bindings)
        bindings.clear()
        gc.collect()
        for ids in ([[0]], [[7, 0, 7], [2, 3, 4]], [[-8, -1]]):
            feed = {"input_ids": np.array(ids, dtype="i8"),
                    "past_key_values.0.key": np.arange(192, dtype="f4").reshape(1, 3, 1, 64)}
            for a, b in zip(original.run(None, feed), actual.run(None, feed), strict=True):
                self.assertEqual(a.shape, b.shape)
                self.assertEqual(a.tobytes(), b.tobytes())

    def test_ort_reads_staged_fp32_offsets_directly(self):
        directory = self.path.parent / "staged"
        report = external.pack(self.path, self.digest, directory)
        self.assertEqual(report["mapped_sha256"], self.digest)
        with external.verified(directory, report["sha256"]) as (path, layout):
            self.assertEqual(layout["sizes"]["weights.bin"], 4096 + self.table.nbytes)
            session = _cpu(path)
            original = _cpu(self.raw)
            feed = {"input_ids": np.array([[0, 3, 5]], dtype="i8"),
                    "past_key_values.0.key": np.arange(192, dtype="f4").reshape(1, 3, 1, 64)}
            for a, b in zip(original.run(None, feed), session.run(None, feed), strict=True):
                self.assertEqual(a.tobytes(), b.tobytes())
            if os.name == "nt":
                for name in layout["sizes"]:
                    with self.assertRaises(PermissionError), (directory / name).open("r+b"):
                        self.fail("Concurrent write allowed")
        with self.assertRaises(FileExistsError):
            external.pack(self.path, self.digest, directory)

    def test_staged_digest_covers_graph_and_weights(self):
        directory = self.path.parent / "staged"
        report = external.pack(self.path, self.digest, directory)
        for name in ("model.onnx", "weights.bin"):
            path = directory / name
            data = path.read_bytes()
            path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "SHA-256"), external.verified(directory, report["sha256"]):
                self.fail("Accepted damaged bundle")
            path.write_bytes(data)
        with self.assertRaises(ValueError), external.verified(directory, ""):
            self.fail("Missing digest")

    def test_partial_or_unverified_bundle_never_becomes_visible(self):
        directory = self.path.parent / "staged"
        before = set(directory.parent.iterdir())
        write = external._write

        def partial(tmp, blob, bindings):
            self.assertFalse(directory.exists())
            self.assertEqual(tmp.parent.parent, directory.parent)
            (tmp / "model.onnx").write_bytes(b"partial")
            raise OSError("disk full")

        def incorrect_digest(tmp, blob, bindings):
            write(tmp, blob, bindings)
            self.assertFalse(directory.exists())
            return "0" * 64

        for fault, error in ((partial, OSError), (incorrect_digest, ValueError)):
            with (self.subTest(fault=fault.__name__), patch.object(external, "_write", fault),
                  self.assertRaises(error)):
                external.pack(self.path, self.digest, directory)
            self.assertEqual(set(directory.parent.iterdir()), before)
        report = external.pack(self.path, self.digest, directory)
        self.assertEqual(set(directory.parent.iterdir()), before | {directory})
        self.assertEqual(set(report["sizes"]), {"model.onnx", "weights.bin"})

    def test_destination_created_during_publication_is_preserved(self):
        publish = external._publish
        before = set(self.path.parent.iterdir())
        for kind in ("empty", "populated", "file"):
            directory = self.path.parent / kind

            def race(staged, destination):
                self.assertEqual(destination, directory)
                self.assertFalse(destination.exists())
                if kind == "file":
                    destination.write_bytes(b"other")
                else:
                    destination.mkdir()
                    if kind == "populated":
                        (destination / "model.onnx").write_bytes(b"other")
                publish(staged, destination)

            with (self.subTest(kind=kind), patch.object(external, "_publish", race),
                  self.assertRaises(OSError)):
                external.pack(self.path, self.digest, directory)
            before.add(directory)
            self.assertEqual(set(directory.parent.iterdir()), before)
            if kind == "file":
                self.assertEqual(directory.read_bytes(), b"other")
            elif kind == "empty":
                self.assertEqual(list(directory.iterdir()), [])
            else:
                self.assertEqual(list(directory.iterdir()), [directory / "model.onnx"])
                self.assertEqual((directory / "model.onnx").read_bytes(), b"other")

    def test_bad_image_or_ambiguous_graph_never_yields_bindings(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            dml.build(self.path, "0"*64)
        original, matrices, table, image = mapped.load(self.path, self.digest)
        invalid = onnx.ModelProto.FromString(original)
        invalid.graph.initializer.add(name=dml._TABLE, data_type=T.INT32)
        bad = table.copy()
        bad[0, 0] = 0x7f80
        for blob, values, words in ((invalid.SerializeToString(), matrices, table),
                                    (original, {}, table), (original, matrices, bad),
                                    (original, matrices, table.T)):
            with patch.object(mapped, "load", return_value=(blob, values, words, image)):
                with self.assertRaises(ValueError):
                    dml.build(self.path, self.digest)
