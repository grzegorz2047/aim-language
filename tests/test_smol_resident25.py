"""CPU-only controls for the shared token table and resident SmolLM2 matrices."""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from onnx import helper, numpy_helper, TensorProto as T
import onnxruntime as ort

from tools.qwen4 import smol_resident as resident


TABLE, HEAD = resident.TABLE, resident.HEAD
ATTN = "model.layers.0.self_attn.q_proj.MatMul.weight"
UP = "model.layers.0.mlp.up_proj.MatMul.weight"
DOWN = "model.layers.0.mlp.down_proj.MatMul.weight"
IDS = np.array([[3, 0, 3], [2, 1, 0]], "i8")


def weights():
    # UP needs one scale per output column, DOWN one per contracted row.
    up = np.array([[2**-23, 512, -2, 4], [-2**-22, 256, 1, 2],
                   [2**-24, -256, -0., 1]], "f4")
    return {
        TABLE: np.array([[1, -0., 2], [3, 2, -1], [1, 2, 3], [2, -1, 1]], "f4") * 2**-18,
        ATTN: np.array([[1, 2, 1], [-1, 2, 3], [3, 1, 2]], "f4") * 2**-16,
        UP: up, DOWN: up.T.copy(),
    }


def graph(matrices=None):
    nodes = [
        helper.make_node("Gather", [TABLE, "input_ids"], ["embedding"], axis=0),
        helper.make_node("MatMul", ["embedding", ATTN], ["attn"]),
        helper.make_node("MatMul", ["attn", UP], ["up"]),
        helper.make_node("MatMul", ["up", DOWN], ["down"]),
        helper.make_node("Transpose", [TABLE], [HEAD], perm=[1, 0]),
        helper.make_node("MatMul", ["down", HEAD], ["logits"]),
    ]
    ports = [("embedding", 3), ("attn", 3), ("up", 4), ("down", 3), ("logits", 4)]
    inputs = [helper.make_tensor_value_info("input_ids", T.INT64, ["batch", "seq"])]
    outputs = [helper.make_tensor_value_info(name, T.FLOAT, ["batch", "seq", n])
               for name, n in ports]
    tensors = [numpy_helper.from_array(a, name) for name, a in (matrices or {}).items()]
    g = helper.make_graph(nodes, "tiny", inputs, outputs, tensors)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)], ir_version=9)


def run_cpu(model, data=None, external=False):
    options = ort.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    feed = {"input_ids": IDS}
    if external:
        held = [ort.OrtValue.ortvalue_from_numpy(a) for a in data.values()]
        options.add_external_initializers(list(data), held)
    elif data:
        feed.update(data)
    session = ort.InferenceSession(model.SerializeToString(), options,
                                   providers=["CPUExecutionProvider"])
    return session.run(None, feed)


class Resident(unittest.TestCase):
    def test_split_rechecks_digest_even_with_restored_size_and_mtime(self):
        raw = graph(weights()).SerializeToString()
        with TemporaryDirectory() as tmp, patch.object(resident, "MODEL", sha256(raw).hexdigest()):
            path = Path(tmp) / "tiny.onnx"
            path.write_bytes(raw)
            before = path.stat()
            _, spans = resident.split_model(path)
            _, proof = resident.split_file(path, lambda name, array: None)
            self.assertEqual(proof["sha256"], resident.MODEL)

            def replace_byte(name, array):
                if name == DOWN:
                    offset = spans[TABLE][1]
                    with path.open("r+b") as f:
                        f.seek(offset)
                        f.write(bytes([raw[offset] ^ 1]))
                    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))

            with self.assertRaisesRegex(ValueError, "SHA-256"):
                resident.split_file(path, replace_byte)
            self.assertEqual(resident._snapshot(path.stat()), resident._snapshot(before))

    def test_validate_token_table_axis_permutation_and_indices_before_rewrite(self):
        layout = {key: resident.payload(key, a, "bound")[1] for key, a in weights().items()}
        for axis in (None, -2):
            model = graph()
            del model.graph.node[4].attribute[:]
            if axis is None:
                del model.graph.node[0].attribute[:]
            else:
                model.graph.node[0].attribute[0].i = axis
            resident.rewrite(model, layout)
        for index, key, value in ((0, "axis", 1), (0, "axis", -1), (0, "axis", 0.),
                                  (4, "perm", [0, 1]), (4, "perm", [1])):
            model = graph()
            model.graph.node[index].attribute[0].CopyFrom(helper.make_attribute(key, value))
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                resident.rewrite(model, layout)
        for shape in (None, [], [3], [1, 2, 1]):
            model = graph()
            model.graph.input[0].CopyFrom(helper.make_tensor_value_info("input_ids", T.INT64, shape))
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "rank-2"):
                resident.rewrite(model, layout)

    def test_reject_untransposed_table_even_with_one_valid_head(self):
        layout = {key: resident.payload(key, a, "half")[1] for key, a in weights().items()}
        for inputs in ([TABLE, "embedding"], ["up", TABLE]):
            model = graph()
            model.graph.node.append(helper.make_node("MatMul", inputs, ["bad"]))
            with self.subTest(inputs=inputs), self.assertRaisesRegex(ValueError, "MatMul"):
                resident.rewrite(model, layout, post=True)

    def test_payload_modes_bitwise_including_negative_zero_and_fallback(self):
        scales = {TABLE: (), ATTN: (), UP: (1, 4), DOWN: (4, 1)}
        for mode in ("bound", "half", "mlp"):
            for name, array in weights().items():
                with self.subTest(mode=mode, name=name):
                    data, spec = resident.payload(name, array, mode)
                    self.assertTrue(data.flags.c_contiguous)
                    self.assertEqual(spec.shape, array.shape)
                    restored = data.T if name == TABLE else data
                    if mode == "half" or (mode == "mlp" and name in (UP, DOWN)):
                        self.assertEqual(data.dtype, np.float16)
                        self.assertEqual(spec.scale.shape, scales[name])
                        restored = restored.astype("f4") * spec.scale
                    else:
                        self.assertIsNone(spec.scale)
                        self.assertEqual(data.dtype, np.float32)
                    np.testing.assert_array_equal(restored.view("u4"), array.view("u4"))
        raw = np.array([[1 + 2**-23, -0.]], "f4")
        data, spec = resident.payload(UP, raw, "half")
        self.assertIsNone(spec.scale)
        np.testing.assert_array_equal(data.view("u4"), raw.view("u4"))

    def test_reject_invalid_payload_and_inexact_encoder(self):
        x = np.array([[1., -0.], [3., 2.]], "f4")
        for array, mode in ((x, "bad"), (x[0], "half"), (x.astype("f8"), "bound")):
            with self.assertRaises(ValueError):
                resident.payload(UP, array, mode)
        half = x.astype("f2")
        for invalid in ((half, np.float32(2)), (half, np.ones((2, 2), "f4")),
                        (np.abs(half), np.float32(1))):
            with patch("tools.qwen4.half_exact.encode", return_value=invalid):
                with self.assertRaises(ValueError):
                    resident.payload(UP, x, "half")

    def check_rewrite(self, matrices, mode, post, external):
        data, layout = {}, {}
        for name, a in matrices.items():
            data[name + ".resident"], layout[name] = resident.payload(name, a, mode)
        model = resident.rewrite(graph(), layout, post=post, external=external)
        ports = {p.name for p in model.graph.input}
        self.assertEqual(ports, {"input_ids"} if external else {"input_ids", *data})
        constants = {t.name: t for t in model.graph.initializer if t.data_location == T.EXTERNAL}
        self.assertEqual(set(constants), set(data) if external else set())
        for name, t in constants.items():
            self.assertFalse(t.HasField("raw_data") or t.float_data)
            self.assertEqual(tuple(t.dims), data[name].shape)
            self.assertEqual(int({e.key: e.value for e in t.external_data}["length"]),
                             data[name].nbytes)
        producer = {n.output[0]: n for n in model.graph.node}
        if mode != "bound":
            # Only a column multiplier can cross the contraction unchanged.
            self.assertEqual(producer["up"].op_type, "Mul" if post else "MatMul")
            self.assertEqual(producer["down"].op_type, "MatMul")
            self.assertEqual(producer[producer["down"].input[1]].op_type, "Mul")
        if mode == "half":
            self.assertEqual(producer["attn"].op_type, "Mul" if post else "MatMul")
            scale = layout[TABLE].scale.T
            moved = post and (not scale.ndim or scale.shape[0] == 1)
            self.assertEqual(producer["logits"].op_type, "Mul" if moved else "MatMul")
        original = run_cpu(graph(matrices))
        actual = run_cpu(model, data, external)
        np.testing.assert_array_equal(original[0].view("u4"), matrices[TABLE][IDS].view("u4"))
        for ref, out in zip(original, actual, strict=True):
            np.testing.assert_array_equal(out.view("u4"), ref.view("u4"))

    def test_cpu_all_modes_bound_and_external_before_and_after_matmul(self):
        for mode in ("bound", "half", "mlp"):
            for external in (False, True):
                for post in (False, True):
                    with self.subTest(mode=mode, external=external, post=post):
                        self.check_rewrite(weights(), mode, post, external)

    def test_table_gather_and_tied_head_use_transposed_scales(self):
        matrices = weights()
        for shape, table in (((4, 1), matrices[DOWN]), ((1, 3), matrices[UP][:, :3])):
            if len(table) != 4:
                table = np.vstack((table, table[:1]))
            matrices[TABLE] = table
            self.assertEqual(resident.payload(TABLE, table, "half")[1].scale.shape, shape)
            for post in (False, True):
                with self.subTest(shape=shape, post=post):
                    self.check_rewrite(matrices, "half", post, external=True)

    def test_reject_extra_consumer_duplicate_lookup_or_missing_projection(self):
        layout = {key: resident.payload(key, a, "bound")[1] for key, a in weights().items()}
        for node in (helper.make_node("Identity", [UP], ["unhandled"]),
                     helper.make_node("Gather", [TABLE, "input_ids"], ["extra"])):
            model = graph()
            model.graph.node.append(node)
            with self.assertRaises(ValueError):
                resident.rewrite(model, layout)
        model = graph()
        del model.graph.node[2]
        with self.assertRaises(ValueError):
            resident.rewrite(model, layout)


if __name__ == "__main__":
    unittest.main()
