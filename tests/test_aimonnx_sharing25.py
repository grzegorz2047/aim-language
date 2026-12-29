"""Synthetic, byte-level ONNX weight sharing. No runtime or accelerator."""

from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from onnx import helper as h, numpy_helper, TensorProto as T

from tools.qwen4 import aimonnx_sharing as sharing


def weight(name, data):
    return numpy_helper.from_array(np.asarray(data), name)


def ext(name, location, offset=0, size=16):
    t = T(name=name, data_type=T.FLOAT, dims=[2, 2], data_location=T.EXTERNAL)
    for k, v in (("location", location), ("offset", str(offset)), ("length", str(size))):
        t.external_data.add(key=k, value=v)
    return t


class SharingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "demo.onnx"
        self.w = np.arange(6, dtype="<f4").reshape(2, 3)

    def model(self, tensors, nodes=(), *, inputs=(), outputs=(), training=False):
        m = h.make_model(h.make_graph(nodes, "demo", inputs, outputs, tensors))
        if training:
            m.training_info.add().algorithm.name = "training"
        self.path.write_bytes(m.SerializeToString())
        return sharing.analyze(self.path)

    def test_existing_tied_table_and_gemm_transpose_do_not_save_disk_bytes(self):
        r = self.model([weight("W", self.w)], [
            h.make_node("Gather", ["W", "tokens"], ["emb"]),
            h.make_node("Transpose", ["W"], ["WT"]),
            h.make_node("MatMul", ["hidden", "WT"], ["logits"]),
            h.make_node("Gemm", ["hidden", "W"], ["scores"], transB=1),
            h.make_node("Gemm", ["WT", "x"], ["y"], transA=1)])
        self.assertEqual((r["payload_bytes"], r["avoidable_bytes"]), (24, 0))
        self.assertFalse(r["plan"] or r["duplicates"] or r["transposes"])
        table, = r["reuse"]
        self.assertEqual(table["views"][0]["perm"], [1, 0])
        self.assertEqual(table["views"][0]["output"], "WT")
        self.assertTrue(table["shared"])
        self.assertEqual([(x["op"], x["transposed"]) for x in table["consumers"]],
                         [("Gather", False), ("MatMul", True), ("Gemm", True), ("Gemm", False)])

    def test_preserve_negative_zero_and_distinct_nan_payloads_even_on_transpose(self):
        base = np.array([0x80000000, 0x7f801004, 0x7fc08010, 0], "<u4").reshape(2, 2)
        zero, nan = base.copy(), base.copy()
        zero[0, 0] = 0
        nan[0, 1] ^= 1
        r = self.model([weight(name, a.view("<f4")) for name, a in
                        (("a", base), ("b", base), ("t", base.T), ("z", zero), ("n", nan))])
        self.assertEqual(r["avoidable_bytes"], 32)
        self.assertEqual([(s["source"], s["target"]) for s in r["plan"]], [("a", "t"), ("a", "b")])

    def test_unequal_types_shapes_square_and_symmetric_matrices(self):
        s = np.zeros((2, 2), "<f4")
        r = self.model([weight("a", s), weight("b", s.T), weight("z", s.view("<i4")),
                        weight("row", s.reshape(1, 4)), weight("column", s.reshape(4, 1)),
                        weight("other", s.reshape(2, 1, 2))])
        self.assertEqual(r["duplicates"], [dict(source="a", target="b", bytes=16)])
        self.assertEqual(r["transposes"], [])
        self.assertEqual(r["avoidable_bytes"], 16)

    def test_reconstruct_chain_and_permutation_independent_plan(self):
        v = (self.w * 2).astype("<f2")
        tensors = [weight(n, a) for n, a in (("d", v.T), ("b", v.T), ("a", v), ("c", v))]
        one = self.model(tensors)
        two = self.model(list(reversed(tensors)))
        self.assertEqual(one["plan"], two["plan"])
        self.assertEqual(one["avoidable_bytes"], 36)
        self.assertEqual(one["duplicate_savings_bytes"] + one["transpose_savings_bytes"], 36)
        # Restore the entire original ONNX from the unchanged header, retained
        # ranges and plan. This also checks the order of dependent recipes.
        original = self.path.read_bytes()
        copy = bytearray(original)
        table = {s["name"]: s for s in two["tensors"]}
        for t in two["omit_ranges"]:
            self.assertIsNone(t["location"])
            start = t["offset"]
            copy[start:start+t["length"]] = bytes(t["length"])
        for action in two["plan"]:
            s, t = table[action["source"]], table[action["target"]]
            data = copy[s["offset"]:s["offset"]+s["length"]]
            if action["operation"] == "transpose":
                data = np.frombuffer(data, "V2").reshape(s["shape"]).T.tobytes()
            self.assertEqual(sha256(data).hexdigest(), t["sha256"])
            copy[t["offset"]:t["offset"]+t["length"]] = data
        self.assertEqual(copy, original)
        self.assertEqual(sha256(copy).hexdigest(), two["model_sha256"])

    def test_tiled_comparison_rejects_middle_byte_and_signature_collisions(self):
        v = np.arange(9*11, dtype="<u4").reshape(9, 11)
        wrong = v.T.copy()
        wrong[4, 4], wrong[5, 5] = wrong[5, 5], wrong[4, 4]  # Same sum and corner bytes.
        bit = v.copy()
        bit[4, 4] ^= 1
        with patch.object(sharing, "_CHUNK", 64), patch.object(sharing, "_read", wraps=sharing._read) as rd:
            r = self.model([weight("a", v), weight("b", wrong), weight("c", v.T), weight("d", bit)])
        self.assertEqual(r["plan"], [dict(operation="transpose", source="a", target="c", bytes=v.nbytes)])
        self.assertLessEqual(max(call.args[2] for call in rd.call_args_list), 64)

    def test_ports_quantized_weights_and_training_are_excluded(self):
        ts = [weight(n, self.w) for n in ("A", "B", "C")]
        r = self.model(ts, inputs=[h.make_tensor_value_info("A", T.FLOAT, [2, 3])],
                       outputs=[h.make_tensor_value_info("B", T.FLOAT, [2, 3])])
        self.assertFalse(r["plan"])
        self.assertFalse(self.model(ts, training=True)["plan"])
        q = self.w.astype("u1")
        r = self.model([weight("A", q), weight("B", q), weight("S", np.array(.5, "f")),
                        weight("T", np.array(.2, "f"))],
                       [h.make_node("DequantizeLinear", ["A", "S"], ["a"]),
                        h.make_node("DequantizeLinear", ["B", "T"], ["b"])])
        self.assertEqual(r["avoidable_bytes"], 0)
        self.assertTrue(all(x["excluded_from_plan"] for x in r["tensors"]))

    def test_scale_and_zero_point_through_non_matrix_views_are_protected(self):
        tensors, nodes = [], []
        for suffix in ("1", "2"):
            tensors.extend([weight("scale"+suffix, np.array(.5, "f")),
                            weight("zero"+suffix, np.array([0], "u1")),
                            weight("shape"+suffix, np.array([], "i8"))])
            nodes.extend([h.make_node("Identity", ["scale"+suffix], ["s"+suffix]),
                          h.make_node("Reshape", ["zero"+suffix, "shape"+suffix], ["tmp"+suffix]),
                          h.make_node("Identity", ["tmp"+suffix], ["z"+suffix]),
                          h.make_node("DequantizeLinear", ["x", "s"+suffix, "z"+suffix], ["out"+suffix])])
        report = self.model(tensors, nodes)
        self.assertEqual(report["plan"], [])
        self.assertEqual({t["name"] for t in report["tensors"] if t["excluded_from_plan"]},
                         {"scale1", "scale2", "zero1", "zero2"})

    def test_quantized_contrib_weights_and_ordinary_copies_are_distinguished(self):
        tensors = [weight(n, self.w.astype("u1")) for n in ("A", "B", "C", "D")]
        for op in ("QAttention", "QOrderedMatMul", "QEmbedLayerNormalization", "QMoE", "MatMulFpQ4"):
            with self.subTest(op=op):
                result = self.model(tensors, [h.make_node(op, ["x", n], ["y"+n], domain="com.microsoft")
                                               for n in ("A", "B")])
                self.assertEqual(result["plan"], [dict(operation="copy", source="C", target="D", bytes=6)])
                self.assertEqual([t["name"] for t in result["tensors"] if t["excluded_from_plan"]], ["A", "B"])

    def test_graph_port_exclusion_follows_only_the_data_input_of_a_view(self):
        tensors = [weight(n, self.w) for n in ("A", "B")]
        tensors.extend(weight(n, np.array([3, 2], "<i8")) for n in ("shapeA", "shapeB"))
        nodes = [h.make_node("Reshape", [n, "shape"+n], ["out"+n]) for n in ("A", "B")]
        report = self.model(tensors, nodes, outputs=[h.make_tensor_value_info("outA", T.FLOAT, [3, 2])])
        self.assertEqual(report["plan"], [dict(operation="copy", source="shapeA", target="shapeB", bytes=16)])
        self.assertEqual(report["tensors"][0]["excluded_from_plan"], "graph port")

    def test_digest_alone_never_justifies_a_copy(self):
        fingerprint = sharing._fingerprint

        def collide(model, span):
            fingerprint(model, span)
            span.digest = "0"*64

        with patch.object(sharing, "_fingerprint", collide), self.assertRaisesRegex(ValueError, "full payload"):
            self.model([weight("a", self.w), weight("b", self.w + 1)])

    def test_packed_integers_use_actual_wire_bytes_and_no_raw_alias(self):
        values = [-1, 200, 300, 0]
        ts = [h.make_tensor(name, T.INT64, (2, 2), values) for name in ("A", "B")]
        r = self.model([*ts, weight("raw", np.array(values, "<i8").reshape(2, 2))])
        self.assertEqual(r["avoidable_bytes"], 15)  # 10 + 2 + 2 + 1 varint bytes.
        self.assertEqual(r["retained_payload_bytes"], 15 + 32)
        self.assertEqual(r["plan"], [dict(operation="copy", source="A", target="B", bytes=15)])

    def test_constant_typed_float_and_nested_names_are_distinct(self):
        branch = h.make_graph([], "then", [], [], [weight("A", self.w)])
        nodes = [h.make_node("Constant", [], ["B"], value=weight("", self.w)),
                 h.make_node("If", ["cond"], ["z"], then_branch=branch, else_branch=branch)]
        r = self.model([h.make_tensor("A", T.FLOAT, [2, 3], self.w.ravel())], nodes)
        self.assertEqual((r["initializer_count"], r["constant_count"], r["analyzed_count"]), (1, 1, 2))
        self.assertEqual(r["plan"], [dict(operation="copy", source="A", target="B", bytes=24)])

    def test_external_alias_and_partial_overlap_count_the_union_only(self):
        file = self.root / "weights.bin"
        file.write_bytes(bytes(24))
        r = self.model([ext("A", file.name), ext("B", file.name), ext("C", file.name, 8)])
        self.assertEqual(r["storage_aliases"], [dict(source="A", target="B", bytes=16, avoidable_bytes=0)])
        self.assertEqual((r["payload_bytes"], r["unique_payload_bytes"]), (48, 24))
        self.assertEqual((r["already_shared_bytes"], r["retained_payload_bytes"], r["avoidable_bytes"]),
                         (24, 16, 8))
        self.assertEqual(r["omit_ranges"], [dict(location=file.name, offset=16, length=8)])
        self.assertEqual(file.read_bytes(), bytes(24))
        file.write_bytes(self.w[:, :2].T.copy().tobytes())
        r = self.model([weight("A", self.w[:, :2]), ext("C", file.name)])
        self.assertEqual((r["transpose_savings_bytes"], r["avoidable_bytes"]), (16, 16))

    def test_reject_unsafe_missing_truncated_or_ambiguous_stores(self):
        (self.root / "short").write_bytes(bytes(15))
        for location in ("../escape", "C:/evil", "x:alt", "short", "missing", self.path.name):
            with self.subTest(location=location), self.assertRaises(ValueError):
                self.model([ext("W", location)])
        with self.assertRaises(ValueError):
            self.model([weight("W", self.w), weight("W", self.w)])
        bad = weight("W", self.w)
        bad.raw_data = bad.raw_data[:-1]
        with self.assertRaises(ValueError):
            self.model([bad])
        with self.assertRaises(ValueError):
            self.model([], [h.make_node("Constant", [], ["w"], value=ext("W", "../escape"))])

    def test_transpose_permutation_and_custom_domain_are_not_inferred_from_the_name(self):
        nodes = [h.make_node("Transpose", ["a"], ["b"], perm=[0, 1]),
                 h.make_node("MatMul", ["x", "b"], ["y"]),
                 h.make_node("Transpose", ["a"], ["custom"], domain="other")]
        r = self.model([weight("a", self.w)], nodes)
        self.assertFalse(any(c["transposed"] for c in r["reuse"][0]["consumers"]))
        self.assertEqual(len(r["reuse"][0]["views"]), 1)

    def test_cli_writes_new_json_and_never_opens_a_runtime(self):
        self.model([weight("A", self.w), weight("B", self.w)])
        original = self.path.read_bytes()
        out = self.root / "sharing.json"
        args = [str(self.path), "--output", str(out), "--no-plan"]
        self.assertEqual(sharing.main(args), 0)
        saved = out.read_bytes()
        self.assertNotIn("plan", json.loads(saved))
        self.assertNotIn("omit_ranges", json.loads(saved))
        with redirect_stderr(StringIO()):
            self.assertEqual(sharing.main(args), 2)
        self.assertEqual(saved, out.read_bytes())
        self.assertEqual(original, self.path.read_bytes())
