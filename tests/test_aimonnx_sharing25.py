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

    def test_packed_views_exclude_weights_and_scales_but_not_ordinary_copies(self):
        tensors = [weight(n, self.w.astype("u1")) for n in ("A", "B", "C", "D")]
        tensors.extend(weight(n, np.array(.5, "f")) for n in ("s", "t"))
        for op in ("MatMulPacked", "GatherPacked", "MoEPacked"):
            with self.subTest(op=op):
                result = self.model(tensors, [
                    h.make_node("Transpose", ["A"], ["at"]),
                    h.make_node("Flatten", ["at"], ["flat"]),
                    h.make_node("Cast", ["s"], ["fp16"], to=T.FLOAT16),
                    h.make_node(op, ["x", "flat", "B", "fp16"], ["out"], domain="com.microsoft")])
                self.assertEqual(result["plan"], [dict(operation="copy", source="C", target="D", bytes=6)])
                self.assertEqual([t["name"] for t in result["tensors"] if t["excluded_from_plan"]],
                                 ["A", "B", "s"])

    def test_if_captures_external_weights_and_distinguishes_sibling_views(self):
        shard = self.root / "weights.bin"
        shard.write_bytes(bytes(48))
        outputs = [h.make_tensor_value_info("y", T.FLOAT, [2, 2])]
        then = h.make_graph([h.make_node("Transpose", ["alias"], ["tmp"]),
                             h.make_node("MatMul", ["x", "tmp"], ["y"])], "then", [], outputs)
        other = h.make_graph([h.make_node("Identity", ["alias"], ["tmp"]),
                              h.make_node("MatMulPacked", ["x", "tmp"], ["y"], domain="com.microsoft")],
                             "else", [], outputs)
        result = self.model([ext(n, shard.name, i * 16) for i, n in enumerate("ABC")], [
            h.make_node("Identity", ["A"], ["alias"]),
            h.make_node("If", ["cond"], ["z"], then_branch=then, else_branch=other)])
        self.assertEqual(result["plan"], [dict(operation="copy", source="B", target="C", bytes=16)])
        self.assertEqual(result["tensors"][0]["excluded_from_plan"], "quantized operator")
        reuse, = result["reuse"]
        self.assertTrue(reuse["shared"])
        self.assertEqual(len({u["subgraph"] for u in reuse["consumers"]}), 2)
        self.assertEqual({u["op"]: u["transposed"] for u in reuse["consumers"]},
                         {"MatMulPacked": False, "MatMul": True})

    def test_subgraph_returned_view_counts_once_and_single_capture_is_visible(self):
        outputs = [h.make_tensor_value_info("y", T.FLOAT, [3, 2])]
        then = h.make_graph([h.make_node("Transpose", ["A"], ["y"])], "then", [], outputs)
        other = h.make_graph([h.make_node("GatherPacked", ["B", "C"], ["y"], domain="com.microsoft")],
                             "else", [], outputs)
        other.sparse_initializer.append(h.make_sparse_tensor(
            weight("C", np.array([1], "i8")), weight("", np.array([0], "i8")), [3]))
        result = self.model([weight(n, self.w) for n in ("A", "B", "C", "D")], [
            h.make_node("MatMul", ["x", "A"], ["main"]),
            h.make_node("If", ["cond"], ["z"], then_branch=then, else_branch=other)])
        self.assertEqual(result["plan"], [dict(operation="copy", source="C", target="D", bytes=24)])
        first, second = result["reuse"]
        self.assertTrue(first["shared"])
        self.assertEqual([u["op"] for u in first["consumers"]], ["MatMul"])
        output, = first["subgraph_outputs"]
        self.assertEqual((output["value"], output["output"], output["transposed"]), ("y", 0, True))
        self.assertFalse(second["shared"])
        self.assertEqual(second["consumers"][0]["op"], "GatherPacked")
        self.assertNotEqual(second["consumers"][0]["subgraph"], output["subgraph"])

    def test_loop_lexical_capture_ignores_local_formal_and_local_weight(self):
        tensors = [weight(n, self.w) for n in ("A", "B", "C", "D", "E")]
        shape = [2, 3]
        body = h.make_graph([
            h.make_node("Constant", [], ["C"], value=weight("", self.w)),
            h.make_node("Identity", ["D"], ["tmp"]),
            h.make_node("MoEPacked", ["A", "B", "C", "tmp"], ["out"], domain="com.microsoft"),
            h.make_node("Identity", ["condition"], ["next"])], "body",
            [h.make_tensor_value_info("i", T.INT64, []), h.make_tensor_value_info("condition", T.BOOL, []),
             h.make_tensor_value_info("A", T.FLOAT, shape)],
            [h.make_tensor_value_info("next", T.BOOL, []), h.make_tensor_value_info("out", T.FLOAT, shape)],
            [weight("B", self.w)])
        result = self.model(tensors, [h.make_node("MatMul", ["x", "D"], ["main"]),
                                      h.make_node("Loop", ["n", "cond", "E"], ["z"], body=body)])
        self.assertEqual([t["name"] for t in result["tensors"] if t["excluded_from_plan"]], ["D", "E"])
        self.assertEqual([t["target"] for t in result["plan"]], ["B", "C"])
        reuse, = result["reuse"]
        self.assertEqual((reuse["name"], reuse["shared"]), ("D", True))
        self.assertEqual([u["op"] for u in reuse["consumers"]], ["MatMul", "MoEPacked"])

    def test_nested_capture_through_parent_view_and_quantization_annotation(self):
        tensors = [weight(n, self.w) for n in ("A", "B", "C", "D")]
        inner = h.make_graph([h.make_node("Reshape", ["alias", "shape"], ["candidate"])],
                             "inner", [], [])
        ann = inner.quantization_annotation.add(tensor_name="candidate")
        ann.quant_parameter_tensor_names.add(key="SCALE_TENSOR", value="B")
        outer = h.make_graph([h.make_node("Identity", ["A"], ["alias"]),
                              h.make_node("If", ["cond"], ["out"], then_branch=inner)], "outer", [], [])
        result = self.model(tensors, [h.make_node("If", ["cond"], ["z"], then_branch=outer)])
        self.assertEqual([t["name"] for t in result["tensors"] if t["excluded_from_plan"]], ["A", "B"])
        self.assertEqual(result["plan"], [dict(operation="copy", source="C", target="D", bytes=24)])

    def test_nested_local_payload_is_not_decoded_and_external_local_is_rejected(self):
        def branch(t):
            return h.make_node("If", ["cond"], ["y"], then_branch=h.make_graph(
                [h.make_node("GatherPacked", ["A", "i"], ["z"], domain="com.microsoft")],
                "local", [], [], [t]))
        tensors = [weight(n, self.w) for n in ("A", "B")]
        with patch.object(sharing, "_metadata", wraps=sharing._metadata) as metadata:
            result = self.model(tensors, [branch(weight("A", np.zeros(8192, "f")))])
        self.assertEqual(result["avoidable_bytes"], self.w.nbytes)
        self.assertLess(max(c.args[2] - c.args[1] for c in metadata.call_args_list), 1024)
        with self.assertRaisesRegex(ValueError, "External data outside"):
            self.model(tensors, [branch(ext("A", "weights.bin"))])

    def test_graph_port_exclusion_follows_only_the_data_input_of_a_view(self):
        tensors = [weight(n, self.w) for n in ("A", "B")]
        tensors.extend(weight(n, np.array([3, 2], "<i8")) for n in ("shapeA", "shapeB"))
        nodes = [h.make_node("Reshape", [n, "shape"+n], ["out"+n]) for n in ("A", "B")]
        report = self.model(tensors, nodes, outputs=[h.make_tensor_value_info("outA", T.FLOAT, [3, 2])])
        self.assertEqual(report["plan"], [dict(operation="copy", source="shapeA", target="shapeB", bytes=16)])
        self.assertEqual(report["tensors"][0]["excluded_from_plan"], "graph port")

    def test_slice_to_loop_and_second_split_output_to_scan_protect_data_only(self):
        tensors = [weight(n, self.w) for n in ("A", "B", "C", "D")]
        tensors.extend(weight(n, np.array([v], "i8")) for n, v in (("start", 0), ("end", 2)))
        info = h.make_tensor_value_info
        loop = h.make_graph([h.make_node("Identity", ["cond_in"], ["cond_out"]),
                             h.make_node("Identity", ["state"], ["next"])], "loop",
                            [info("i", T.INT64, []), info("cond_in", T.BOOL, []), info("state", T.FLOAT, [2, 3])],
                            [info("cond_out", T.BOOL, []), info("next", T.FLOAT, [2, 3])])
        scan = h.make_graph([h.make_node("Identity", ["row"], ["out"])], "scan",
                            [info("row", T.FLOAT, [3])], [info("out", T.FLOAT, [3])])
        result = self.model(tensors, [
            h.make_node("Slice", ["A", "start", "end"], ["s"]),
            h.make_node("Loop", ["n", "cond", "s"], ["final"], body=loop),
            h.make_node("Split", ["B"], ["first", "second"], num_outputs=2),
            h.make_node("Scan", ["second"], ["scanned"], body=scan, num_scan_inputs=1)])
        self.assertEqual(result["plan"], [dict(operation="copy", source="C", target="D", bytes=24)])
        self.assertEqual([t["name"] for t in result["tensors"] if t["excluded_from_plan"]], ["A", "B"])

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

    def test_quantized_range_protects_aliases_and_partial_chain_but_not_adjacent_data(self):
        # A [0,16), B and Q [16,32), C [24,40), D [32,48), E [48,64).
        # D only overlaps C. The order of names must not affect propagation.
        shard = self.root / "weights.bin"
        tensors = [ext(name, shard.name, offset) for name, offset in
                   (("A", 0), ("D", 32), ("B", 16), ("C", 24), ("Q", 16), ("E", 48))]
        nodes = [h.make_node("MatMulPacked", ["x", "Q"], ["y"], domain="com.microsoft")]
        self.path.write_bytes(h.make_model(h.make_graph(nodes, "main", [], [], tensors)).SerializeToString())
        metadata = sharing.metadata_only(self.path)
        self.assertEqual(metadata["declared_external_aliases"],
                         [dict(location=shard.name, offset=16, length=16, names=["B", "Q"])])
        shard.write_bytes(bytes(64))
        full = sharing.analyze(self.path)
        for report in (metadata, full):
            protected = {t["name"]: t["excluded_from_plan"] for t in report["tensors"] if t["excluded_from_plan"]}
            self.assertEqual(set(protected), {"B", "C", "D", "Q"})
            self.assertEqual(protected["Q"], "quantized operator")
        self.assertEqual(full["plan"], [dict(operation="copy", source="A", target="E", bytes=16)])
        self.assertEqual(full["omit_ranges"], [dict(location=shard.name, offset=48, length=16)])

    def test_metadata_report_cannot_create_a_missing_shard(self):
        folder = self.root / "weights"
        folder.mkdir()
        missing = folder / "data.bin"
        tensors = [ext("W", "weights/data.bin")]
        self.path.write_bytes(h.make_model(h.make_graph([], "main", [], [], tensors)).SerializeToString())
        args = [str(self.path), "--metadata-only", "--output"]
        with redirect_stderr(StringIO()) as err:
            self.assertEqual(sharing.main([*args, str(missing)]), 2)
        self.assertIn("declared external weights", err.getvalue())
        self.assertFalse(missing.exists())
        self.assertEqual(sharing.main([*args, str(self.root / missing.name)]), 0)
        self.assertFalse(missing.exists())

    def test_transpose_permutation_and_custom_domain_are_not_inferred_from_the_name(self):
        nodes = [h.make_node("Transpose", ["a"], ["b"], perm=[0, 1]),
                 h.make_node("MatMul", ["x", "b"], ["y"]),
                 h.make_node("Transpose", ["a"], ["custom"], domain="other")]
        r = self.model([weight("a", self.w)], nodes)
        self.assertFalse(any(c["transposed"] for c in r["reuse"][0]["consumers"]))
        self.assertEqual(len(r["reuse"][0]["views"]), 1)

    def test_metadata_only_distinguishes_exclusion_from_payload_verification(self):
        x = ext("W", "absent.bin", size=4)
        x.data_type = T.UINT8
        nodes = [h.make_node("MatMulPacked", ["x", "W"], ["y"], domain="com.microsoft")]
        self.path.write_bytes(h.make_model(h.make_graph(nodes, "main", [], [], [x])).SerializeToString())
        out = self.root/"metadata.json"
        with patch.object(sharing, "_fingerprint", side_effect=AssertionError):
            self.assertEqual(sharing.main([str(self.path), "--metadata-only", "--output", str(out)]), 0)
        result = json.loads(out.read_bytes())
        self.assertEqual(result["by_type"]["UINT8"], dict(indexed=1, excluded=1))
        self.assertFalse(result["payloads_checked"] or result["optimization_accepted"])
        self.assertEqual(result["tensors"][0]["excluded_from_plan"], "quantized operator")
        for field in ("plan", "omit_ranges", "avoidable_bytes", "duplicates"):
            self.assertNotIn(field, result)
        with self.assertRaises((ValueError, OSError)):
            sharing.analyze(self.path)

    def test_metadata_aliases_require_the_same_file_offset_and_length(self):
        weights = [ext("A", "absent.bin"), ext("B", "absent.bin"),
                   ext("C", "absent.bin", 8), ext("D", "elsewhere.bin")]
        nodes = [h.make_node("Add", ["A", "A"], ["y"])]
        self.path.write_bytes(h.make_model(h.make_graph(nodes, "main", [], [], weights)).SerializeToString())
        result = sharing.metadata_only(self.path)
        self.assertEqual(result["declared_external_aliases"],
                         [dict(location="absent.bin", offset=0, length=16, names=["A", "B"])])
        self.assertTrue(result["reuse"][0]["shared"])
        self.assertNotIn("avoidable_bytes", result["reuse"][0])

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
