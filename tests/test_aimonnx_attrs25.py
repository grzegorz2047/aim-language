"""Synthetic ONNX attributes without a model runtime."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from onnx import AttributeProto as A, helper as h, TensorProto as T

from tools.qwen4 import aimonnx_attrs as attrs, aimonnx_patterns as patterns, aimonnx_roles as roles
from tools.qwen4.dense_hf import _snapshot


class AttributeTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "graph.onnx"

    def save(self, *nodes, tensors=()):
        model = h.make_model(h.make_graph(nodes, "main", [], [], tensors))
        self.path.write_bytes(model.SerializeToString())
        return _snapshot(self.path.stat())

    def read(self, *nodes):
        return attrs.read_attributes(self.path, self.save(*nodes))

    def test_numeric_fields_match_pattern_encoding_and_ignore_docs_and_order(self):
        nodes = [h.make_node("Gather", ["w", "i"], ["a"], axis=-1),
                 h.make_node("Transpose", ["a"], ["b"], perm=[1, 0]),
                 h.make_node("Gemm", ["b", "w"], ["c"], alpha=-0., beta=1., transB=1),
                 h.make_node("Identity", ["c"], ["d"])]
        for n in nodes:
            for a in n.attribute:
                a.doc_string = "ignored"
        result = self.read(*nodes)
        filtered, _ = roles._read(self.path)
        self.assertEqual(result, [(patterns._label(n)[4], ()) for n in filtered])
        self.assertEqual(result[-1], ((), ()))
        nodes[2].attribute.reverse()
        self.assertEqual(self.read(*nodes), result)
        nodes[0].attribute[0].i = 0
        self.assertNotEqual(self.read(*nodes)[0], result[0])

    def test_missing_scalar_is_distinct_from_explicit_zero(self):
        node = h.make_node("Extension", [], ["x"], integer=0, real=0.0)
        node.attribute.add(name="absent_int", type=A.INT)
        node.attribute.add(name="absent_float", type=A.FLOAT)
        (numeric, omitted), = self.read(node)
        self.assertEqual(omitted, ("absent_float", "absent_int"))
        self.assertEqual(numeric, patterns._label(h.make_node(
            "Extension", [], ["x"], integer=0, real=0.0))[4])

    def test_attention_metadata_float_lists_empty_lists_and_ordered_values(self):
        node = h.make_node("GroupQueryAttention", ["q", "k", "v"], ["o"],
                           domain="com.microsoft", num_heads=9, kv_num_heads=3, scale=.125,
                           factors=[.5, 1.5], axes=[3, 0])
        node.attribute.add(name="empty", type=A.INTS)
        result, = self.read(node)
        self.assertEqual(result, (patterns._label(node)[4], ()))
        values = {k: A.FromString(bytes.fromhex(v)) for k, v in result[0]}
        self.assertEqual(values["num_heads"].i, 9)
        self.assertEqual(list(values["axes"].ints), [3, 0])
        self.assertEqual(list(values["factors"].floats), [.5, 1.5])
        self.assertEqual(list(values["empty"].ints), [])

    def test_large_tensor_nested_graph_and_text_are_never_loaded(self):
        marker = b"secret-value"
        data = marker * 200000
        tensor = T(name="large", dims=[len(data)], data_type=T.UINT8, raw_data=data)
        external = T(name="external", dims=[3], data_type=T.FLOAT, data_location=T.EXTERNAL)
        external.external_data.add(key="location", value="never-open.bin")
        branch = h.make_graph([h.make_node("Gather", ["x", "i"], ["y"], axis=1)], "inner", [], [])
        node = h.make_node("VendorCall", [], ["x"], domain="acme", unrelated=tensor,
                           branch=branch, text=marker, names=[marker, marker], axis=1)
        for a in node.attribute:
            a.doc_string = marker.decode()
        stamp = self.save(node, tensors=[tensor, external])
        original = roles._metadata

        def guarded_read(f, start, end):
            self.assertLess(end-start, 100)
            raw = original(f, start, end)
            self.assertNotIn(marker, raw)
            return raw

        with patch.object(roles, "_metadata", guarded_read):
            (numeric, omitted), = attrs.read_attributes(self.path, stamp)
        self.assertEqual([k for k, _ in numeric], ["axis"])
        self.assertEqual(omitted, ("branch", "names", "text", "unrelated"))
        self.assertFalse((self.path.parent / "never-open.bin").exists())

    def test_unknown_reference_constant_payload_and_oversized_numeric_fields(self):
        node = h.make_node("Extension", [], ["x"], accepted=list(range(64)),
                           big=list(range(65)), huge=[1.5]*70000)
        node.attribute.add(name="ref", type=A.INT, ref_attr_name="actual")
        node.attribute.add(name="missing", type=A.INT)
        node.attribute.add(name="undefined")
        node.attribute.add(name="mixed", type=A.INT, i=1, s=b"private")
        node.attribute.add(name="future", type=A.INT, i=1).MergeFromString(b"\x98\x06\x01")
        constant = h.make_node("Constant", [], ["data"], value_floats=[1., 2.])
        (numeric, omitted), payload = self.read(node, constant)
        self.assertEqual([k for k, _ in numeric], ["accepted"])
        self.assertEqual(omitted, ("big", "future", "huge", "missing", "mixed", "ref", "undefined"))
        self.assertEqual(payload, ((), ("value_floats",)))

    def test_duplicate_names_stale_stamp_and_index_budget_fail_closed(self):
        node = h.make_node("Gather", ["w", "i"], ["x"], axis=0)
        stamp = self.save(node)
        with patch.object(attrs, "_MAX_INDEX_BYTES", 1), self.assertRaisesRegex(ValueError, "index"):
            attrs.read_attributes(self.path, stamp)
        node.attribute.add(name="axis", type=A.STRING, s=b"unknown")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.read(node)
        with self.assertRaisesRegex(ValueError, "changed"):
            attrs.read_attributes(self.path, stamp)
