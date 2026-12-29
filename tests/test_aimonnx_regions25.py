"""Synthetic metadata tests for repeated ONNX regions."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from onnx import helper as h, TensorProto as T

from tools.qwen4 import aimonnx_regions as regions


def branch(tag):
    return [h.make_node("MatMul", ["x", "w"+tag], ["z"+tag]),
            h.make_node("Sigmoid", ["z"+tag], ["sig"+tag]),
            h.make_node("Mul", ["z"+tag, "sig"+tag], ["gate"+tag]),
            h.make_node("Relu", ["gate"+tag], ["a"+tag]),
            h.make_node("Identity", ["a"+tag], ["result"+tag])]


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "graph.onnx"

    def scan(self, nodes, shapes=None, outputs=(), depth=3):
        g = h.make_graph(nodes, "synthetic", [], [h.make_tensor_value_info(k, T.FLOAT, None) for k in outputs])
        for key, dims in (shapes or {}).items():
            t = g.initializer.add(name=key, data_type=T.FLOAT, dims=dims, data_location=T.EXTERNAL)
            t.external_data.add(key="location", value="never-read.bin")
        self.path.write_bytes(h.make_model(g).SerializeToString())
        return regions.inspect(self.path, depth=depth)

    def test_interleaving_and_names_do_not_change_signature_or_bindings(self):
        flat = self.scan(branch("a")+branch("b"), {"wa": [8, 4], "wb": [8, 4]})
        mixed = self.scan([n for pair in zip(branch("c"), branch("d")) for n in pair],
                          {"wc": [8, 4], "wd": [8, 4]})
        group, = mixed["groups"]
        self.assertEqual(group["signature"], flat["groups"][0]["signature"])
        self.assertEqual((group["size"], group["count"], group["disjoint"]), (5, 2, 2))
        self.assertEqual((mixed["disjoint_occurrences"], mixed["disjoint_nodes"]), (2, 10))
        self.assertEqual(group["inputs"], [None, [8, 4]])
        self.assertEqual(group["steps"][2]["inputs"], [["node", 3, 0], ["node", 4, 0]])
        self.assertEqual(group["steps"][4]["inputs"], [["node", 3, 0]])
        self.assertEqual(group["examples"][1]["nodes"], [9, 7, 5, 1, 3])
        self.assertEqual(group["examples"][0]["roles"][0]["role"], "silu")
        self.assertEqual(group["examples"][0]["roles"][0]["bindings"], {"silu": 2, "sigmoid": 4})
        self.assertFalse(mixed["optimization_accepted"])

    def test_grouped_ties_are_reported_only_at_graph_level(self):
        nodes = [h.make_node("Gather", ["w", "ids"], ["lookup"]),
                 h.make_node("Relu", ["lookup"], ["hidden"])]
        nodes.extend(h.make_node("Gemm", ["hidden", "w"], [f"p{i}"], transB=1) for i in range(17))
        report = self.scan(nodes, {"w": [12, 4]}, depth=2)
        self.assertEqual(report["grouped_pairs_in_graph"], 17)
        group, = report["groups"]
        self.assertTrue(group["examples"])
        self.assertTrue(all(not e["roles"] for e in group["examples"]))
        small = self.scan(nodes[:4], {"w": [12, 4]}, depth=2)
        self.assertEqual(small["grouped_pairs_in_graph"], 0)
        self.assertEqual(small["groups"][0]["examples"][0]["roles"][0]["role"], "tied_embedding_projection")

    def test_graph_outputs_and_side_consumers_are_explicit(self):
        report = self.scan(branch("a")+branch("b")+[h.make_node("Add", ["za", "za"], ["outside"])],
                           outputs=["resultb", "siga"])
        a, b = report["groups"][0]["examples"]
        self.assertEqual(a["outputs"][1], dict(node=3, port=0, outside_uses=2, graph_output=False))
        self.assertEqual(a["outputs"][2], dict(node=4, port=0, outside_uses=0, graph_output=True))
        self.assertEqual(b["outputs"], [dict(node=0, port=0, outside_uses=0, graph_output=True)])

    def test_distant_operators_shapes_and_reused_boundary_values(self):
        a, b = branch("a"), branch("b")
        self.assertFalse(self.scan(a+b, {"wa": [4, 8], "wb": [8, 4]})["groups"])
        b[0].op_type = "Add"
        self.assertFalse(self.scan(a+b)["groups"])
        b[0].op_type = "MatMul"
        b[0].input[1] = "x"
        self.assertFalse(self.scan(a+b)["groups"])
        self.assertTrue(self.scan(a+b, depth=2)["groups"])

    def test_extend_only_repeats_and_retain_singletons(self):
        first, second, third = branch("a"), branch("b"), branch("c")
        third[0].op_type = "Add"
        report = self.scan(first+second+third, depth=2)
        group, = (g for g in report["groups"] if g["steps"][0]["op"] == "Identity")
        detail = group["depth3"]
        self.assertTrue(detail["split"])
        self.assertEqual(detail["covered"], 3)
        self.assertFalse(detail["all_same"])
        self.assertEqual(detail["variants"], 2)
        self.assertEqual([x["count"] for x in detail["examples"]], [2, 1])
        self.assertEqual([x["extra"][0]["op"] for x in detail["examples"]], ["MatMul", "Add"])
        self.assertEqual([x["differences"] for x in detail["examples"]], [[], ["operator"]])
        deep = self.scan(first+second+third, depth=3)
        self.assertEqual(detail["examples"][0]["signature"], deep["groups"][0]["signature"])
        with patch.object(regions, "MAX_NODES", 4):
            limited = self.scan(first+second, depth=2)
            group, = (g for g in limited["groups"] if g["steps"][0]["op"] == "Identity")
            self.assertEqual(group["depth3"]["oversized"], 2)
            self.assertFalse(group["depth3"]["split"])
            self.assertEqual(group["depth3"]["covered"], 0)
            self.assertFalse(group["depth3"]["all_same"])

    def test_partial_coverage_does_not_confirm_a_repeated_region(self):
        long_a, long_b, short = branch("a"), branch("b"), branch("c")[2:]
        for nodes, missing in ((long_a+long_b, 0), (long_a+long_b+short, 1)):
            report = self.scan(nodes, depth=2)
            group, = (g for g in report["groups"] if g["steps"][0]["op"] == "Identity")
            detail = group["depth3"]
            self.assertEqual((detail["covered"], detail["too_short"]), (2, missing))
            self.assertFalse(detail["split"])
            self.assertEqual(detail["all_same"], not missing)

    def test_difference_categories_for_identically_named_operators(self):
        def compare(first, second, shapes=None):
            report = self.scan(first+second, shapes=shapes, depth=2)
            group, = (g for g in report["groups"] if g["steps"][0]["op"] == "Identity")
            return group["depth3"]["examples"][1]["differences"]

        a, b = branch("a"), branch("b")
        self.assertEqual(compare(a, b, {"wa": [3, 5], "wb": [4, 5]}), ["shape_or_alias"])
        b[0].input[1] = "x"
        self.assertEqual(compare(a, b), ["shape_or_alias"])
        a[0] = h.make_node("Transpose", ["x"], ["za"], perm=[1, 0])
        b[0] = h.make_node("Transpose", ["x"], ["zb"], perm=[0, 1])
        self.assertEqual(compare(a, b), ["attributes"])
        a[0] = h.make_node("Split", ["x"], ["za", "unused_a"])
        b[0] = h.make_node("Split", ["x"], ["unused_b", "zb"])
        self.assertEqual(compare(a, b), ["connection_or_port"])

    def test_nonzero_producer_port_and_order_matter(self):
        def part(tag, port):
            return [h.make_node("Split", ["x"], ["a"+tag, "b"+tag]),
                    h.make_node("Relu", [port+tag], ["r"+tag]),
                    h.make_node("Clip", ["r"+tag, "", "limit"], ["c"+tag])]
        self.assertFalse(self.scan(part("1", "a")+part("2", "b"), depth=2)["groups"])
        same = self.scan(part("1", "b")+part("2", "b"), depth=2)
        steps = same["groups"][0]["steps"]
        self.assertEqual(steps[1]["inputs"], [["node", 2, 1]])
        self.assertIsNone(steps[0]["inputs"][1])
        with self.assertRaises(ValueError):
            self.scan(part("1", "b")[::-1], depth=2)

    def test_overlap_limits_and_no_vacuous_short_regions(self):
        nodes = [h.make_node("Relu", [str(i)], [str(i+1)]) for i in range(10)]
        result = self.scan(nodes)
        group, = result["groups"]
        self.assertEqual((group["count"], group["disjoint"]), (7, 2))
        self.assertEqual(len(group["examples"]), regions.MAX_EXAMPLES)
        self.assertEqual(result["disjoint_nodes"], 8)
        with patch.object(regions, "MAX_NODES", 3):
            limited = self.scan(nodes)
            self.assertEqual(limited["skipped_oversize"], 7)
            self.assertFalse(limited["groups"])
        with patch.object(regions, "MAX_GROUPS", 0):
            self.assertEqual(self.scan(nodes)["omitted_groups"], 1)
        with self.assertRaises(ValueError):
            self.scan(nodes, depth=4)

    def test_cli_writes_new_report_only(self):
        expected = self.scan(branch("a")+branch("b"))
        target = self.path.with_suffix(".json")
        args = [str(self.path), "--output", str(target), "--depth", "3"]
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(regions.main(args), 0)
            self.assertEqual(regions.main(args), 2)
        self.assertEqual(json.loads(target.read_bytes()), expected)
