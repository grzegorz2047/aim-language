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

    def test_numeric_fields_refine_the_same_structure_without_losing_candidates(self):
        for op, field, values in (("Softmax", "axis", (-1, 0)),
                                  ("MRotaryEmbedding", "num_heads", (16, 2))):
            nodes = []
            for tag, value in zip("ab", values):
                part = branch(tag)
                part[3] = h.make_node(op, ["gate"+tag], ["a"+tag], **{field: value})
                nodes.extend(part)
            report = self.scan(nodes, depth=2)
            group, = (g for g in report["groups"] if g["steps"][0]["op"] == "Identity")
            check = group["attribute_check"]
            self.assertFalse(check["same"])
            diff, = check["differences"]
            self.assertEqual((diff["node"], diff["name"]), (1, field))
            self.assertEqual({e["integer"] for e in diff["examples"]}, set(values))
            self.assertTrue(group["depth3"]["same_structure"])
            self.assertIs(group["depth3"]["all_same"], False)
            self.assertEqual(group["depth3"]["examples"][0]["attribute_check"], check)
            self.assertEqual(self.scan(nodes)["groups"][0]["attribute_check"], check)

    def test_unknown_attribute_disables_confirmation_and_hides_its_value(self):
        a, b = branch("a"), branch("b")
        for part in (a, b):
            part[0].attribute.extend([h.make_attribute("mode", "secret-text")])
        report = self.scan(a+b, depth=2)
        group, = (g for g in report["groups"] if g["steps"][0]["op"] == "Identity")
        self.assertIs(group["attribute_check"]["same"], True)
        self.assertIsNone(group["depth3"]["all_same"])
        check = group["depth3"]["examples"][0]["attribute_check"]
        self.assertEqual(check["omitted"], [dict(node=3, op="MatMul", name="mode", count=2)])
        self.assertNotIn("secret-text", json.dumps(report))

    def test_explicit_and_unset_attributes_are_distinct(self):
        a, b = branch("a"), branch("b")
        a[3] = h.make_node("Softmax", ["gatea"], ["aa"], axis=-1)
        b[3] = h.make_node("Softmax", ["gateb"], ["ab"])
        g, = self.scan(a+b)["groups"]
        self.assertIsNone(g["attribute_check"]["same"])
        self.assertEqual(g["attribute_check"]["presence"],
                         [dict(node=1, op="Softmax", name="axis", absent=1, explicit=1)])

    def test_if_consumers_escape_the_region_and_are_counted_per_port(self):
        then = h.make_graph([h.make_node("Add", ["za", "za"], ["out"])], "then", [],
                            [h.make_tensor_value_info("out", T.FLOAT, [1])])
        other = h.make_graph([h.make_node("Identity", ["za"], ["out"])], "else", [],
                             [h.make_tensor_value_info("out", T.FLOAT, [1])])
        cond = h.make_node("If", ["condition"], ["joined"], then_branch=then, else_branch=other)
        report = self.scan(branch("a")+branch("b")+[cond])
        self.assertEqual(report["subgraph_uses"], 3)
        a, b = report["groups"][0]["examples"]
        self.assertIn(dict(node=3, port=0, outside_uses=3, subgraph_uses=3, captured_by=1,
                           graph_output=False), a["outputs"])
        self.assertEqual(len(b["outputs"]), 1)

    def test_hidden_inputs_inside_a_region_are_local_or_external_without_identifiers(self):
        def model(prefix):
            nodes = []
            for tag in ("a", "b"):
                name = prefix+tag
                cond = name+"flag"
                value = name+"earlier"
                graph = h.make_graph([h.make_node("And", [value, cond], ["out"])], "branch", [],
                                     [h.make_tensor_value_info("out", T.BOOL, [])])
                nodes.extend([h.make_node("Identity", ["input"], [value]),
                              h.make_node("Not", ["input"], [name+"neg"]),
                              h.make_node("Not", [name+"neg"], [name+"second"]),
                              h.make_node("Not", [name+"second"], [cond]),
                              h.make_node("If", [cond], [name+"result"], then_branch=graph, else_branch=graph)])
            return self.scan(nodes, depth=2)
        report = model("secret")
        self.assertEqual(report, model("different"))
        self.assertNotIn("secret", json.dumps(report))
        grp, = (g for g in report["groups"] if g["steps"][0]["op"] == "If")
        self.assertIsNone(grp["depth3"]["all_same"])
        example = grp["examples"][0]
        self.assertEqual(example["hidden_inputs"], [dict(node=0, values=2, reads=4, external_values=1)])
        self.assertEqual([o["node"] for o in example["outputs"]], [0])

    def test_late_attribute_difference_beyond_examples_and_signed_zero(self):
        nodes = []
        for i in range(6):
            part = branch(str(i))
            part[0].attribute.extend([h.make_attribute("coefficient", -0.0 if i == 5 else 0.0)])
            nodes.extend(part)
        report = self.scan(nodes, depth=2)
        group, = (g for g in report["groups"] if g["steps"][0]["op"] == "Identity")
        self.assertEqual(len(group["examples"]), 3)
        self.assertIs(group["depth3"]["all_same"], False)
        diff, = group["depth3"]["examples"][0]["attribute_check"]["differences"]
        self.assertEqual([x["count"] for x in diff["examples"]], [5, 1])
        self.assertEqual(len({x["protobuf_hex"] for x in diff["examples"]}), 2)

    def test_large_numeric_constant_is_opaque_and_preserves_groups(self):
        nodes = []
        for tag in "ab":
            part = branch(tag)
            part[0] = h.make_node("Constant", [], ["z"+tag], value_floats=[1.5]*70000)
            nodes.extend(part)
        report = self.scan(nodes)
        self.assertEqual(report["repeated_groups"], 1)
        self.assertEqual(report["attribute_omissions_shown"], 1)
        self.assertEqual(report["attribute_unknown_shown"], 1)
        self.assertIsNone(report["groups"][0]["attribute_check"]["same"])
        with patch.object(regions, "MAX_GROUPS", 0):
            limited = self.scan(nodes)
        self.assertEqual(limited["omitted_groups"], 1)
        self.assertEqual(limited["attribute_omissions_shown"], 0)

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
