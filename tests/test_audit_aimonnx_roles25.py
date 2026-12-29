"""Metadata-only sensitivity tests for role bindings and one-hop windows."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from onnx import helper, TensorProto as T

from tools.qwen4 import audit_aimonnx_roles as audit


def graph():
    op = helper.make_node
    return [op("Gather", ["w", "ids"], ["x"]),
            op("Transpose", ["w"], ["head"], perm=[1, 0]),
            op("Sigmoid", ["x"], ["s"]),
            op("Sigmoid", ["y"], ["s2"]),
            op("Mul", ["s", "x"], ["a"]),
            op("Mul", ["s2", "y"], ["b"]),
            op("Add", ["a", "b"], ["h"]),
            op("MatMul", ["h", "head"], ["out"])]


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "graph.onnx"
        g = helper.make_graph(graph(), "synthetic", [], [])
        t = g.initializer.add(name="w", data_type=T.FLOAT, dims=[15, 5], data_location=T.EXTERNAL)
        t.external_data.add(key="location", value="never-open.bin")
        self.path.write_bytes(helper.make_model(g).SerializeToString())

    def test_invariant_with_identical_windows_and_a_shared_table_hypothesis(self):
        before = self.path.read_bytes()
        report = audit.audit(self.path, seed=3, trials=5)
        self.assertEqual(report, audit.audit(self.path, seed=3, trials=5))
        self.assertEqual((report["role_count"], report["uncertain_roles"], report["window_count"]), (3, 1, 5))
        self.assertTrue(report["invariant"] and report["order_tested"])
        self.assertFalse(report["optimization_accepted"])
        self.assertEqual((report["changed_roles"], report["changed_windows"]), (0, 0))
        self.assertEqual(len(report["runs"]), 15)
        for r in report["runs"]:
            self.assertEqual(r["moved"] > 0, r["variant"] != "rename")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_repeated_inputs_optional_ports_and_order_constraints(self):
        op = helper.make_node
        nodes = [op("Split", ["x"], ["left", "right"]),
                 op("Identity", ["y"], ["other"]),
                 op("Clip", ["left", "", "w"], ["a"]),
                 op("Add", ["right", "right"], ["b"]),
                 op("Sum", ["a", "b", "other"], ["result"])]
        shapes = {"w": ()}
        rng = random.Random(12)
        renamed, changed = audit._rename(nodes, shapes, rng)
        self.assertNotEqual(renamed[0].output[0], "left")
        self.assertEqual(renamed[2].input[1], "")
        self.assertEqual(renamed[2].input[2], next(iter(changed)))
        self.assertEqual(renamed[3].input[1], renamed[3].input[0])
        self.assertEqual(nodes[0].output[0], "left")
        for _ in range(10):
            order = audit._order(nodes, rng)
            self.assertEqual(order[0], 1)
            self.assertEqual(order[-1], 4)
            self.assertLess(order.index(0), min(order.index(2), order.index(3)))
            self.assertEqual(audit._keys(nodes, shapes, range(5)),
                             audit._keys([renamed[i] for i in order], changed, order))

    def test_grouped_table_survives_reordering_and_endpoint_counts_are_checked(self):
        from tools.qwen4.aimonnx_regions import inspect
        op = helper.make_node
        nodes = [op("Gather", ["w", f"id{i}"], [f"v{i}"]) for i in range(6)]
        nodes.append(op("Sum", [f"v{i}" for i in range(6)], ["x"]))
        nodes += [op("Gemm", ["x", "w"], [f"p{i}"], transB=1) for i in range(5)]
        g = helper.make_graph(nodes, "synthetic", [], [])
        g.initializer.add(name="w", data_type=T.FLOAT, dims=[15, 5], data_location=T.EXTERNAL)
        self.path.write_bytes(helper.make_model(g).SerializeToString())
        report = audit.audit(self.path, trials=2)
        self.assertTrue(report["invariant"])
        self.assertEqual(report["role_count"], 30)
        self.assertEqual(report["uncertain_roles"], 30)
        self.assertEqual(inspect(self.path, depth=2)["repeated_roots"], 5)
        scan = audit._Topology.scan

        def faulty_scan(topology):
            result = scan(topology)
            if topology.nodes[0].name:
                projections = topology.grouped[0]["projections"]
                projections[0]["matches"] -= 1
                projections[1]["matches"] += 1
            return result

        with patch.object(audit._Topology, "scan", faulty_scan):
            self.assertFalse(audit.audit(self.path, trials=1)["invariant"])

    def test_single_chain_and_no_findings_do_not_claim_success(self):
        op = helper.make_node
        chain = [op("Sigmoid", ["x"], ["s"]), op("Mul", ["x", "s"], ["y"])]
        with patch.object(audit, "_read", return_value=(chain, {})):
            report = audit.audit(self.path, trials=1)
            self.assertIsNone(report["invariant"])
            self.assertFalse(report["order_tested"])
            self.assertEqual([r["variant"] for r in report["runs"]], ["rename"])
        with patch.object(audit, "_read", return_value=([chain[0], op("Relu", ["y"], ["z"])], {})):
            report = audit.audit(self.path)
            self.assertTrue(report["order_tested"])
            self.assertIsNone(report["invariant"])
        with patch.object(audit, "_read", return_value=(chain[::-1], {})), self.assertRaises(ValueError):
            audit.audit(self.path)

    def test_same_role_counts_cannot_hide_a_binding_swap(self):
        scan = audit._Topology.scan

        def faulty_scan(topology):
            found = scan(topology)
            if topology.nodes[0].name:
                activation = next(f for f in found if f["role"] == "silu")
                b = activation["bindings"]
                b["sigmoid"], b["silu"] = b["silu"], b["sigmoid"]
            return found

        with patch.object(audit._Topology, "scan", faulty_scan):
            report = audit.audit(self.path, trials=1)
        self.assertFalse(report["invariant"])
        self.assertEqual((report["changed_roles"], report["changed_windows"]), (2, 0))
        self.assertEqual([r["lost_roles"] for r in report["runs"]], [1, 0, 1])

    def test_same_window_count_cannot_hide_changed_key_at_one_root(self):
        original = audit._windows

        def faulty_windows(nodes, shapes):
            for key, occurrence in original(nodes, shapes):
                n = nodes[occurrence["root"]]
                if n.name and n.op_type == "Add":
                    key = key[::-1]
                yield key, occurrence

        with patch.object(audit, "_windows", faulty_windows):
            report = audit.audit(self.path, trials=1)
        self.assertFalse(report["invariant"])
        self.assertEqual((report["changed_roles"], report["changed_windows"]), (0, 2))
        self.assertEqual([r["example_changed_roots"] for r in report["runs"]], [[6], [], [6]])

    def test_cli_writes_new_report_only(self):
        target = self.path.with_suffix(".json")
        args = [str(self.path), "--output", str(target), "--seed", "42", "--trials", "2"]
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(audit.main(args), 0)
            self.assertEqual(audit.main(args), 2)
        self.assertEqual(json.loads(target.read_bytes()), audit.audit(self.path, seed=42, trials=2))
        for bad in (True, 0, -1, 1.5):
            with self.assertRaises(ValueError):
                audit.audit(self.path, trials=bad)
