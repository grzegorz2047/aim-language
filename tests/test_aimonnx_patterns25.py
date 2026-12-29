"""Motifs are candidates for review only, including when names disappear."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from onnx import helper as h
from tools.qwen4 import aimonnx_patterns as patterns


def layer(n):
    return [h.make_node("MatMul", ["x", "w"+n], ["a"+n], name="proj"+n),
            h.make_node("Sigmoid", ["a"+n], ["b"+n]),
            h.make_node("Mul", ["b"+n, "a"+n], ["c"+n])]


class NeighborhoodTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.d/"test.onnx"
        self.a, self.b = layer("1"), layer("2")

    def save(self, nodes):
        self.path.write_bytes(h.make_model(h.make_graph(nodes, "x", [], [])).SerializeToString())
        return patterns.inspect(self.path)

    def test_interleaving_and_names_do_not_change_signature(self):
        flat = self.save(self.a+self.b)
        self.assertEqual((flat["repeated_roots"], flat["interleaved_roots"]), (4, 0))
        interleaved = self.save([x for pair in zip(layer("3"), layer("4")) for x in pair])
        self.assertEqual(interleaved["interleaved_roots"], 4)
        self.assertEqual([g["signature"] for g in flat["groups"]],
                         [g["signature"] for g in interleaved["groups"]])
        self.assertFalse(interleaved["optimization_accepted"])
        self.assertTrue(interleaved["diagnostic_only"])

    def test_reuse_shapes_domains_and_ports_are_material(self):
        a, b = self.a, self.b
        def same(shapes=None):
            windows = list(patterns._windows(a+b, shapes or {}))
            return windows[1][0] == windows[3][0]
        self.assertTrue(same())
        self.assertFalse(same({"w1": (2, 1), "w2": (1, 2)}))
        b[0].domain = "vendor"
        self.assertFalse(same())
        b[0].domain = ""
        b[2].input.reverse()
        self.assertFalse(same())
        b[2].input.reverse()
        b[0].input[1] = "x"
        self.assertFalse(same())

    def test_distinct_outputs_of_same_parent_and_missing_inputs(self):
        def steps(n, port):
            return [h.make_node("Split", ["x"], ["a"+n, "b"+n]),
                    h.make_node("Op", [port+n, "", "x"], ["c"+n])]
        self.assertFalse(self.save(steps("1","a")+steps("2","b"))["groups"])
        other = steps("2","a")
        other[1].input[1] = "y"
        self.assertFalse(self.save(steps("1","a")+other)["groups"])

    def test_permutation_and_affine_orientation_are_material(self):
        def part(n, perm, trans):
            return [h.make_node("Transpose", ["w"+n], ["t"+n], perm=perm),
                    h.make_node("Gemm", ["x", "t"+n], ["z"+n], transB=trans)]
        first = part("a", [0, 1], 0)
        self.assertTrue(self.save(first+part("b", [0, 1], 0))["groups"])
        self.assertFalse(self.save(first+part("b", [1, 0], 0))["groups"])
        self.assertFalse(self.save(first+part("b", [0, 1], 1))["groups"])

    def test_corrupt_nested_protobuf_is_a_clean_cli_error(self):
        # A graph with a truncated varint in the initializer's packed dimensions.
        self.path.write_bytes(b"\x3a\x05\x2a\x03\x0a\x01\x80")
        out = self.d/"motifs.json"
        with redirect_stderr(StringIO()) as err:
            self.assertEqual(patterns.main([str(self.path), "--output", str(out)]), 2)
        self.assertIn("Cannot analyze", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())
        self.assertFalse(out.exists())

    def test_invalid_order_or_duplicate_producer_and_no_overwrite(self):
        for nodes in (self.a[::-1], self.a+self.a):
            with self.assertRaises(ValueError):
                self.save(nodes)
        self.save(self.a+self.b)
        out = self.d/"motifs.json"
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(patterns.main([str(self.path), "--output", str(out)]), 0)
            expected = out.read_bytes()
            self.assertEqual(patterns.main([str(self.path), "--output", str(out)]), 2)
            self.assertEqual(out.read_bytes(), expected)
