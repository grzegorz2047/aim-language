"""AIM 4.2. Wektory bajtów, wybór pierwszego indeksu i sumy w szerszym typie."""

import json
import unittest

import numpy as np
import onnx
from safetensors.numpy import load

from aim_lang.frames.compiler import check_frames, compile_frames, validate_frames
from aim_lang.core.network import CompileError
from tests.test_frame_compiler import Frames, HERE, code


STATS = """frame row: [u8; 49] output 40 {
    let v: [u8; 24] = row[1:25]
    let m = row[25:49]
    let total: u13 = sum(v)
    print total print "," print masked_sum(v, m)
    print "," print count(v) print "," print count(v, row[0])
    print "," print min(v) print "," print max(v)
    print "," print argmin(v) print "," print argmax(v)
}"""


def expected(row):
    x, mask = row[1:25], row[25:]
    selected = sum(a for a, mark in zip(x, mask) if mark)
    values = (sum(x), selected, 24 - x.count(0), x.count(row[0]), min(x), max(x),
              x.index(min(x)), x.index(max(x)))
    return ",".join(map(str, values)).encode()


class Vectors42Tests(Frames):
    def test_mask_and_ties_in_whole_batches(self):
        batch = np.random.default_rng(42).integers(0, 256, size=(1024, 49), dtype=np.uint8)
        batch[:, 25:] %= 3  # także 2 oznacza wybraną pozycję
        batch[0] = 0
        batch[1] = 255
        batch[2, 1:25] = [2, 8, 8, 1, 1, 2] * 4
        batch[2, 25:] = [0, 1, 0, 2, 0, 255] * 4
        batch[3, 1:25] = 0
        batch[3, 24] = 1
        model = self.make(STATS)
        for n in (0, 1, 4, len(batch)):
            with self.subTest(n=n):
                self.compare(model, batch[:n], [expected(r) for r in batch[:n].tolist()])

    def test_loads_example(self):
        rows = np.zeros((6, 48), np.uint8)
        rows[1, :5] = [3, 3, 2, 2, 2]
        rows[1, 24:26] = 1
        rows[2, :24] = 255
        rows[3, -1] = 2
        rows[4, 23] = 9
        rows[4, 47] = 1
        rows[5, 1:4] = [3, 3, 4]
        rows[5, 25:27] = 1
        self.compare(self.make(code("loads")), rows,
                     [b"0,0,-\n", b"6,6,0\n", b"0,6120,0\n", b"?\n", b"9,0,23\n", b"6,4,3\n"])

    def test_empty_slice_and_static_length(self):
        source = """frame r:[u8;3] output 20 {
            let v = r[3:3]
            print len(v) print min(v) print max(v) print sum(v)
            print count(v) print count(v, 1) print masked_sum(v,r[0:0])
            print argmin(v) print argmax(v)
        }"""
        compiled = self.make(source)
        self.compare(compiled, np.array([[0, 0, 0], [1, 2, 3]], np.uint8), [b"0000000-1-1"] * 2)
        self.compare(compiled, np.empty((0, 3), np.uint8), [])

    def test_maximum_frame_size_without_wrapping(self):
        source = """frame r:[u8;256] output 18 {
            let s: u16 = sum(r)
            let n: u9 = count(r)
            print s print "," print n print "," print argmax(r)
        }"""
        rows = np.full((2, 256), 255, np.uint8)
        rows[1, :-1] = 0
        self.compare(self.make(source), rows, [b"65280,256,0", b"255,1,255"])

    def test_nested_views_and_classifier_features(self):
        source = """immutable model machines from "../lab/capacity.safetensors"
        frame r:[u8;5] output 12 {
            let t = r[1:5]
            let pair = t[1:3]
            print t[1] print "," print pair[1] print "," print len(pair)
            print "," print machines(pair)
        }"""
        self.compare(self.make(source), np.array([[5, 42, 100, 5, 0]], np.uint8), [b"100,5,2,4"])

    def test_vector_argument_errors_are_isolated(self):
        source = """frame r:[u8;3] output 1 {
            if r[0] > 0 { print count(r, 10 / r[1]) }
        }"""
        rows = np.array([[0, 0, 0], [1, 0, 1], [1, 2, 5], [2, 5, 2]], np.uint8)
        self.compare(self.make(source), rows, [b"", b"", b"1", b"2"], [0, 3, 0, 0])

    def test_shape_bounds_types_and_width_proof(self):
        for body in (
            "print sum(q[0:25])", "print argmin(q[3:2])", "print sum(q[q[0]:5])",
            "let a = q[3:8] print a[5]", "let a = q[3:3] print a[0]",
            "let t: [u8;2] = q", "let t: [i8;24] = q", "let n: u12 = sum(q)",
            "let n: u8 = argmax(q[0:0])", "print len(q, 4)", "print count(q, true)",
            "print count(q, 256)", "print masked_sum(q, q[0:23])", "print masked_sum(q)",
            "print argmin(q[3])", "print sum(q, q)", "print q[0:2]", "if q {}",
            "print sum(q) + q", "let t = q[0:3] let n = t - 1",
        ):
            with self.subTest(body=body), self.assertRaisesRegex(CompileError, r"\d+:\d+"):
                check_frames("frame q:[u8;24] output 24 {" + body + "}")
        with self.assertRaisesRegex(CompileError, "output"):
            check_frames("frame q:[u8;24] output 3 { print sum(q) }")
        with self.assertRaisesRegex(CompileError, "Wycinek"):
            check_frames('model m from "../lab/capacity.safetensors" '
                         'frame q:[u8;24] output 3 { print m(q[1:4]) }', HERE)

    def test_standard_onnx_ops_and_corrupt_vector_plans(self):
        safe, raw = compile_frames(STATS)
        graph = onnx.load_model_from_string(raw).graph
        ops = {node.op_type for node in graph.node}
        self.assertTrue({"Slice", "ReduceSum", "ArgMin", "ArgMax", "Where"} <= ops)
        self.assertFalse({"Loop", "Scan", "If"} & ops)
        self.assertFalse(any(node.domain for node in graph.node))
        for op, bad in (("vector", [1, 50]), ("vector", [7, 4]), ("vector", [False, 1]),
                        ("masked_sum", [0, 1]), ("count", []), ("argmin", [2, 3])):
            with self.subTest(op=op, bad=bad):
                tensors = load(safe)
                spec = json.loads(tensors["frame.plan"].tobytes())
                row = next(item for item in spec["ops"] if item[0] == op)
                row[1:] = bad
                tensors["frame.plan"] = np.frombuffer(json.dumps(spec).encode(), np.uint8)
                with self.assertRaises(ValueError):
                    validate_frames(tensors)


if __name__ == "__main__":
    unittest.main()
