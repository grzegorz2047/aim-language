"""AIM 5.1–5.7. Typed fields, bounded evaluation and independent verification."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save

from aim_extensions import Artifact, compile_pair, FORMATS
from aim_records import compile_record
from program_tests import test_program as check_cases


HERE = Path(__file__).resolve().parents[1] / "examples/decisions"


def compare(source, data, root=HERE):
    pair = compile_record(source, root)
    a, b = [Artifact(raw, ext) for raw, ext in zip(pair, FORMATS)]
    expected = a.run(data)
    for result, wanted in zip(b.run(data), expected, strict=True):
        np.testing.assert_array_equal(result, wanted)
        assert result.dtype == wanted.dtype
    return expected


def weights(directory):
    path = Path(directory) / "p.safetensors"
    path.write_bytes(save({"weight": np.array([[1], [1], [-1], [2]], np.float32),
                           "bias": np.zeros(4, np.float32)}))
    return path


class RecordTests(unittest.TestCase):
    def test_51_endian_arrays_and_384_bytes(self):
        src = """record Form { image: [[u8; 64]; 6] values:[u16le;2] }
        frame f: Form output 16 {
            for i in 0..6 { emit f.image[i][63] }
            print f.values[1]
        }"""
        data = np.arange(2*388).astype(np.uint8).reshape(2, 388)
        data[:, -2:] = [[1, 2], [2, 1]]
        out, count, status = compare(src, data)
        np.testing.assert_array_equal(out[:, :6], data[:, 63:384:64])
        self.assertEqual([bytes(row[6:n]) for row, n in zip(out, count)], [b"513", b"258"])
        self.assertFalse(status.any())
        for invalid in ("[u8;0]", "[[u8;4096];4096]", "u16", "[]"):
            with self.assertRaises(ValueError):
                compile_record(src.replace("[[u8; 64]; 6]", invalid))
        with self.assertRaises(ValueError):
            compile_record(src.replace("[63]", "[64]"))

    def test_52_loop_wide_operators_zero_and_overflow(self):
        pre = """record R { nums:[u8;3] d:u16le }
        immutable fn code(n:u16, d:u16) -> u16 { return (n * 256) % d }
        frame r:R output 18 {"""
        a = pre + "print code(sum(i in 0..3, r.nums[i]),r.d) }"
        b = pre + "print code(r.nums[0]+r.nums[1]+r.nums[2],r.d) }"
        data = np.array([[255]*5, [3, 5, 6, 0, 0], [1, 0, 0, 1, 1]], np.uint8)
        out, n, status = compare(a, data)
        for actual, expected in zip((out, n, status), compare(b, data)):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(status.tolist(), [0, 3, 0])
        self.assertEqual([bytes(x[:k]) for x, k in zip(out, n)], [str(765*256%65535).encode(), b"", b"256"])
        for src in (a.replace("n * 256", "d * d"), a.replace("n * 256", "code(n,d)"),
                    a.replace("0..3", "0..257"), pre+"emit r.d}",
                    pre+"for i in 0..256 { for j in 0..256 { let q=i+j } } }"):
            with self.assertRaises(ValueError):
                compile_record(src)

    def test_54_rule_cannot_depend_on_model_through_argument(self):
        source = """record X { data: u8 }
        model net from "p.safetensors"
        immutable fn fits(x:u8) -> bool { return x > 0 }
        frame row:X output 1 { let q=net(row.data)
            if fits((q+1)%4) { emit 1 } else { emit 0 }
        }"""
        with tempfile.TemporaryDirectory() as root:
            path = weights(root)
            with self.assertRaisesRegex(ValueError, "immutable"):
                compile_record(source, root)
            good = source.replace("fits((q+1)%4)", "fits(row.data)")
            with self.assertRaisesRegex(ValueError, "zależność"):
                compile_pair(good, root, targets=[path])
            compare(good, np.array([[0], [2]], np.uint8), root)

    def test_csv_user_cases(self):
        for name in ("order", "crate"):
            self.assertEqual(check_cases(HERE / (name+".aim"), HERE / (name+".test.csv")), 2)


class DecisionTests(unittest.TestCase):
    def test_53_top_with_ties_and_forbidden_model_sources(self):
        src = """record Item { data:u8 }
        model net from "p.safetensors"
        decide it:Item { propose m from top(net(it.data), 2)
        check m != 0 minimize m else unknown }"""
        with tempfile.TemporaryDirectory() as root:
            weights(root)
            rows = np.array([[0], [1]], np.uint8)
            answer, status = compare(src, rows, root)
            self.assertFalse(status.any())
            self.assertEqual(answer.tolist(), [[1, 1, 1], [1, 3, 3]])
            for text in (src.replace(", 2", ", 5"), src.replace("minimize m", "minimize net(it.data)"),
                         src.replace("m != 0", "m != net(it.data)"), src.replace("unknown", "infeasible")):
                with self.assertRaises(ValueError):
                    compile_record(text, root)

    def test_55_duplicates_domain_cost_and_budget(self):
        src = """record Req { allowed:u8 picks:[u8;9] }
        decide r: Req { propose pick from r.picks limit 8
          require r.allowed < 250
          check pick <= r.allowed
          maximize pick * 1000000
          else unknown
        }"""
        rows = np.array([[8, *([9]*8), 7], [8, *([6]*8), 8], [250]*10,
                         [241, 240, 1, 2, 3, 4, 5, 6, 7, 250]], np.uint8)
        result, status = compare(src, rows)
        self.assertEqual(result.tolist(), [[0,0,0], [1,6,6000000], [0,0,0], [1,240,240000000]])
        self.assertEqual(status.tolist(), [0,0,1,0])
        for bad in (src.replace("limit 8", "limit 9"), src.replace("pick * 1000000", "r.picks[4]"),
                    src.replace("else unknown", "else infeasible"), src.replace("limit 8", "limit 0")):
            with self.assertRaises(ValueError):
                compile_record(bad)
        result, status = compare(src.replace("pick * 1000000", "1 / pick"),
                                 np.array([[8, *([0]*9)]], np.uint8))
        self.assertEqual(status.tolist(), [3])
        self.assertFalse(result.any())

    def test_56_exhaustive_masks_and_impossible_threshold(self):
        rng = np.random.default_rng(60)
        data = rng.integers(0, 256, (81, 28), np.uint8)
        for j, row in enumerate(data):
            row[2:4] = [j % 7, j % 3]
            for field in row[4:].reshape(3,8):
                field[j%9:] = 0
        data[0] = 0
        data[1] = [1, 1, 0, 0, *([1]*24)]
        src = (HERE / "crate.aim").read_text("utf8")
        truth = []
        for kg, litres, lo, hi, *items in data.tolist():
            choices = []
            for m in range(256):
                picked = [i for i in range(8) if m & (1 << i)]
                if any(not items[i] for i in picked):
                    continue
                a,b,c = [sum(items[base+i] for i in picked) for base in (0,8,16)]
                if a <= kg and b <= litres and c >= lo + 256*hi:
                    choices.append((c, -m))
            best, neg = max(choices, default=(0, 0))
            truth.append([2 if choices else 3, -neg, best])
        out, status = compare(src, data)
        self.assertFalse(status.any())
        self.assertEqual(out.tolist(), truth)
        self.assertEqual(truth[1], [2, 1, 1])

    def test_57_alone_and_chunked(self):
        for name in ("crate", "short"):
            data = np.loadtxt(HERE/(name+".csv"), delimiter=",", ndmin=2, dtype=np.uint8)
            for ext in FORMATS:
                m = Artifact.open(HERE/(name+ext))
                reference = m.run(data)
                for part in (data[:0], data[:1], data[::-1].copy()):
                    outputs = m.run(part)
                    for port, expected in zip(outputs, reference):
                        goal = expected[::-1] if len(part) == len(data) else expected[:len(part)]
                        np.testing.assert_array_equal(port, goal)
