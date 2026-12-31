"""AIM 6.1, 6.7 and 7.0. Test all ports, including denied records."""
import json
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np
from onnx import load_model_from_string
from safetensors.numpy import load

from aim_lang.records.extensions import Artifact, compile_pair, FORMATS
from aim_lang.records.pipeline import PORTS
from aim_lang.core.contracts import save_tensors
from aim_lang.frames.program import metadata
from aim_lang.planning.planner import encode_jobs
from aim_lang.core.program_tests import test_program as check_cases


BASE = Path(__file__).resolve().parents[1] / "examples/pipeline"
TICKET = (BASE / "ticket.aim").read_text("utf8")
# Ten sam program z numerami pól zamiast nazw, jak w AIM 7.0.
NUMBERED = re.sub(r"match schedule.*?\n    }", "require schedule[0] == 1", TICKET, flags=re.S)
for index, port in enumerate(("load_a", "load_b", "finish"), 2):
    NUMBERED = NUMBERED.replace(f"schedule.{port}", f"schedule[{index}]")


def models(source=TICKET, base=BASE):
    return [Artifact(raw, ext) for raw, ext in zip(compile_pair(source, base), FORMATS)]


def row(jobs=(3, 3, 2, 2, 2), end=8, number=b"003124", seed=9):
    return number + bytes([seed]) + encode_jobs(jobs, end)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pair = models()

    def compare(self, raw, pair=None):
        data = np.frombuffer(raw, np.uint8)
        a, b = [m.run(data) for m in (pair or self.pair)]
        for port, expected, actual in zip(PORTS, a, b, strict=True):
            np.testing.assert_array_equal(expected, actual, err_msg=port)
            self.assertEqual(expected.dtype, actual.dtype)
        if int(a[2]):
            self.assertGreater(a[6], 0)
            for i in [0, 1, 3, 5]:
                self.assertFalse(a[i].any(), PORTS[i])
        return a

    def test_61_types_and_arity(self):
        for old, new in [("input[7:34]", "input[8:34]"), ("input[7:34]", "input[8:35]"),
                         ("input[7:34]", "words"), ("schedule[2] as u16le", "schedule[2]"),
                         ("schedule[0] == 1", "schedule[5] == 1"), ("step bars", "step schedule"),
                         ("input[6:7]", "input[6:7] as u8"), ("image picture", "image words"),
                         ("return words", "return schedule"), ("report schedule", "report bars"),
                         ("scale.aim", "ticket.aim"), ("input 34", "input 0")]:
            with self.subTest(case=new), self.assertRaises(ValueError):
                self.assertIn(old, NUMBERED)
                models(NUMBERED.replace(old, new))
        with self.assertRaises(ValueError):
            self.pair[0].run(np.zeros((1, 34), np.uint8))

    def test_numbered_ports_still_work(self):
        old = models(NUMBERED)
        for raw in (row(), row([3, 3, 4], 5), row([], None)):
            for port, a, b in zip(PORTS, self.compare(raw), self.compare(raw, old), strict=True):
                np.testing.assert_array_equal(a, b, err_msg=port)

    def test_61_length_and_binary_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / "part.aim").write_text(
                "record Value {x:u8} frame v:Value output 2 { emit v.x if v.x > 0 { emit 255 } }")
            (base / "echo.aim").write_text(
                "record Pair {a:u8 b:u8} frame p:Pair output 2 { emit p.b emit p.a }")
            source = '''pipeline Bytes input 1 {
                step a from "part.aim" (input)
                step b from "echo.aim" (a)
                return b
            }'''
            pair = models(source, base)
            self.assertEqual(self.compare(b"\0", pair)[2], 5)
            self.assertEqual(self.compare(b"\1", pair)[0].tobytes(), b"\xff\1")
            self.assertEqual(self.compare(b"\0", pair)[6], 2)
            guarded = models(source.replace("step b", "require a[1] != 0 step b"), base)
            self.assertEqual(self.compare(b"\0", guarded)[6], 1)
            self.assertEqual(self.compare(b"\1", guarded)[2], 0)

    def test_61_narrowing_cannot_wrap(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            plan = (BASE.parent / "planning/shop.aim").read_text("utf8")
            (base / "plan.aim").write_text(plan.replace("mode exact", "mode reference").split("proposer")[0] + "}")
            (base / "byte.aim").write_text("record Value { n:u8 } frame p:Value output 1 { emit p.n }")
            pair = models('''pipeline Time input 27 {
                step p from "plan.aim" (input)
                step b from "byte.aim" (p[4] as u8)
                return b
            }''', base)
            self.assertEqual(self.compare(encode_jobs([255, 255]), pair)[0].tolist(), [255])
            self.assertEqual(self.compare(encode_jobs([255, 255, 1]), pair)[2], 5)

    def test_61_decision_rejects_unproven_answer(self):
        source = '''pipeline Pack input 28 {
            step d from "../decisions/crate.aim" (input)
            require d[0] == 2
            step t from "../decisions/order.aim" (input[0:6], d[2] as u16le)
            return t report d
        }'''
        pair = models(source)
        first, second = np.loadtxt(BASE.parent / "decisions/crate.csv", delimiter=",", dtype=np.uint8)
        ok = self.compare(first.tobytes(), pair)
        self.assertEqual(ok[4].tolist(), [2, 6, 8])
        self.assertIn(b"8 min", ok[0].tobytes())
        denied = self.compare(second.tobytes(), pair)
        self.assertEqual(denied[2], 6)
        self.assertEqual(denied[4][0], 3)

    def test_61_reader_review_stops_before_confirmation(self):
        pair = models((BASE / "read.aim").read_text("utf8"))
        cases = (BASE.parent / "recognition/review.test.csv").read_text("utf-8-sig").splitlines()
        for line in cases:
            left, right = line.split(",", 1)
            ports = self.compare(bytes(map(int, left.split())) + b"\x06\0\t", pair)
            if right.startswith("!"):
                self.assertEqual(ports[2], int(right[1:]))
                self.assertEqual(ports[6], 1)
            else:
                self.assertIn(json.loads(right).encode(), ports[0].tobytes())
                self.assertEqual(ports[2], 0)

    def test_67_chart_text_and_repeated_runs(self):
        from aim_lang.records.raster import compile_raster, RasterProgram
        chart = (BASE.parent / "raster/load_chart.aim").read_text("utf8")
        renderer = RasterProgram(compile_raster(chart)[0], ".safetensors")
        for jobs, end in [([3,3,2,2,2], 8), ([7], None), ([255]*24, 65534),
                          ([5,7,9], 12), ([255]*24, None), ([3,3,2,2,2], 8)]:
            out, size, code, path, report, image, failed = self.compare(row(jobs, end))
            verdict, mask, left, right, finish = map(int, report)
            self.assertEqual((verdict, code, failed, path), (1, 0, 0, 1))
            self.assertEqual(left, sum(x for i, x in enumerate(jobs) if mask & (1 << i)))
            self.assertEqual(left + right, sum(jobs))
            self.assertEqual(finish, max(left, right))
            self.assertIn("003124", bytes(out[:size]).decode())
            self.assertIn(f" {finish} min.", bytes(out[:size]).decode())
            scale = end or finish
            expected = renderer.run([(left*255+scale-1)//scale, (right*255+scale-1)//scale, 255, 1])
            np.testing.assert_array_equal(image, expected)

    def test_67_boundary_line_and_minute_remain_visible(self):
        for limit in [1, 100, 65534]:
            picture = self.compare(row([1], limit))[5]
            self.assertEqual(picture[24, 176], 6)
            self.assertEqual(picture[24, 177], 1)
            widths = [(picture[24] == 3).sum(), (picture[54] == 4).sum()]
            self.assertEqual(sum(widths), (((255 + limit-1)//limit)*160+254)//255)
            self.assertGreater(sum(widths), 0)

    def test_67_reject_without_confirming_any_time(self):
        for raw, step in [(row([], None), 1), (row(end=5), 1), (row(number=b"abc123"), 4),
                          (row()[:7] + bytes([25]) + row()[8:], 1), (row(end=0, number=b"abc123"), 1)]:
            ports = self.compare(raw)
            self.assertNotEqual(ports[2], 0)
            self.assertEqual(ports[-1], step)
        fast = models(NUMBERED.replace("shop.aim", "fast.aim"))
        ports = self.compare(row([3,3,4], 5), fast)
        self.assertEqual((ports[2], ports[4][0]), (6, 0))
        self.assertEqual(self.compare(row([3,3,4], 5))[4][0], 2)
        self.assertEqual(self.compare(row())[2], 0)

    def test_70_reproducibility_and_corrupt_port(self):
        safe, graph = compile_pair(TICKET, BASE)
        self.assertEqual((safe, graph), compile_pair(TICKET, BASE))
        model = load_model_from_string(graph)
        self.assertEqual(tuple(p.name for p in model.graph.output), PORTS)
        self.assertTrue(all(node.domain == "" for node in model.graph.node))
        meta = metadata(safe, ".safetensors")
        info = json.loads(meta["aim.pipeline"])
        info["steps"][0]["fields"][0][1] = 900
        meta["aim.pipeline"] = json.dumps(info)
        with self.assertRaises(ValueError):
            Artifact(save_tensors(load(safe), metadata=meta), ".safetensors")

    def test_70_distributed_programs(self):
        pair = [Artifact.open(BASE / ("ticket" + suffix)) for suffix in FORMATS]
        self.assertEqual(self.compare(row(), pair)[2], 0)
        self.assertEqual(check_cases(BASE / "ticket.aim", BASE / "ticket.test.csv"), 3)
        with self.assertRaises(ValueError):
            compile_pair(TICKET, BASE, targets=(BASE.parent / "generation/writer.safetensors",))
