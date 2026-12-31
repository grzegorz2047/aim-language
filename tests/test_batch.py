from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from aim_lang.records.extensions import Artifact, compile_pair, FORMATS
from aim_lang.records.batch import PORTS, count_ids, render_batch

HERE = Path(__file__).resolve().parents[1] / "examples/batch"


def open_pair(name):
    src = (HERE / (name + ".aim")).read_text("utf8")
    return [Artifact(raw, ext) for raw, ext in zip(compile_pair(src, HERE), FORMATS)]


class Tiny(io.BytesIO):
    """Każdy zapis przyjmuje jeden bajt."""

    def write(self, data):
        return super().write(data[:1])


class BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pair = open_pair("palette")
        cls.marks = open_pair("marks")

    def both(self, pair, *args):
        ports = [model.run(*args) for model in pair]
        for x, y in zip(*ports, strict=True):
            np.testing.assert_array_equal(x, y)
            self.assertEqual(x.dtype, y.dtype)
        return ports[0]

    def test_73_palette_equivalence_split_and_order(self):
        random = np.random.default_rng(42)
        rows = random.integers(0, 256, (302, 6), np.uint8)
        rows[:, 5] %= 3
        mask = np.ones(24, np.uint8)
        out, n, status, counts, _ = self.both(self.pair, rows, mask)
        source = Artifact.open(HERE.parent / "lab5/mosaic.onnx")
        expected = source.run(np.column_stack([rows, np.tile(mask, (len(rows),1))]))
        for a,b in zip(expected, (out, n, status)):
            np.testing.assert_array_equal(a, b)
        parts = [self.both(self.pair, x, mask) for x in np.array_split(rows[::-1], 3)]
        np.testing.assert_array_equal(out, np.concatenate([p[0] for p in parts])[::-1])
        np.testing.assert_array_equal(counts, sum(p[3] for p in parts))

    def test_73_spread(self):
        base = HERE.parent / "lab5"
        src = (base / "mosaic.aim").read_text("utf8")
        short = src[:src.index("emit swatch")] + "emit swatch(...p.rgb, offset, level, ...p.available) } }"
        rows = np.random.default_rng(42).integers(0, 256, (100,30), np.uint8)
        rows[:, 5] %= 3
        rows[:, 6:] %= 2
        expected = Artifact.open(base / "mosaic.onnx").run(rows)
        for raw, suffix in zip(compile_pair(short,base), FORMATS):
            actual = Artifact(raw,suffix).run(rows)
            for x,y in zip(actual,expected,strict=True):
                np.testing.assert_array_equal(x,y)
        for wrong in ("...p.mode", "...p.rgb[0:2]", "...p.rgb, p.mode", ".p.rgb"):
            with self.assertRaises(ValueError):
                compile_pair(short.replace("...p.rgb",wrong),base)

    def test_73_indices(self):
        data = np.random.default_rng(901).integers(0, 27, (100,9), np.uint8)
        ref = Artifact.open(HERE.parent / "lab7/marks.safetensors")
        expected = ref.run(np.eye(27, dtype=np.uint8)[data].reshape(100, 243))
        out = self.both(self.marks, data)
        np.testing.assert_array_equal(out[0], expected[0])
        data[4, 8] = 27
        data[5, 0] = 255
        ports = self.both(self.marks, data)
        self.assertEqual(ports[2][4:6].tolist(), [8, 8])
        self.assertEqual(ports[3].sum(), 98)

    def test_bad_index_precedes_error_from_map(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"rec.aim").write_text("record Row { x:[u8;2] } frame f: Row output 1 { emit 1 / max(f.x) }")
            text = 'batch Probe limit 12 { map "rec.aim" indices 2 histogram 256 top 1 }'
            pair = [Artifact(raw,ext) for raw,ext in zip(compile_pair(text,root),FORMATS)]
            ports = self.both(pair,np.array([[0],[1],[2]],np.uint8))
            self.assertEqual(ports[2].tolist(),[0,0,8])
            self.assertEqual(ports[3][1],2)

    def test_74_counts(self):
        rows = np.zeros((300, 6), np.uint8)
        out = self.both(self.pair, rows, np.ones(24, np.uint8))
        self.assertEqual(out[3][0], 300)
        self.assertEqual(out[4].tolist(), [0,1,2,3,4])
        ids = out[0].copy().ravel()
        ids[0] = 9
        hist, top = count_ids(ids, 24, 2)
        self.assertEqual(top.tolist(), [0,9])
        self.assertEqual((hist[0], hist[9]), (299,1))
        empty = self.both(self.pair, rows, np.zeros(24, np.uint8))
        self.assertFalse(empty[3].any())
        self.assertTrue((empty[2] == 8).all())

    def test_partial_writes_deliver_complete_answers(self):
        for option in ("json", "rows_json", None):
            args = SimpleNamespace(rows=None, shared=None, json=option == "json", rows_json=option == "rows_json")
            answers = []
            for sink in (io.BytesIO(), Tiny()):
                with redirect_stdout(io.TextIOWrapper(sink, encoding="utf-8", write_through=True)):
                    render_batch(self.marks, args, bytes(18))
                    answers.append(sink.getvalue())
            with self.subTest(option=option):
                self.assertEqual(answers[0], answers[1])
                if option:
                    self.assertEqual(json.loads(answers[1]).keys(), set(PORTS))

    def test_74_limits(self):
        for model in self.pair:
            for n in (0, 25601):
                with self.assertRaises(ValueError):
                    model.run(np.zeros((n, 6), np.uint8), np.ones(24, np.uint8))
            with self.assertRaises(ValueError):
                model.run(np.zeros((1,6), np.uint8))
        source = (HERE / "palette.aim").read_text("utf8")
        for a,b in [("available","rgb"), ("top 5","top 25"), ("25600","0"),
                    ("shared available","indices 11"), ("24","0")]:
            with self.assertRaises(ValueError):
                compile_pair(source.replace(a,b), HERE)
        with self.assertRaises(ValueError):
            count_ids(np.array([1.5]), 24, 5)
