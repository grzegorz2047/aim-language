"""Eksperymentalna specjalizacja działa także na małej sieci bez danych UCI."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx

from aim_lang.core.compiler import compile_source
from examples.roadmap import specialize as lab
from aim_lang.core.models import export_classifier
from aim_lang.core.runtime import infer


class FieldGraphTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        weight = np.zeros((3, 64), np.float32)
        weight[1, 0] = weight[2, -1] = 1
        self.layers = [(weight, np.array([4, 0, 0], np.float32))]
        (self.root / "example.safetensors").write_bytes(export_classifier(self.layers)[0])
        self.source = 'model digit from "example.safetensors"\n' + " ".join(lab.FRAME)
        self.x = np.zeros((4, 64), np.uint8)
        self.x[1, 0] = self.x[2, -1] = 8
        self.x[3, 0] = self.x[3, -1] = 4  # remis trzech klas

    def test_from_aim_to_ascii(self):
        layers = lab.prepare(self.source, self.root)
        raw = lab.specialize(layers, 4)
        control = compile_source(self.source, base_dir=self.root, layout="sparse", optimize=True)
        self.assertEqual(infer(control, self.x.tobytes()), b"0120")
        (self.root / "example.safetensors").unlink()
        graph = onnx.load_model_from_string(raw).graph
        self.assertTrue(all(not node.domain for node in graph.node))
        self.assertEqual(graph.input[0].name, "bytes")
        self.assertEqual(graph.output[0].name, "digits")
        run = lab.bound_runner(raw, 4)
        self.assertEqual(run(self.x.tobytes()), b"0120")
        self.assertEqual(run(self.x[::-1].tobytes()), b"0210")
        with self.assertRaises(ValueError):
            run(b"x" * 255)
        with self.assertRaises(ValueError):
            run(b"x" * 257)

    def test_shipped_graph_accepts_bytes_and_prints_ascii(self):
        from examples.lab2 import demo
        root = Path(lab.__file__).parent
        raw = (root / "fields-4.onnx").read_bytes()
        new = onnx.load_model_from_string(raw)
        old = onnx.load(demo.HERE / "fields.batch4.onnx")
        weights = {v.name: v for v in new.graph.initializer}
        for v in old.graph.initializer:
            self.assertEqual(v, weights[v.name])
        year = demo.pixels((demo.HERE / "year.txt").read_text("utf8"))
        self.assertEqual(lab.bound_runner(raw, 4)(year.astype(np.uint8).tobytes()), b"2026")
        report = json.loads((root / "fields-report.json").read_text("utf8"))
        for row in report["batches"]:
            self.assertEqual((row["correct"], row["verified"]), (1701, 1797))
            if row["n"] == 4:
                self.assertEqual(row["size"], len(raw))
            fastest = min(s["p50"] for k, s in row["stats"].items() if k != "specialized")
            self.assertAlmostEqual(row["ratio"], fastest / row["stats"]["specialized"]["p50"])

    def test_reject_out_of_scope_semantics(self):
        for changed in (self.source + ' print "ok"', self.source.replace("== 64", "== 63"),
                        self.source.replace("pixels [ i ]", "pixels [ 0 ]"),
                        self.source.replace("model digit", "adaptive model digit")):
            with self.assertRaises(ValueError):
                lab.prepare(changed, self.root)
        for size in (0, 1025, 1.5, True):
            with self.assertRaises(ValueError):
                lab.specialize(self.layers, size)

    def test_score_all_and_pad_only_last_group(self):
        # 3 pola w partii wymuszają dopełnienie ostatniej grupy.
        for n in (1, 3):
            raw, row = lab.study(self.layers, self.x, n, 3, np.array([0, 1, 2, 0]))
            self.assertEqual(row["verified"], 4)
            self.assertEqual(row["correct"], 4)
            self.assertEqual(row["size"], len(raw))
            self.assertEqual(row["calls_per_round"], (4 + n - 1) // n)
            self.assertEqual(len(row["stats"]), 5)
            for summary in row["stats"].values():
                self.assertEqual(len(summary["median_us"]), 3)
                self.assertGreaterEqual(summary["p95"], summary["p50"])
