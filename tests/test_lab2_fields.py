"""Lab 02. Testy bez sieci, danych UCI i progów czasu dla sprzętu CI."""
import json
import tempfile
from pathlib import Path
import unittest

import numpy as np
import onnx

from aim_lang.core.compiler import Program, compile_program
from examples.lab2 import bench, demo
from aim_lang.core.models import export_classifier
from aim_lang.core.optimizer import optimize
from aim_lang.core.runtime import infer


class FieldsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        sizes = (64, 13, 7, 10)
        cls.layers = [(rng.normal(0, .1, (m, n)).astype(np.float32),
                       rng.normal(0, .1, m).astype(np.float32))
                      for n, m in zip(sizes, sizes[1:])]
        cls.raw = export_classifier(cls.layers)[1]
        cls.x = rng.integers(0, 17, size=(11, 64), dtype=np.uint8).astype(np.float32)
        values = cls.x.astype(np.float64)
        for w, b in cls.layers[:-1]:
            values = np.maximum(0, values @ w.T + b)
        w, b = cls.layers[-1]
        cls.reference = values @ w.T + b

    def test_adapter_only_changes_first_dimension(self):
        self.assertIs(bench.adapt(self.raw, 1), self.raw)
        original = onnx.load_model_from_string(self.raw)
        adapted = onnx.load_model_from_string(bench.adapt(self.raw, 4))
        for port in (adapted.graph.input[0], adapted.graph.output[0]):
            dim = port.type.tensor_type.shape.dim[0]
            self.assertEqual(dim.dim_value, 4)
            dim.dim_value = 1
        self.assertEqual(adapted, original)

    def test_multiple_calls_and_buffer_reuse(self):
        for n in (1, 2, 4):
            engines = [bench.engine(self.raw, n)]
            for method in (bench.folded, bench.separate):
                for columns in (True, False):
                    engines.append(method(self.layers, n, columns))
            for run in engines:
                for start in (0, 3, 5, 0):
                    x = self.x[start:start+n]
                    y = run(x)
                    ref = self.reference[start:start+n]
                    self.assertEqual(y.dtype, np.float32)
                    np.testing.assert_allclose(y, ref, rtol=2e-5, atol=1e-5)
                    self.assertEqual(bench.read_bytes(run, x.astype(np.uint8).tobytes()),
                                     "".join(map(str, ref.argmax(1))).encode("ascii"))

    def test_measurement_counts_tail_for_quality_only(self):
        labels = self.reference.argmax(axis=1)
        labels[-1] = (labels[-1] + 1) % 10
        for byte_mode in (False, True):
            report = bench.measure(self.layers, self.raw, self.x, labels, self.reference,
                                   n=4, repeats=3, byte_mode=byte_mode)
            self.assertEqual(report["calls"], 2)
            self.assertEqual(len(report["methods"]), 5)
            for stats in report["methods"].values():
                self.assertEqual(stats["correct"], 10)
                self.assertEqual(stats["disagreements"], 0)
                self.assertEqual(len(stats["rounds_us"]), 3)

    def test_shipped_demo_and_input_order(self):
        text = (demo.HERE / "year.txt").read_text(encoding="utf-8")
        self.assertEqual(demo.recognize(demo.HERE / "fields.batch4.onnx", text), "2026")
        fields = demo.pixels(text)
        np.testing.assert_array_equal(fields[0], fields[2])
        self.assertEqual(fields[0, :8].tolist(), [0, 0, 8, 16, 16, 0, 0, 0])
        for bad in (text.replace("#", "?"), text[1:], text + text, ""):
            with self.assertRaises(ValueError):
                demo.pixels(bad)

    def test_complete_program_handles_trailing_partial_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            header = ",".join(f"r{i//8}c{i%8}" for i in range(64)) + ",label"
            rows = [",".join(map(str, list(row) + [label]))
                    for label, row in enumerate(self.x[:10].astype(np.uint8))]
            Path(tmp, "train.csv").write_text("\n".join([header] + rows), encoding="utf-8")
            program = Program(bench.SOURCE.read_text("utf-8"), Path(tmp))
            weights = optimize(compile_program(program, layout="sparse"))
            trained = program.trained["digit"]
            model = export_classifier(trained.layers, trained.contract)[1]
        data = self.x[0].astype(np.uint8).tobytes()
        expected = bench.read_bytes(bench.engine(model, 1), data)
        self.assertEqual(infer(weights, data + data[:1]), expected + b"!")
        self.assertEqual(infer(weights, b""), b"")

    def test_saved_measurements(self):
        report = json.loads((demo.HERE / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(report["test_count"], 1797)
        for row in report["batches"]:
            stats = row["methods"]
            fastest = min(item["median_us"] for k, item in stats.items() if k != "onnx")
            self.assertAlmostEqual(row["ratio"], fastest / stats["onnx"]["median_us"])
            for item in stats.values():
                self.assertEqual(item["correct"], 1701)
                self.assertEqual(item["disagreements"], 0)


if __name__ == "__main__":
    unittest.main()
