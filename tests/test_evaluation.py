"""AIM 1.7 — opis cech i klas oraz niezależnie policzone miary jakości."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import load, save

import aim
from aim_lang.core.compiler import CompileError, compile_source
from aim_lang.core.contracts import Contract, KEY
from aim_lang.core.evaluation import evaluate, format_report
from aim_lang.core.models import export_classifier, load_classifier
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer, infer_onnx


ROOT = Path(__file__).resolve().parents[1]
MODEL = 'model dark { input 2 output 2 }\n'
TRAIN = '''train dark from "train.csv" {
    epochs 80
    learning_rate 0.3
    classes ["tło", "znak"]
}
'''
PREDICT = "print dark(1, 200)"
LABELS = Contract(("x", "y"), ("tło", "znak"))
# Logity to x i y. Przy remisie zwycięża klasa 0 z oceną 50%.
IDENTITY = ((np.eye(2, dtype=np.float32), np.zeros(2, dtype=np.float32)),)
EXTENSIONS = ("safetensors", "onnx")


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.train = self.root / "train.csv"
        self.train.write_text("x,y,label\n200,1,0\n1,200,1\n", encoding="utf-8")
        self.test = self.root / "test.csv"
        self.test.write_text("x,y,label\n4,0,0\n0,4,0\n1,1,1\n0,8,1\n0,7,1\n", encoding="utf-8")

    def make(self, stem, contract=LABELS):
        paths = []
        for ext, blob in zip(EXTENSIONS, export_classifier(IDENTITY, contract), strict=True):
            path = self.root / (stem + "." + ext)
            path.write_bytes(blob)
            paths.append(path)
        return paths

    def cli(self, *args, fail=False):
        result = subprocess.run([sys.executable, ROOT / "aim.py", *args], cwd=self.root,
                                capture_output=True, timeout=30, encoding="utf-8")
        self.assertEqual(result.returncode, 1 if fail else 0, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        return result.stderr if fail else result.stdout

    def test_confusion_matrix_accuracy_and_rejection(self):
        for path in self.make("identity"):
            with self.subTest(format=path.suffix):
                report = evaluate(path, self.test, threshold=51)
                self.assertEqual(report["confusion_matrix"], [[1, 1], [1, 2]])
                self.assertEqual(report["features"], ["x", "y"])
                self.assertEqual(report["classes"], ["tło", "znak"])
                self.assertEqual(report["accuracy"], 3 / 5)
                self.assertEqual(report["per_class"][0],
                                 dict(index=0, label="tło", support=2, predicted=2,
                                      correct=1, precision=0.5, recall=0.5))
                self.assertEqual(report["per_class"][1]["precision"], 2 / 3)
                self.assertEqual(report["per_class"][1]["recall"], 2 / 3)
                self.assertEqual(report["accepted"], 4)
                self.assertEqual(report["rejected"], 1)
                self.assertEqual(report["accepted_correct"], 3)
                self.assertEqual(report["accepted_accuracy"], 0.75)
                self.assertEqual(evaluate(path, self.test, threshold=50)["rejected"], 0)
                self.assertIn("75.00%", format_report(report))
                self.assertEqual(json.loads(format_report(report, as_json=True)), report)

    def test_missing_classes_unknown_order_and_no_accepted_samples(self):
        self.test.write_text("x,y,label\n0,0,0\n", encoding="utf-8")
        for path in self.make("legacy", None):
            report = evaluate(path, self.test, threshold=100)
            self.assertIsNone(report["features"])
            self.assertIsNone(report["accepted_accuracy"])
            self.assertIsNone(report["per_class"][1]["recall"])
            self.assertIsNone(report["per_class"][1]["precision"])
            self.assertIn("Brak opisu", format_report(report))
            self.assertIn("null", format_report(report, as_json=True))
            with self.assertRaisesRegex(ValueError, "--model"):
                evaluate(path, self.test, name="unknown")
            for threshold in (-1, 101):
                with self.assertRaisesRegex(ValueError, "--threshold"):
                    evaluate(path, self.test, threshold=threshold)

    def test_contract_survives_training_build_import_and_optimization(self):
        source = self.root / "app.aim"
        source.write_text(MODEL + TRAIN + PREDICT, encoding="utf-8")
        self.cli("check", source)
        self.cli("build", "-O", source)
        source.unlink()
        self.train.unlink()
        for ext in EXTENSIONS:
            with self.subTest(format=ext):
                single = self.root / f"app.dark.{ext}"
                self.assertEqual(load_classifier(single)[1], LABELS)
                compiled = self.root / f"app.opt.{ext}"
                report = evaluate(single, self.test)
                self.assertEqual(evaluate(compiled, self.test, name="dark"), dict(report, model="dark"))
                self.assertEqual(evaluate(compiled, self.test), dict(report, model="dark"))
                weights = compile_source(f'model copied from "{single.name}" print copied(1, 200)',
                                         base_dir=self.root)
                self.assertEqual(infer(weights), b"1")
                graph = export_onnx(weights)
                self.assertEqual(infer_onnx(graph, b""), b"1")
                copied = self.root / "copied.onnx"
                copied.write_bytes(graph)
                self.assertEqual(evaluate(copied, self.test), dict(report, model="copied"))

    def test_training_check_rejects_bad_names_and_missing_header(self):
        for bad in ('["tło"]', '["tło", "tło"]', '["", "x"]', '["A", "B", "C"]',
                    '["a", " z"]', '["x", 1]', '["\\n", "ok"]', '["x", "\\ud800"]'):
            with self.subTest(bad=bad), self.assertRaises(CompileError):
                compile_source(MODEL + TRAIN.replace('["tło", "znak"]', bad), base_dir=self.root)
        self.train.write_text("1,2,0\n2,1,1\n", encoding="utf-8")
        source = self.root / "app.aim"
        source.write_text(MODEL + TRAIN, encoding="utf-8")
        with self.assertRaisesRegex(CompileError, "nagłówka"):
            aim.check(source)

    def test_mixed_and_reordered_schemas_fail_even_if_shapes_match(self):
        self.make("ref")
        program = ('model a from "ref.onnx" model b from "alt.safetensors" '
                   'ensemble mix = [a,b] print mix(1, 2)')
        for other in (None, Contract(("y", "x"), LABELS.classes),
                      Contract(LABELS.features, ("znak", "tło"))):
            self.make("alt", other)
            with self.subTest(other=other), self.assertRaisesRegex(CompileError, "kolejności"):
                compile_source(program, base_dir=self.root)
        self.make("alt")
        weights = compile_source(program, base_dir=self.root)
        stored = self.root / "mix.safetensors"
        stored.write_bytes(save(weights))
        with self.assertRaisesRegex(ValueError, "a, b"):
            evaluate(stored, self.test)
        self.assertEqual(evaluate(stored, self.test, name="b")["accuracy"], 0.6)
        self.assertEqual(infer(weights), b"1")
        self.assertEqual(infer_onnx(export_onnx(weights), b""), b"1")

    def test_check_compares_new_and_imported_class_order(self):
        self.make("ref")
        source = self.root / "app.aim"
        source.write_text(MODEL + TRAIN.replace('["tło", "znak"]', '["znak", "tło"]')
                          + 'model alt from "ref.onnx" ensemble mix = [dark,alt]', encoding="utf-8")
        with self.assertRaisesRegex(CompileError, "kolejności"):
            aim.check(source)

    def test_invalid_contract_and_test_columns(self):
        safe, graph = self.make("ref")
        for data in ("1,2,0\n", "y,x,label\n1,2,0\n", "x,z,label\n1,2,0\n"):
            self.test.write_text(data, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "kolejność"):
                evaluate(graph, self.test)
        tensors = load(safe.read_bytes())
        for raw in ("{}", "null", '{"version":1,"version":1}', '{"version":1,"classifier":42}'):
            tensors[KEY] = np.frombuffer(raw.encode(), np.uint8)
            safe.write_bytes(save(tensors))
            with self.assertRaises(ValueError):
                load_classifier(safe)

    def test_documented_example_cli(self):
        example = ROOT / "examples"
        (self.root / "data").mkdir()
        (self.root / "quality").mkdir()
        for path in ("quality/evaluate.aim", "data/colors.csv", "data/colors_test.csv"):
            (self.root / path).write_bytes((example / path).read_bytes())
        self.cli("build", "quality/evaluate.aim")
        report = json.loads(self.cli("evaluate", "quality/evaluate.onnx", "data/colors_test.csv",
                                     "--threshold", "95", "--json"))
        self.assertEqual(report["classes"][5], "żółty")
        self.assertEqual(report["rows"], 18)
        self.assertEqual(report["correct"], 18)
        self.assertIn("Macierz pomyłek", self.cli("evaluate", "quality/evaluate.rgb.safetensors",
                                                  "data/colors_test.csv"))
        self.assertIn("--threshold", self.cli("evaluate", "quality/evaluate.onnx", "data/colors_test.csv",
                                              "--threshold", "-1", fail=True))
