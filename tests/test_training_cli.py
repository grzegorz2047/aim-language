"""AIM training declarations through the compiler and command line."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import load, save

from aim_lang.core.compiler import CompileError, compile_source
from aim_lang.core.models import export_classifier, load_model
from aim_lang.core.runtime import infer, infer_onnx


CLI = Path(__file__).resolve().parents[1] / "aim.py"
ARCH = "model classifier { input 1 output 2 }\n"
TRAIN = 'train classifier from "data/train.csv" { epochs 250 learning_rate 0.5 }\n'
MLP = """
    model classifier { input 1; hidden 12 relu; output 2; }
    train classifier from "data/train.csv" {
        epochs 250; learning_rate 0.5; seed 42;
        validate "data/test.csv";
    }
"""
PREDICT = "for b in input { print classifier(b) }"
SAMPLES = bytes([255, 8, 247, 0])


class TrainingCliTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.app = self.root / "project"
        self.source = self.app / "program.aim"
        self.train = self.app / "data" / "train.csv"
        self.valid = self.app / "data" / "test.csv"
        self.train.parent.mkdir(parents=True)
        self.train.write_text("x,label\n0,0\n16,0\n239,1\n255,1\n", encoding="utf-8")
        self.valid.write_text("x,label\n8,0\n247,1\n", encoding="utf-8")

    def cli(self, command, source, *, fail=False):
        self.source.write_text(source, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, CLI, command, "project/program.aim"],
            cwd=self.root, capture_output=True, timeout=30
        )
        self.assertEqual(result.returncode, 1 if fail else 0, result.stderr.decode())
        self.assertNotIn(b"Traceback", result.stderr)

    def reimport(self, name):
        for ext in ("safetensors", "onnx"):
            with self.subTest(model=name, ext=ext):
                source = f'model classifier from "program.{name}.{ext}"\n' + PREDICT
                weights = compile_source(source, base_dir=self.app)
                self.assertEqual(infer(weights, SAMPLES), b"1010")

    def test_build_produces_independent_classifiers_and_programs(self):
        self.cli("build", MLP + PREDICT)
        self.source.unlink()
        self.train.unlink()
        self.valid.unlink()
        self.reimport("classifier")
        for ext in ("safetensors", "onnx"):
            (self.app / f"program.classifier.{ext}").unlink()
        for ext in ("safetensors", "onnx"):
            artifact = self.root / ("standalone." + ext)
            self.source.with_suffix("." + ext).rename(artifact)
            result = subprocess.check_output(
                [sys.executable, CLI, "run", artifact, "--stdin"],
                cwd=self.root, input=SAMPLES, timeout=30
            )
            self.assertEqual(result, b"1010")
            artifact.unlink()

    def test_train_writes_only_reusable_classifiers(self):
        second = MLP.replace("classifier", "second")
        self.cli("train", ARCH + TRAIN + second + PREDICT)
        self.assertFalse(self.source.with_suffix(".onnx").exists())
        self.assertFalse(self.source.with_suffix(".safetensors").exists())
        self.reimport("classifier")
        self.reimport("second")

    def test_build_allows_declarations_without_statements(self):
        self.cli("build", ARCH + TRAIN)
        self.reimport("classifier")
        weights = load(self.source.with_suffix(".safetensors").read_bytes())
        self.assertEqual(infer(weights), b"")
        self.assertEqual(infer_onnx(self.source.with_suffix(".onnx"), b""), b"")

    def test_compiler_trains_ensemble_and_reloads_changed_data(self):
        source = ARCH + TRAIN + MLP.replace("classifier", "other") + """
            ensemble mix = [classifier, other]
            fn main() {
                let id: u8 = 0
                let pct: u8 = 0
                for b in input {
                    (id, pct) = mix(b)
                    print id
                }
            }
        """
        first = compile_source(source, base_dir=self.app)
        self.train.write_text("0,1\n16,1\n239,0\n255,0\n", encoding="utf-8")
        self.valid.write_text("8,1\n247,0\n", encoding="utf-8")
        second = compile_source(source, base_dir=self.app)
        self.assertEqual(infer(first, SAMPLES), b"1010")
        self.assertEqual(infer(second, SAMPLES), b"0101")

    def test_training_keywords_remain_contextual(self):
        source = """
            fn train(hidden: u8) -> u8 { return hidden }
            let epochs = 42
            let validate = true
            let model = train(epochs)
            if validate { print model }
        """
        self.assertEqual(infer(compile_source(source)), b"42")

    def test_invalid_budget_does_not_start_training(self):
        source = ARCH + TRAIN + "while true limit 65535 { while true limit 65535 {} }"
        with patch("aim_lang.core.training.fit", side_effect=AssertionError), self.assertRaises(CompileError):
            compile_source(source, base_dir=self.app)

    def test_transposed_linear_weights_survive_both_exports(self):
        w = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32).T
        b = np.arange(6, dtype=np.float32)[::2]
        for ext, blob in zip(("safetensors", "onnx"), export_classifier([(w, b)]), strict=True):
            path = self.app / ("matrix." + ext)
            path.write_bytes(blob)
            (stored_w, stored_b), = load_model(path)
            np.testing.assert_array_equal(w, stored_w)
            np.testing.assert_array_equal(b, stored_b)

    def test_seven_hidden_layers_and_largest_seed(self):
        arch = ARCH.replace("output", "hidden 2 relu " * 7 + "output")
        recipe = 'train classifier from "data/train.csv" { epochs 1 learning_rate 1 seed 4294967295 }'
        weights = compile_source(arch + recipe + "print classifier(0)", base_dir=self.app)
        self.assertIn(infer(weights), (b"0", b"1"))

    def test_train_needs_a_recipe_and_reports_missing_files(self):
        self.cli("train", 'print "ok"', fail=True)
        self.cli("build", ARCH + TRAIN.replace("train.csv", "absent.csv") + PREDICT, fail=True)
        self.assertFalse(list(self.app.glob("*.onnx")))
        self.assertFalse(list(self.app.glob("*.safetensors")))

    def test_companion_must_not_overwrite_an_import(self):
        target = self.app / "program.classifier.safetensors"
        original = save({"weight": np.eye(2, 1, dtype=np.float32), "bias": np.zeros(2, np.float32)})
        target.write_bytes(original)
        source = f'model prior from "{target.name}"\n' + ARCH + TRAIN + "print prior(0)"
        for command in ("train", "build"):
            with self.subTest(command=command):
                self.cli(command, source, fail=True)
                self.assertEqual(target.read_bytes(), original)
                self.assertFalse(list(self.app.glob("*.onnx")))

    def test_invalid_declarations_and_data_mismatches(self):
        self.valid.write_text("x,y,label\n8,0,0\n247,255,1\n", encoding="utf-8")
        for source in (
            ARCH, TRAIN, ARCH + ARCH + TRAIN, ARCH + TRAIN + TRAIN,
            ARCH + TRAIN.replace("classifier", "unknown"),
            "fn f() { " + ARCH + TRAIN + " }",
            ARCH.replace("input 1", "input 2") + TRAIN,
            ARCH.replace("output 2", "output 3") + TRAIN,
            ARCH.replace("output 2", "output 1") + TRAIN,
            ARCH.replace("output", "hidden 3 sigmoid output") + TRAIN,
            ARCH.replace("output", "hidden 2 relu " * 8 + "output") + TRAIN,
            MLP, MLP.replace("test.csv", "absent.csv"),
            ARCH + TRAIN + "print classifier(0, 0)",
        ):
            with self.subTest(source=source), self.assertRaises(CompileError):
                compile_source(source, base_dir=self.app)

    def test_invalid_training_options(self):
        for options in (
            "epochs 5", "learning_rate 0.5", "epochs 0 learning_rate 1",
            "epochs 100001 learning_rate 1", "epochs 1.5 learning_rate 1",
            "epochs 2 learning_rate 0", "epochs 2 learning_rate 1.1",
            "epochs 2 learning_rate 0.1 seed -1", "epochs 2 learning_rate 1 seed 4294967296",
            "epochs 2 epochs 3 learning_rate 0.1", "epochs 2 learning_rate 0.1 unknown 1",
        ):
            source = ARCH + 'train classifier from "data/train.csv" { ' + options + ' }'
            with self.subTest(options=options), self.assertRaises(CompileError):
                compile_source(source, base_dir=self.app)
