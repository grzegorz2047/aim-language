"""Wybór architektury na walidacji i ponowne użycie wag bez projektu źródłowego."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.core.compiler import CompileError, compile_source
from aim_lang.core.evaluation import evaluate
from aim_lang.core.models import load_classifier
from aim_lang.core.replacement import _publish
from aim_lang.core.runtime import infer
from aim_lang.core.training import fit
from aim_lang.core.tuning import tune


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "tuning"


class TuningTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.project = self.root / "example"
        self.project.mkdir()
        for filename in ("signal.aim", "read.aim", "train.csv", "validate.csv", "test.csv"):
            shutil.copyfile(DEMO / filename, self.project / filename)
        self.source = self.project / "signal.aim"
        self.original = self.source.read_text("utf-8")

    def cli(self, *args, fail=False):
        proc = subprocess.run(
            [sys.executable, ROOT / "aim.py", "tune", "example/signal.aim", "--model", "signal",
             *args], cwd=self.root, capture_output=True, timeout=30
        )
        self.assertEqual(proc.returncode, 1 if fail else 0, proc.stderr.decode())
        self.assertNotIn(b"Traceback", proc.stderr)
        return proc

    def test_selects_smallest_among_best_on_validation_and_reimports_both(self):
        result = self.cli("--hidden", "0", "4", "8", "--json")
        self.assertFalse(result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual((report["rows"], report["validation_rows"]), (16, 8))
        summary = [(c["shape"], c["validation_correct"], c["parameters"])
                   for c in report["candidates"]]
        self.assertEqual(summary, [([1, 2], 4, 4), ([1, 4, 2], 8, 18), ([1, 8, 2], 8, 34)])
        self.assertEqual(report["best"], report["candidates"][1])
        self.assertEqual(self.source.read_text("utf-8"), self.original)
        self.source.unlink()
        (self.project / "train.csv").unlink()
        (self.project / "validate.csv").unlink()
        reader = (self.project / "read.aim").read_text("utf-8")
        for ext in ("safetensors", "onnx"):
            path = self.root / report["outputs"][ext]
            self.assertEqual(path, self.project / f"signal.signal.tuned.{ext}")
            layers, contract = load_classifier(path)
            self.assertEqual([w.shape for w, b in layers], [(4, 1), (2, 4)])
            self.assertEqual(contract.classes, ("poza zakresem", "w zakresie"))
            self.assertEqual(contract.features, ("value",))
            source = reader.replace(".onnx", "." + ext)
            self.assertEqual(infer(compile_source(source, base_dir=self.project),
                                   bytes([4, 116, 140, 252])), b"0110")
            self.assertEqual(evaluate(path, self.project / "test.csv")["correct"], 8)

    def test_reproducible_across_order_and_repeated_widths_without_test_set(self):
        (self.project / "test.csv").unlink()
        a = tune(self.source, name="signal", hidden=[8, 4, 4, 0])
        b = tune(self.source, name="signal", hidden=[4, 8], output_prefix=self.root / "model.v2")
        for ext in ("safetensors", "onnx"):
            self.assertEqual(Path(a["outputs"][ext]).read_bytes(),
                             Path(b["outputs"][ext]).read_bytes())
            self.assertEqual(Path(b["outputs"][ext]), self.root / f"model.v2.{ext}")
        a.pop("outputs")
        b.pop("outputs")
        self.assertEqual(a, b)

    def test_validation_beats_higher_training_accuracy(self):
        (self.project / "validate.csv").write_text(
            "value,label\n8,0\n48,0\n92,0\n112,0\n144,1\n164,1\n208,1\n248,1\n", encoding="utf-8"
        )
        result = tune(self.source, name="signal", hidden=[4])
        linear, hidden = result["candidates"]
        self.assertLess(linear["correct"], hidden["correct"])
        self.assertGreater(linear["validation_correct"], hidden["validation_correct"])
        self.assertEqual(result["best"], linear)

    def test_includes_declared_deep_architecture_and_skips_unselected_training(self):
        deep = self.original.replace("input 1", "input 1 hidden 6 relu hidden 3 relu")
        self.source.write_text(deep + self.original.replace("signal", "other"), encoding="utf-8")
        with patch("aim_lang.core.tuning.fit", wraps=fit) as train:
            result = tune(self.source, name="signal", hidden=[0, 4])
        self.assertEqual(train.call_count, 3)
        declared = result["candidates"][0]
        self.assertEqual(declared["shape"], [1, 6, 3, 2])
        self.assertEqual(declared["parameters"], 41)
        self.assertFalse((self.project / "signal.other.tuned.onnx").exists())

    def test_invalid_widths_names_or_sources_never_train(self):
        with patch("aim_lang.core.tuning.fit", side_effect=AssertionError):
            for widths in ([], [True], [-1], [1, 257], [3.5]):
                with self.subTest(widths=widths), self.assertRaisesRegex(ValueError, "hidden"):
                    tune(self.source, name="signal", hidden=widths)
            with self.assertRaisesRegex(ValueError, "train"):
                tune(self.source, name="absent", hidden=[0])
            with self.assertRaisesRegex(ValueError, "aim"):
                tune(self.project / "no.txt", name="signal", hidden=[4])
            with self.assertRaisesRegex(ValueError, "output-prefix"):
                tune(self.source, name="signal", hidden=[4], output_prefix=".")
            self.source.write_text(self.original + "print missing", encoding="utf-8")
            with self.assertRaises(CompileError):
                tune(self.source, name="signal", hidden=[4])

    def test_requires_an_explicit_separate_validation_file(self):
        with patch("aim_lang.core.tuning.fit", side_effect=AssertionError):
            for value in ("", 'validate "train.csv"', 'validate "copy.csv"'):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    shutil.copyfile(self.project / "train.csv", self.project / "copy.csv")
                    self.source.write_text(self.original.replace('validate "validate.csv"', value),
                                           encoding="utf-8")
                    tune(self.source, name="signal", hidden=[0])
            self.source.write_text(self.original, encoding="utf-8")
            (self.project / "validate.csv").write_text("wrong,label\n4,0\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nagłówki"):
                tune(self.source, name="signal", hidden=[4])
        self.assertFalse(list(self.project.glob("*.onnx")))
        self.assertFalse(list(self.project.glob("*.safetensors")))

    def test_cli_no_overwrite_and_custom_prefix(self):
        existing = self.project / "signal.signal.tuned.onnx"
        existing.write_bytes(b"keep")
        failed = self.cli("--hidden", "4", fail=True)
        self.assertIn(b"--output-prefix", failed.stderr)
        self.assertFalse(failed.stdout)
        self.assertEqual(existing.read_bytes(), b"keep")
        self.assertFalse(existing.with_suffix(".safetensors").exists())
        ok = self.cli("--hidden", "4", "--output-prefix", "trial")
        self.assertIn(b"wybrano", ok.stdout)
        for ext in ("safetensors", "onnx"):
            self.assertTrue((self.root / f"trial.{ext}").is_file())

    def test_concurrent_second_file_creation_rolls_back_first(self):
        def collision(staged, output):
            if output.suffix == ".onnx":
                output.write_bytes(b"other run")
            _publish(staged, output)

        with patch("aim_lang.core.tuning._publish", side_effect=collision), self.assertRaises(FileExistsError):
            tune(self.source, name="signal", hidden=[4])
        self.assertEqual((self.project / "signal.signal.tuned.onnx").read_bytes(), b"other run")
        self.assertFalse((self.project / "signal.signal.tuned.safetensors").exists())
