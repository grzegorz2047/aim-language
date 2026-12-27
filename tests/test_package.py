"""Run the packaged CLI outside the source tree, with Python isolated mode."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "tools" / "package_aim.py"


class PackageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.python("-I", "-S", BUILDER)
        self.archive = self.directory / "dist" / "aim.pyz"

    def python(self, *args):
        return subprocess.check_output(
            [sys.executable, *args], cwd=self.directory, timeout=30
        )

    def test_deterministic_archive_contains_only_cli_sources(self):
        other = self.directory / "different name" / "aim-release.pyz"
        self.python("-I", "-S", BUILDER, "--output", other)
        self.assertEqual(self.archive.read_bytes(), other.read_bytes())
        modules = (
            "aim.py", "compiler.py", "integers.py", "memory.py", "model_onnx.py",
            "models.py", "network.py", "onnx_export.py", "optimizer.py", "runtime.py",
            "syntax.py", "training.py", "sparse.py", "streaming.py", "contracts.py",
            "evaluation.py", "replacement.py", "audit.py", "onnx_learning.py", "tuning.py", "profiling.py",
        )
        with ZipFile(other) as package:
            self.assertCountEqual(package.namelist(), ("__main__.py", *modules))
            for filename in modules:
                expected = (ROOT / filename).read_text("utf-8").encode()
                self.assertEqual(package.read(filename), expected)

    def test_packaged_version_matches_source(self):
        expected = self.python("-B", ROOT / "aim.py", "--version")
        self.assertTrue(expected.startswith(b"AIM Language "))
        self.assertEqual(self.python("-I", self.archive, "--version"), expected)

    def test_isolated_training_optimized_build_and_inference(self):
        data = self.directory / "train.csv"
        data.write_text("x,label\n0,0\n16,0\n239,1\n255,1\n", encoding="utf-8")
        source = self.directory / "próba.aim"
        source.write_text("""
            model gate { input 1 output 2 }
            train gate from "train.csv" { epochs 250 learning_rate 0.5 }
            print "Cześć! "
            for b in input { print gate(b) }
        """, encoding="utf-8")
        log = self.python("-I", self.archive, "build", "-O", source.name)
        self.assertIn("próba.opt.safetensors".encode(), log)
        self.python("-I", self.archive, "inspect", "próba.gate.onnx")
        source.unlink()
        data.unlink()
        for ext in ("safetensors", "onnx"):
            source.with_suffix(".gate." + ext).unlink()
        for ext in ("safetensors", "onnx"):
            with self.subTest(ext=ext):
                result = self.python("-I", self.archive, "run", "próba.opt." + ext,
                                     "--bytes", "255", "0", "16", "239")
                self.assertEqual(result, "Cześć! 1001".encode())
