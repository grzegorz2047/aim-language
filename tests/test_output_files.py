"""Spójność zestawu plików zapisywanego przez polecenia build i train."""

import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from aim_lang.core.models import load_model


CLI = Path(__file__).resolve().parents[1] / "aim.py"


class OutputFileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "data.csv").write_text("0,0\n255,1\n", encoding="utf-8")
        (self.root / "app.aim").write_text("""
            model m { input 1 output 2 }
            train m from "data.csv" { epochs 5 learning_rate 0.1 }
            print m(255)
        """, encoding="utf-8")

    def cli(self, command):
        return subprocess.run(
            [sys.executable, "-B", CLI, command, "app.aim"],
            cwd=self.root, capture_output=True, timeout=30
        )

    def test_build_read_only_last_target_preserves_entire_batch(self):
        if os.name == "posix" and os.geteuid() == 0:
            self.skipTest("Root może zapisywać pliki tylko do odczytu.")
        # Jeden z wcześniejszych celów jest nowy, dwa pozostałe już istnieją.
        (self.root / "app.m.safetensors").write_bytes(b"old classifier")
        (self.root / "app.safetensors").write_bytes(b"old program")
        last = self.root / "app.onnx"
        last.write_bytes(b"read only")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        mode = last.stat().st_mode
        try:
            last.chmod(stat.S_IREAD)
            try:
                with last.open("r+b"):
                    self.skipTest("System pozwala zapisywać plik tylko do odczytu.")
            except PermissionError:
                pass
            result = self.cli("build")
            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertNotIn(b"Traceback", result.stderr)
            self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, before)
        finally:
            if last.exists():
                last.chmod(mode)

    def test_train_breaks_hard_link_without_changing_program(self):
        program = self.root / "app.safetensors"
        program.write_bytes(b"old program")
        classifier = self.root / "app.m.safetensors"
        try:
            classifier.hardlink_to(program)
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"Nie można utworzyć dowiązania twardego: {exc}")
        result = self.cli("train")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(program.read_bytes(), b"old program")
        self.assertFalse(program.samefile(classifier))
        for path in (classifier, self.root / "app.m.onnx"):
            self.assertEqual(load_model(path)[0][0].shape, (2, 1))
        self.assertFalse((self.root / "app.onnx").exists())
