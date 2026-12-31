"""Weryfikacja wznawiania w kolejnych procesach, bez źródła AIM."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from aim_lang.core.compiler import compile_source
from aim_lang.core.sparse import output_pair

ROOT = Path(__file__).resolve().parents[1]


class StateCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.state = self.root / "stan.safetensors"

    def compile(self, source):
        data = output_pair(compile_source(source, layout="sparse"), stream=True)
        for ext, raw in zip(("safetensors", "onnx"), data, strict=True):
            model = self.root / ("model." + ext)
            model.write_bytes(raw)
            yield model

    def cli(self, model, *args, data=b"", success=True):
        p = subprocess.run([sys.executable, ROOT / "aim.py", "run", model, *args, "--stdin"],
                           input=data, capture_output=True, cwd=self.root, timeout=30)
        self.assertEqual(p.returncode, 0 if success else 1, p.stderr)
        self.assertNotIn(b"Traceback", p.stderr)
        return p.stdout

    def test_resume_at_eof(self):
        for model in self.compile((ROOT / "examples/parity.aim").read_text("utf-8")):
            self.assertEqual(self.cli(model, "--save-state", self.state, data=b"10"), b"")
            self.assertEqual(self.cli(model, "--resume", self.state, data=b"01"), b"parzysta")
            self.assertEqual(self.cli(model, "--resume", self.state), b"nieparzysta")
            self.state.unlink()

    def test_live_and_atomic_progress(self):
        source = 'print "[" for b in input { print b if b == 0 { print 1 / 0 } } print "]"'
        for model in self.compile(source):
            self.assertEqual(self.cli(model, "--save-state", self.state, data=b"A"), b"[A")
            last = self.state.read_bytes()
            flags = ("--resume", self.state, "--save-state", self.state, "--chunk-size", "1")
            self.assertEqual(self.cli(model, *flags, data=b"B\0", success=False), b"")
            self.assertEqual(last, self.state.read_bytes())
            self.assertEqual(self.cli(model, *flags, "--live", data=b"C"), b"C")
            self.assertEqual(self.cli(model, "--resume", self.state, data=b"D"), b"D]")
            self.state.unlink()

    def test_refuse_collisions(self):
        self.state.write_bytes(b"untouched")
        for model in self.compile('for b in input { print b }'):
            for target in (self.state, model):
                before = target.read_bytes()
                self.assertEqual(self.cli(model, "--save-state", target, data=b"X", success=False), b"")
                self.assertEqual(target.read_bytes(), before)

    def test_checkpoint_alias_is_an_independent_copy_after_atomic_save(self):
        model = next(self.compile((ROOT / "examples/parity.aim").read_text("utf-8")))
        alias = self.root / "other.state"
        self.cli(model, "--save-state", self.state, data=b"1")
        try:
            alias.hardlink_to(self.state)
        except OSError:
            self.skipTest("Brak obsługi dowiązań twardych.")
        self.cli(model, "--resume", self.state, "--save-state", alias, data=b"1")
        self.assertEqual(self.cli(model, "--resume", self.state), b"nieparzysta")
        self.assertEqual(self.cli(model, "--resume", alias), b"parzysta")
