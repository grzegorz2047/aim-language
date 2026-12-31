"""Synthetic files only. Neither the verifier nor a native child is executed."""
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.qwen4 import qwen2_iq_check as check


ROOT = Path(__file__).resolve().parents[1]


class SourceTree(unittest.TestCase):
    def test_help_works_from_any_directory(self):
        for name in ("qwen2_iq_check", "qwen2_compare32", "qwen32_verify", "qwen32_plan", "qwen32_compare",
                     "qwen32_budget"):
            with self.subTest(name=name), TemporaryDirectory() as cwd:
                proc = subprocess.run([sys.executable, "-B", str(ROOT / f"tools/qwen4/{name}.py"), "--help"],
                                      cwd=cwd, capture_output=True, text=True, timeout=60)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("usage:", proc.stdout)

    def test_shell_scripts_have_unix_line_endings_on_windows(self):
        rules = (ROOT / ".gitattributes").read_text("utf-8").splitlines()
        self.assertIn("*.sh text eol=lf", rules)


class RuntimeFiles(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bin = self.root / "build/bin"
        self.bin.mkdir(parents=True)
        self.library = self.bin / "libggml.so.1.2"
        self.library.write_bytes(b"old")
        for name in ("model.gguf", "model.plan", "model.aim", "model.aimdata", "ref", "native"):
            (self.root / name).touch()
        (self.root / "prompt").write_text("1 2", encoding="ascii")
        self.out = self.root / "out"
        self.args = list(map(str, [self.root / "model.gguf", self.root, self.root / "prompt"]))

    def run_check(self, *args, change=lambda: None, expected=0):
        def measure(argv):
            self.out.mkdir()
            change()
            return 0

        with patch.object(check.platform, "platform", return_value="test"), \
             patch.object(check.subprocess, "run") as verify, \
             patch.object(check.qwen2_compare32, "main", side_effect=measure) as compare, \
             redirect_stderr(StringIO()) as err:
            verify.return_value.returncode = 0
            verify.return_value.stdout = b'{"ok":true,"verified_existing":true}'
            self.assertEqual(check.main([*self.args, str(self.out), *args]), expected, err.getvalue())
        if not self.out.exists():
            compare.assert_not_called()
            return None
        command, = compare.call_args.args
        self.timeout = float(command[command.index("--timeout") + 1])
        return json.loads((self.out / "integrity.json").read_bytes())

    def test_hashes_include_versioned_libraries_only(self):
        (self.bin / "libllama.so").write_bytes(b"llama")
        (self.bin / "libllama.a").touch()
        report = self.run_check()
        self.assertEqual(self.timeout, 900)
        self.assertTrue(report["accepted"])
        self.assertEqual(set(report["libraries"]), {"libllama.so", self.library.name})
        self.assertEqual(report["libraries"][self.library.name]["sha256"], sha256(b"old").hexdigest())

    def test_same_size_substitution_rejects_even_when_stats_are_unchanged(self):
        with patch.object(check, "snapshot", return_value=[0]*5):
            report = self.run_check("--timeout", "0.25", change=lambda: self.library.write_bytes(b"new"),
                                    expected=2)
        self.assertEqual(self.timeout, 0.25)
        self.assertFalse(report["inputs_unchanged"])
        self.assertFalse(report["accepted"])

    def test_added_or_missing_library_fails(self):
        added = self.bin / "libextra.so"
        self.assertFalse(self.run_check(change=added.touch, expected=2)["accepted"])
        self.out = self.root / "out2"
        self.assertFalse(self.run_check(change=added.unlink, expected=2)["accepted"])
        self.out = self.root / "out3"
        self.assertFalse(self.run_check(change=self.library.unlink, expected=2)["accepted"])
        self.out = self.root / "out4"
        self.assertIsNone(self.run_check(expected=2))

    def test_retargeting_alias_to_identical_bytes_fails(self):
        alias = self.bin / "libggml.so"
        other = self.bin / "other"
        other.write_bytes(b"old")
        try:
            alias.symlink_to(self.library.name)
        except OSError as exc:
            self.skipTest(f"Cannot create symlinks: {exc}")

        def retarget():
            alias.unlink()
            alias.symlink_to(other.name)

        report = self.run_check(change=retarget, expected=2)
        self.assertFalse(report["accepted"])
        original = report["libraries"][alias.name]
        self.assertEqual(original["target"], str(self.library.resolve()))
        self.assertEqual(original["link"], self.library.name)
        self.assertEqual(original["sha256"], report["libraries"][self.library.name]["sha256"])
        other.unlink()
        self.out = self.root / "out2"
        self.assertIsNone(self.run_check(expected=2))

    def test_reject_invalid_timeout(self):
        for value in ("0", "-1", "inf", "nan"):
            with self.subTest(value=value):
                self.assertIsNone(self.run_check("--timeout", value, expected=2))
