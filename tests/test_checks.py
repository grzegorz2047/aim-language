"""Kontrola programu i porównanie czterech wykonań bez zapisywania artefaktów."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from safetensors.numpy import save

import aim
from aim_lang.core import runtime
from aim_lang.core import training


CLI = Path(__file__).resolve().parents[1] / "aim.py"
TRAIN = """
    model gate { input 1 hidden 8 relu output 2 }
    train gate from "train.csv" { epochs 100 learning_rate 0.2 validate "test.csv" }
    for b in input { print gate(b) }
"""


class CheckTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "project" / "app.aim"
        self.source.parent.mkdir()

    def snapshot(self):
        return {p.relative_to(self.root): (p.read_bytes(), p.stat().st_mtime_ns)
                for p in self.root.rglob("*") if p.is_file()}

    def cli(self, command, *args, data=b"", fail=False):
        before = self.snapshot()
        result = subprocess.run(
            [sys.executable, "-B", CLI, command, "project/app.aim", *args],
            cwd=self.root, input=data, capture_output=True, timeout=30
        )
        self.assertEqual(self.snapshot(), before)
        self.assertNotIn(b"Traceback", result.stderr)
        self.assertEqual(result.returncode != 0, fail, result.stderr)
        if fail:
            self.assertEqual(result.stdout, b"")
            self.assertTrue(result.stderr.strip())
        elif command == "verify":
            self.assertIn(b"SafeTensors", result.stderr)
            self.assertIn(b"ONNX", result.stderr)
        return result

    def test_verify_text_bytes_stdin_and_empty_output(self):
        self.source.write_text("for b in input { print b }", encoding="utf-8-sig")
        for args, data, expected in [
            ([], b"", b""),
            (["Łucja 🌍"], b"", "Łucja 🌍".encode()),
            (["--bytes", "0", "255", "10"], b"", b"\0\xff\n"),
            (["--stdin"], bytes(range(256)), bytes(range(256))),
        ]:
            with self.subTest(args=args):
                self.assertEqual(self.cli("verify", *args, data=data).stdout, expected)
        self.cli("verify", "--bytes", "256", fail=True)

    def test_check_validates_syntax_types_and_execution_limits(self):
        for source in (
            'if true { print "incomplete"',
            "let x: u8 = 256",
            "while true limit 65535 { while true limit 65535 {} }",
            "let a: [u64; 220] = [0; 220] for b in input { print a[b] }",
            'model m from "missing.onnx" print m(0)',
        ):
            with self.subTest(source=source):
                self.source.write_text(source, encoding="utf-8")
                self.cli("check", fail=True)

    def test_check_does_not_execute_and_verify_discards_partial_output(self):
        self.source.write_text("while true limit 0 {}", encoding="utf-8")
        self.cli("check")
        self.source.write_text("""
            print "partial"
            let a: [u8; 1] = [42]
            for b in input {
                if b == 0 { while true limit 1 {} }
                print a[b]
            }
        """, encoding="utf-8")
        for byte, diagnostic in (("0", b"while"), ("1", b"indeks")):
            result = self.cli("verify", "--bytes", byte, fail=True)
            self.assertIn(diagnostic, result.stderr)

    def test_relative_import_and_unrelated_existing_binaries(self):
        self.source.write_text('model m from "gate.safetensors" for b in input { print m(b) }',
                               encoding="utf-8")
        imported = self.source.parent / "gate.safetensors"
        imported.write_bytes(save({"weight": np.array([[0], [1]], np.float32),
                                   "bias": np.array([127, 0], np.float32)}))
        for suffix in (".onnx", ".safetensors", ".opt.onnx", ".opt.safetensors"):
            self.source.with_suffix(suffix).write_bytes(b"old program")
        self.cli("check")
        self.assertEqual(self.cli("verify", "--bytes", "127", "128").stdout, b"01")
        imported.write_bytes(b"invalid model")
        self.cli("check", fail=True)

    def test_check_validates_both_csv_files_without_training(self):
        self.source.write_text(TRAIN, encoding="utf-8")
        train = self.source.parent / "train.csv"
        valid = self.source.parent / "test.csv"
        train.write_text("x,label\n0,0\n255,1\n", encoding="utf-8")
        valid.write_text("x,label\n5,0\n250,1\n", encoding="utf-8")
        before = self.snapshot()
        with patch("aim_lang.core.training.fit", side_effect=AssertionError), redirect_stdout(io.StringIO()):
            aim.check(self.source)
        self.assertEqual(self.snapshot(), before)
        self.cli("check")
        self.assertEqual(self.cli("verify", "--bytes", "250", "5").stdout, b"10")
        valid.write_text("x,label\n256,1\n", encoding="utf-8")
        self.assertIn(b"test.csv", self.cli("check", fail=True).stderr)
        valid.write_text("x,label\n5,0\n", encoding="utf-8")
        train.write_text("x,label\n0,0\n", encoding="utf-8")
        self.assertIn(b"train.csv", self.cli("check", fail=True).stderr)

    def test_verify_trains_once_for_all_four_variants(self):
        self.source.write_text(TRAIN, encoding="utf-8")
        (self.source.parent / "train.csv").write_text("0,0\n255,1\n", encoding="utf-8")
        (self.source.parent / "test.csv").write_text("5,0\n", encoding="utf-8")
        for suffix in (".gate.onnx", ".gate.safetensors"):
            self.source.with_suffix(suffix).write_bytes(b"old classifier")
        before = self.snapshot()
        with (patch("aim_lang.core.training.fit", wraps=training.fit) as fit,
              patch("aim_lang.core.runtime.infer", wraps=runtime.infer) as tensors,
              patch("aim_lang.core.runtime.infer_onnx", wraps=runtime.infer_onnx) as graphs,
              redirect_stderr(io.StringIO())):
            self.assertEqual(aim.verify(self.source, data=b"\x00\xff"), b"01")
        fit.assert_called_once()
        self.assertEqual(tensors.call_count, 2)
        self.assertEqual(graphs.call_count, 2)
        self.assertEqual({call.args[0]["W"].dtype for call in tensors.call_args_list},
                         {np.dtype(np.float32), np.dtype(np.int8)})
        types = set()
        for call in graphs.call_args_list:
            graph = onnx.load_model_from_string(call.args[0]).graph
            types.add(next(t.data_type for t in graph.initializer if t.name == "W"))
        self.assertEqual(types, {onnx.TensorProto.FLOAT, onnx.TensorProto.INT8})
        self.assertEqual(self.snapshot(), before)

    def test_verify_rejects_a_backend_mismatch(self):
        self.source.write_text('print "ok"', encoding="utf-8")
        for outputs in ((b"wrong", b"ok"), (b"ok", b"wrong")):
            with (self.subTest(outputs=outputs), patch("aim_lang.core.runtime.infer_onnx", side_effect=outputs),
                  self.assertRaises(ValueError)):
                aim.verify(self.source, data=b"")
