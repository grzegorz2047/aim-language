"""Diagnostyka nagłówków funkcji i ostrzeżenia o cyfrach spoza ASCII."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnxruntime as ort

from aim_lang.core.compiler import CompileError, compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "aim.py"


class DiagnosticsTests(unittest.TestCase):
    def check_program(self, source, expected, data=b"", *, base_dir=ROOT):
        warnings = []
        weights = compile_source(source, base_dir=base_dir, warnings_out=warnings)
        self.assertEqual(infer(weights, data), expected)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            export_onnx(weights), options, providers=["CPUExecutionProvider"]
        )
        result, *status = session.run(None, {"input": np.frombuffer(data, np.uint8)})
        if status:
            self.assertEqual(status[0].item(), 0)
        self.assertEqual(result.tobytes(), expected)
        return warnings

    def test_malformed_fn_headers_have_specific_diagnostics(self):
        cases = (
            ("fn f(x) {}", r"^1:7  Parametr 'x' wymaga dwukropka i typu, np\. x: u8\."),
            ("fn f(a: u8, b) -> u9 { return a }", r"^1:14  Parametr 'b' wymaga dwukropka i typu, np\. b: u8\."),
            ("fn f(a: u8,) {}", r"^1:12  Usuń nadmiarowy przecinek przed '\)' w liście parametrów\."),
            ("fn f(a: u8 b: u8) {}", r"^1:12  Oczekiwano ',' między parametrami lub '\)' na końcu listy\."),
            ("fn f(x: u8) -> u8", r"^1:18  Oczekiwano '\{'"),
            ("fn f(x: u8 { return x }", r"^1:12  Oczekiwano ',' między parametrami lub '\)' na końcu listy\."),
            ("if true {\n  fn f(x) {}\n}", r"^2:3  Funkcję zadeklaruj na najwyższym poziomie\."),
        )
        for source, pattern in cases:
            with self.subTest(source=source):
                with self.assertRaisesRegex(CompileError, pattern):
                    compile_source(source)

    def test_module_warning_once_even_when_called_twice(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "helper.aim").write_text("fn show(a: [u8; 1]) { print a[٠] }", "utf-8")
            source = 'import "helper.aim" let arr: [u8; 1] = [9] show(arr) show(arr)'
            warnings = self.check_program(source, b"99", base_dir=root)
            self.assertEqual(len(warnings), 1)
            self.assertIn("helper.aim:1:", warnings[0])

    def test_legacy_fn_variable_remains_compatible(self):
        for source, expected in (
            ('fn f() { print "!" } let fn = 1 print fn f()', b"1!"),
            ('let fn = 2 print fn show(fn) fn show(x: u8) { print x }', b"22"),
            ('let fn = 1 print fn if true { print "ok" }', b"1ok"),
        ):
            with self.subTest(source=source):
                self.assertEqual(self.check_program(source, expected), [])

    def test_non_ascii_digits_in_expressions_warn_and_run_in_both_backends(self):
        warnings = self.check_program("let x: u8 = \u0661\u0662 print x", b"12")
        self.assertEqual(len(warnings), 1)
        self.assertIn("1:13", warnings[0])
        self.assertIn("Ostrzeżenie:", warnings[0])
        self.assertIn("odczytano jako 12", warnings[0])

        long_zero = "\u0660" * 20 + "\u0667"
        warnings = self.check_program(f"let x: u8 = {long_zero} print x", b"7")
        self.assertEqual(len(warnings), 1)
        self.assertIn("odczytano jako 000000000000000000007", warnings[0])

    def test_non_ascii_digits_in_bounds_and_training(self):
        warnings = self.check_program(
            "let a: [u8; \u0662] = [\u0661; \u0662] while false limit \u0660 {} print a[0]",
            b"1",
        )
        self.assertEqual(len(warnings), 4)
        self.assertTrue(all("Ostrzeżenie:" in w for w in warnings))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data.csv").write_text("x,label\n0,0\n255,1\n", encoding="utf-8")
            source = """
                model g { input \u0661 output \u0662 }
                train g from "data.csv" {
                    epochs \u0665\u0660
                    learning_rate \u0660.\u0665
                    seed \u0664\u0662
                }
                print g(0)
            """
            warnings = self.check_program(source, b"0", base_dir=root)
            self.assertEqual(len(warnings), 5)
            self.assertTrue(any("odczytano jako 0.5" in w for w in warnings))

    def test_non_ascii_digit_warning_deduplicated_and_checked_for_unused_fn(self):
        warnings = self.check_program(
            "fn f() -> u8 { return \u0667 } print f() print f()",
            b"77",
        )
        self.assertEqual(len(warnings), 1)
        warnings = self.check_program(
            "fn unused() -> u8 { return \u0669 } print 1",
            b"1",
        )
        self.assertEqual(len(warnings), 1)
        self.assertIn("odczytano jako 9", warnings[0])

    def test_ascii_program_has_no_warnings_and_unicode_type_suffix_rejected(self):
        self.assertEqual(self.check_program("let x: u8 = 42 print x", b"42"), [])
        with self.assertRaises(CompileError):
            compile_source("let x: u\u0668 = 1")

    def test_cli_check_verify_build_emit_warning_on_stderr_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "digits.aim"
            source.write_text("let x: u8 = \u0661\u0662\nprint x\n", encoding="utf-8")
            for command in ("check", "verify", "build"):
                with self.subTest(command=command):
                    proc = subprocess.run(
                        [sys.executable, "-B", CLI, command, str(source)],
                        cwd=root, capture_output=True, timeout=30,
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    stderr = proc.stderr.decode("utf-8")
                    self.assertIn("1:13", stderr)
                    self.assertIn("Ostrzeżenie:", stderr)
                    self.assertIn("odczytano jako 12", stderr)
                    if command == "verify":
                        self.assertEqual(proc.stdout, b"12")


if __name__ == "__main__":
    unittest.main()
