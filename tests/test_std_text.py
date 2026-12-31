"""Filtry z biblioteki standardowej są wykonywane przez skompilowane wagi."""

from pathlib import Path
from itertools import product
import json
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import load, save

from aim_lang.core.compiler import CompileError, Program, compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer, infer_onnx
from aim_lang.core.streaming import Stream


ROOT = Path(__file__).resolve().parents[1]


class StandardTextTests(unittest.TestCase):
    def check_filter(self, name, cases):
        source = f'import "std:text"\nlet value = {name}(input)\nprint value'
        for optimized in (False, True):
            weights = load(save(compile_source(source, optimize=optimized)))
            graph = export_onnx(weights)
            for data, expected in cases:
                with self.subTest(name=name, data=data, optimized=optimized):
                    self.assertEqual(infer(weights, data), expected)
                    self.assertEqual(infer_onnx(graph, data), expected)

    def test_remove_ascii_spaces_only(self):
        self.check_filter("remove_spaces", [
            (b"A 1 2", b"A12"), (b"", b""), (b"   ", b""),
            (" Żółć 🐈\t\n\u00a0  ".encode(), "Żółć🐈\t\n\u00a0".encode()),
            (bytes(range(256)), bytes(range(256)).replace(b" ", b"")),
        ])

    def test_keep_only_ascii_digits(self):
        self.check_filter("digits_only", [
            (b"", b""), (b"+48 123-045", b"48123045"),
            ("Ł١４ 09".encode(), b"09"), (bytes(range(256)), b"0123456789"),
        ])

    def test_trim_and_collapse_ascii_whitespace(self):
        self.check_filter("normalize_spaces", [
            (b"", b""), (b" \t\r\n\v\f", b""),
            (b"  A\r\nB\t \v C\fD  ", b"A B C D"),
            ("  Łódź \t 🐈\u00a0 \n".encode(), "Łódź 🐈\u00a0".encode()),
            (bytes(range(256)), b" ".join(bytes(range(256)).split())),
        ])

    def test_filter_in_main_carries_pending_space_across_chunks(self):
        weights = compile_source(
            'import "std:text" fn main() { print "[" print normalize_spaces(input) print "]" }'
        )
        stream = Stream(weights)
        chunks = [b" ", b"\xc5", b"\x81\t ", b" \n", b"", b"A ", b""]
        result = b"".join(stream.feed(chunk) for chunk in chunks) + stream.feed(final=True)
        self.assertEqual(result, "[Ł A]".encode())

    def test_idempotent_import_includes_indirect_import_without_file_dependency(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "lib.aim"
            path.write_text('import "std:text"', encoding="utf-8")
            source = 'import "lib.aim" import "std:text" import "std:text" print digits_only(input)'
            program = Program(source, folder)
            self.assertEqual(program.dependencies, {path.resolve()})
            self.assertEqual(infer(compile_source(source, base_dir=folder), b"a42"), b"42")

    def test_unused_filters_do_not_increase_model_size(self):
        expected = compile_source('print "ok"')
        actual = compile_source('import "std:text" print "ok"')
        self.assertEqual(expected.keys(), actual.keys())
        for key in expected:
            np.testing.assert_array_equal(expected[key], actual[key])

    def test_invalid_module_collisions_and_input_scope(self):
        for source, error in (
            ('import "std:unknown"', "Nieznany moduł standardowy"),
            ('import "std:text" fn digits_only() {}', "Kolizja nazwy"),
            ('import "std:text" model remove_spaces from "missing.onnx"', "Kolizja nazwy"),
            ('digits_only()', "Nieznana funkcja"),
            ('import "std:text" remove_spaces("a b")', "Użyj wyniku"),
            ('import "std:text" print remove_spaces()', "Brak tekstu"),
            ('import "std:text" print digits_only(input) print remove_spaces(input)', "ponownie"),
            ('import "std:text" for x in input {} print digits_only(input)', "ponownie"),
            ('import "std:text" print digits_only(input) for x in input {}', "jedna pętla"),
            ('import "std:text" if true { print digits_only(input) }', "bezpośrednio"),
            ('import "std:text" fn wrap_digits() { print digits_only(input) }', "bezpośrednio"),
            ('import "std:text" print digits_only(2)', "Oczekiwano tekstu"),
            ('import "std:text" print digits_only(input, input)', "jednego tekstu"),
            ('let t = input print t print t', "ponownie"),
            ('let t = input t = "abc"', "niezmienny"),
            ('let t = input let t = 0', "Zajęta nazwa"),
            ('let t = input if t == "ok" {}', "oznacza tekst"),
            ('let t = input print t + "!"', "dwóch instrukcji"),
            ('let t: u8 = input', "oznacza tekst"),
            ('let t = input for b in t {} print input', "ponownie"),
            ('fn f(x: u8) {} let t = input f(t)', "oznacza tekst"),
            ('let t = input while false {print t}', "bezpośrednio"),
            ('let t = input for x in input {print t}', "bezpośrednio"),
            ('import "std:text" print ' + "digits_only(" * 65 + "input" + ")" * 65, "64"),
            ('fn stream() {print unknown} print input', "Nieznana zmienna"),
            ('fn ordinary() { for x in input {} }', "Pętlę po wejściu"),
        ):
            with self.subTest(source=source), self.assertRaisesRegex(CompileError, error):
                compile_source(source)

    def test_let_has_no_io_and_print_controls_order(self):
        for body, expected in (
            ('', b''), ('print "ok"', b'ok'), ('print input', b'A 1 2'),
            ('print "[" print kod print "]"', b'[A12]'),
            ('let digits = digits_only(kod) print digits', b'12'),
            ('for b in input { print b }', b'A 1 2'),
        ):
            warnings = []
            weights = compile_source('import "std:text" let kod = remove_spaces(input) ' + body,
                                     warnings_out=warnings)
            self.assertEqual(infer(weights, b"A 1 2"), expected)
            self.assertEqual(infer_onnx(export_onnx(weights), b"A 1 2"), expected)
            self.assertEqual(bool(warnings), "kod" not in body)
            if warnings:
                self.assertIn("print kod", warnings[0])

    def test_literal_is_reusable_next_to_stream_and_local_names_are_isolated(self):
        source = ('import "std:text" let pending = " " let started = input '
                  'let b = remove_spaces("Ł \\" 1 \\n") print b print pending '
                  'print normalize_spaces(started) print b')
        expected = 'Ł"1\n Ola AŁ"1\n'.encode()
        weights = compile_source(source)
        self.assertEqual(infer(weights, b" Ola \tA "), expected)
        self.assertEqual(infer_onnx(export_onnx(weights), b" Ola \tA "), expected)

    def test_fused_stream_has_same_semantics_as_literal_for_all_triples(self):
        data = "  Ł ó\t dź  🦊\n 0 1\n\n 4\u00a0 ٢ "
        operations = {
            "remove_spaces": lambda s: s.replace(" ", ""),
            "normalize_spaces": lambda s: re.sub(r"[ \t\n]+", " ", s).strip(" "),
            "digits_only": lambda s: "".join(c for c in s if "0" <= c <= "9"),
        }
        for order in product(operations, repeat=3):
            with self.subTest(order=order):
                code = "input"
                expected = data
                for name in order:
                    code = f"{name}({code})"
                    expected = operations[name](expected)
                literal = code.replace("input", json.dumps(data, ensure_ascii=False))
                source = f'import "std:text" print {literal} print "|" print {code}'
                weights = compile_source(source)
                self.assertEqual(infer(weights, data.encode()), (expected + "|" + expected).encode())

    def test_legacy_filter_has_migration_warning_and_clean_stdout(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.aim"
            path.write_text('import "std:text"\nremove_spaces()', encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, ROOT / "aim.py", "verify", path, "A 1 2"],
                cwd=folder, capture_output=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, b"A12")
            self.assertIn(b"print remove_spaces(input)", proc.stderr)

    def test_verify_takes_positional_text_without_module_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "filtr.aim"
            path.write_text('import "std:text"\nprint remove_spaces(input)', encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, ROOT / "aim.py", "verify", path, "A 1 2"],
                cwd=folder, capture_output=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, b"A12")
