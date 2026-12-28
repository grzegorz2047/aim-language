"""Filtry z biblioteki standardowej są wykonywane przez skompilowane wagi."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import load, save

from compiler import CompileError, Program, compile_source
from onnx_export import export_onnx
from runtime import infer, infer_onnx
from streaming import Stream


ROOT = Path(__file__).resolve().parents[1]


class StandardTextTests(unittest.TestCase):
    def check_filter(self, name, cases):
        source = f'import "std:text"\n{name}()'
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
            'import "std:text" fn main() { print "[" normalize_spaces() print "]" }'
        )
        stream = Stream(weights)
        chunks = [b" ", b"\xc5", b"\x81\t ", b" \n", b"", b"A ", b""]
        result = b"".join(stream.feed(chunk) for chunk in chunks) + stream.feed(final=True)
        self.assertEqual(result, "[Ł A]".encode())

    def test_idempotent_import_includes_indirect_import_without_file_dependency(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "lib.aim"
            path.write_text('import "std:text"', encoding="utf-8")
            source = 'import "lib.aim" import "std:text" import "std:text" digits_only()'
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
            ('import "std:text" remove_spaces("a b")', "0 argumentów"),
            ('import "std:text" print remove_spaces()', "nie zwraca"),
            ('import "std:text" digits_only() remove_spaces()', "jednego wejścia"),
            ('import "std:text" for x in input {} digits_only()', "jednego wejścia"),
            ('import "std:text" digits_only() for x in input {}', "jedna pętla"),
            ('import "std:text" if true { digits_only() }', "bezpośrednio"),
            ('import "std:text" fn wrap_digits() { digits_only() }', "bezpośrednio"),
            ('fn ordinary() { for x in input {} }', "Pętlę po wejściu"),
        ):
            with self.subTest(source=source), self.assertRaisesRegex(CompileError, error):
                compile_source(source)

    def test_verify_takes_positional_text_without_module_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "filtr.aim"
            path.write_text('import "std:text"\nremove_spaces()', encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, ROOT / "aim.py", "verify", path, "A 1 2"],
                cwd=folder, capture_output=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, b"A12")
