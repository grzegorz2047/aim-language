"""Nazwane testy AIM sprawdzają typy i wartości zwracane przez funkcje."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from aim_lang.core.program_tests import test_units as check_units


ROOT = Path(__file__).resolve().parents[1]
IMPORTS = 'import "std:text"\nimport "liczby.aim"\n'


class UnitCasesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "próba.test.aim"
        self.path.with_name("liczby.aim").write_text("""
            fn echo(x: i8) -> i8 { return x }
            fn inaczej(x: bool) -> bool { return !x }
            fn iloraz(a: u8, b: u8) -> u8 { return a / b }
            fn procedura() {}
        """, encoding="utf-8")

    def suite(self, cases):
        self.path.write_text(IMPORTS + cases, encoding="utf-8-sig")
        return check_units(self.path)

    def test_published_suite_from_another_directory(self):
        result = subprocess.run(
            [sys.executable, "-X", "utf8", ROOT / "aim.py", "test",
             ROOT / "demos" / "tekst17" / "tekst.test.aim"],
            cwd=self.path.parent, capture_output=True, encoding="utf-8", timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("8/8", result.stdout)

    def test_literal_types_and_independent_text_streams(self):
        self.assertEqual(self.suite(r'''
            test "polskie litery" { assert normalize_spaces(" Łódź \n 🚲 ") == "Łódź 🚲" }
            test "pusty" { assert normalize_spaces(" \t") == "" }
            test "znaki składni" { assert remove_spaces(" # \" } ") == "#\"}" } # uwaga
            test "minimum" { assert echo(-128) == -128 }
            test "maksimum" { assert echo(127) == 127 }
            test "negacja" { assert inaczej(false) == true }
        '''), 6)

    def test_reject_wrong_types_ranges_and_unsupported_expressions(self):
        for expr in (
            'echo("-1") == -1', 'echo(1) == "1"', 'echo(-129) == 0', 'echo(0) == 128',
            'inaczej(1) == false', 'inaczej(true) == 0', 'digits_only(3) == "3"',
            'digits_only("3") == 3', r'remove_spaces("\ud800") == ""',
            'echo() == 0', 'echo(1, 2) == 1', 'echo(1 + 2) == 3', 'echo(inaczej(true)) == 1',
            'procedura() == 0', 'brak() == 0',
        ):
            with self.subTest(expr=expr), self.assertRaisesRegex(ValueError, "granica"):
                self.suite(f'test "granica" {{ assert {expr} }}')

    def test_require_unique_names_and_at_least_one_assertion(self):
        valid = 'test "x" { assert echo(1) == 1 }'
        for cases in ("", 'print "x"', valid + valid, valid.replace('"x"', '"  "'),
                      'test "x" {}', valid[:-1], valid.replace("==", "="),
                      valid.replace("}", "assert echo(2) == }")):
            with self.subTest(cases=cases), self.assertRaises(ValueError):
                self.suite(cases)

    def test_composed_calls_and_multiple_assertions(self):
        self.assertEqual(self.suite('''
            test "złożenia" {
                assert echo(echo(1)) == 1
                assert inaczej(inaczej(true)) == true;
                assert digits_only(remove_spaces("PL 00-7")) == "007"
            }
        '''), 3)

    def test_failure_reports_source_test_and_both_formats(self):
        for call, expected, actual in (
            ('remove_spaces("Ł A")', '"A"', '"ŁA"'),
            ('iloraz(1, 0)', '0', '!3'),
            ('echo(-128)', '-127', '-128'),
            ('inaczej(true)', 'true', 'false'),
        ):
            with self.subTest(call=call):
                with self.assertRaises(ValueError) as error:
                    self.suite(f'test "błąd" {{ assert {call} == {expected} }}')
                for fragment in (self.path.name + ":3:", "błąd", call, "SafeTensors", "ONNX", actual):
                    self.assertIn(fragment, str(error.exception))

    def test_print_inside_a_function_is_not_its_return_value(self):
        self.path.with_name("liczby.aim").write_text(
            'fn wynik() -> u8 { print "1" return 2 }\n'
            r'fn zgoda() -> bool { print "false\u0000x" return true }', encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            self.suite('test "wynik" { assert wynik() == 12 }')
        self.assertEqual(self.suite('test "liczba" { assert wynik() == 2 }\n'
                                    'test "bool" { assert zgoda() == true }'), 2)
