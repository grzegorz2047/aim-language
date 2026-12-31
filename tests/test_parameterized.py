"""Tabele przypadków, niezależne asercje i zbiorcze raporty AIM."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.core import program_tests as runner


class ParameterizedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "zestaw.test.aim"
        self.module = self.root / "lib.aim"
        self.module.write_text("""
            import "std:text"
            fn znak(x: i8) -> i8 { return x }
            fn miesci(x: u8, limit: u8) -> bool { return x <= limit }
            fn dziel(x: u8, y: u8) -> u8 { return x / y }
            fn kod(s: text) -> text { return remove_spaces(s) }
            fn drugi(x: text, y: text) -> text { return y }
        """, encoding="utf-8")

    def run_cases(self, suite, **opts):
        self.path.write_text('import "lib.aim"\nimport "std:text"\n' + suite, encoding="utf-8-sig")
        return runner.run_units(self.path, **opts)

    def test_text_rows_use_one_real_input_model_and_no_files(self):
        with patch.object(runner, "_sequential", wraps=runner._sequential) as compile_case:
            report = self.run_cases(r'''
                test "numery" (s, wynik) in [
                    ("A 1 2", "A12"),
                    ("", ""),
                    (" \u0000 Ł 🔥 \n", "\u0000Ł🔥\n"),
                    (" \uFEFF 7 \u00a0", "\uFEFF7\u00a0"),
                    ("\"}\n# assert f() == false", "\"}\n#assertf()==false"),
                ] {
                    assert kod(s) == wynik
                    assert kod(wynik) == wynik
                }
            ''')
        self.assertEqual(report, (10, 10, []))
        compile_case.assert_called_once()
        self.assertIn("kod(input)", compile_case.call_args.args[0].source)
        self.assertEqual(set(self.root.iterdir()), {self.path, self.module})

    def test_first_different_unicode_position_and_missing_characters(self):
        passed, total, errors = self.run_cases(r"""
            test "odstępy" {
                assert kod("Ł🙂\u00a0Z") == "Ł🙂 Z"
                assert kod("1\r\n") == "1\n"
                assert kod("A ") == "A "
                assert kod("\ufeff") == ""
            }
        """)
        self.assertEqual((passed, total, len(errors)), (0, 4, 4))
        for error, difference in zip(errors, [
            "pozycja 3, oczekiwano U+0020, otrzymano U+00A0",
            "pozycja 2, oczekiwano U+000A, otrzymano U+000D",
            "pozycja 2, oczekiwano U+0020, otrzymano koniec tekstu",
            "pozycja 1, oczekiwano koniec tekstu, otrzymano U+FEFF",
        ], strict=True):
            self.assertEqual(error.count(difference), 2)
        self.assertEqual(runner._text_difference(b"1", b"\xff"), "")

    def test_multiple_text_arguments_escaped_and_composed(self):
        self.assertEqual(self.run_cases(r'''
            test "zachowaj drugi" (a, b) in [
                ("", "\u0000Ł"),
                ("pierwszy", "X\" ) print \"Y\" # \\ \u0000 \t"),
                ("stary", "nowy\n")
            ] {
                assert drugi(a, b) == b
                assert drugi(kod(a), b) == b
                assert drugi(b, a) == a
            }
        '''), (9, 9, []))

    def test_every_text_in_a_nested_call_reaches_the_port(self):
        with patch.object(runner, "_sequential", wraps=runner._sequential) as compile_case:
            report = self.run_cases(r'''
                test "ten sam tekst" (s,) in [("A B",)] {
                    assert drugi(kod(s), drugi("A B", s)) == s
                }
            ''')
        self.assertEqual(report, (1, 1, []))
        scripts = [call.args[0].source.splitlines()[-1] for call in compile_case.call_args_list]
        self.assertEqual(scripts, [
            'print drugi(kod(input), drugi("A B", "A B"))',
            'print drugi(kod("A B"), drugi(input, "A B"))',
            'print drugi(kod("A B"), drugi("A B", input))',
        ])

    def test_one_failed_assertion_reports_all_wrong_ports_without_stopping(self):
        def faulty(program):
            if 'drugi(input, "x")' in program.source:
                raise ValueError("problem pierwszego modelu")
            return None, lambda _: b"z", lambda _: b"z"

        with patch.object(runner, "_sequential", side_effect=faulty):
            report = self.run_cases('''
                test "obie próby" {
                    assert drugi("y", "x") == "x"
                    assert drugi("z", "z") == "z"
                }
            ''')
        passed, total, errors = report
        self.assertEqual((passed, total, len(errors)), (1, 2, 1))
        self.assertIn("argument tekstowy 1/2", errors[0])
        self.assertIn("problem pierwszego modelu", errors[0])
        self.assertIn("argument tekstowy 2/2", errors[0])
        self.assertIn('ONNX otrzymano "z"', errors[0])

    def test_mismatch_only_on_second_text_argument_fails(self):
        with patch.object(runner, "_sequential", return_value=(None, lambda _: b"B", lambda s: s)):
            report = self.run_cases('test "różnica" { assert drugi("B", "A") == "B" }')
        passed, total, errors = report
        self.assertEqual((passed, total, len(errors)), (0, 1, 1))
        self.assertNotIn("argument tekstowy 1/2", errors[0])
        self.assertIn("argument tekstowy 2/2", errors[0])
        self.assertIn('ONNX otrzymano "A"', errors[0])

    def test_text_to_bool_branch_and_nested_numeric_consumer(self):
        self.module.write_text("""
            import "std:text"
            fn nr(s: text, cyfry: bool) -> text {
                if cyfry { return digits_only(s) }
                return remove_spaces(s)
            }
            fn ile_x(s: text) -> u16 {
                let n: u16 = 0
                for b in s {
                    if b == "X" && n < 65535 { n = wrap(n + 1) }
                }
                return n
            }
        """, encoding="utf-8")
        self.assertEqual(self.run_cases(r'''
            test "odczyty" (s, cyfry, wynik, n) in [
                ("A X 1 X0", false, "AX1X0", 2),
                ("A X 1 X0", true, "10", 0),
                ("", true, "", 0),
                ("Ł 秘\u0000 X", false, "Ł秘\u0000X", 1)
            ] {
                assert nr(s, cyfry) == wynik
                assert ile_x(nr(s, cyfry)) == n
            }
        '''), (8, 8, []))

    def test_aggregate_compiler_warning_once_for_multiple_assertions(self):
        self.module.write_text("""
            fn wskaznik(x: u8) -> u8 {
                let n = 0
                n = wrap(n + 1)
                return x
            }
        """, encoding="utf-8")
        warnings = []
        self.assertEqual(self.run_cases('''
            test "ostrzeżenie" (x) in [(0), (1), (2)] { assert wskaznik(x) == x }
        ''', warnings=warnings), (3, 3, []))
        self.assertEqual(len(warnings), 1)
        self.assertIn("lib.aim", warnings[0])
        self.assertIn("0…1", warnings[0])

    def test_each_assertion_has_its_own_state_and_location(self):
        passed, total, errors = self.run_cases(
            'test "paczka" (n, limit, ok) in [\n'
            '    (40, 40, false),\n'
            '    (41, 40, false)\n'
            '] {\n'
            '    assert miesci(n, limit) == ok\n'
            '    assert dziel(n, 0) == 1\n'
            '    assert dziel(n, 1) == n\n'
            '}\n'
            'test "ujemny" { assert znak(-128) == -127 assert znak(5) == 5 }'
        )
        self.assertEqual((passed, total, len(errors)), (4, 8, 4))
        for message, (line, row, detail) in zip(errors, [
            (7, "wiersz 1", "miesci(40, 40)"),
            (8, "wiersz 1", "!3"),
            (8, "wiersz 2", "!3"),
            (11, "ujemny", "znak(-128)"),
        ], strict=True):
            for expected in [f"{self.path}:{line}:", row, detail, "SafeTensors", "ONNX", "Oczekiwano"]:
                self.assertIn(expected, message)
        with self.assertRaises(ValueError) as caught:
            runner.test_units(self.path)
        self.assertIn("4/8", str(caught.exception))
        self.assertIn("wiersz 2", str(caught.exception))

    def test_invalid_column_types_do_not_skip_subsequent_checks(self):
        passed, total, errors = self.run_cases('''
            test "zakres" (x, y) in [(-128, -128), (128, 5), (false, 0), (0, "0"), (1, 1)] {
                assert znak(x) == y
            }
            test "kolejny" { assert znak(0) == 0 }
        ''')
        self.assertEqual((passed, total, len(errors)), (3, 6, 3))
        for message, index in zip(errors, [2, 3, 4], strict=True):
            self.assertIn(f"wiersz {index}", message)

    def test_empty_ragged_duplicate_unused_or_unknown_columns_fail(self):
        for table in (
            '(x) in [] { assert znak(x) == 1 }',
            '(x) in [(1)] {}',
            '(x, y) in [(1)] { assert znak(x) == y }',
            '(x, x) in [(1, 2)] { assert znak(x) == 1 }',
            '(x, y) in [(1, 2)] { assert znak(x) == 1 }',
            '(x) in [(1)] { assert znak(x) == brak }',
            '(x) in [(1)] { assert znak(x) == znak(x) }',
        ):
            with self.subTest(table=table):
                passed, _, errors = self.run_cases(f'test "błąd" {table}\n'
                                                   'test "następny" { assert znak(5) == 5 }')
                self.assertEqual(passed, 1)
                self.assertEqual(len(errors), 1)
                self.assertIn("błąd", errors[0])

    def test_match_by_normalized_name_only(self):
        cases = ('test "Ło\u0301DŹ" (x) in [(-1), (2)] { assert znak(x) == x } '
                 'test "inne" { assert kod("Łódź") == "błąd" }')
        self.assertEqual(self.run_cases(cases, match="łód"), (2, 2, []))
        self.assertEqual(self.run_cases(cases, match="brak"), (0, 0, []))
        self.assertEqual(self.run_cases(cases, match="INNE")[:2], (0, 1))

    def test_one_column_short_form_and_expected_error_status(self):
        self.assertEqual(self.run_cases(r'''
            test "odstępy" (s) in ["", "   ", ("\t\n",), (" ")] {
                assert normalize_spaces(s) == ""
            }
            test "liczby" (x) in [0, -128, 127] { assert znak(x) == x }
            test "iloraz" (x, y, wynik) in [(8, 2, 4), (8, 0, !3), (0, 1, 0)] {
                assert dziel(x, y) == wynik
            }
            test "różne użycia !3" {
                assert dziel(3, 0) == !3
                assert kod("! 3") == "!3"
            }
        '''), (12, 12, []))

    def test_status_is_distinct_from_number_and_text(self):
        passed, total, errors = self.run_cases(r'''
            test "niezgodne" {
                assert dziel(6, 2) == !3
                assert kod("!3") == !3
                assert dziel(6, 0) == 3
                assert dziel(6, 0) == !-1
                assert znak(!3) == 3
            }
        ''')
        self.assertEqual((passed, total, len(errors)), (0, 5, 5))
        self.assertIn("Oczekiwano !3, SafeTensors otrzymano 3", errors[0])
        self.assertIn('Oczekiwano !3, SafeTensors otrzymano "!3"', errors[1])
        self.assertIn("Oczekiwano 3, SafeTensors otrzymano !3", errors[2])
        self.assertIn("Oczekiwano !-1, SafeTensors otrzymano !3", errors[3])
        self.assertIn("Status", errors[4])
        for value in ("!0", "!6", "!03", "!-2", "!true"):
            _, _, errors = self.run_cases(f'test "błąd" {{ assert dziel(1, 0) == {value} }}')
            self.assertTrue(errors)

    def test_malformed_block_does_not_hide_following_test(self):
        passed, total, errors = self.run_cases(
            'test "pierwszy" { assert znak(1) == } '
            'test "drugi" { assert znak(2) == 3 }'
        )
        self.assertEqual((passed, total, len(errors)), (0, 1, 2))
        self.assertIn("pierwszy", errors[0])
        self.assertIn("drugi", errors[1])

    def test_equivalent_titles_require_distinct_names_but_keep_following_tests(self):
        passed, total, errors = self.run_cases(
            'test "Łódź" { assert znak(5) == 5 } '
            'test "Ło\u0301dź" { assert znak(5) == 5 } '
            'test "ostatni" { assert znak(1) == 2 }'
        )
        self.assertEqual((passed, total, len(errors)), (1, 2, 2))
        self.assertIn("Powtórzona nazwa", errors[0])
        self.assertIn("ostatni", errors[1])

    def test_failure_in_one_runtime_does_not_hide_the_other(self):
        def faulty(_):
            raise RuntimeError("pomiar")

        with patch.object(runner, "_sequential", return_value=(None, faulty, lambda _: b"B")):
            _, total, errors = self.run_cases('test "silnik" { assert kod("A") == "A" }')
        self.assertEqual((total, len(errors)), (1, 1))
        self.assertIn("SafeTensors: pomiar", errors[0])
        self.assertIn('ONNX otrzymano "B"', errors[0])

    def test_csv_report_includes_all_bad_rows_and_both_formats(self):
        program = self.root / "filtr.aim"
        program.write_text('import "lib.aim"\nprint kod(input)', encoding="utf-8")
        cases = self.root / "filtr.test.csv"
        cases.write_text('wejście,wynik\n"A B","A"\n" X","X"\n"1",""\n', encoding="utf-8")
        passed, total, errors = runner.run_program(program, cases)
        self.assertEqual((passed, total, len(errors)), (1, 4, 3))
        for message, line in zip(errors, [1, 2, 4], strict=True):
            self.assertIn(f"{cases}, wiersz {line}", message)
        self.assertIn("ONNX", errors[2])
        self.assertIn("SafeTensors", errors[2])
