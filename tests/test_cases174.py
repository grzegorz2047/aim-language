"""Rekord JSON jako pierwsza kolumna .test.csv. Wyniki wpisane niezależnie od kodera."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from aim_lang.core.program_tests import run_program


ROOT = Path(__file__).resolve().parents[1]
WEATHER = ROOT / "demos/mycie/mycie.aim"
RESULT = '"-7,4 °C · Nie myj, woda może zamarznąć."'
ROW = '{"poryw":180,"temperatura":-74},' + RESULT


class RecordCases(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cases = self.root / "dane.test.csv"

    def test_records_and_raw_bytes_in_one_file(self):
        self.cases.write_text(
            ROW + '\n182 255 180 0,' + RESULT + '\n{"temperatura":601,"poryw":400},""\n',
            encoding="utf-8-sig",
        )
        self.assertEqual(run_program(WEATHER, self.cases), (3, 3, []))
        report = subprocess.run(
            [sys.executable, "-X", "utf8", ROOT / "aim.py", "test", WEATHER, self.cases, "--json"],
            cwd=self.root, capture_output=True, timeout=90, check=True,
        )
        result = json.loads(report.stdout)
        self.assertEqual((result["ok"], result["passed"], result["total"]), (True, 3, 3))

    def test_record_errors_point_at_field_and_row_and_do_not_match_expected_status(self):
        wrong = [
            ('{"poryw":0}', "temperatura"),
            ('{"temperatura":0,"poryw":null}', "poryw"),
            ('{"obce":1}', "obce"),
            ('{"poryw":0,"poryw":1}', "Powtórzony"),
            ('{"temperatura":-32769,"poryw":0}', "temperatura"),
            ('{"temperatura":0,"poryw":true}', "poryw"),
            ('{"poryw":0,}', "JSON"),
            ('{}z', "przecinek"),
            ('{"poryw":' + "[" * 5000 + "]" * 5000 + "}", "JSON"),
        ]
        rows = [value + ",!1" for value, _ in wrong] + [ROW]
        self.cases.write_text("\n".join(rows), encoding="utf8")
        passed, total, errors = run_program(WEATHER, self.cases)
        self.assertEqual((passed, total, len(errors)), (1, len(rows), len(wrong)))
        for number, (message, (_, fragment)) in enumerate(zip(errors, wrong), 1):
            self.assertIn(f"wiersz {number}:", message)
            self.assertIn(fragment, message)

    def test_arrays_quotes_and_commas(self):
        program = self.root / "t.aim"
        program.write_text(
            'record T { a:[i16le;2], b:u8 } frame t:T output 32 '
            '{print t.a[0] print "," print t.a[1] print "," print t.b}',
            encoding="utf8",
        )
        self.cases.write_text(
            '  {"b":5, "a":[-1,300]}  , "-1,300,5"\n'
            '{"b":5, "a":[-1,300]},"zły wynik"\n'
            '{"b":5, "a":[-1]},!1\n{"b":5,"a":[1,null]},!1\n',
            encoding="utf8",
        )
        passed, total, errors = run_program(program, self.cases)
        self.assertEqual((passed, total), (1, 4), errors)
        for fragment in ("wiersz 2", "SafeTensors", "ONNX", '"a":[-1,300]', "-1,300,5"):
            self.assertIn(fragment, errors[0])
        self.assertIn("Pole a", errors[1])
        self.assertIn("pole a", errors[2])

    def test_action_and_decide_and_unnamed_input(self):
        for path, rows, expected in (
            ("demos/grocy/dostawa.aim", '{"quantity":500},[1]\n{"quantity":0},[2]', 2),
            ("demos/tabela/wybor.aim", '{"cena":100,"dostawa":100},"OPTIMAL 0 100\\n"\n'
             '{"cena":100,"dostawa":101},!1', 1),
            ("demos/tekst17/filtr.aim", '{},""\n"{}","{}"', 1),
            ("examples/frames/ratio.aim", '{"x":1},!1\n8 0,!3', 1),
        ):
            with self.subTest(path=path):
                self.cases.write_text(rows, encoding="utf8")
                passed, total, errors = run_program(ROOT / path, self.cases)
                self.assertEqual((passed, total), (expected, 2), errors)
                if expected == 1:
                    self.assertIn("dostawa" if "tabela" in path else "record", errors[0])
        self.assertFalse(any(self.root.glob("*.db")))
