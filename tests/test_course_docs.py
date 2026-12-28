"""Sprawdź kod z lekcji i samodzielnych ćwiczeń w obu formatach wag."""
import json
from pathlib import Path
import tempfile
import unittest

from program_tests import test_program as check_cases


ROOT = Path(__file__).resolve().parents[1]
CODE = {
    lesson["id"]: lesson["code"]
    for group in ("podstawy", "narzedzia", "projekty")
    for lesson in json.loads((ROOT / "site" / f"kurs-{group}.json").read_text("utf-8-sig"))
}


class CourseDocsTests(unittest.TestCase):
    def test_text_lessons_match_downloadable_sources(self):
        for name in ("filtr", "odstepy", "cyfry"):
            with self.subTest(lesson=name):
                demo = ROOT / "demos" / "tekst17" / f"{name}.aim"
                self.assertEqual(CODE[name], demo.read_text("utf-8").rstrip("\n"))

    def check_lesson(self, name, cases, *, source=None):
        with self.subTest(lesson=name), tempfile.TemporaryDirectory() as folder:
            program = Path(folder) / f"{name}.aim"
            tests = program.with_suffix(".test.csv")
            program.write_text(CODE[name] if source is None else source, encoding="utf-8")
            tests.write_text(cases, encoding="utf-8")
            self.assertEqual(check_cases(program, tests), len(cases.splitlines()))

    def test_input_and_filter_edits(self):
        brackets = CODE["wejscie"].replace('"["', '"("').replace('"]"', '")"')
        self.check_lesson("wejscie", '"Ewa","(Ewa)"\n"","()"', source=brackets)
        self.check_lesson("filtr", '"Ł 0 7","Ł07"')
        # Zmiana samego print ma wystarczyć do ukrycia przefiltrowanego tekstu.
        edited = CODE["filtr"].replace("print kod", 'print "Gotowe"')
        self.check_lesson("filtr", '"Ł 0 7","Gotowe"', source=edited)

    def test_cutting_boundaries(self):
        self.check_lesson(
            "docinka",
            '200 133 65,"Reszta 0 cm"\n'
            '200 134 65,"Na styk, jedno cięcie"\n'
            '200 140 65,"Za krótka listwa"\n'
            '200 0 65,"Błędna długość"',
        )

    def test_counter_covers_more_than_a_byte(self):
        self.check_lesson("licznik", '"' + "X" * 256 + '","256"')

    def test_record_limits(self):
        # Pierwsze dwa bajty to u16le sztuk lub i16le dziesiątych części stopnia.
        self.check_lesson("pakowanie", '44 1 0,"?"\n255 255 1,"65535"')
        self.check_lesson("liczby-ujemne", '0 128,"-3276,8 °C"\n255 127,"3276,7 °C"')
        self.check_lesson("akcje-odczyt", '0,[2]\n1,[1]\n3,[1]\n4,[2]')
