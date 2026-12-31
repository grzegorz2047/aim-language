"""Sprawdź kod z lekcji, ćwiczenia w obu formatach wag i polecenia kursu."""
import argparse
import json
from pathlib import Path
import re
import shlex
import tempfile
import unittest

from aim_lang.learn.project import Project, command, register
from aim_lang.core.program_tests import test_program as check_cases, test_units as check_units


ROOT = Path(__file__).resolve().parents[1]
CODE = {
    lesson["id"]: lesson["code"]
    for group in ("podstawy", "narzedzia", "projekty", "uczenie")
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

    def test_scaled_temperature(self):
        self.check_lesson("prog-temperatury",
                          '20 0,"Do 2 °C"\n21 0,"Powyżej 2 °C"\n89 2,!1\n167 253,!1')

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

    def test_counter_digit_and_byte(self):
        source = CODE["licznik"]
        self.check_lesson("licznik", '"101","2"\n1,"0"', source=source.replace('"X"', '"1"'))
        self.check_lesson("licznik", '"101","0"\n1,"1"', source=source.replace('"X"', '1'))

    def test_enter_does_not_confirm_withdrawal(self):
        # Windows PowerShell 5.1 pomija puste argumenty programów zewnętrznych.
        # Sprawdź argumenty z lekcji bez uruchamiania kodu kursu w powłoce.
        parser = argparse.ArgumentParser()
        register(parser.add_subparsers(dest="command", required=True))
        lines = [line for line in CODE["uczenie-cofanie"].splitlines() if "--confirm" in line]
        self.assertEqual([line.split()[2] for line in lines], ["rollback", "revoke"])
        with tempfile.TemporaryDirectory() as folder:
            project = Project.create(Path(folder) / "KursAIM")
            correction = project.correct("nasz spacer", "nasz spacer", "Kraków", role="city")
            lesson = project.learn(correction, confirm=correction["token"])["id"]
            project.activate(lesson, confirm=project.compare(lesson)["token"])
            before = project.path.read_bytes()
            for line in lines:
                for answer in ("", "   "):
                    with self.subTest(line=line, answer=answer):
                        self.assertRegex(line, r'''"--confirm=\$\(Read-Host '[^']+'\)"$''')
                        expanded = re.sub(r"\$\(Read-Host '[^']+'\)", answer, line)
                        argv = [arg for arg in shlex.split(expanded) if arg]
                        args = parser.parse_args(argv[1:])
                        self.assertEqual(args.confirm, answer)
                        args.folder = project.folder
                        with self.assertRaisesRegex(ValueError, "--confirm"):
                            command(args)
                        self.assertEqual(project.path.read_bytes(), before)

    def test_order_number_lesson_and_module_use_the_same_function(self):
        root = ROOT / "demos" / "tekst172"
        program = root / "numer-zamowienia.aim"
        module = (root / "numery.aim").read_text("utf-8").rstrip()
        self.assertEqual(program.read_text("utf-8").rstrip(), CODE["numer-zamowienia"])
        self.assertEqual(CODE["numer-zamowienia"], module + "\n\nprint scal_numer(input)")
        self.assertEqual(check_units(root / "numery.test.aim"), 12)
        self.assertEqual(check_cases(program, root / "numer-zamowienia.test.csv"), 6)

    def test_order_number_exercise(self):
        name = "numer-zamowienia"
        backwards = CODE[name].replace("remove_spaces(normalize_spaces(kopia))",
                                       "normalize_spaces(remove_spaces(kopia))")
        self.check_lesson(name, r'"ZAM-00\n 73/Ł","ZAM-00 73/Ł"', source=backwards)
        literal = CODE[name].replace("scal_numer(input)", r'scal_numer("A 0\t7")')
        self.check_lesson(name, '"bez znaczenia","A07"', source=literal)

    def test_record_limits(self):
        # Pierwsze dwa bajty to u16le sztuk lub i16le dziesiątych części stopnia.
        self.check_lesson("pakowanie", '44 1 0,"?"\n255 255 1,"65535"')
        self.check_lesson("liczby-ujemne", '0 128,"-3276,8 °C"\n255 127,"3276,7 °C"')
        self.check_lesson("akcje-odczyt", '0,[2]\n1,[1]\n3,[1]\n4,[2]')
