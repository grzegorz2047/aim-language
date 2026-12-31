"""Przypadki testowe AIM, dwa formaty i osobny stan każdego wiersza."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.core import compiler
from aim_lang.frames import compiler as frame_compiler
from aim_lang.core import program_tests


FRAMES = Path(__file__).resolve().parents[1] / "examples" / "frames"
RATIO = FRAMES / "ratio.aim"
CASES = FRAMES / "ratio.test.csv"
STREAM = r'''let a: u8 = 0
let second = false
for b in input {
    if second {
        if a != 0 { print a / b print "\n" }
    } else { a = b }
    second = !second
}'''


class ProgramCasesTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cases = self.root / "cases.csv"
        self.source = self.root / "sample.aim"

    def test_same_csv_both_programs_compile_once_without_files(self):
        self.cases.write_bytes(CASES.read_bytes())
        for module, name, source in (
            (compiler, "compile_program", STREAM),
            (frame_compiler, "compile_frames", RATIO.read_text(encoding="utf-8")),
        ):
            with self.subTest(name=name):
                self.source.write_text(source, encoding="utf-8")
                for ext in (".onnx", ".safetensors"):
                    self.source.with_suffix(ext).write_bytes(b"keep")
                before = {p: p.read_bytes() for p in self.root.iterdir()}
                with patch.object(module, name, wraps=getattr(module, name)) as compile_once:
                    self.assertEqual(program_tests.test_program(self.source, self.cases), 5)
                    compile_once.assert_called_once()
                self.assertEqual({p: p.read_bytes() for p in self.root.iterdir()}, before)

    def test_mismatch_and_status_in_both_directions(self):
        runners = program_tests._prepare(RATIO)
        for row, expected, actual in (
            (r'8 2,"5\n"', r'"5\n"', r'"4\n"'),
            ('8 2,!3', '!3', r'"4\n"'),
            ('8 0,""', '""', '!3'),
            ('8 0,!2', '!2', '!3'),
        ):
            with self.subTest(row=row), patch.object(program_tests, "_prepare", return_value=runners):
                self.cases.write_text('0 0,""\n' + row, encoding="utf-8")
                with self.assertRaises(ValueError) as caught:
                    program_tests.test_program(RATIO, self.cases)
                message = str(caught.exception)
                for fragment in ("wiersz 2", "SafeTensors", "ONNX", expected, actual):
                    self.assertIn(fragment, message)

    def test_invalid_inputs_report_physical_line(self):
        runners = program_tests._prepare(RATIO)
        for row in (b'256 1,""', b'1,""', b'1 2 3,""', b'-1 0,""', b'1 2,42',
                    b'0 0,!0', b'1 2,"\\ud800"', b'1 2,"x",3', b'1 2,\xff', b'', b'1 2'):
            with self.subTest(row=row), patch.object(program_tests, "_prepare", return_value=runners):
                self.cases.write_bytes(b'0 0,""\r\n' + row + b'\r\n')
                with self.assertRaisesRegex(ValueError, "wiersz 2"):
                    program_tests.test_program(RATIO, self.cases)
        self.cases.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "wiersz 1"):
            program_tests.test_program(RATIO, self.cases)

    def test_utf8_json_quotes_comma_and_fresh_state(self):
        self.source.write_text('print "Ż," for b in input { print b }', encoding="utf-8")
        self.cases.write_text(',"Ż,"\n56,"Ż,8"\n,"Ż,"\n', encoding="utf-8-sig")
        self.assertEqual(program_tests.test_program(str(self.source), str(self.cases)), 3)
        self.assertEqual(program_tests._case(br'1,"a,\"b\""', 1), (b"\1", b'a,"b"'))

    def test_text_filter_examples_on_both_formats(self):
        demo = FRAMES.parents[1] / "demos" / "tekst17"
        self.assertEqual(program_tests.test_program(demo / "filtr.aim", demo / "filtr.test.csv"), 8)

    def test_text_and_bytes_in_same_file_with_bom(self):
        self.source.write_text("for b in input { print b }", encoding="utf-8")
        self.cases.write_text(
            r'  "  Ż, \"b\" \n"  ,  "  Ż, \"b\" \n"' + "\n"
            '"65",[54,53]\n65,"A"\n,""\n"",""\n'
            r'"\ud83d\udeb2","🚲"', encoding="utf-8-sig",
        )
        self.assertEqual(program_tests.test_program(self.source, self.cases), 6)
        self.assertEqual(program_tests._case(br'"a,b",!6', 1), (b"a,b", 6))

    def test_text_frame_uses_utf8_width_and_preserves_status(self):
        self.cases.write_text(r'"Ł","1\n"' + "\n" + r'"\b\u0000",!3', encoding="utf-8")
        self.assertEqual(program_tests.test_program(RATIO, self.cases), 2)
        self.cases.write_text('"" ,""', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "wymaga 2 bajtów"):
            program_tests.test_program(RATIO, self.cases)

    def test_input_in_error_matches_author_format_with_escaped_newlines(self):
        self.source.write_text("for b in input { print b }", encoding="utf-8")
        runners = program_tests._prepare(self.source)
        sentence = r'"Ż, \"B\"\n"'
        for field, label in ((sentence, sentence), ("65 66", "[65, 66]")):
            with self.subTest(field=field), patch.object(program_tests, "_prepare", return_value=runners):
                self.cases.write_text(f'"A","A"\n{field},"zły"\n"B","C"', encoding="utf-8-sig")
                with self.assertRaises(ValueError) as caught:
                    program_tests.test_program(self.source, self.cases)
                message = str(caught.exception)
                self.assertIn(f'wiersz 2: Wejście {label}. Oczekiwano "zły"', message)
                self.assertNotIn("\n", message)
                self.assertIn("SafeTensors", message)
                self.assertIn("ONNX", message)

    def test_bad_text_input_rejected_at_first_invalid_physical_line(self):
        runners = (None, lambda data: data, lambda data: data)
        for row in (br'"a,"', br'"a"x,"a"', br'"a" "b","ab"', br'"\ud800",""',
                    br'"\z",""', br'"a""b","a"', b'"a\tb",""', b'\xef\xbb\xbf"",""'):
            with self.subTest(row=row), patch.object(program_tests, "_prepare", return_value=runners):
                self.cases.write_bytes(b'"",""\r\n' + row + b'\r\n')
                with self.assertRaisesRegex(ValueError, "wiersz 2"):
                    program_tests.test_program(self.source, self.cases)

    def test_binary_bytes_and_reader_status(self):
        self.assertEqual(program_tests._case(b'1,[0,255,128]', 1), (b'\1', b'\0\xff\x80'))
        self.assertEqual(program_tests._case(b'1,[]', 1), (b'\1', b''))
        self.assertEqual(program_tests._case(b'1,!6', 1), (b'\1', 6))
        for value in (b'[true]', b'[256]', b'[-1]', b'[2.0]', b'["1"]', b'[[]]'):
            with self.assertRaises(ValueError):
                program_tests._case(b'1,' + value, 1)

    def test_identifies_which_format_failed(self):
        self.cases.write_bytes(b'1,"ok"')
        runners = (None, lambda _: b"ok", lambda _: b"\xff")
        with patch.object(program_tests, "_prepare", return_value=runners):
            with self.assertRaises(ValueError) as caught:
                program_tests.test_program(RATIO, self.cases)
        self.assertIn("ONNX", str(caught.exception))
        self.assertNotIn("SafeTensors", str(caught.exception))
        self.assertIn("255", str(caught.exception))

    def test_reject_plan(self):
        self.source.write_text("plan shop { }", encoding="utf-8")
        self.cases.write_bytes(b',""')
        with self.assertRaisesRegex(ValueError, "plan"):
            program_tests.test_program(self.source, self.cases)


if __name__ == "__main__":
    unittest.main()
