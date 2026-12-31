"""AIM Lab 06. Żadnych danych użytkownika, dostępu do sieci ani wymagania Tk."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import unicodedata

import numpy as np
from safetensors.numpy import load

from aim_lang.records.source import compile_record
from examples.lab6.organizer import (HERE, MAX_CHARS, MAX_LINES, Organizer, filtered, flags,
                                     markdown, read_note, split, warning)
from examples.lab6.train import audit, corpus, train
from aim_lang.frames.program import FrameProgram
from aim_lang.core.program_tests import test_program as check_program


class NotesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Organizer()
        cls.safe = Organizer(HERE / "notes.safetensors")
        cls.demo = read_note(HERE / "piknik.txt")

    def test_training_and_separate_corpus(self):
        actual = load(train())
        saved = load((HERE / "intent.safetensors").read_bytes())
        self.assertEqual(len(corpus(HERE / "train.tsv")), 96)
        self.assertEqual(saved.keys(), actual.keys())
        for key in actual:
            np.testing.assert_array_equal(actual[key], saved[key])
        with redirect_stdout(StringIO()):
            result = audit()
        np.testing.assert_array_equal(result, [[9, 1, 0, 0], [3, 7, 0, 0],
                                               [2, 0, 8, 0], [1, 1, 0, 8]])

    def test_compiled_graph_all_65536_binary_inputs(self):
        safe, graph = compile_record((HERE / "notes.aim").read_text("utf-8"), HERE)
        programs = [self.model.program, self.safe.program, FrameProgram(safe, ".safetensors"),
                    FrameProgram(graph, ".onnx")]
        rows = ((np.arange(65536)[:, None] >> np.arange(16)) & 1).astype(np.uint8)
        for start in range(0, len(rows), 4096):
            data = rows[start:start+4096]
            expected = programs[0].run(data)[0]
            self.assertTrue(np.all(expected[:, 0] < 4))
            np.testing.assert_array_equal(expected[:, 1], data[:, 10:12].max(axis=1))
            np.testing.assert_array_equal(expected[data[:, 0] == 1, 0], 3)
            other = (data[:, 0] == 0) & ((data[:, 8] == 1) | (data[:, 15] == 1))
            np.testing.assert_array_equal(expected[other, 0], 0)
            for program in programs:
                values, length, status = program.run(data)
                np.testing.assert_array_equal(values, expected)
                np.testing.assert_array_equal(length, 2)
                np.testing.assert_array_equal(status, 0)

    def test_invalid_flags(self):
        data = np.eye(16, dtype=np.uint8) * 2
        data[4, 4] = 255
        for model in (self.model, self.safe):
            output, length, status = model.program.run(data)
            np.testing.assert_array_equal(output, [[255, 0]]*16)
            np.testing.assert_array_equal(length, 2)
            np.testing.assert_array_equal(status, 0)

    def test_piknik_and_csv(self):
        items = self.model.process(self.demo)
        rows = np.loadtxt(HERE / "notes.csv", delimiter=",", dtype=np.uint8)
        np.testing.assert_array_equal(rows, [flags(e.text) for e in items])
        self.assertEqual(items, self.safe.process(self.demo))
        self.assertEqual(filtered(items, 1), [2, 3, 8])
        self.assertEqual(filtered(items, 2), [1, 5])
        self.assertEqual(filtered(items, 3), [4, 7])
        self.assertEqual(filtered(items, "time"), [1, 3, 8])
        self.assertEqual(markdown(items), (HERE / "piknik.md").read_text("utf-8"))
        self.assertEqual(check_program(HERE / "notes.aim", HERE / "notes.test.csv"), 10)

    def test_manual_review_of_missed_negation(self):
        item = self.model.process("Ania nie kupi napojów.")[0]
        self.assertTrue(warning(item))
        self.assertIn("Sprawdź przeczenie", markdown([item]))
        item.done = True
        self.assertIn("[x]", markdown([item]))
        item.change(0)
        self.assertFalse(item.done)
        self.assertFalse(warning(item))
        self.assertEqual(item.original, 1)
        self.assertIn("Pozostałe informacje", markdown([item]))
        self.assertNotIn("[x]", markdown([item]))
        with self.assertRaises(ValueError):
            item.change(8)

    def test_unicode_segmentation_preserves_lines_and_repetitions(self):
        text = "  Środa o 12:00. Kto przyjdzie?  \n\nŚroda o 12:00."
        self.assertEqual([x.line for x in self.model.process(text)], [1, 1, 3])
        self.assertEqual(len(split(text, sentences=False)), 2)
        self.assertEqual(flags("Środa"), flags(unicodedata.normalize("NFD", "środa")))
        self.assertEqual(flags("CZY JUŻ GOTOWE?")[1], 1)
        self.assertEqual(flags("o 08:05")[11], 1)
        self.assertEqual(flags("15.12.2026")[11], 1)
        self.assertEqual(flags("28:99")[11], 0)

    def test_markdown_preserves_text_as_text(self):
        items = self.model.process("Kup <taśmę> i [klej](x).\nUwagi *do druku*.")
        result = markdown(items)
        self.assertIn(r"\<taśmę\> i \[klej\](x)", result)
        self.assertIn(r"\*do druku\*", result)
        self.assertIn("- [ ]", result)

    def test_rejects_empty_over_limit_and_bad_file(self):
        for text in ("", " \t\n", "\0", "a"*(MAX_CHARS+1), "x\n"*(MAX_LINES+1)):
            with self.assertRaises(ValueError):
                self.model.process(text)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notatka.txt"
            path.write_bytes(b"\xef\xbb\xbftekst")
            self.assertEqual(read_note(path), "tekst")
            for raw in (b"\x00", b"\xff", b" "* (4*MAX_CHARS+4)):
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    read_note(path)

    def test_cli_markdown_both_formats(self):
        for ext in ("safetensors", "onnx"):
            run = subprocess.run([sys.executable, "-B", str(HERE / "notes.py"),
                                  "--markdown", "--model", ext],
                                 check=True, capture_output=True, timeout=60)
            self.assertEqual(run.stdout.decode("utf-8"), (HERE / "piknik.md").read_text("utf-8"))


if __name__ == "__main__":
    unittest.main()
