"""Edytor Ogonek, format danych, jakość i działanie kompilacji odtwarzającej."""
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from safetensors.numpy import load

from aim_lang.records.source import compile_record
from examples.lab7.evaluate import quality
from examples.lab7.ogonek import (AMBIGUOUS, HERE, Editor, MAX_CHARS, POLISH, encode, encode_indices,
                                  labels, plain, read_text, records, render, revise)
from aim_lang.frames.program import FrameProgram
from aim_lang.core.program_tests import test_program as check_program


class PolishTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.editor = Editor()
        cls.safe = Editor(HERE / "marks.safetensors")
        cls.audit = (HERE / "audit.txt").read_text("utf-8")
        cls.train = (HERE / "train.txt").read_text("utf-8")

    def test_feature_layout_and_targets(self):
        data, offsets = encode("Ala i z")
        small, positions = encode_indices("Ala i z")
        self.assertEqual(offsets, [0, 1, 2, 6])
        self.assertEqual(positions, offsets)
        self.assertEqual(data.shape, (4, 243))
        np.testing.assert_array_equal(data.reshape(-1, 9, 27).sum(axis=2), 1)
        np.testing.assert_array_equal(data.reshape(-1, 9, 27).argmax(axis=2), small)
        np.testing.assert_array_equal(small[0], [26,26,26,26,0,11,0,26,26])
        np.testing.assert_array_equal(small[-1], [26,26,26,26,25,26,26,26,26])
        np.testing.assert_array_equal(labels("a ż ź n Ł"), [0,1,2,0,1])
        self.assertEqual(records("7!").shape, (0, 243))

    def test_weight_bounds_and_shapes(self):
        source = load((HERE / "weights.safetensors").read_bytes())
        for key, shape, limit in [("0.weight", (64, 243), 127), ("0.bias", (64,), 127),
                                  ("1.weight", (3, 64), 127), ("1.bias", (3,), 8192)]:
            data = source["layers."+key]
            self.assertEqual(data.shape, shape)
            self.assertEqual(data.dtype, np.float32)
            self.assertLessEqual(np.abs(data).max(), limit)
            np.testing.assert_array_equal(data, np.rint(data))

    def test_both_fresh_and_saved_formats_with_integer_reference(self):
        x = records(plain(self.train + self.audit))
        source = load((HERE / "weights.safetensors").read_bytes())
        def layer(i, values):
            w = source[f"layers.{i}.weight"].astype(np.int32)
            b = source[f"layers.{i}.bias"].astype(np.int32)
            return values @ w.T + b
        expected = layer(1, np.maximum(0, layer(0, x.astype(np.int32)))).argmax(axis=1)
        safe, graph = compile_record((HERE / "marks.aim").read_text("utf-8"), HERE)
        for program in (FrameProgram(safe, ".safetensors"), FrameProgram(graph, ".onnx"),
                        self.editor.model, self.safe.model):
            out, size, status = program.run(x)
            np.testing.assert_array_equal(out[:, 0], expected)
            np.testing.assert_array_equal(size, 1)
            np.testing.assert_array_equal(status, 0)
        self.assertEqual(check_program(HERE / "marks.aim", HERE / "marks.test.csv"), 3)

    def test_unseen_sentence_and_existing_accents(self):
        text = "Czy w piątek pójdziemy na łąkę?"
        self.assertNotIn(text, self.train)
        self.assertNotIn(text, self.audit)
        self.assertEqual(self.editor.restore(plain(text)), text)
        self.assertEqual(self.safe.restore(plain(text).upper()), text.upper())
        original = "DZIŚ\tKĄT, ŁÓDŹ\r\n" + POLISH + POLISH.upper()
        restored = self.editor.restore(original)
        self.assertEqual(plain(restored), plain(original))
        for a, b in zip(original, restored):
            if a.lower() in POLISH:
                self.assertEqual(a, b)

    def test_preserves_spacing_addresses_and_code(self):
        text = "  \t🌿  Dzien dobry!\r\nhttps://tekst.pl/zolc  imie@domena.pl `paczki`\n@zrodlo #zolta  123_Lodz"
        self.assertEqual(self.editor.restore(text), text.replace("Dzien", "Dzień"))
        self.assertEqual(self.editor.restore(""), "")
        self.assertEqual(self.editor.restore("x--1"), "x--1")

    def test_ambiguity_and_manual_review(self):
        example = "Sad, paczki, KAT"
        choices = self.editor.suggestions(example)
        self.assertTrue(all(c.ambiguous for c in choices))
        self.assertEqual(render(example, choices), example)
        revise(choices[0], "Sąd")
        revise(choices[1], "pączki")
        self.assertEqual(render(example, choices), "Sąd, pączki, KAT")
        revise(choices[0], "Sad")
        with self.assertRaises(ValueError):
            revise(choices[0], "sad")
        with self.assertRaises(ValueError):
            revise(choices[1], "kropki")
        for key, options in AMBIGUOUS.items():
            for value in options:
                self.assertEqual(plain(value), key)

    def test_documented_quality(self):
        self.assertFalse(set(self.audit.splitlines()) & set(self.train.splitlines()))
        source = plain(self.audit)
        result = self.editor.restore(source)
        self.assertEqual(result, self.safe.restore(source))
        self.assertEqual(quality(self.audit, result),
                         dict(required=174, restored=138, missing=36, wrong_accent=0, unnecessary=19,
                              words=246, exact_words=196, lines=40, exact_lines=12))
        self.assertEqual(quality(self.audit, self.editor.raw(source))["unnecessary"], 20)

    def test_input_limits(self):
        for raw in (b"\x00", b"\xff", b"x"*(MAX_CHARS+1)):
            with self.assertRaises(ValueError):
                read_text(BytesIO(raw))
        with self.assertRaises(ValueError):
            encode("x"*(MAX_CHARS+1))

    def test_cli_both_variants_preserve_newlines(self):
        text = "\ufeffDzien dobry,\r\n\tCzy w piatek pojdziemy na lake?\r\n"
        for fmt in ("onnx", "safetensors"):
            run = subprocess.run([sys.executable, "-B", str(HERE / "ogonek.py"), "--stdout",
                                  "--model", fmt], input=text.encode("utf-8"), capture_output=True,
                                 timeout=60, check=True)
            self.assertEqual(run.stdout.decode("utf-8"), "\ufeffDzień dobry,\r\n\tCzy w piątek pójdziemy na łąkę?\r\n")
