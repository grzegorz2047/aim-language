"""8.1 i 8.2. Profil, ochrona i źródłowe zakresy UTF-8."""
import json
from pathlib import Path
import shutil
import unittest

from aim_lang.text.profile import (check_splits, editable, flags, key, plain, unique_lines,
                              verify, words)
from examples.text9.profil import compare


class ProfileTests(unittest.TestCase):
    def test_manual_features(self):
        lexicon = json.loads((Path(__file__).resolve().parents[1]
                              / "examples/text9/model/features.json").read_bytes())
        for sentence, expected in (("", set()), ("Czy wysłać?", {0, 1, 12}),
                                   ("NIE KUP", {3, 9}),
                                   ("ZAMO\u0301W WODĘ JUTRO", {3, 10}),
                                   ("Zadanie 23:59", {2, 11}),
                                   ("09:12Ż", set()), ("Ł9:31", set()), ("_1:28", set()),
                                   ("09:60 24:00 0/0", set()), ("🍐9:01", {11}),
                                   ("31.02.2024", {11}), ("12:05_3", set())):
            with self.subTest(sentence=sentence):
                actual = {i for i, bit in enumerate(flags(sentence, lexicon)) if bit}
                self.assertEqual(actual, expected)

    @unittest.skipUnless(shutil.which("node") and shutil.which("gcc"), "Do kontroli C i JS potrzebne są GCC i Node")
    def test_three_executors(self):
        self.assertEqual(compare(256)["mismatches"], 0)

    def test_public_evidence(self):
        report = json.loads((Path(__file__).resolve().parents[1]
                             / "examples/text9/profile-results.json").read_bytes())
        self.assertEqual((report["mismatches"], report["cases"]), (0, 1_000_000))

    def test_frozen_groups(self):
        a = "Jutro   przyjdź do mnie na spotkanie!"
        b = "JUTRO PRZYJDZ DO MNIE NA spotkanie"
        near = "Jutro przyjdź do mnie na kolację."
        self.assertEqual(key(a), key(b))
        self.assertEqual(unique_lines([a, b, near, "Koniec"]), [a, "Koniec"])
        self.assertEqual(unique_lines([near, "Koniec"], exclude=[a]), ["Koniec"])
        check_splits([a], ["Koniec"])
        for bad in ([a], [b], [near], [" "], []):
            with self.assertRaises(ValueError):
                check_splits([a], bad)

    def test_original_bytes_and_edges(self):
        text = "🍎 Żółty sad rośnie przy domu.\nJutro pada."
        tokens = list(words(text))
        self.assertEqual(tokens[0].context, ("", "", "sad", "rosnie"))
        self.assertEqual(tokens[2].context, ("zolty", "sad", "przy", "domu"))
        self.assertEqual(tokens[4].context, ("rosnie", "przy", "", ""))
        self.assertEqual(tokens[5].context, ("", "", "pada", ""))
        for t in tokens:
            self.assertEqual(text.encode()[t.start:t.end].decode(), t.original)
        self.assertEqual(list(words("")), [])
        self.assertEqual(plain("ŹRÓDŁO"), "ZRODLO")
        self.assertTrue(editable("Zażolc", "Zażółć"))
        self.assertFalse(editable("Żaba", "Zaba"))
        self.assertFalse(editable("kot", "Kot"))

    def test_protected_text(self):
        text = ("Dziś xxx_22 https://example.net/sad test@domena.pl #sad www.dom.pl "
                "n\u0301owy " + chr(96) + "sad" + chr(96) + " rano.")
        result = list(words(text))
        self.assertEqual([r.original for r in result], ["Dziś", "rano"])
        self.assertEqual(result[0].context[2], "")
        self.assertEqual(list(words(chr(96)*3 + "\nsad\n" + chr(96)*3)), [])
        for bad in ("\0", "\ud800", "x"*100001):
            with self.assertRaises(ValueError):
                verify(bad)
