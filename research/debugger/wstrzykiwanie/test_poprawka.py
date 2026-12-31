"""Testy kroku 4 bez pobierania modelu: warstwy z losowymi wagami, o wymiarach SmolLM2."""

import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import poprawka_dobor as dobor
import poprawka_koniec as koniec
import sprawdz_poprawka as s
from test_petla import CFG, nan_after_first_sentence, network

SENTENCES = [[3, 1, 4, 1, 5], [9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3], [8, 8, 2, 7]]


def made_up_settings(model):
    """Ustawienia dla sieci losowej: klucz to stan ostatniego słowa pierwszego zdania. Próg i siła jak w programach."""
    real = json.loads((s.FOLDER / "ustawienia.json").read_text("utf-8"))
    runner, rng, out = s.Runner(model), np.random.default_rng(1), {}
    layer = model.cfg.layers - 2
    x = s.uruchom.layer(runner, layer, s.uruchom.before(runner, SENTENCES[0], layer, 16))
    hit = dobor.level(x, model.cfg.eps)[len(SENTENCES[0]) - 1]
    for n, c in real.items():
        key = None if c["klucz"] is None else (hit / (hit @ hit) * (1.3 * c["prog"] if c["prog"] else 1)).astype(np.float32)
        out[n] = {"warstwa": layer, "ile": c["ile"], "prog": c["prog"], "klucz": key, "odpowiedz": rng.standard_normal(576).astype(np.float32)}
    return out


class PatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = network(0, replace(CFG, layers=3))
        cls.settings = made_up_settings(cls.model)
        cls.out = s.check(cls.model, cls.settings, SENTENCES)

    def test_every_rule_holds(self):
        self.assertEqual([k for k, ok in s.verdict(self.out).items() if not ok], [])
        self.assertEqual({(r["dlugosc_programu"], r["liczby"]) for r in self.out["porownania"]}, {(16, "FP32"), (16, "FP64"), (11, "FP32"), (11, "FP64")})
        self.assertEqual(set(self.out["bledy"]), {"odwrócony znak", "próg po złej stronie", "losowy klucz tej samej długości", "dodatek przed MLP"})

    def test_nan_in_the_second_sentence_stops_the_check(self):
        with nan_after_first_sentence(), self.assertRaises(FloatingPointError):
            s.check(self.model, self.settings, SENTENCES[:2], (16,))

    def test_a_patch_that_leaks_below_the_threshold_is_noticed(self):
        out = copy.deepcopy(self.out)
        out["porownania"][0]["wersje"]["poprawka"]["cicho_te_same_bity"] = False
        self.assertFalse(s.verdict(out)["słowa z siłą zero mają te same bity"])

    def test_programs_use_the_saved_threshold_and_amount(self):
        for n, c in json.loads((s.FOLDER / "ustawienia.json").read_text("utf-8")).items():
            text = (s.FOLDER / f"{n}.aim").read_text("utf-8")
            self.assertIn(f"let ile = vector_f32(values=[{c['ile']:g}])", text)
            self.assertEqual(c["prog"] is not None, "relu(" in text)
            if c["prog"] is not None:
                self.assertIn(f"let prog = vector_f32(values=[{c['prog']:g}])", text)

    def test_broken_program_differs_only_in_the_side_of_the_threshold(self):
        good, bad = ((s.FOLDER / f"{n}.aim").read_text("utf-8").splitlines()[1:] for n in ("poprawka", "zepsuta"))
        self.assertEqual([(a.strip(), b.strip()) for a, b in zip(good, bad, strict=True) if a != b], [("let ponad = podobne - prog", "let ponad = prog - podobne")])

    def test_runner_knows_nothing_about_the_patch(self):
        self.assertNotRegex((s.HERE / "uruchom.py").read_text("utf-8").lower(), r"klucz|prog(?!ram)|relu|odpowiedz\b|poprawk")


class SelectionTest(unittest.TestCase):
    def test_many_versions_at_once_match_one_by_one(self):
        model = network(0, replace(CFG, layers=4))
        runner, x = s.Runner(model), np.random.default_rng(3).standard_normal((3, 7, 576)).astype(np.float32)
        many = dobor.after_many(runner, x, 1)
        for a, b in zip(many, x):
            np.testing.assert_allclose(a, s.uruchom.after(runner, b, 1, 6), rtol=1e-4, atol=1e-4)

    def test_quiet_words_stop_when_the_question_is_complete(self):
        self.assertEqual(dobor.quiet_words(["The", "␣capital", "␣of", "␣France", "␣is"]), 3)
        self.assertEqual(dobor.quiet_words(["France", "'s", "␣capital", "␣is"]), 2)

    def test_least_squares_key_separates_and_mean_hit_strength_is_one(self):
        rng = np.random.default_rng(0)
        hits, quiet = rng.standard_normal((8, 576)) + 1, rng.standard_normal((60, 576))
        key, threshold = dobor.key_and_threshold("kwadraty-0.1", hits, quiet, 0.5)
        self.assertGreater((hits @ key).min(), threshold)
        self.assertLess((quiet @ key).max(), threshold)
        self.assertAlmostEqual(float((hits @ key).mean()) - threshold, 1, places=2)

    def test_threshold_gives_an_exact_zero(self):
        x = np.random.default_rng(0).standard_normal((5, 576)).astype(np.float32)
        c = {"klucz": x[0] / 576, "prog": 0.5, "ile": 2, "odpowiedz": x[1]}
        y, strength = dobor.patched(x, 1e-5, c)
        self.assertEqual((strength != 0).tolist(), [True] + [False] * 4)
        self.assertEqual(y[1:].tobytes(), x[1:].tobytes())

    def test_an_arrangement_without_a_result_goes_last(self):
        rows = [{"punkty": None, "srednia_kl": None, "ile": 1, "warstwa": 3}, {"punkty": -1.5, "srednia_kl": 9.0, "ile": 3, "warstwa": 27}]
        self.assertEqual(min(rows, key=dobor.order)["warstwa"], 27)

    def test_sentence_groups_are_disjoint(self):
        data = json.loads((s.FOLDER / "zdania.json").read_text("utf-8"))
        texts = [t for g in "ABCD" for v in data[g].values() for t in v]
        self.assertEqual(len(texts), len(set(texts)))
        self.assertEqual([sum(map(len, data[g].values())) for g in "ABCD"], [44, 12, 28, 28])


class VerdictTest(unittest.TestCase):
    def summary(self, rome=8, c=(3, 2), d=(1, 0), others=(8, 10)):
        ours = {"B": {"rome": rome}, "C": {"dodano": c[0], "zmienione": c[1]}, "D": {"dodano": d[0], "zmienione": d[1]}}
        other = {"B": {"rome": others[0]}, "C": {"dodano": 28, "zmienione": others[1]}, "D": {"dodano": 28, "zmienione": 0}}
        return {"poprawka": ours, "bez-warunku": other, "krok-2": other}

    def test_limits_are_those_from_the_plan(self):
        self.assertEqual(koniec.verdict(self.summary())["razem"], "działa")
        self.assertTrue(koniec.verdict(self.summary())["warunek pomaga"])
        self.assertEqual(koniec.verdict(self.summary(rome=7))["razem"], "działa częściowo")
        for change in ({"c": (4, 0)}, {"c": (3, 3)}, {"d": (2, 0)}, {"d": (1, 1)}):
            self.assertEqual(koniec.verdict(self.summary(**change))["razem"], "działa częściowo")
            self.assertEqual(koniec.verdict(self.summary(rome=7, **change))["razem"], "nie działa")
        self.assertFalse(koniec.verdict(self.summary(others=(9, 10)))["warunek pomaga"])
        self.assertFalse(koniec.verdict(self.summary(others=(8, 2)))["warunek pomaga"])

    def test_final_sentences_open_only_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "start.json").write_text("{}")
            with mock.patch.object(koniec, "START", Path(tmp) / "start.json"), mock.patch.object(sys, "argv", ["x"]), self.assertRaisesRegex(SystemExit, "już otwarte"):
                koniec.main()


if __name__ == "__main__":
    unittest.main()
