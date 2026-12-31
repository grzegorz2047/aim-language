"""Testy kroku 3 bez pobierania modelu: trzy warstwy z losowymi wagami, o wymiarach SmolLM2."""

import copy
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import sprawdz_wyjscie as s
from test_petla import CFG, network

LAYERS = [1, 2, 3]
SENTENCES = [[3, 1, 4, 1, 5], [9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3], [8, 8, 2, 7]]


class ExitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = network(0, replace(CFG, layers=4, vocab=s.wagi.ROWS + 8), 0.35)
        cls.out = s.check(cls.model, LAYERS, SENTENCES)

    def broken(self, version, **change):
        out = copy.deepcopy(self.out)
        out["przebiegi"][0]["wersje"][version].update(change)
        return [k for k, ok in s.verdict(out).items() if not ok]

    def test_every_rule_holds(self):
        self.assertEqual([k for k, ok in s.verdict(self.out).items() if not ok], [])
        self.assertEqual({(r["dlugosc_programu"], r["liczby"]) for r in self.out["przebiegi"]}, {(16, "FP32"), (16, "FP64"), (9, "FP32"), (9, "FP64")})

    def test_an_extra_start_is_noticed(self):
        row = next(r for r in self.out["przebiegi"] if sum(r["wersje"]["prog"]["uruchomienia"]) == 1)
        out = copy.deepcopy(self.out)
        out["przebiegi"][self.out["przebiegi"].index(row)]["wersje"]["prog"]["uruchomienia"] = [1, 1, 0]
        self.assertFalse(s.verdict(out)["po „koniec” dalsze programy nie ruszyły"])

    def test_a_runner_that_ignores_the_decision_falls_into_the_trap(self):
        with mock.patch.object(s.Chain, "__call__", lambda self, state, word, decision: [state := p(state)[:, :576] for p in self.programs]):
            with self.assertRaisesRegex(RuntimeError, "nie powinien"):
                s.check(self.model, LAYERS, SENTENCES[:1], (16,))

    def test_wrong_state_and_wrong_signal_are_noticed(self):
        self.assertIn("cały przebieg zgodny z debuggerem", self.broken("prog", kroki_stanu=s.CALOSC + 1))
        self.assertIn("sygnał zgodny z debuggerem", self.broken("zwykla", roznica_sygnalu=0.6))
        self.assertIn("wynik po „koniec” to stan z tego miejsca pełnego przebiegu", self.broken("prog", te_same_bity_co_pelny_przebieg=False))

    def test_decision_programs_differ_only_in_the_comparison(self):
        good, bad = ((s.FOLDER / f"decyzja-{n}.aim").read_text("utf-8").splitlines()[1:] for n in ("prog", "zepsuta"))
        self.assertEqual([(a.strip(), b.strip()) for a, b in zip(good, bad, strict=True) if a != b],
                         [("if s.promile >= 700 {", "if s.promile < 700 {")])

    def test_decision_rejects_a_number_outside_the_range(self):
        with self.assertRaises(ValueError):
            s.Decision(s.FOLDER / "decyzja-prog.aim")(1001)

    def test_runner_does_not_know_the_threshold(self):
        self.assertNotRegex((s.HERE / "uruchom_wyjscie.py").read_text("utf-8"), r"700|koniec\"|>=|0\.7")


if __name__ == "__main__":
    unittest.main()
