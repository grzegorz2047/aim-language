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
from test_petla import CFG, nan_after_first_sentence, network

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

    def test_nan_in_the_second_sentence_stops_the_check(self):
        with nan_after_first_sentence(), self.assertRaises(FloatingPointError):
            s.check(self.model, LAYERS, SENTENCES[:2], (16,))

    def test_nan_in_the_signal_or_the_answer_of_the_second_sentence_stops_the_check(self):
        """Stan jest dobry, a NaN pojawia się dopiero w sygnale albo w logitach debuggera."""
        reading, logits, seen = s.reading, s.Runner.answer_logits, []
        with mock.patch.object(s, "reading", lambda r, x: seen.append(1) or (reading(r, x) if len(seen) <= 2 else float("nan"))):
            with self.assertRaises(FloatingPointError):
                s.check(self.model, LAYERS, SENTENCES[:2], (16,))
        calls = []

        def broken(runner, x):
            calls.append(1)
            return logits(runner, x) * (np.nan if len(calls) > 6 else 1)   # Jedno zdanie to trzy wersje, każda z odczytem AIM i debuggera.
        with mock.patch.object(s, "reading", lambda r, x: reading(mock.Mock(answer_logits=lambda y: logits(r, y)), x)), mock.patch.object(s.Runner, "answer_logits", broken):
            with self.assertRaises(FloatingPointError):
                s.check(self.model, LAYERS, SENTENCES[:2], (16,))

    def test_an_extra_start_is_noticed(self):
        row = next(r for r in self.out["przebiegi"] if sum(r["wersje"]["prog"]["uruchomienia"]) == 1)
        out = copy.deepcopy(self.out)
        out["przebiegi"][self.out["przebiegi"].index(row)]["wersje"]["prog"]["uruchomienia"] = [1, 1, 0]
        self.assertFalse(s.verdict(out)["po „koniec” dalsze programy nie ruszyły"])

    def test_a_runner_that_ignores_the_decision_falls_into_the_trap(self):
        original = s.Chain.__call__

        def secret(self, state, word, decision):
            """Licznik programu nic nie pokaże, bo dodatkowe uruchomienia go omijają."""
            x = state
            for p in self.programs:
                x = p(x)[:, :576]
            return original(self, state, word, decision)
        with mock.patch.object(s.Chain, "__call__", secret), self.assertRaisesRegex(RuntimeError, "nie powinien"):
            s.check(self.model, LAYERS, SENTENCES[1:2], (16,))

    def test_a_part_started_twice_is_noticed(self):
        self.assertIn("po „koniec” dalsze programy nie ruszyły", self.broken("zwykla", uruchomienia=[2, 1, 1]))

    def test_signal_is_rounded_to_whole_promille(self):
        decision = s.Decision(s.FOLDER / "decyzja-prog.aim")
        for signal, starts in ((699.4, [1, 1, 1]), (699.6, [1, 0, 0])):
            chain = s.Chain.__new__(s.Chain)
            part = lambda state: np.concatenate([state, np.full((len(state), 1), signal)], 1)
            chain.programs, chain.layers, chain.starts = [part] * 3, LAYERS, [0] * 3
            chain(np.zeros((4, 576)), 2, decision)
            self.assertEqual(chain.starts, starts)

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
