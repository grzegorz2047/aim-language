"""Testy kroku 2 bez pobierania modelu: jedna warstwa z losowymi wagami, o wymiarach SmolLM2."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import sprawdz_regula as s
from test_petla import CFG, nan_after_first_sentence, network

SENTENCES = [[3, 1, 4, 1, 5], [9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3]]


class RuleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = network()
        cls.direction = np.random.default_rng(1).standard_normal(CFG.width).astype(np.float32)
        cls.out = s.check(cls.model, 1, SENTENCES, cls.direction)

    def test_every_rule_holds(self):
        self.assertEqual([k for k, ok in s.verdict(self.out).items() if not ok], [])
        self.assertEqual({(r["dlugosc_programu"], r["liczby"]) for r in self.out["porownania"]}, {(16, "FP32"), (16, "FP64"), (9, "FP32"), (9, "FP64")})

    def test_nan_in_the_second_sentence_stops_the_check(self):
        with nan_after_first_sentence(), self.assertRaises(FloatingPointError):
            s.check(self.model, 1, SENTENCES, self.direction, (16,))

    def test_rule_in_the_wrong_head_fails_the_comparison(self):
        """Gdy „regula” trafia do głowicy 1, zasada zgodności z debuggerem musi nie przejść."""
        runner = s.Runner(self.model)
        h = s.uruchom.before(runner, SENTENCES[0], 1, 16)
        change = ("regula", "numer = vector_f32(values=[0])", "numer = vector_f32(values=[1])")
        with tempfile.TemporaryDirectory() as tmp:
            got = s.uruchom.Program(s.variant(self.model, self.direction, Path(tmp), 1, change=change) / "regula.aim")(h)
        self.assertGreater(s.petla.distance(got, s.ruled(runner, 1, h)), s.petla.GRANICA)
        self.assertLessEqual(s.petla.distance(got, s.ruled(runner, 1, h, 1)), s.petla.GRANICA)

    def test_broken_program_differs_only_in_the_head_number(self):
        good, bad = ((s.FOLDER / f"{n}.aim").read_text("utf-8").splitlines()[1:] for n in ("regula", "zepsuta"))
        self.assertEqual([(a.strip(), b.strip()) for a, b in zip(good, bad, strict=True) if a != b],
                         [("let numer = vector_f32(values=[0])", "let numer = vector_f32(values=[1])")])

    def test_runner_knows_nothing_about_the_rule(self):
        self.assertNotRegex((s.HERE / "uruchom.py").read_text("utf-8").lower(), r"regula|kierunek|głowic|numer = ")


if __name__ == "__main__":
    unittest.main()
