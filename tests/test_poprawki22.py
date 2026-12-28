"""AIM 21.3/21.4. Separate memory, transfer, generalisation and factual freshness."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from demos.poprawki22 import badanie as study


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = study.run(details=True)

    def test_splits_are_disjoint_and_frozen(self):
        seen = set()
        for split in study.FROZEN:
            study.read_split(split, seen)
        self.assertEqual(len(seen), 124)
        with self.assertRaisesRegex(ValueError, "Powtórzone"):
            study.read_split("proba", seen)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "proba.json").write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Zmieniono próbę"):
                study.read_split("proba", set(), root)

    def test_selection_has_no_access_to_final_test(self):
        seen = set()
        lessons, choice = study.read_split("lekcje", seen), study.read_split("wybor", seen)
        with patch.object(study, "read_split", side_effect=AssertionError("leak")):
            selected = study.select(lessons, choice)
        self.assertEqual(selected, self.report["selection"])
        self.assertEqual(selected["method"], "reguly")
        self.assertEqual({k: row["net"] for k, row in selected["validation"].items()},
                         {"slownik": 1, "reguly": 14, "bm25": 10, "menu": -16})

    def test_every_method_respects_approved_examples_and_counterexamples(self):
        lessons = study.read_split("lekcje", set())
        self.assertEqual(sum(r["intent"] is None for r in lessons), 4)
        for n in study.SIZES:
            for name in (*study.BASELINES, "tfidf"):
                suggest = study.simple(name, lessons[:n])
                for row in lessons[:n]:
                    self.assertEqual(suggest(row["text"]), row["intent"])
        self.assertEqual([s["exact"] for s in self.report["checkpoints"]], list(study.SIZES))

    def test_benchmark_counts_every_prediction_and_abstention(self):
        trial = study.read_split("proba", set())
        stages = self.report["checkpoints"]
        self.assertEqual([row["lessons"] for row in stages], list(study.SIZES))
        self.assertEqual(len({s["checkpoint"] for s in stages}), 5)
        for row in stages:
            for method, result in row["trial"].items():
                self.assertEqual(result, study.score(trial, row["suggestions"][method]))
                self.assertEqual(result["correct"] + result["wrong"] + result["missed"], 40)
                self.assertEqual(result["trap_suggestions"] + result["refused"], 24)
        expected = {"aim": (20, 2, 6), "reguly": (27, 0, 2), "tfidf": (9, 0, 8)}
        for name, result in stages[-1]["trial"].items():
            self.assertEqual((result["correct"], result["wrong"], result["trap_suggestions"]), expected[name])
        self.assertEqual(stages[-1]["suggestions"]["aim"][40], "paczka")  # adresatem jest brat
        self.assertEqual(stages[-1]["suggestions"]["aim"][46], "zwrot")   # dwa cele

    def test_approval_transfer_unsupported_goal_and_document_update(self):
        self.assertEqual(self.report["transfer"], {
            "before": "CONFIRM_FORM", "after": "HIT", "other_goal": "kanal",
            "value": "wrzutnia", "unsupported": "MISSING_GOAL", "undo": "CONFIRM_FORM"})
        update = self.report["document"]
        self.assertIn("przy wejściu", update["before"])
        self.assertEqual(update["stale"], "ASK")
        self.assertIn("przy bramie", update["after"])
        self.assertEqual(update["claims"], ["R3", "I3"])
        self.assertRegex(update["student_sha256"], "^[0-9a-f]{64}$")

    def test_model_restart_export_and_undo(self):
        check = self.report["verification"]
        self.assertTrue(check["export"] and check["restart"])
        self.assertEqual(check["cases_per_level"], 124)
        self.assertEqual(check["undo_batches"], 4)
        self.assertEqual(check["runtimes"], ["AIM SafeTensors", "AIM ONNX", "ONNX Runtime CPU"])
        with TemporaryDirectory() as temp, patch.object(study, "_restart", return_value=[]), \
                patch.object(study, "SIZES", (0,)):
            with self.assertRaisesRegex(ValueError, "restarcie"):
                study._verified_models(Path(temp), [], [{"text": "Test"}])

    def test_one_lost_control_overrides_multiple_gains(self):
        rows = [{"intent": label} for label in ("paczka", "odpady", None)]
        old = [None, None, None]
        self.assertTrue(study.compare(rows, old, ["paczka", "odpady", None])["replace"])
        self.assertFalse(study.compare(rows, old, old)["replace"])
        self.assertEqual(study.compare(rows, old, ["paczka", "odpady", "paczka"]),
                         {"replace": False, "gains": [1, 2], "losses": [3]})
        final = self.report["checkpoints"][-1]["regression"]
        self.assertEqual(final["losses"], [9, 10, 11, 12])
        self.assertEqual(final["kept"], 0)

    def test_perfect_synthetic_results_still_require_a_human_study(self):
        perfect = [{"lessons": 20, "exact": 20, "regression": {"losses": []},
                    "trial": {"aim": {"wrong": 0, "trap_suggestions": 0}}}]
        gate = study.promotion(perfect)
        self.assertFalse(gate["allowed"])
        self.assertEqual(gate["users"], 0)
        self.assertIsNone(gate["correct_per_10_minutes"])
        self.assertEqual(gate["reasons"], ["NO_HUMAN_TRIAL", "NO_TIMED_COMPARISON"])
        self.assertIn("CONTROL_REGRESSION", self.report["promotion"]["reasons"])
        self.assertIn("MORE_WRONG_SUGGESTIONS", self.report["promotion"]["reasons"])
        perfect[0]["exact"] = 19
        self.assertIn("LESSON_MISMATCH", study.promotion(perfect)["reasons"])

    def test_every_hint_requires_a_choice_with_a_rejection_option(self):
        for text in ("Gdzie odebrać paczkę?", "Kiedy odbiór odpadów?", "Nie pytam o odbiór paczki.",
                     "Gdzie odebrać paczkę dla brata?", "Gdzie odebrać paczkę i jak oddać książkę?"):
            answer = study.question(text)
            self.assertEqual(answer["decline"], "Żaden z tych celów")
            for proposal in answer["proposals"].values():
                self.assertEqual(proposal["decision"], "CLARIFY")
                self.assertIn(proposal["suggestion"], proposal["options"])
                self.assertIsNone(proposal["options"][-1])
                self.assertNotIn("value", proposal)
        with self.assertRaises(ValueError):
            study.question("Niepoprawna liczba", 17)
        with self.assertRaises(ValueError):
            study.offer("obcy_cel")
