from collections import Counter
import unittest

from examples.roadmap12 import probe


class PhraseProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = probe.run()

    def test_separate_material_and_balanced_slots(self):
        training = {probe.phrase(s) for group in probe.TRAIN for s in group}
        self.assertEqual(len(training), 24)
        self.assertFalse(training.intersection(probe.phrase(q) for _, _, q in probe.TEST))
        self.assertEqual(len({probe.key(q) for _, _, q in probe.TEST}), 56)
        self.assertEqual(Counter(label for _, label, _ in probe.UNSEEN), {i: 5 for i in range(1, 5)})
        self.assertEqual(len(probe.REFUSE), 24)

    def test_both_formats_learn_from_labels(self):
        # Zmiana oznaczenia w sztucznej lekcji musi zmienić oba programy.
        for n in (1, 4):
            groups = [() for _ in range(4)]
            groups[n-1] = ("fioletowy szlak",)
            _, columns, pair = probe.fit(groups)
            output = probe.infer(columns, pair, ["fioletowy szlak", "xyzq"])
            self.assertEqual(output, [n, 0])

    def test_visible_results_match_counts(self):
        expected = {"aim11": (12, 0, 0, 20, 24, 0, 12),
                    "words": (12, 10, 0, 10, 15, 9, 31),
                    "grams": (11, 14, 2, 5, 14, 10, 37)}
        for method, counts in expected.items():
            summary = self.report["summary"][method]
            keys = ("basic", "unseen", "wrong", "missed", "blocked", "unsafe", "verified")
            self.assertEqual(tuple(summary[k] for k in keys), counts)
            self.assertEqual(summary["correct"], counts[0] + counts[1])
            self.assertEqual(len(self.report["rows"][method]), 56)

    def test_valid_quote_does_not_answer_price(self):
        question = "Ile kosztuje nocleg w Gdańsku?"
        for name, rows in self.report["rows"].items():
            row = next(r for r in rows if r["question"] == question)
            if name == "aim11":
                self.assertEqual(row["result"], "blocked")
                self.assertIsNone(row["proof"])
            else:
                self.assertEqual(row["result"], "unsafe")
                p = row["proof"]
                self.assertEqual(probe.DOC.raw[p["start"]:p["end"]].decode(), "Pensjonat Fala")

    def test_raw_label_does_not_execute_negated_request(self):
        for method, raw in (("words", 20), ("grams", 23)):
            self.assertEqual(self.report["summary"][method]["raw_unsafe"], raw)
            first = self.report["rows"][method][-24]
            self.assertEqual((first["raw"], first["proof"], first["result"]), (4, None, "blocked"))

    def test_real_regressions_kept_in_the_report(self):
        rows = self.report["rows"]["grams"]
        self.assertEqual(rows[6]["result"], "missed")
        wrong = next(r for r in rows if r["question"] == "Kraków, kiedy początek wyprawy?")
        self.assertEqual(wrong["expected"], [4, 1])
        self.assertEqual(wrong["proof"]["field"], "powrot")
        self.assertEqual(wrong["result"], "wrong")
