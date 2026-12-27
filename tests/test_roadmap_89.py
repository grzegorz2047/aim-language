"""Feasibility tests for the AIM 8 and 9 proposals, with no external data."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from examples.roadmap import porty, kontekst
from examples.roadmap.ogonek_check import (by_frequency, coverage, damage, evaluate, interval, key, lookup, main, plain, sample,
                                           study, vocabulary)


class PortableExamples(unittest.TestCase):
    def test_existing_models_and_status_fixtures(self):
        fixture = porty.inputs()
        self.assertEqual(len(fixture["models"]), 2)
        ticket, mosaic = fixture["models"]
        self.assertEqual(len(ticket["rows"]), 6)
        self.assertEqual(sum(len(item["ports"]) for item in ticket["rows"]), 42)
        self.assertEqual(sum(len(item["ports"]) for item in mosaic["rows"]), 9)
        self.assertEqual(fixture["notes"][2]["timed"], fixture["notes"][3]["timed"])
        self.assertFalse(fixture["notes"][4]["timed"])
        self.assertFalse(fixture["notes"][5]["timed"])
        self.assertFalse(fixture["notes"][6]["timed"])

    def test_port_comparison_covers_shape_dtype_order_and_values(self):
        a = np.arange(6, dtype="<i8")
        self.assertEqual(porty.digest(a), porty.digest(a.astype(">i8")))
        for other in (a.reshape(3, 2), a.astype("uint8"), a[::-1], a+1):
            self.assertNotEqual(porty.digest(a), porty.digest(other))


class LanguageStudy(unittest.TestCase):
    def test_pairs_require_context_and_remove_annotator_markup(self):
        class Lookup:
            def __init__(self):
                self.seen = {}

            def predict(self, s):
                if "[" in s or "]" in s:
                    raise ValueError("Znaczniki trafiły do wejścia.")
                return lookup(s, self.seen)
        baseline = Lookup()
        for first, _ in kontekst.PAIRS:
            word = first.split("[")[1].split("]")[0]
            baseline.seen[plain(word)] = word
        self.assertEqual(len(baseline.seen), 12)
        self.assertEqual(kontekst.score(baseline.predict), (12, 0))

    def test_dedup_normalize_and_keep_holdout(self):
        self.assertEqual(key("  ŁÓDŹ \t WIOSNĄ"), "lodz wiosna")
        data = ["Łódź.", "Też?", "Kąt.", "Kat.", "Tez?", "Dzisiaj."]
        got = sample(data, "Zdanie.   Lodz. Też?", 2)
        self.assertEqual(set(got), {"Kąt.", "Dzisiaj."})
        with self.assertRaises(ValueError):
            sample(data, "Zdanie.   Lodz. Też?", 3)

    def test_baseline_accents_case_unseen_words_and_ties(self):
        table = vocabulary("Żółw żółw zolw. być być. Kąt, kat.")
        self.assertEqual(lookup("ZOLW byc zaba, kat!", table), "ŻÓŁW być zaba, kat!")

    def test_unnecessary_changes_and_exact_lines(self):
        self.assertEqual(evaluate("Łódź, kat.", "Łódź, kąt."), (1, 1, 1, 1, 0))
        self.assertEqual(evaluate("Łódź, kat.", "Łódź, kat."), (1, 1, 1, 0, 1))
        with self.assertRaises(ValueError):
            evaluate("Łódź, kat.", "Łódź, KAT.")
        self.assertEqual(interval(np.array([1, 2]), np.array([2, 4])), [50, 50])

    def test_missing_form_is_not_a_ranking_error(self):
        got = coverage(["Sąd, lek, żółw, pączki."], "sad żółw paczki pączki")
        self.assertEqual((got["marked"], got["known"], got["available"], got["correct"]), (3, 3, 2, 1))
        self.assertEqual((got["ambiguous"], got["intact"], got["unnecessary"]), (1, 1, 0))

        class Example:
            def restore(self, text):
                return text.replace("kot", "kót")

        buckets = by_frequency(["Dom sad kot."], "Dom dom sąd", Example())
        self.assertEqual([r["intact"] for r in buckets.values()], [1, 1, 1])
        self.assertEqual(buckets["absent"]["unnecessary"], 1)

    def test_partial_loss_and_intact_text(self):
        text = "Pójdę w środę po śliwki. " * 20
        self.assertEqual(damage(text, 100), plain(text))
        self.assertEqual(damage(text, 0), text)
        partial = damage(text, 40)
        self.assertEqual(partial, damage(text, 40))
        self.assertEqual(plain(partial), plain(text))
        self.assertNotIn(partial, (text, plain(text)))
        self.assertEqual(evaluate("Łódź i dom.", "Łódź i dom.", "Łodz i dom."), (1, 1, 2, 0, 1))
        self.assertEqual(lookup("Łodz", {"lodz":"łódź"}), "Łódź")
        self.assertEqual(lookup("Łodz", {"lodz":"lodź"}), "Łodz")
        with self.assertRaises(ValueError):
            evaluate("Łódź", "Lódź", "Łodz")

    def test_wrong_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "other.conllu"
            f.write_bytes(b"# text = Wrong file")
            with self.assertRaisesRegex(ValueError, "r2.19"):
                main(f)

    def test_perfect_dictionary_does_not_count_as_model_gain(self):
        class NoChange:
            def raw(self, text):
                return plain(text)

            restore = raw

        results = study(["Łódź, dom.", "Łódź i kot."], "Łódź.", NoChange())
        self.assertEqual(results["editor"]["gain_pp"], -100)
        self.assertFalse(results["editor"]["quality_gate"])
        self.assertEqual(results["dictionary"]["exact"], 2)
