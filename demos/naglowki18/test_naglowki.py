"""Porównanie podpowiedzi i regresje na fikcyjnych danych AIM Lab."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import naglowki as demo
else:
    import naglowki as demo
from tests.test_frozen_names import original


class HeaderTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)/"projekt"

    def test_evidence_keeps_original_byte_offsets(self):
        lines = "Rachunek 11/06\r\nKupujący: Łąka Meble\r\nSprzedawca:\r\n  Beta  Papier  \r\n"
        proof = demo.issuer(lines)
        self.assertEqual(proof["quote"], "Beta  Papier")
        start, stop = proof["span"]
        self.assertEqual(lines.encode()[start:stop], b"Beta  Papier")
        self.assertNotEqual(start, lines.index("Beta"))
        self.assertEqual(stop-start, len(b"Beta  Papier"))

    def test_rejects_extra_lines_anywhere(self):
        body = ["Faktura VAT", "Sprzedawca:", "Alfa Druk", "Nabywca: Łąka Meble"]
        self.assertIsNotNone(demo.issuer("\n".join(body)))
        for line in ("Korekta", "Sprzedawca: Beta Papier", "Nabywca: Alfa Druk",
                     "Sprzedawca: Alfa Druk", "Anulowano", "Oddział", "Faktura 18"):
            for i in range(len(body)+1):
                mutated = body[:i]+[line]+body[i:]
                self.assertIsNone(demo.issuer("\n".join(mutated)), mutated)
        for text in ("FV\rSprzedawca: Alfa Druk", "\fFV\nSprzedawca: Alfa Druk",
                     "FV\nWystawca: Alfa Druk\u200b", " \n"*555, None, "Wystawca: Alfa Druk"):
            self.assertIsNone(demo.issuer(text))

    def test_preview_activation_and_rollback_after_reopening(self):
        project = demo.Project.create(self.root)
        docs = ["FV 01\nSprzedawca: Alfa Druk", "FV 02\nSprzedawca: Beta Papier",
                "FV 03\nSprzedawca: Alfa Druk B", "FV 04\nSprzedawca: Łąka Meble"]

        def check(first="ASK", second="ASK"):
            rows = demo.observe(demo.Project(self.root), docs)
            self.assertEqual([x["candidate"] for x in rows], [first, second, "ASK", "ASK"])
            self.assertTrue(all(not row["authorized"] for row in rows))

        check()
        demo.approve(project, "Alfa Druk", "ALFA")
        check("ALFA")
        edit = project.correct("Wystawca: Beta Papier", "Beta Papier", "BETA")
        stage = project.learn(edit, confirm=edit["token"])
        preview = project.compare(stage["id"])
        check("ALFA")
        project.activate(stage["id"], confirm=preview["token"])
        check("ALFA", "BETA")
        for first in ["ALFA", "ASK"]:
            preview = project.withdrawal(rollback=True)
            project.rollback(confirm=preview["token"])
            check(first)

    def test_measurement_distinguishes_errors(self):
        rows = [dict(group="p", expected=v) for v in ("BETA", "ASK", "ALFA", "ASK", "BETA")]
        results = [dict(candidate=v) for v in ("ALFA", "ALFA", "ASK", "ASK", "BETA")]
        self.assertEqual(demo.measure(rows, results)["all"],
                         dict(correct=1, needed=1, wrong=2, missed=1))

    def test_52_new_cases(self):
        report = demo.trial(details=True)
        self.assertEqual(report["count"], 52)
        self.assertEqual(report["before"]["all"], dict(correct=1, needed=36, wrong=0, missed=15))
        self.assertEqual(report["after"]["all"], dict(correct=12, needed=36, wrong=0, missed=4))
        for row in report["rows"]:
            self.assertIn(row["after"], ("ASK", row["expected"]))
            if row["after"] != "ASK":
                proof = row["evidence"]
                lo, hi = proof["span"]
                self.assertEqual(row["text"].encode()[lo:hi].decode(), proof["quote"])
                self.assertEqual(demo.canonical(proof["quote"]),
                                 "alfa druk" if row["after"] == "ALFA" else "beta papier")

    def test_separate_author_ocr_headers(self):
        report = demo.trial(details=True, separate=True)
        self.assertEqual(report["count"], 20)
        self.assertEqual(report["before"]["all"], dict(correct=0, needed=12, wrong=0, missed=8))
        self.assertEqual(report["before"], report["after"])
        self.assertTrue(all(row["evidence"] is None for row in report["rows"]))

    def test_frozen_sources_and_unique_texts(self):
        fingerprints = {
            "proby.jsonl": "2553deb66e0e1e58c837d1a36b9226aebd5ebbbccd010518881d4f45644c381b",
            "oddzielne.jsonl": "9cdafe5a38a537b08ad1057f0265ca5c773613a6139e4cf0be5e6310b1cb91f3",
        }
        # Od dnia próby w kodzie zmieniły się tylko nazwy modułów.
        self.assertEqual(sha256(original("demos/naglowki18/naglowki.py")).hexdigest(),
                         "b1d0f0759849914ab6d0ba7b5457f1cf834804145c04fa4ce2b6e64f99149163")
        seen = set()
        for name, fingerprint in fingerprints.items():
            text = (demo.HERE/name).read_text(encoding="utf-8")
            self.assertEqual(sha256(text.encode()).hexdigest(), fingerprint)
            if name.endswith(".jsonl"):
                for line in text.splitlines():
                    case = json.loads(line)
                    key = demo.canonical(case["text"])
                    self.assertNotIn(key, seen)
                    self.assertEqual(case["group"] == "jasne", case["expected"] != "ASK")
                    self.assertIn(case["expected"], ("ASK", "ALFA", "BETA"))
                    seen.add(key)
        self.assertEqual(len(seen), 72)

    def test_reversed_assignment_only_the_weights_choose(self):
        project = demo.Project.create(self.root)
        demo.approve(project, "Alfa Druk", "BETA")
        demo.approve(project, "Beta Papier", "ALFA")
        result = demo.observe(project, ["FV\nWystawca: Alfa Druk", "FV\nWystawca: Beta Papier"])
        self.assertEqual([r["candidate"] for r in result], ["BETA", "ALFA"])


if __name__ == "__main__":
    unittest.main()
