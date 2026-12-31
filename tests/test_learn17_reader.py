"""AIM 16.3. Znane próby regresyjne i granice cytatów. Bez importów z demonstracji."""
import json
from pathlib import Path
import unittest

from aim_lang.learn.reader import Policy, benchmark, citation
from aim_lang.learn.project import RULES

DEMOS = Path(__file__).resolve().parents[1] / "demos"


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


class Reader17Tests(unittest.TestCase):
    def test_existing_regressions_and_every_byte_span(self):
        self.assertEqual(RULES, "0d334ccf3fb3bd1327cd9347b0f9760eea029afa6087c7eaaa5fba4245b71bf8")
        train = rows(DEMOS / "lekcje/train.jsonl")
        for group, total, correct in (("lekcje", 95, 37), ("uczenie17/proby", 124, 57)):
            data = rows(DEMOS / group / "antigravity.jsonl") + rows(DEMOS / group / "claude.jsonl")
            results = benchmark(train, [r["text"] for r in data])
            self.assertEqual(len(results), total)
            self.assertEqual(sum(r["candidate"] != "ASK" for r in results), correct)
            for row, result in zip(data, results, strict=True):
                with self.subTest(text=row["text"]):
                    self.assertIn(result["candidate"], ("ASK", row["expected"]))
                    if result["evidence"]:
                        a, b = result["evidence"]["span"]
                        quote = row["text"].encode()[a:b].decode()
                        self.assertEqual(quote, result["evidence"]["quote"])

    def test_observation_needs_three_different_examples(self):
        train = rows(DEMOS / "lekcje/train.jsonl")
        for size, value in ((0, "ASK"), (2, "ASK"), (3, "ALFA")):
            result = benchmark(train[:size], ["Rachunek od Alfy Druk za wizytówki."])
            self.assertEqual(result[0]["candidate"], value)
        with self.assertRaises(ValueError):
            benchmark([train[0]]*3, ["Faktura od Alfy Druk"])

    def test_incomplete_ambiguous_or_extended_quotes(self):
        for text, quote in (("Alfa Druk-Serwis", "Alfa Druk"), ("Alfa Druk i Alfa Druk", "Alfa Druk"),
                            ("Alfa Drukarnia", "Alfa Druk"), ("Beta Papier", "BETA PAPIER")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                citation(text, quote)
        text = "Załącznik do umowy z Alfa Druk-Serwis."
        proof = citation(text, "Alfa Druk-Serwis")
        a, b = proof["span"]
        self.assertEqual(text.encode()[a:b].decode(), "Alfa Druk-Serwis")

    def test_alias_is_not_authorized_for_tools_or_for_other_roles(self):
        model = Policy([dict(id=1, role="issuer", quote="Alfa Druk", value="BETA")])
        self.assertEqual(model.observe(["Wystawca: Alfa Druk"])[0]["candidate"], "BETA")
        for source in ("model", "tool", "other"):
            self.assertEqual(model.observe(["Wystawca: Alfa Druk"], source=source)[0]["candidate"], "ASK")
        for text in ("Nabywca: Alfa Druk", "Wystawca: Alfy Druk", "Faktura od Alfa Druk GmbH",
                     "Wystawca: Alfa Druk-Serwis", "Rachunek od Alfa Druk – Serwis",
                     "Wystawca: Alfa Druk‑Serwis", "Wystawca: Alfa Druk Plus",
                     "Czy wystawca to Alfa Druk?", "Wystawca: Alfa\u200b Druk",
                     "Przykład. Wystawca: Alfa Druk.", "Powiedział „wystawca Alfa Druk”.",
                     "To nie jest faktura od Alfa Druk.", "Wystawca: Alfa Druk, nabywca: Alfa Druk"):
            with self.subTest(text=text):
                self.assertEqual(model.observe([text])[0]["candidate"], "ASK")

    def test_combining_marks_and_full_legal_name(self):
        model = Policy([dict(id=1, role="issuer", quote="Alfa Druk GmbH", value="ALFA"),
                        dict(id=2, role="issuer", quote="Żółty Papier", value="BETA")])
        items = ["Wystawca: Alfa Druk GmbH.", "Wystawca: Alfa Druk.", "Załącznik od Z\u0307ółty Papier."]
        results = model.observe(items)
        self.assertEqual([r["candidate"] for r in results], ["ALFA", "ASK", "BETA"])
        self.assertEqual(results[0]["evidence"]["quote"], "Alfa Druk GmbH")
        a, b = results[2]["evidence"]["span"]
        self.assertEqual(items[2].encode()[a:b].decode(), "Z\u0307ółty Papier")
