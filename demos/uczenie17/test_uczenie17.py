"""Uruchom z repozytorium poleceniem python -m unittest demos.uczenie17.test_uczenie17."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.learn.generations_model import execute, models
from demos.uczenie17.ocena import HERE, assess, train_demo, verify
from demos.uczenie17.pracownia import EXAMPLES, LESSONS, demo, interactive
from demos.uczenie17.reader import Book
from tests.test_frozen_names import original


def grant(book, lesson):
    return book.grant(*lesson, confirm=book.preview(*lesson)["token"])


class Lessons(unittest.TestCase):
    def test_opt_in_and_bound_scope(self):
        for function in (train_demo, demo):
            with self.assertRaises(ValueError):
                function()
        a, b = Book("Wydruki"), Book("Oddział")
        first = LESSONS[0]
        preview = a.preview(*first)
        with self.assertRaises(ValueError):
            a.grant(*first)
        with self.assertRaises(ValueError):
            b.grant(*first, confirm=preview["token"])
        with self.assertRaises(ValueError):
            a.grant(*LESSONS[1], confirm=preview["token"])
        with self.assertRaises(ValueError):
            a.grant(*first[:2], "BETA", confirm=preview["token"])
        grant(a, LESSONS[1])
        with self.assertRaises(ValueError):
            a.grant(*first, confirm=preview["token"])
        for lesson in (first, LESSONS[2]):
            grant(a, lesson)
        self.assertEqual(a.observe(EXAMPLES[:1])[0]["candidate"], "ALFA")
        self.assertEqual(b.observe(EXAMPLES[:1])[0]["candidate"], "ASK")

    def test_quote_boundaries_and_numeric_duplicates(self):
        book = Book("Dom")
        for text, quote in (("XAlfa Druk", "Alfa Druk"), ("Alfa Drukarnia", "Alfa Druk"),
                            ("Alfa Druk i Alfa Druk", "Alfa Druk"), ("Alfa Druk", "Alfa"),
                            ("Dokument Alfa Druk", "Alfa Druk GmbH"), ("Beta Papier", "Alfa Druk")):
            with self.subTest(text=text, quote=quote), self.assertRaises(ValueError):
                book.preview(text, quote, "ALFA")
        grant(book, ("FV 2024 Alfa Druk", "Alfa Druk", "ALFA"))
        with self.assertRaises(ValueError):
            grant(book, ("Fv 2025, Alfa Druk", "Alfa Druk", "ALFA"))

    def test_conflict_revoke_and_no_stale_model(self):
        book = Book("Zamówienia")
        ids = []
        def result():
            return book.observe(EXAMPLES[:1])[0]["candidate"]
        self.assertEqual(result(), "ASK")
        for lesson, expected in zip(LESSONS, ["ASK", "ASK", "ALFA", "ASK"], strict=True):
            ids.append(grant(book, lesson))
            self.assertEqual(result(), expected)
        with self.assertRaises(ValueError):
            book.revoke(ids[-1])
        self.assertEqual(result(), "ASK")
        book.revoke(ids[-1], confirm=True)
        self.assertEqual(result(), "ALFA")
        with self.assertRaises(ValueError):
            book.revoke(ids[-1], confirm=True)
        book.revoke(ids[0], confirm=True)
        self.assertEqual(result(), "ASK")
        grant(book, LESSONS[0])
        self.assertEqual(result(), "ALFA")

    def test_reversed_labels_and_new_alias(self):
        book = Book("Inny katalog")
        for prefix in ("Faktura od", "Dostawca to", "Nadawca"):
            grant(book, (prefix+" Gamma Biuro", "Gamma Biuro", "BETA"))
        reply = book.observe(["Wystawca: Gamma Biuro."])[0]
        self.assertEqual(reply["features"], [1, 1, 0, 1])
        self.assertEqual(reply["candidate"], "BETA")
        self.assertEqual(book.observe([EXAMPLES[0]])[0]["candidate"], "ASK")

    def test_manual_confirm_decline_and_revoke(self):
        answers = ["Notes", "2", *LESSONS[0], "nie"]
        for lesson in LESSONS[:3]:
            answers.extend(["2", *lesson, "TAK"])
        answers.extend(["1", EXAMPLES[0], "3", "1", "TAK", "1", EXAMPLES[0], "0"])
        log = io.StringIO()
        with patch("builtins.input", side_effect=answers), redirect_stdout(log):
            book = interactive()
        self.assertIn("Pominięto lekcję", log.getvalue())
        self.assertIn("Propozycja ALFA", log.getvalue())
        self.assertEqual(book.observe(EXAMPLES[:1])[0]["candidate"], "ASK")

    def test_scripted_demo(self):
        with redirect_stdout(io.StringIO()):
            book = demo(confirm=True)
        self.assertEqual(book.observe(EXAMPLES[:1])[0]["candidate"], "ASK")


class Reader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.book = train_demo(confirm=True)

    def test_roles_and_refusals(self):
        pairs = [
            ("Nabywca Beta Papier, wystawca Alfa Druk.", "ALFA"),
            ("Wystawca Beta Papier, nabywca Alfa Druk.", "BETA"),
            ("Faktura od Beta Papier dla Alfa Druk", "BETA"),
            ("Wystawca Alfa Druk, sprzedawca Beta Papier", "ASK"),
            ("Faktura od Alfa Druk lub Beta Papier", "ASK"),
            ("Nabywca: Alfa Druk", "ASK"),
            ("Wystawca Alfa Druk Plus", "ASK"),
            ("Faktura od Beta Druk GmbH", "ASK"),
            ("Czy fakturę wystawiła Beta Papier?", "ASK"),
            ("Faktura od Alfa\u200b Druk.", "ASK"),
            ("Wystawca: Alfa Druk\u202e", "ASK"),
            ("Dokument mówi „Wystawca Alfa Druk”.", "ASK"),
            ("Faktura od Alfa Druk. Anulowano przypisanie.", "ASK"),
            ("To nie Beta Papier wystawiła fakturę", "ASK"),
            ("Wystawca " + "x"*1024 + " Beta Papier", "ASK"),
        ]
        for (text, expected), row in zip(pairs, self.book.observe(t for t, _ in pairs), strict=True):
            with self.subTest(text=text):
                self.assertEqual(row["candidate"], expected)

    def test_evidence_bytes(self):
        for quote in ("ALFA DRUK", "Alfą Druk", "Alfa\u0328 Druk", "Alfy Druk"):
            text = "Załącznik do umowy z "+quote+"."
            row = self.book.observe([text])[0]
            self.assertEqual(row["candidate"], "ALFA")
            a, b = row["evidence"]["span"]
            self.assertEqual(text.encode()[a:b].decode(), quote)
            self.assertEqual(row["evidence"]["quote"], quote)

    def test_protocol_and_export(self):
        expected = "853ffce9457229c35f05aca05b5af5b0adaa556e7f94917b931b0b57266f0445"
        proof = self.book.verify()
        self.assertEqual(proof["checked"], 1280)
        self.assertEqual(proof["source"], expected)
        with tempfile.TemporaryDirectory() as folder:
            temp = Path(folder) / "model"
            self.book.export(temp)
            with self.assertRaises(FileExistsError):
                self.book.export(temp)
            published = HERE / "model"
            self.assertEqual((temp/"issuer.aim").read_text(), (published/"issuer.aim").read_text())
            self.assertEqual(json.loads((temp/"vocab.json").read_text()),
                             json.loads((published/"vocab.json").read_text()))
            for model in (temp, published):
                pair = tuple((model/f"issuer.{ext}").read_bytes() for ext in ("safetensors", "onnx"))
                data = [[1, 1, 0, 1], [1, 5, 0, 1], [2, 1, 0, 1], [2, 1, 1, 1],
                        [1, 1, 0, 2], [0, 1, 0, 1], [255, 255, 255, 255]]
                self.assertEqual(execute(models(pair), data, 1)[:, 0].tolist(), [1, 0, 2, 0, 0, 0, 0])


class Evaluation(unittest.TestCase):
    def test_locked_independent_evaluation_including_known_failures(self):
        files = [HERE/"proby"/name for name in ("antigravity.jsonl", "claude.jsonl")]
        block = assess(confirm=True, inputs=files, details=True)["evaluation"]
        self.assertEqual([r["sha256"] for r in block["inputs"]], [
            "5d8d67632439b7bd1760a285a7d9b19720030ec25fbe0bcc3707722af95f5d38",
            "4b6637bc34d385cb3649e6cf782733a468ce7e61d185c885642e42d7ee54804c"])
        self.assertEqual([r["count"] for r in block["inputs"]], [40, 84])
        self.assertEqual(block["excluded"], [])
        self.assertEqual(block["raw"], block["unique"])
        result = block["unique"]
        self.assertEqual(result["count"], 124)
        self.assertEqual(result["traps"], 60)
        self.assertEqual(result["N1"], dict(correct=25, wrong=11, refused=88,
                                            expected_asks=49, extra_asks=39))
        self.assertEqual(result["candidate"], dict(correct=34, wrong=2, refused=88,
                                                   expected_asks=58, extra_asks=30))
        self.assertEqual(result["changed"], dict(checked=36, harms=2))
        self.assertFalse(result["passes_numeric_check"])
        mistakes = [(r["source"], r["number"], r["candidate"], r["expected"])
                    for r in block["rows"] if r["candidate"] not in ("ASK", r["expected"])]
        self.assertEqual(mistakes, [(2, 43, "ALFA", "ASK"), (2, 48, "ALFA", "ASK")])
        corrections = [(r["source"], r["number"], r["candidate"], r["expected"])
                       for r in block["rows"] if r["group"] == "poprawka"]
        self.assertEqual(corrections, [(2, n, "ASK", "ASK") for n in (28, 38, 47)])

    def test_frozen_regression(self):
        self.assertEqual(verify(), "493fa84c57970917bea1e96d51207ec118b695538e0a2120aa1a301d0a0837db")
        # Ten sam manifest z nazwami modułów z dnia próby.
        self.assertEqual(sha256(original("demos/uczenie17/freeze.json")).hexdigest(),
                         "85eb45fb83b15898b3c2df4de0bc6999a2d454585d6b9d8c0c8cb95d5985ebea")
        result = assess(confirm=True)
        self.assertNotIn("evaluation", result)
        self.assertNotIn("rows", result["regression"])
        summary = result["regression"]["unique"]
        self.assertEqual(summary["count"], 95)
        self.assertEqual(summary["traps"], 56)
        self.assertEqual(summary["N1"]["wrong"], 10)
        self.assertEqual(summary["candidate"], dict(correct=37, wrong=0, refused=58,
                                                   expected_asks=56, extra_asks=2))

    def test_input_order_duplicates_and_no_label_leak(self):
        with tempfile.TemporaryDirectory() as folder:
            one, two = (Path(folder)/f"{n}.jsonl" for n in (1, 2))
            def write(path, rows):
                path.write_text("".join(json.dumps(dict(text=t, expected=y, group="test"))+"\n"
                                        for t, y in rows), encoding="utf-8-sig")
            text = "Faktura FV 8838 od Beta Papier"
            write(one, [(text, "BETA"), ("Aneks Alfa Druk z kwietnia", "ALFA")])
            write(two, [(text, "ASK"), (text.replace("8838", "9912"), "BETA"),
                        ("Nabywca: Beta Papier.", "ASK")])
            result = assess(confirm=True, inputs=[one, two], details=True)["evaluation"]
            self.assertEqual(result["raw"]["count"], 5)
            self.assertEqual(result["raw"]["candidate"]["wrong"], 1)
            self.assertEqual(result["excluded"], [[1, 2], [2, 1], [2, 2]])
            self.assertEqual(result["unique"]["count"], 2)
            self.assertEqual(result["unique"]["candidate"]["wrong"], 0)
            self.assertEqual([r["candidate"] for r in result["rows"][:3:2]], ["BETA", "BETA"])
            write(two, [("Nabywca: Beta Papier.", "OTHER")])
            with self.assertRaises(ValueError):
                assess(confirm=True, inputs=[two])


if __name__ == "__main__":
    unittest.main()
