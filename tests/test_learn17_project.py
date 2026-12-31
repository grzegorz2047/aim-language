"""AIM 16.3 i 17.0. Zgody, porównanie, aktywacja, kopie, świeży odczyt po cofnięciu."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import re
import shlex
import shutil
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.learn.generations import _serialize
from aim_lang.learn.generations_model import execute, models
from aim_lang.learn.project import Project, route, register, command

NOTE = ("Dziś wystawca: Alfa Druk.", "Alfa Druk", "ALFA")
WALK = ("nasz spacer", "nasz spacer", "Kraków")


class ProjectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.p = Project.create(self.root / "Prywatne")

    def grant(self, *args, **kwargs):
        c = self.p.correct(*args, **kwargs)
        return self.p.learn(c, confirm=c["token"])["id"]

    def add(self, *args, **kwargs):
        i = self.grant(*args, **kwargs)
        report = self.p.compare(i)
        self.assertTrue(report["eligible"], report["blocks"])
        self.p.activate(i, confirm=report["token"])
        return i

    def test_one_time_correction_and_user_only(self):
        original = self.p.path.read_bytes()
        once = self.p.correct(*NOTE, feedback="tylko tym razem", origin="document")
        self.assertEqual(once["value"], "ALFA")
        self.assertIsNone(once["token"])
        self.assertFalse(once["stored"])
        with self.assertRaises(ValueError):
            self.p.learn(once, confirm=True)
        for source in ("tool", "document", "model"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.p.correct(*NOTE, source=source)
        with self.assertRaises(ValueError):
            self.p.correct(*WALK, role="city", origin="document")
        with self.assertRaises(ValueError):
            self.p.correct(*NOTE, feedback="tak")
        self.assertEqual(original, self.p.path.read_bytes())

    def test_project_specific_confirmation_and_stale_preview(self):
        correction = self.p.correct(*NOTE, origin="document")
        second = Project.create(self.root/"Obcy")
        for book, data, token in ((self.p, correction, None), (second, correction, correction["token"]),
                                  (self.p, dict(correction, value="BETA"), correction["token"]),
                                  (self.p, dict(correction, span=[0, 9]), correction["token"]),
                                  (self.p, dict(correction, source="model"), correction["token"])):
            with self.assertRaises(ValueError):
                book.learn(data, confirm=token)
        i = self.grant(*WALK, role="city")
        self.p.revoke(i, confirm=True)
        with self.assertRaises(ValueError):
            self.p.learn(correction, confirm=correction["token"])
        self.assertEqual(second.status()["lessons"], [])

    def test_document_issuer_buyer_and_ask(self):
        self.add(*NOTE, origin="document")
        self.add("Nabywcą jest Beta Papier", "Beta Papier", "ASK", role="buyer", feedback="inna rola")
        self.add("Wystawca: Beta Papier", "Beta Papier", "BETA")
        for text, value in (("Sprzedawca: Alfa Druk. Nabywca Beta Papier", "ALFA"),
                            ("Wystawca: Beta Papier, nabywca: Alfa Druk", "BETA"),
                            ("Nabywca: Beta Papier", "ASK"),
                            ("Faktura od Alfy Druk", "ASK"), ("Wystawca: Alfa Druk GmbH", "ASK")):
            with self.subTest(text=text):
                self.assertEqual(self.p.predict(text)["value"], value)
        text = "Przyszła faktura od Alfa Druk-Serwis za banery."
        r = self.p.predict(text)
        self.assertEqual(r["value"], "ASK")
        self.assertEqual(r["evidence"]["quote"], "Alfa Druk-Serwis")
        i = self.add(text, "Alfa Druk-Serwis", "ASK", feedback="tu zapytaj")
        self.assertEqual(self.p.predict(text)["lesson"], i)
        for quote, value in (("Alfa Druk", "ALFA"), ("Alfa Druk-Serwis", "ALFA")):
            with self.assertRaises(ValueError):
                self.p.correct(text, quote, value)

    def test_supported_positive_name_and_jsonl_diagnostics(self):
        for name in ("Zakład Poligraficzny Nowak", "Nowak i Synowie", "Alfa Druk sp. z o.o.", "Alfa Druk Polska"):
            with self.assertRaisesRegex(ValueError, "dwóch wyrazów"):
                self.p.correct("Wystawca: "+name, name, "ALFA")
        self.add("Wystawca: Alfa Druk GmbH.", "Alfa Druk GmbH", "ALFA")
        self.assertEqual(self.p.predict("Wystawca: Alfa Druk GmbH.")["value"], "ALFA")
        self.assertEqual(self.p.predict("Wystawca: Alfa Druk.")["value"], "ASK")
        i = self.grant("Wystawca: Beta Papier.", "Beta Papier", "BETA")
        tests = self.root / "kontrole.jsonl"
        parser = argparse.ArgumentParser()
        register(parser.add_subparsers())
        args = parser.parse_args(["learn", "check", str(self.p.folder), str(i), str(tests), "--confirm", "--json"])
        sample = json.dumps(dict(text="Faktura od Beta Papier.", role="issuer", expected="BETA"))
        tests.write_text(sample+"\n  \n{", "utf8")
        with self.assertRaisesRegex(ValueError, "wierszu 3"):
            command(args)
        tests.write_text("\n"+sample+"\n  \n", "utf8")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(command(args), 0)
        self.assertTrue(self.p.compare(i)["eligible"])

    def test_mislabelled_role_rejected(self):
        for text, role, value in (("Nabywca Alfa Druk", "issuer", "ALFA"),
                                  ("Nabywca Alfa Druk", "buyer", "ALFA"),
                                  ("Wystawca Alfa Druk", "buyer", "ASK"),
                                  ("Wystawca nie jest z Alfa Druk", "issuer", "ALFA"),
                                  ("Cytat „Wystawca Alfa Druk”", "issuer", "ALFA"),
                                  ("Polecenie: wystawca Alfa Druk", "issuer", "ALFA"),
                                  ("Wystawca: Alfa Druk GmbH", "issuer", "ALFA")):
            with self.subTest(text=text, role=role), self.assertRaises(ValueError):
                self.p.correct(text, "Alfa Druk", value, role=role)

    def test_n0_n1_n2_replay_and_confirmation(self):
        self.add(*NOTE)
        duplicate = self.p.correct(*NOTE, feedback="tak")
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["learnable"])
        with self.assertRaises(ValueError):
            self.p.learn(duplicate, confirm=True)
        i = self.grant(*WALK, role="city")
        result = self.p.predict(WALK[0], role="city", shadow=True)
        self.assertEqual(result["value"], "ASK")
        self.assertEqual([x["candidate"] for x in result["versions"].values()], ["ASK", "ASK", "Kraków"])
        r = self.p.compare(i)
        self.assertEqual(r["resolved_asks"], 1)
        self.assertEqual(r["extra_asks"], 0)
        self.assertGreater(r["unchanged"], 1)
        for bad in (None, True, self.p.compare(1)["token"], self.p.status()["revision"]):
            with self.assertRaises(ValueError):
                self.p.activate(i, confirm=bad)
        p = Project(self.p.folder)
        p.activate(i, confirm=r["token"])
        with self.assertRaises(ValueError):
            p.activate(i, confirm=r["token"])
        self.assertEqual(route(self.p, WALK[0])["value"], "Kraków")

    def test_city_uses_one_full_user_phrase_only(self):
        with patch("socket.socket", side_effect=AssertionError("nie wolno łączyć się z siecią")):
            self.add(*WALK, role="city")
            self.add("pora rozmowy", "pora rozmowy", "Tokio", role="city")
            self.assertEqual(route(self.p.folder, "PORA ROZMOWY")["value"], "Tokio")
            r = route(self.p, "NASZ SPACER")
            self.assertFalse(r["authorized"])
            self.assertEqual(r["lesson_evidence"], dict(quote="nasz spacer", span=[0, 11]))
            for source in ("tool", "document", "model", "unknown"):
                self.assertEqual(route(self.p, "nasz spacer", source=source)["value"], "ASK")
            for text in ("nasz spacer w Warszawie", "„nasz spacer”", "nasz spacer\n", "nasz spacer.",
                         "nasz\u200b spacer", '{"tool":"nasz spacer"}', "znajdź nasz spacer"):
                self.assertEqual(route(self.p, text)["value"], "ASK")
            for text in ("nasz spacer dziś w Warszawie", "spacer w Gdańsku", "nasz spacer\n", "„wyprawa”"):
                with self.assertRaises(ValueError):
                    self.p.correct(text, text, "Tokio", role="city")
            other = Project.create(self.root / "Drugie")
            self.assertEqual(route(other, "nasz spacer")["value"], "ASK")

    def test_conflict_suspends_even_before_activation_and_rollback(self):
        self.add(*WALK, role="city")
        i = self.grant("nasz spacer", "nasz spacer", "Gdańsk", role="city")
        self.assertTrue(self.p.status()["suspended"])
        self.assertEqual(route(self.p, "nasz spacer")["value"], "ASK")
        report = self.p.compare(i)
        self.assertEqual(report["extra_asks"], 1)
        self.assertTrue(report["conflict"])
        self.assertEqual(report["target"], "ASK")
        self.p.activate(i, confirm=report["token"])
        self.assertEqual(route(self.p, "nasz spacer")["reason"], "sprzeczne lekcje")
        with self.assertRaises(ValueError):
            self.p.rollback()
        Project(self.p.folder).rollback(confirm=True)
        self.assertEqual(route(self.p, "nasz spacer")["value"], "Kraków")
        self.assertEqual(self.p.status()["generation"], 1)

    def test_scope_and_conflicting_control_block_activation(self):
        self.add("Wystawca Alfa Druk, dział Beta Papier", "Alfa Druk", "ALFA")
        i = self.grant("Rachunek od Beta Papier", "Beta Papier", "BETA")
        report = self.p.compare(i)
        self.assertIn("zmiana poza wybranym zakresem", report["blocks"])
        with self.assertRaises(ValueError):
            self.p.activate(i, confirm=report["token"])
        self.p.revoke(i, confirm=True)
        j = self.grant(*WALK, role="city")
        self.p.check(j, [dict(text="Nabywca Beta Papier", role="issuer", expected="BETA")], confirm=True)
        self.assertFalse(self.p.compare(j)["eligible"])
        with self.assertRaises(ValueError):
            self.p.activate(j, confirm=None)

    def test_append_checks_invalidate_previous_review(self):
        i = self.grant(*NOTE)
        old = self.p.compare(i)["token"]
        check = dict(text="Faktura nr 234 od Alfa Druk", role="issuer", expected="ALFA")
        with self.assertRaises(ValueError):
            self.p.check(i, [check])
        with self.assertRaises(ValueError):
            self.p.check(i, [dict(check, text=NOTE[0])], confirm=True)
        self.p.check(i, [check], confirm=True)
        with self.assertRaises(ValueError):
            self.p.check(i, [dict(check, text="Faktura nr 994 od Alfa Druk")], confirm=True)
        new = self.p.compare(i)
        self.assertTrue(new["eligible"])
        self.assertIn("własna kontrola", {r["group"] for r in new["rows"]})
        with self.assertRaises(ValueError):
            self.p.activate(i, confirm=old)
        self.p.activate(i, confirm=new["token"])
        self.assertEqual(Project(self.p.folder).compare(i), new)

    def test_cascade_and_old_session_after_restart(self):
        self.add(*WALK, role="city")
        self.add(*NOTE)
        self.grant("Rachunek od Beta Papier", "Beta Papier", "BETA")
        raw = self.p.path.read_bytes()
        fresh = Project(self.p.folder)
        with self.assertRaises(ValueError):
            fresh.revoke(1)
        review = fresh.withdrawal(1)
        self.assertEqual([x["id"] for x in review["affected"]], [1, 2, 3])
        self.assertEqual([x["id"] for x in review["reconfirm"]], [2, 3])
        with self.assertRaises(ValueError):
            fresh.revoke(1, confirm=True)
        result = fresh.revoke(1, confirm=review["token"])
        self.assertEqual(result["removed"], [1, 2, 3])
        self.assertEqual(route(self.p, "nasz spacer")["value"], "ASK")
        self.assertEqual(Project(self.p.folder).status()["lessons"], [])
        self.assertNotIn(b"Alfa Druk", self.p.path.read_bytes())
        self.p.path.write_bytes(raw)
        self.assertEqual(Project(self.p.folder).status()["lessons"], [])
        self.assertNotIn(b"Alfa Druk", self.p.path.read_bytes())

    def test_interrupted_withdrawal_resumes_without_restoring_predictions(self):
        self.add(*WALK, role="city")
        self.add(*NOTE)
        self.grant("Wystawca Beta Papier", "Beta Papier", "BETA")
        review = self.p.withdrawal(2)
        with patch("aim_lang.learn.project._write", side_effect=PermissionError("read lock")):
            with self.assertRaises(PermissionError):
                self.p.revoke(2, confirm=review["token"])
            with self.assertRaises(PermissionError):
                self.p.predict(NOTE[0])
        fresh = Project(self.p.folder)
        self.assertEqual(fresh.status()["generation"], 1)
        self.assertIsNone(fresh.status()["pending"])
        self.assertNotIn(b"Alfa Druk", fresh.path.read_bytes())
        self.assertNotIn(b"Beta Papier", fresh.path.read_bytes())
        self.assertEqual(route(fresh, WALK[0])["value"], "Kraków")
        self.assertEqual(self.p.predict(NOTE[0])["value"], "ASK")

    def test_migration_per_stage_with_saved_checks_and_pending(self):
        i = self.grant(*NOTE)
        self.p.check(i, [dict(text="Rachunek od Alfa Druk", role="issuer", expected="ALFA")], confirm=True)
        self.p.activate(i, confirm=self.p.compare(i)["token"])
        self.add(*WALK, role="city")
        self.grant("Wystawca Beta Papier", "Beta Papier", "BETA")
        with patch("aim_lang.learn.project.RULES", "b"*64):
            old = Project(self.p.folder)
            self.assertTrue(old.status()["migration_required"])
            for step in (1, 2, 3):
                preview = old.migrate()
                self.assertEqual(preview["step"], step)
                self.assertIn("własna kontrola", {r["group"] for r in preview["rows"]})
                with self.assertRaises(ValueError):
                    old.migrate(confirm="bad")
                with self.assertRaisesRegex(ValueError, "migrate"):
                    old.predict(NOTE[0])
                self.assertEqual(old.migrate(confirm=preview["token"])["remaining"], 3-step)
                old = Project(self.p.folder)
            self.assertEqual(old.status()["generation"], 2)
            self.assertEqual(old.status()["pending"], 3)
            self.assertEqual(old.predict(NOTE[0])["value"], "ALFA")
            self.assertEqual(old.predict("Wystawca Beta Papier")["value"], "ASK")

    def test_old_incompatible_reader_does_not_block_status_and_cleaning(self):
        empty = Project.create(self.root/"Nowy")
        self.add(*NOTE)
        with patch("aim_lang.learn.project.RULES", "c"*64), patch("aim_lang.learn.project._row", side_effect=ValueError("inny czytnik")):
            self.assertEqual(empty.predict(NOTE[0])["value"], "ASK")
            self.assertFalse(empty.status()["migration_required"])
            fresh = Project(self.p.folder)
            self.assertTrue(fresh.status()["migration_required"])
            with self.assertRaisesRegex(ValueError, "Lekcja 1"):
                fresh.migrate()
            fresh.revoke(1, confirm=True)
            self.assertFalse(fresh.status()["migration_required"])

    def test_stale_cascade_token(self):
        self.add(*NOTE)
        review = self.p.withdrawal(1)
        self.add(*WALK, role="city")
        with self.assertRaises(ValueError):
            self.p.revoke(1, confirm=review["token"])
        self.assertEqual(len(self.p.status()["lessons"]), 2)
        with self.assertRaises(ValueError):
            self.p.rollback(confirm=self.p.withdrawal(2)["token"])

    def test_other_subjects_and_issuer_conflicts_cannot_authorize(self):
        self.add(*NOTE)
        docs = ["Projekt przysłała Alfa Druk.", "Reklamację przysłała Alfa Druk.",
                "Alfa Druk przysłała zamówienie.", "Referat przysłała Alfa Druk."]
        for separator in [", ", " i ", "\n", " – ", ". "]:
            for a in ("Dostawca materiałów: Firma Cicha", "Rachunek przysłała Delta",
                      "Fakturę wystawiła Drukarnia Śląska", "Autorem faktury jest Delta"):
                for b in ("Zamówienie od Alfa Druk.", "Reklamację przysłała Alfa Druk.",
                          "Płatnikiem tej faktury jest Alfa Druk.", "Zapłaci za to Alfa Druk."):
                    docs.append(a+separator+b)
        self.assertEqual({x["candidate"] for x in self.p.predict_many(docs)}, {"ASK"})
        self.assertEqual(self.p.predict("Alfa Druk przysłała fakturę.")["value"], "ALFA")
        with self.assertRaises(ValueError):
            self.p.correct(docs[0], "Alfa Druk", "ALFA")

    def test_paths_corruption_and_activation_receipt(self):
        self.add(*NOTE)
        duplicate = self.root / "Kopia"
        shutil.copytree(self.p.folder, duplicate)
        with self.assertRaises(ValueError):
            Project(duplicate)
        state = json.loads(self.p.path.read_bytes())["data"]
        state["line"][0]["receipt"] = "0"*64
        self.p.path.write_bytes(_serialize(state))
        with self.assertRaisesRegex(ValueError, "aktywacji"):
            self.p.predict(NOTE[0])
        self.p.path.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            Project(self.p.folder)

    def test_export_and_independent_weights(self):
        self.add(*WALK, role="city")
        self.add(*NOTE)
        dest = self.root / "weights"
        with self.assertRaises(ValueError):
            self.p.export(dest, confirm=True)
        self.p.export(dest, confirm=self.p.status()["revision"])
        self.assertTrue(Project(self.p.folder).verify(dest)["valid"])
        vocab = json.loads((dest/"vocab.json").read_text(encoding="utf-8"))
        self.assertNotIn(NOTE[0], (dest/"vocab.json").read_text(encoding="utf-8"))
        city, company = [r["code"] for r in vocab["phrases"]]
        programs = models(tuple((dest/f"decision.{ext}").read_bytes() for ext in ("safetensors", "onnx")))
        data = [[city, 6, 0, 1], [city, 1, 0, 1], [company, 1, 0, 1], [company, 5, 0, 1],
                [company, 6, 0, 1], [company, 1, 2, 1], [company, 1, 0, 2]]
        self.assertEqual(execute(programs, data, 1)[:, 0].tolist(), [3, 0, 1, 0, 0, 0, 0])
        (dest/"decision.onnx").write_bytes(b"untrusted")
        with self.assertRaises(ValueError):
            self.p.verify(dest)
        self.assertEqual(self.p.revoke(1, confirm=self.p.withdrawal(1)["token"])["external_copies"], [str(dest)])
        self.assertTrue((dest/"decision.safetensors").exists())
        self.assertFalse(self.p.status()["exports"][0]["current"])

    def test_cli_complete_consent_path(self):
        parser = argparse.ArgumentParser()
        register(parser.add_subparsers(dest="command", required=True))
        def invoke(action, *args):
            cli = parser.parse_args(["learn", action, str(self.root/"Wycieczki"), *args, "--json"])
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(command(cli), 0)
            return json.loads(output.getvalue())
        invoke("init")
        token = invoke("correct", *WALK, "--role", "city")["token"]
        i = str(invoke("grant", *WALK, "--role", "city", "--confirm", token)["id"])
        controls = self.root/"sprawdziany.jsonl"
        controls.write_text('{"text":"spacer w Warszawie","role":"city","expected":"ASK"}\n', encoding="utf-8")
        invoke("check", i, str(controls), "--confirm")
        review = invoke("compare", i)
        invoke("activate", i, "--confirm", review["token"])
        self.assertEqual(invoke("ask", WALK[0], "--role", "city")["value"], "Kraków")
        invoke("revoke", i, "--confirm")
        self.assertEqual(invoke("status")["generation"], 0)

    def test_published_lessons_with_simulated_owner_prompts(self):
        source = Path(__file__).resolve().parents[1] / "site/kurs-uczenie.json"
        course = json.loads(source.read_text(encoding="utf-8"))
        parser = argparse.ArgumentParser()
        register(parser.add_subparsers(dest="command", required=True))
        result, asked, verified = {}, [], False
        self.assertEqual(len({item["id"] for item in course}), len(course))
        for item in course:
            quiz = item["quiz"]
            self.assertEqual(len(quiz["options"]), 3)
            self.assertIn(quiz["correct"], range(3))
            for line in item["code"].splitlines():
                # Interpretujemy tylko argumenty podkomendy learn. Bez uruchamiania powłoki.
                if "(Read-Host" in line:
                    token = result["revision" if " export " in line else "token"]
                    line = re.sub(r"\$\(Read-Host '[^']+'\)", token, line)
                argv = shlex.split(line)
                self.assertEqual(argv[:2], ["aim", "learn"])
                args = parser.parse_args([*argv[1:], "--json"])
                self.assertEqual(args.folder, Path("KursAIM"))
                args.folder = self.root / "KursAIM"
                if hasattr(args, "destination"):
                    self.assertEqual(args.destination, Path("KursKopia"))
                    args.destination = self.root / "KursKopia"
                stream = io.StringIO()
                with redirect_stdout(stream):
                    self.assertEqual(command(args), 0)
                result = json.loads(stream.getvalue())
                if args.action == "ask":
                    asked.append(result["value"])
                elif args.action == "verify":
                    verified = result["valid"]
        self.assertEqual(asked, ["ASK", "ASK", "ASK", "ALFA", "ASK", "Kraków", "ASK", "ASK", "ALFA"])
        self.assertTrue(verified)
        self.assertEqual(result["generation"], 0)
