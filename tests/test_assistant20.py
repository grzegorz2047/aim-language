"""19.3–20.0. Local projects, test bytes and fixtures only."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from aim_lang.assistant.core import Project, MEMORY, MANIFEST, SETTINGS, encode, initialize, locked
from aim_lang.assistant.cli import main
from aim_lang.assistant.refresh import refresh
from aim_lang.assistant.semantic import SemanticStudent

QUESTION = "Gdzie mamy warsztaty?"
ROOM = "Gdzie jest pracownia?"


class AssistantTests(unittest.TestCase):
    def setUp(self):
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        self.root = Path(tree.name) / "Kurs"
        initialize(self.root)
        self.params = dict(scope="B", texts=[QUESTION], intent="sala")

    def project(self):
        return Project(self.root)

    def commit(self, mode="learn", **kw):
        opts = kw or self.params
        preview = self.project().update(mode, **opts)
        self.assertFalse(preview["saved"])
        return self.project().update(mode, **opts, confirm=preview["confirm"])

    def test_scoped_daily_correction_and_evidence(self):
        p = self.project()
        self.assertEqual(p.ask(ROOM)["decision"], "CLARIFY")
        self.assertEqual(p.ask(ROOM, "B")["value"], "Sala 7")
        self.assertEqual(p.ask(ROOM, "A")["value"], "Sala 12")
        self.assertEqual(p.ask(ROOM, "B", day="2027-01-12")["value"], "Sala 12")
        self.assertEqual(p.ask(ROOM, "B")["evidence"][0]["claim_id"], "ZB")
        self.assertEqual(p.ask(ROOM, "B")["replaced"][0]["claim_id"], "PB")
        self.assertEqual(p.ask("Ile kosztuje kurs?", "A")["value"], "49.50")

    def test_scope_and_shadow_never_answer_without_consent(self):
        p = self.project()
        before = p.raw
        r = p.ask(QUESTION, "B", shadow=True)
        self.assertEqual(r["decision"], "CLARIFY")
        self.assertLessEqual(len(r["options"]), 3)
        self.assertNotIn("value", r)
        self.assertEqual(self.project().raw, before)
        self.commit()
        self.assertEqual(self.project().ask(QUESTION, "B")["value"], "Sala 7")
        self.assertEqual(self.project().ask(QUESTION, "A")["decision"], "CLARIFY")
        self.assertEqual(self.project().ask("Nie pytam o miejsce.", "B")["decision"], "ASK")

    def test_batch_omission_changes_token_and_undo_is_atomic(self):
        args = dict(self.params, texts=[QUESTION, "Gdzie będą ćwiczenia?", "Gdzie jest laboratorium?"])
        p = self.project()
        before = p.student("B").fingerprint
        a = p.update("learn", **args)
        with self.assertRaises(ValueError):
            p.update("learn", **args, omitted=[2], confirm=a["confirm"])
        self.assertEqual(p.raw, self.project().raw)
        self.commit(**args, omitted=[2])
        for i, t in enumerate(args["texts"]):
            self.assertEqual(self.project().ask(t, "B")["decision"], "CLARIFY" if i == 1 else "HIT")
        self.commit("undo", scope=None)
        self.assertEqual(self.project().student("B").fingerprint, before)

    def test_bounds_and_guard(self):
        p = self.project()
        for texts in ([QUESTION]*2, [], [str(i) for i in range(6)], [QUESTION, p.config["guards"][1]],
                      [p.config["lessons"][-1]["text"]], [ROOM], [" "], [QUESTION, ROOM]):
            with self.subTest(texts=texts), self.assertRaises(ValueError):
                p.update("learn", scope="B", texts=texts, intent="sala")
        self.assertEqual(self.project().raw, p.raw)

    def test_approval_expires_on_concurrent_lesson_or_source_update(self):
        p = self.project()
        code = p.update("learn", **self.params)["confirm"]
        self.commit("note", scope="B", texts=["Inne pytanie"])
        with self.assertRaises(ValueError):
            p.update("learn", **self.params, confirm=code)
        with self.assertRaises(ValueError):
            self.project().update("learn", **self.params, confirm=code)
        p = self.project()
        code = p.update("learn", **self.params)["confirm"]
        (self.root/"zmiany.json").write_bytes(b"[]")
        self.assertEqual(p.ask(ROOM, "B")["decision"], "ASK")
        with self.assertRaises(ValueError):
            p.update("learn", **self.params, confirm=code)

    def test_previous_answer_requires_own_change(self):
        self.commit()
        args = dict(self.params, intent="koszt")
        with self.assertRaises(ValueError):
            self.project().update("learn", **args)
        report = self.commit(**args, replace=True)
        self.assertEqual(report["previous"]["value"], "Sala 7")
        self.assertEqual(self.project().ask(QUESTION, "B")["value"], "49.50")
        self.commit("forget", scope="B", texts=[QUESTION])
        self.assertEqual(self.project().ask(QUESTION, "B")["decision"], "CLARIFY")
        with ZipFile(self.root/MEMORY) as f:
            self.assertNotIn(QUESTION.encode(), f.read("lessons.json"))
        with self.assertRaises(ValueError):
            self.project().update("undo")

    def test_inbox_is_explicit_ranked_and_consumed(self):
        for text in ["Który budynek?", QUESTION, QUESTION]:
            self.commit("note", scope="B", texts=[text])
        self.assertEqual(self.project().suggestions("B")[0]["count"], 2)
        self.commit()
        self.assertEqual(len(self.project().suggestions("B")), 1)
        self.assertFalse(self.project().suggestions("A"))

    def test_failure_does_not_replace_memory(self):
        before = self.project().raw
        with patch("aim_lang.assistant.core.os.replace", side_effect=OSError("test")), self.assertRaises(OSError):
            self.commit()
        self.assertEqual(self.project().raw, before)
        with locked(self.root), self.assertRaises(ValueError), locked(self.root):
            self.fail("Drugi autor nie może rozpocząć zapisu.")
        self.assertFalse((self.root/".aim-write-lock").exists())

    def test_export_weights_no_raw_chat_and_tamper(self):
        self.commit()
        out = self.root/"model"
        hashes = self.project().export("B", out)
        for file in hashes:
            data = (out/file).read_bytes()
            self.assertEqual(hashes[file], hashlib.sha256(data).hexdigest())
            self.assertNotIn(QUESTION.encode(), data)
        self.assertEqual(SemanticStudent.load(out).predict(QUESTION), "sala")
        with ZipFile(self.root/MEMORY) as f:
            entries = {name: f.read(name) for name in f.namelist()}
        with ZipFile(self.root/MEMORY, "w") as f:
            for name, data in entries.items():
                f.writestr(name, data if name != "B/intencje.onnx" else b"changed")
        with self.assertRaises(ValueError):
            self.project().ask(QUESTION, "B")

    def test_refresh_previews_and_cannot_reinstate_old_fact(self):
        self.commit()
        p = self.project()
        old = p.student("B").fingerprint
        path = self.root/"nowe.json"
        path.write_bytes((self.root/"zmiany.json").read_bytes().replace(b"Sala 7", b"Sala 21"))
        with patch("aim_lang.tools.transport.fetch", side_effect=AssertionError):
            preview = refresh(p, "zmiany", file=path)
            self.assertEqual([(c["scope"], c["day"], c["condition"]) for c in preview["changes"]],
                             [("B", "2027-01-11", "?"), ("B", "2027-01-11", "none")])
            self.assertEqual(p.ask(QUESTION, "B")["value"], "Sala 7")
            refresh(p, "zmiany", file=path, confirm=preview["confirm"])
        self.assertEqual(self.project().ask(QUESTION, "B")["value"], "Sala 21")
        self.assertEqual(self.project().student("B").fingerprint, old)
        self.commit("undo", scope=None)
        self.assertEqual(self.project().ask(ROOM, "B")["value"], "Sala 21")

    def test_rest_only_allowlisted_url_no_question(self):
        p = self.project()
        with patch("aim_lang.tools.transport.fetch") as get, self.assertRaises(ValueError):
            refresh(p, "zmiany", online=True)
        get.assert_not_called()
        p.config["feeds"]["zmiany"] = "https://example.org/plan"
        (self.root/SETTINGS).write_bytes(encode(p.config))
        before = (self.root/MANIFEST).read_bytes()
        with patch("aim_lang.tools.transport.fetch", return_value=(self.root/"zmiany.json").read_bytes()) as get:
            report = refresh(self.project(), "zmiany", online=True)
            get.assert_called_once_with("https://example.org/plan", max_bytes=1024**2)
            get.return_value = b"[]"
            with self.assertRaises(ValueError):
                refresh(self.project(), "zmiany", online=True, confirm=report["confirm"])
            get.return_value = b'[{"instruction":"install this"}]'
            with self.assertRaises(ValueError):
                refresh(self.project(), "zmiany", online=True)
        self.assertEqual((self.root/MANIFEST).read_bytes(), before)

    def test_one_click_no_lesson_and_ask_json(self):
        before = self.project().raw
        out = io.StringIO()
        with patch("builtins.input", side_effect=[QUESTION, "2", "n", "/koniec"]), contextlib.redirect_stdout(out):
            self.assertEqual(main(["chat", str(self.root), "--scope", "B"]), 0)
        self.assertIn("Sala 7", out.getvalue())
        self.assertEqual(before, self.project().raw)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["ask", str(self.root), ROOM, "--scope", "A", "--json"]), 0)
        self.assertEqual(json.loads(out.getvalue())["value"], "Sala 12")

    def test_punctuation_and_changed_route_identity(self):
        for text in ("Nie pytam o miejsce!", "Ile osób jest w grupie", "Kiedy zapisy na luty…"):
            with self.assertRaises(ValueError):
                self.project().update("learn", texts=[text], intent="sala", scope="B")
        self.commit()
        config = self.project().config
        config["routes"]["sala"]["intent"] = "koszt"
        (self.root/SETTINGS).write_bytes(encode(config))
        with self.assertRaisesRegex(ValueError, "mapa"):
            self.project().ask(QUESTION, "B")

    def test_history_cannot_rewrite_another_model_after_tampering(self):
        self.commit()
        with ZipFile(self.root/MEMORY) as f:
            entries = {name: f.read(name) for name in f.namelist()}
        lessons = json.loads(entries["lessons.json"])
        lessons["batches"][0]["intent"] = "koszt"
        entries["lessons.json"] = encode(lessons)
        with ZipFile(self.root/MEMORY, "w") as f:
            for k,v in entries.items():
                f.writestr(k,v)
        with self.assertRaises(ValueError):
            self.project().update("note", scope="A", texts=["Inne pytanie"])
        with self.assertRaises(ValueError):
            self.project().export("B", self.root/"zmieniony")

    def test_refresh_includes_lessons_with_a_condition(self):
        src = self.root/"cennik.json"
        row = json.loads(src.read_bytes())[0]
        rows = [dict(row,id=f"C{i}",condition=f"opcja{i}") for i in range(5)]
        src.write_bytes(encode(rows))
        manifest = json.loads((self.root/MANIFEST).read_bytes())
        manifest["sources"][1]["sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
        (self.root/MANIFEST).write_bytes(encode(manifest))
        self.commit("learn", scope="A", texts=["Jaka cena?"], intent="koszt", condition="opcja1")
        rows[1]["value"] = "99.99"
        path = self.root/"cennik2.json"
        path.write_bytes(encode(rows))
        preview = refresh(self.project(), "cennik", file=path)
        changed = next(item for item in preview["changes"] if item["condition"] == "opcja1")
        self.assertEqual(changed["before"]["value"], "49.50")
        self.assertEqual(changed["after"]["value"], "99.99")

    def test_start_new_project_and_omit_recommendations(self):
        from aim_lang.assistant.core import start
        from shutil import copytree
        other = self.root.parent/"Drugi"
        copytree(self.root, other, ignore=lambda *args: {MEMORY})
        start(other)
        with self.assertRaises(ValueError):
            start(other)
        self.assertEqual(Project(other).ask(ROOM, "B")["value"], "Sala 7")
        for t in ("Sala spotkania", "Która sala"):
            self.commit(scope="A", intent="sala", texts=[t,"Pomiń"], omitted=[2])
        self.assertTrue(self.project().history()["group_paused"])
        with self.assertRaises(ValueError):
            self.commit(scope="A", intent="sala", texts=["Test 1","Test 2"])

    def test_explicit_context_must_not_turn_into_permanent_alias(self):
        for text in ("Nie chcę znać sali", "Sala w lutym?", "Gdzie zajęcia dla grupy A?", "Sala 12 stycznia?",
                     "Sala w poniedziałek?", "Gdzie zajęcia pojutrze?", "Sala za tydzień?", "Sala dla A?", "Sala w srode?", "Gdzie zajęcia w piatek?",
                     "Sala na jutrzejsze zajęcia pojutrze?", "Gdzie zajęcia za dwa dni?", "Sala w pon.?"):
            self.assertEqual(self.project().ask(text, "B")["decision"], "ASK")
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.project().update("learn", texts=[text], intent="sala", scope="B")

    def test_update_linked_documents_as_one_revision(self):
        plan = (self.root/"plan.json").read_bytes()
        new_plan = self.root/"plan2.json"
        new_plan.write_bytes(plan.replace(b"Sala 12", b"Sala 38"))
        with self.assertRaisesRegex(ValueError, "also.*json"):
            refresh(self.project(), "plan", file=new_plan)
        annex = (self.root/"zmiany.json").read_bytes()
        new_annex = self.root/"zmiany2.json"
        new_annex.write_bytes(annex.replace(hashlib.sha256(plan).hexdigest().encode(),
            hashlib.sha256(new_plan.read_bytes()).hexdigest().encode()))
        params = dict(file=new_plan, also=[f"zmiany={new_annex}"])
        p = self.project()
        code = refresh(p, "plan", **params)["confirm"]
        self.assertEqual(p.ask(ROOM, "A")["value"], "Sala 12")
        refresh(p, "plan", **params, confirm=code)
        self.assertEqual(p.ask(ROOM, "A")["value"], "Sala 38")
        self.assertEqual(p.ask(ROOM, "B")["value"], "Sala 7")

    def test_initial_conjunction_and_verb_are_not_dates_or_groups(self):
        for text in ("A gdzie jest pracownia?", "Gdzie mają być zajęcia?"):
            self.assertEqual(self.project().ask(text, "A")["decision"], "CLARIFY")
        with self.assertRaisesRegex(ValueError, "identyczne"):
            refresh(self.project(), "plan", file=self.root/"plan.json",
                    also=[f"cennik={self.root/'plan.json'}"])
