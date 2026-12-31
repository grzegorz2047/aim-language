"""AIM 20.0. Recovery of a project and corrections to learned routes."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.assistant import core as assistant


class UpdateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "kurs"
        assistant.initialize(self.root)
        self.memory = self.root / assistant.MEMORY
        self.settings = self.root / assistant.SETTINGS
        self.manifest = self.root / assistant.MANIFEST

    def commit(self, mode, **kwargs):
        preview = assistant.Project(self.root).update(mode, **kwargs)
        return assistant.Project(self.root).update(mode, confirm=preview["confirm"], **kwargs)

    def test_all_scopes_and_routes_are_selectable(self):
        self.memory.unlink()
        cfg = json.loads(self.settings.read_bytes())
        cfg["routes"]["parking"] = dict(label="Parking", intent="sala", subject="parking")
        cfg["scopes"].extend(["C", "D"])
        self.settings.write_bytes(assistant.encode(cfg))
        self.assertEqual(assistant.start(self.root)["warnings"], [])
        p = assistant.Project(self.root)
        self.assertEqual(p.ask("Gdzie zaparkuję?")["options"], ["A", "B", "C", "D"])
        self.assertCountEqual(p.ask("Gdzie zaparkuję?", "B")["options"], cfg["routes"])

    def test_only_a_label_may_change_in_the_mapping(self):
        self.commit("learn", texts=["Gdzie warsztaty?"], scope="B", intent="sala")
        before = self.memory.read_bytes()
        cfg = json.loads(self.settings.read_bytes())
        cfg["routes"]["sala"]["label"] = "Pracownia"
        self.settings.write_bytes(assistant.encode(cfg))
        p = assistant.Project(self.root)
        self.assertEqual(p.ask("Gdzie warsztaty?", "B")["value"], "Sala 7")
        cfg["routes"]["sala"]["subject"] = "parking"
        self.settings.write_bytes(assistant.encode(cfg))
        with self.assertRaisesRegex(ValueError, "bez memory.aimzip.*lekcje"):
            assistant.Project(self.root)
        self.assertEqual(self.memory.read_bytes(), before)

    def test_old_route_may_require_a_condition_when_corrected(self):
        price = self.root / "cennik.json"
        rows = [dict(row, id=row["id"] + key, condition=key, value=value)
                for row in json.loads(price.read_bytes())
                for key, value in [("student", "30.00"), ("zwykly", "49.50")]]
        price.write_bytes(assistant.encode(rows))
        manifest = json.loads(self.manifest.read_bytes())
        manifest["sources"][1]["sha256"] = assistant.digest(price.read_bytes())
        self.manifest.write_bytes(assistant.encode(manifest))
        params = dict(scope="A", texts=["Gdzie warsztaty?"])
        self.commit("learn", **params, intent="koszt", condition="student")
        change = self.commit("learn", **params, intent="sala", replace=True)
        self.assertEqual(change["previous"]["decision"], "CLARIFY")
        self.assertEqual(change["answer"]["value"], "Sala 12")

    def test_undo_works_with_invalid_documents(self):
        self.commit("learn", scope="B", texts=["Jaka pracownia?"], intent="sala")
        self.manifest.write_text("{", encoding="utf-8")
        result = self.commit("undo")
        self.assertEqual(result["current_source"]["reason"], "SOURCE_ERROR")
        self.assertTrue(result["current_source"]["message"])
        self.assertFalse(assistant.Project(self.root).history()["batches"])

    def test_atomic_retry_only_for_winerror_five(self):
        original = assistant.os.replace
        failed = PermissionError("Odczyt w toku")
        failed.winerror = 5
        target = self.root / "wynik.json"
        attempts = 0

        def busy_then_ok(before, after):
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                raise failed
            original(before, after)

        with patch.object(assistant.os, "replace", side_effect=busy_then_ok):
            assistant.atomic(target, b"nowy")
        self.assertEqual(attempts, 3)
        for error, expected in ((OSError("brak miejsca"), 1), (failed, 7)):
            with patch.object(assistant.os, "replace", side_effect=error) as replace, \
                    patch.object(assistant.time, "sleep"), self.assertRaises(OSError):
                assistant.atomic(target, b"inna wersja")
            self.assertEqual(replace.call_count, expected)
        self.assertEqual(target.read_bytes(), b"nowy")
        self.assertFalse(list(self.root.glob(".aim-tmp-*.part")))

    def test_start_rejects_bad_day_before_creating_memory(self):
        self.memory.unlink()
        cfg = json.loads(self.settings.read_bytes())
        cfg["day"] = "2027-02-29"
        self.settings.write_bytes(assistant.encode(cfg))
        with self.assertRaises(ValueError):
            assistant.start(self.root)
        self.assertFalse(self.memory.exists())

    def test_start_warns_about_changed_and_unconfirmed_sources(self):
        self.memory.unlink()
        manifest = json.loads(self.manifest.read_bytes())
        source = self.root / "oddzielny.txt"
        source.write_bytes(b"Tekst do sprawdzenia.")
        manifest["sources"].append(dict(
            manifest["sources"][1], path=source.name, id="tekst",
            sha256=assistant.digest(source.read_bytes())))
        self.manifest.write_bytes(assistant.encode(manifest))
        (self.root/"cennik.json").write_bytes(b"[]")
        result = assistant.start(self.root)
        self.assertCountEqual(result["warnings"], ["cennik: CHANGED_SOURCE", "tekst: UNCONFIRMED_CLAIM"])

    def test_start_warns_outside_the_document_review_period(self):
        self.memory.unlink()
        manifest = json.loads(self.manifest.read_bytes())
        manifest["sources"][0].update(checked="2000-01-01", expires="2001-01-01")
        manifest["sources"][1].update(checked="2099-01-01", expires="2099-12-31")
        self.manifest.write_bytes(assistant.encode(manifest))
        self.assertCountEqual(assistant.start(self.root)["warnings"],
                              ["plan: STALE_SOURCE", "cennik: STALE_SOURCE"])

    def test_preview_binding_migrates_on_approved_write_only(self):
        self.commit("learn", scope="B", texts=["Gdzie warsztaty?"], intent="sala")
        prev = assistant.Project(self.root)
        prev.binding = assistant.digest(assistant.encode({
            k: prev.config[k] for k in ("routes", "lessons", "scopes", "guards")}))
        prev.save(prev.state)
        original = self.memory.read_bytes()
        current = assistant.Project(self.root)
        self.assertNotEqual(current.binding, prev.binding)
        self.assertEqual(current.ask("Gdzie warsztaty?", "B")["value"], "Sala 7")
        self.assertEqual(original, self.memory.read_bytes())
        self.commit("note", scope="B", texts=["Czy jest szatnia?"])
        self.assertEqual(assistant.Project(self.root).state["binding"], current.binding)

    def test_full_history_blocks_the_preview(self):
        self.commit("learn", scope="B", texts=["Gdzie warsztaty?"], intent="sala")
        p = assistant.Project(self.root)
        batch = p.state["batches"][0]
        state = dict(p.state, revision=256, batches=[dict(batch, revision=i+1) for i in range(256)])
        p.save(state)
        with self.assertRaisesRegex(ValueError, "Historia pełna"):
            p.update("learn", scope="B", texts=["Gdzie spotkanie?"], intent="sala")
        self.assertFalse(p.update("undo")["saved"])
