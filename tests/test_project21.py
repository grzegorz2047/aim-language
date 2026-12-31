"""Exercise the same public commands used in the course."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import aim
from aim_lang.assistant import core as legacy
from aim_lang.assistant import facts
from aim_lang.assistant.pack import pack
from aim_lang.assistant.project import contract, lesson, public, scenarios, step, trace

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demos" / "zwroty21"
DAY = "2027-01-11"
ASK = "Gdzie oddać grę po zamknięciu w filii Rynek?"
FORM = ("form", "książkę", "rzecz", "ksiazka")


class ProjectTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "zwroty.aim"
        for name in ("zwroty.aim", "lexicon.json", "sources.json", "instrukcje.json", "reguly.json", "rozmowy.json"):
            shutil.copyfile(DEMO / name, self.root / name)

    def cli(self, *args, code=0):
        out = io.StringIO()
        out.reconfigure = lambda **kwargs: None
        with patch.object(sys, "argv", ["aim", *map(str, args)]), redirect_stdout(out):
            with self.assertRaises(SystemExit) as ex:
                aim.main()
        self.assertEqual(ex.exception.code, code, out.getvalue()[:300])
        return out.getvalue()

    def save(self, *args):
        report = lesson(self.path, *args)
        self.assertFalse(report["saved"])
        self.assertTrue(lesson(self.path, *args, confirm=report["token"])["saved"])

    def test_check_build_models_and_explicit_contract(self):
        self.assertIn("Wagi ONNX", self.cli("check", self.path))
        self.cli("build", self.path)
        meta = json.loads(self.path.with_suffix(".plan.json").read_bytes())
        self.assertEqual(meta["contract"], contract(*public(self.path)))
        for ext, digest in zip((".safetensors", ".onnx"), meta["model_sha256"], strict=True):
            self.assertEqual(legacy.digest(self.path.with_suffix(ext).read_bytes()), digest)
        before = trace(step(self.path, {}, ASK, DAY))
        text = self.path.read_text("utf8").replace("wrzutnia, pracownik", "pracownik, wrzutnia")
        self.path.write_text(text, encoding="utf8")
        self.assertNotEqual(meta["contract"], contract(*public(self.path)))
        self.assertEqual(before, trace(step(self.path, {}, ASK, DAY)))

    def test_frozen_conversations(self):
        cases = self.root / "rozmowy.json"
        report = json.loads(self.cli("test", self.path, cases, "--json"))
        self.assertEqual((report["passed"], report["turns"]), (40, 122))
        data = json.loads(cases.read_bytes())
        data["conversations"][0]["turns"][1]["expect"]["claims"] = ["R4", "I3"]
        cases.write_bytes(legacy.encode(data))
        args = ("test", self.path, cases, "-k", "książkę", "--json")
        failure = json.loads(self.cli(*args, code=1))["errors"][0]
        self.assertEqual(failure["turn"], 2)
        self.assertEqual(failure["actual"]["claims"], ["R4", "I2"])
        self.assertEqual(failure["actual"]["explicit"], ["filia"])
        self.assertEqual(failure["actual"]["inherited"], ["pora", "rzecz"])
        with self.assertRaises(ValueError):
            scenarios(self.path, cases, "nieistniejąca")

    def test_confirmation_is_scoped_and_undoable(self):
        args = ("assistant", "form", self.path, "książkę", "--field", "rzecz", "--value", "ksiazka", "--json")
        token = json.loads(self.cli(*args))["token"]
        self.assertFalse(self.path.with_suffix(".lessons.json").exists())
        self.cli(*args, "--confirm", "NIE", code=1)
        self.cli(*args, "--confirm", token)
        q = "Gdzie oddać książkę po zamknięciu?"
        self.assertEqual(trace(step(self.path, {"fields":{"filia":"park"}}, q, DAY))["claims"], ["R7", "I6"])
        other = step(self.path, {}, "Czy mogę przedłużyć książkę?", DAY)
        self.assertEqual(other["reason"], "MISSING_GOAL")
        self.assertEqual(other["state"]["fields"], {"rzecz":"ksiazka"})
        self.assertEqual(step(self.path, {}, q, DAY, personal=False)["reason"], "CONFIRM_FORM")
        self.save("undo")
        self.cli(*args, "--confirm", token, code=1)
        self.assertEqual(step(self.path, {}, q, DAY)["reason"], "CONFIRM_FORM")

    def test_form_collision_never_decides_an_answer(self):
        self.save(*FORM)
        self.save("form", "książkę", "rzecz", "gra")
        q = ASK.replace("grę", "książkę")
        self.assertEqual(step(self.path, {}, q, DAY)["reason"], "AMBIGUOUS_FIELD")
        self.save("forget", "książkę")
        for bad in ("nie", "brata", "rynek", "jutro", "w", "książka", "/cel", "po zamknięciu"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lesson(self.path, "form", bad, "rzecz", "gra")

    def test_approval_and_control_are_separate_from_facts(self):
        self.save("goal", "dokąd zanieść", "", "gdzie")
        self.save("guard", "kara")
        self.assertEqual(step(self.path, {}, ASK+" kara", DAY)["reason"], "GUARD")
        self.assertEqual(step(self.path, {}, ASK.replace("Gdzie oddać", "Dokąd zanieść"), DAY)["decision"], "HIT")
        unknown = step(self.path, {}, "zanieść powieść", DAY, shadow=True)
        self.assertIn("student_sha256", unknown)
        self.assertFalse(unknown["steps"])
        self.path.write_text(self.path.read_text("utf8").replace("Zwroty", "Inny"), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "lekcje"):
            step(self.path, {}, ASK, DAY)

    def test_pack_requires_all_sources_but_no_private_data(self):
        self.save("goal", "tajny synonim", "", "gdzie")
        (self.root / "settings.json").write_bytes(b"SECRET42")
        target = self.root / "test.html"
        ids = ["reguly", "instrukcje"]
        self.assertEqual(pack(self.path, preview=True)["claims"], 14)
        for invalid in [[], ids[:1], ids+["inna"], ids+ids]:
            with self.assertRaises(ValueError):
                pack(self.path, target, invalid)
        self.assertFalse(target.exists())
        pack(self.path, target, ids, title="</script><img src=x>")
        data = target.read_text("utf8")
        for secret in ("tajny synonim", "SECRET42", "<img src=x>", str(self.root)):
            self.assertNotIn(secret, data)
        self.assertIn("WebAssembly.Instance", data)
        with self.assertRaises(FileExistsError):
            pack(self.path, target, ids)

    def test_guided_teaching_requires_positive_consent(self):
        for consent in ("", "TAK"):
            with patch("builtins.input", side_effect=["/naucz książeczkę", "2", "1", consent, "/koniec"]):
                self.cli("assistant", "chat", self.path)
            self.assertEqual(len(lesson(self.path, "history")["lessons"]), int(bool(consent)))
        result = step(self.path, {}, ASK.replace("grę", "książeczkę"), DAY)
        self.assertEqual(trace(result)["claims"], ["R3", "I3"])
        self.save("goal", "gdzie oddać w bibliotece", "", "gdzie")
        self.save("guard", "zwrot z opóźnieniem")
        self.assertEqual(step(self.path, {}, "zwrot z opóźnieniem", DAY)["reason"], "GUARD")

    def test_pinned_publication_stale_sources_and_lexicon_warnings(self):
        target = self.root / "page.html"
        ids = ["instrukcje", "reguly"]
        before = pack(self.path, preview=True)
        file = self.root / "lexicon.json"
        data = json.loads(file.read_bytes())
        data["forms"]["rzecz"]["gra"].append("dla dziecka")
        file.write_bytes(legacy.encode(data))
        self.assertIn("PERSON_CHANGE", self.cli("check", self.path))
        with self.assertRaisesRegex(ValueError, "preview"):
            pack(self.path, target, ids, confirm=before["token"])
        self.assertFalse(target.exists())
        report = pack(self.path, preview=True)
        pack(self.path, target, ids, confirm=report["token"])
        manifest = self.root / "sources.json"
        facts_data = json.loads(manifest.read_bytes())
        facts_data["sources"][0]["expires"] = "2025-01-02"
        manifest.write_bytes(legacy.encode(facts_data))
        self.assertEqual(pack(self.path, preview=True)["stale"], ["reguly"])
        with self.assertRaisesRegex(ValueError, "nieaktualne"):
            pack(self.path, self.root / "old.html", ids)

    def test_legacy_migration_cli_and_private_questions(self):
        src, dest = self.root / "v20", self.root / "v21"
        legacy.initialize(src)
        args = ("assistant", "migrate", src, "--output", dest, "--json")
        preview = json.loads(self.cli(*args))
        self.assertFalse(dest.exists())
        self.cli(*args, "--confirm", preview["token"])
        path = dest / "assistant.aim"
        q = "Gdzie jest pracownia?"
        args = ("assistant", "ask", path, q, "--scope", "B", "--day", DAY, "--json")
        self.assertEqual(json.loads(self.cli(*args))["value"], "Sala 7")
        ids = [row["source_id"] for row in facts.validate(path)["review"]["sources"]]
        pack(path, include=ids)
        self.assertNotIn(q, path.with_suffix(".html").read_text("utf8"))
        self.assertEqual(step(path, {}, q, DAY, personal=False)["decision"], "ASK")
        self.assertTrue((src / "assistant.json").is_file())


if __name__ == "__main__":
    unittest.main()
