"""21.2 · Słowo, cel i wersja dokumentu mają niezależne skutki."""
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

from aim_lang.assistant.facts import add_source, resolve, validate
from aim_lang.assistant.project import lesson, step
from aim_lang.assistant.sources_model import policy_pair


EXAMPLE = Path(__file__).resolve().parents[1] / "demos" / "zwroty21"
DAY = "2027-01-15"
NEW = "Filia Rynek. Wrzutnia działa przy bramie ogrodu."
FORM = ("form", "książkę", "rzecz", "ksiazka")
GOAL = ("goal", "dokąd zanieść", "", "gdzie")


class RefreshTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.folder = root / "zwroty"
        self.folder.mkdir()
        for name in ("zwroty.aim", "sources.json", "lexicon.json", "reguly.json", "instrukcje.json"):
            copyfile(EXAMPLE / name, self.folder / name)
        self.program = self.folder / "zwroty.aim"
        self.manifest = self.folder / "sources.json"
        self.candidate = root / "styczen.json"
        self.old = (self.folder / "instrukcje.json").read_bytes()
        docs = json.loads(self.old)
        self.original = next(r for r in docs if r["id"] == "I3")["value"]
        next(r for r in docs if r["id"] == "I3").update(value=NEW, start=DAY)
        self.candidate.write_bytes(json.dumps(docs, ensure_ascii=False).encode())

    def ask(self, phrase="Gdzie oddać książkę po zamknięciu?"):
        state = dict(day=DAY, fields=dict(filia="rynek"))
        return step(self.program, state, phrase, date.today().isoformat())

    def lookup(self, day=DAY):
        return resolve(self.program, "gdzie", dict(filia="rynek", rzecz="ksiazka", pora="po_zamknieciu"),
                       day=day, today=date.today().isoformat())

    def update(self, token=None):
        return add_source(self.program, "instrukcje", self.candidate, rank=5, days=7, confirm=token)

    def teach(self, *args):
        before = self.manifest.read_bytes()
        preview = lesson(self.program, *args)
        self.assertFalse(preview["saved"])
        self.assertTrue(lesson(self.program, *args, confirm=preview["token"])["saved"])
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_change_fact_undo_form_and_recheck(self):
        original_weights = policy_pair()
        self.assertEqual(self.ask()["reason"], "CONFIRM_FORM")
        self.teach(*FORM)
        self.assertEqual(self.ask()["value"], self.original)
        before = self.program.with_suffix(".lessons.json").read_bytes()
        proposal = self.update()
        self.assertFalse(proposal["saved"])
        self.assertEqual([r["id"] for r in proposal["changes"]], ["I3"])
        self.assertEqual(proposal["changes"][0]["after"]["start"], DAY)
        self.assertEqual(self.lookup()["value"], self.original)
        result = self.update(proposal["token"])
        self.assertTrue(result["saved"])
        self.assertTrue(validate(self.program)["ready"])
        self.assertEqual(self.program.with_suffix(".lessons.json").read_bytes(), before)
        self.assertEqual((self.folder / "instrukcje.json").read_bytes(), self.old)
        self.assertEqual(self.ask()["value"], NEW)
        self.assertEqual(self.lookup("2027-01-14")["reason"], "NO_CLAIM")
        self.assertEqual(self.lookup()["steps"][-1]["evidence"][0]["source_sha256"],
                         sha256(self.candidate.read_bytes()).hexdigest())
        self.teach("undo")
        self.assertEqual(self.ask()["reason"], "CONFIRM_FORM")
        self.assertEqual(self.lookup()["value"], NEW)
        self.assertEqual(lesson(self.program, "history")["lessons"], [])
        self.assertEqual(policy_pair(), original_weights)

    def test_goal_and_form_can_be_forgotten_separately(self):
        self.teach(*FORM)
        self.teach(*GOAL)
        phrase = "Dokąd zanieść książkę po zamknięciu?"
        self.assertEqual(self.ask(phrase)["value"], self.original)
        self.update(self.update()["token"])
        self.assertEqual(self.ask(phrase)["value"], NEW)
        self.teach("forget", "dokąd zanieść")
        self.assertNotEqual(self.ask(phrase)["decision"], "HIT")
        self.assertEqual(self.ask()["value"], NEW)
        self.teach("forget", "książkę")
        self.assertEqual(self.ask()["reason"], "CONFIRM_FORM")
        self.assertEqual(self.lookup()["value"], NEW)

    def test_stale_preview_and_invalid_keys_do_not_change_manifest(self):
        current = self.manifest.read_bytes()
        preview = self.update()
        self.candidate.write_bytes(self.candidate.read_bytes() + b"\n")
        with self.assertRaises(ValueError):
            self.update(preview["token"])
        self.candidate.write_bytes(self.candidate.read_bytes().replace(b'"wrzutnia"', b'"inna"'))
        with self.assertRaises(ValueError):
            self.update()
        self.assertEqual(self.manifest.read_bytes(), current)
        self.assertEqual(self.lookup()["value"], self.original)


if __name__ == "__main__":
    unittest.main()
