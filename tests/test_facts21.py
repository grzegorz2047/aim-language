"""20.1–20.2. Declaration checks, two reads of one revision and guarded migration."""
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.assistant import facts
from aim_lang.assistant.core import initialize, Project
from aim_lang.assistant import sources as source_api

DEMO = Path(__file__).resolve().parents[1] / "demos" / "dojazd21"
DAY = "2027-01-12"
SAMPLE = """assistant Zwroty {
    scope filia: [rynek, park]
    field rzecz: [ksiazka, gra]
    field pora: [w_godzinach, po_zamknieciu]
    field kanal_zwrotu: [wrzutnia, pracownik]
    goal kanal: kanal_zwrotu "Sposób zwrotu" = fact("zwrot", rzecz)
    goal gdzie: text "Gdzie oddać" = fact("instrukcja", kanal, pora)
}
"""


def write(path, data):
    raw = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_text("utf8"))


def files(root):
    return {f.relative_to(root): f.read_bytes() for f in root.rglob("*") if f.is_file()}


class ParserTests(unittest.TestCase):
    def test_tutorial_examples_match_live_projects(self):
        guide = (DEMO.parents[1] / "docs/fakty-21.md").read_text("utf8")
        examples = re.findall(r"```aim-assistant\n(.+?)```", guide, re.S)
        self.assertEqual(len(examples), 2)
        for example, file in zip(examples, [DEMO / "dojazd.aim", DEMO.parent / "zwroty21/zwroty.aim"]):
            live = file.read_text("utf8")
            self.assertEqual(facts.parse(example), facts.parse(live[live.index("assistant "):]))
        [snippet] = re.findall(r"```json\n(.+?)```", guide, re.S)
        manifest = read(DEMO.parent / "zwroty21/sources.json")
        self.assertEqual(json.loads(snippet)["conditions"], manifest["conditions"])

    def test_closed_plan_and_transitive_needs(self):
        plan = facts.parse(SAMPLE)
        self.assertEqual(plan["scope"], "filia")
        self.assertEqual(plan["fields"]["kanal_zwrotu"], ["wrzutnia", "pracownik"])
        self.assertEqual(plan["goals"]["kanal"]["needs"], ["filia", "rzecz"])
        self.assertEqual(plan["goals"]["gdzie"], {
            "line": 7, "type": "text", "label": "Gdzie oddać", "intent": "instrukcja",
            "subject": "kanal", "subject_kind": "goal", "condition": "pora",
            "needs": ["filia", "rzecz", "pora"]})
        both = facts.parse(SAMPLE.replace('"zwrot", rzecz)', '"zwrot", rzecz, pora)'))
        self.assertEqual(both["goals"]["gdzie"]["needs"], ["filia", "rzecz", "pora"])

    def test_line_errors(self):
        for old, new, line in (
            ("field rzecz", "field filia", 3),
            ("field rzecz", "scope rzecz", 3),
            ("rynek, park", "rynek, RYNEK", 2),
            ("kanal_zwrotu \"", "liczba \"", 6),
            (", rzecz)", ", nieznane)", 6),
            (", rzecz)", ", gdzie)", 6),
            (", rzecz)", ", kanal)", 6),
            (", kanal, pora)", ", kanal, samotny)", 7),
            (", kanal, pora)", ", kanal, kanal)", 7),
            ("kanal_zwrotu \"", "text \"", 7),
            ("goal gdzie", "goal kanal", 7),
            ("scope filia", "scope constructor", 2),
            ("field rzecz", "field day", 3),
            ("rynek, park", "", 2),
            ("rynek, park", "foo/bar", 2),
            ("\"Sposób zwrotu\"", "\"\"", 6),
            ("= fact(", "= fetch(", 6),
            ("}", 'goal dalej: text "Dalej" = fact("nowy", gdzie)\n}', 8),
            ("}", "} import", 8),
        ):
            with self.subTest(old=old, new=new), self.assertRaisesRegex(ValueError, f"wiersz {line}"):
                facts.parse(SAMPLE.replace(old, new))
        with self.assertRaises(ValueError):
            facts.parse("assistant P {}")
        with self.assertRaises(ValueError):
            facts.parse("# sam komentarz")

    def test_literal_is_not_a_variable(self):
        source = SAMPLE.replace('"zwrot", rzecz', '"zwrot", "rzecz"').replace("Gdzie oddać", "Gdzie #1")
        goal = facts.parse("\ufeff" + source.replace("\n", "\r\n"))["goals"]["kanal"]
        self.assertEqual(goal["subject_kind"], "literal")
        self.assertEqual(goal["needs"], ["filia"])


class ProjectTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root / "plan"
        self.path = self.directory / "dojazd.aim"
        self.manifest = self.path.with_name("sources.json")
        shutil.copytree(DEMO, self.directory)

    def route(self, group="B", day=DAY, **fields):
        return facts.resolve(self.path, "przystanek", dict(grupa=group, **fields), day=day, today=DAY)

    def mutate(self, name, fn):
        path = self.directory / name
        before = path.read_text("utf8")
        after = fn(before)
        self.assertNotEqual(before, after)
        sha = write(path, after.encode("utf8"))
        manifest = read(self.manifest)
        spec = next(s for s in manifest["sources"] if s["path"] == name)
        spec["sha256"] = sha
        write(self.manifest, manifest)

    def test_complete_plan_and_both_quotes(self):
        self.assertTrue(facts.validate(self.path)["ready"])
        for group, day, value, claims in (("A", DAY, "Ratusz", ["A12", "SA12"]),
                                          ("B", DAY, "Stawowa", ["B7", "SB7"]),
                                          ("B", "2027-01-13", "Ratusz", ["B12", "SB12"])):
            result = self.route(group, day)
            self.assertEqual((result["decision"], result["value"], result["unit"]), ("HIT", value, "text"))
            self.assertEqual([s["goal"] for s in result["steps"]], ["sala", "przystanek"])
            self.assertEqual([s["evidence"][0]["claim_id"] for s in result["steps"]], claims)
            for s in result["steps"]:
                self.assertEqual(s["query"]["day"], day)
                self.assertEqual(s["query"]["scope"], group)
                self.assertTrue(s["evidence"][0]["checked"])
                self.assertTrue(s["coverage"][0]["expires"])
        self.assertEqual(self.route(numer_sali="12")["value"], "Stawowa")
        self.assertEqual(self.route()["steps"][0]["replaced"][0]["claim_id"], "B12")

    def test_missing_or_unrecognized_value_does_not_read_source(self):
        with patch.object(source_api, "query", side_effect=AssertionError):
            for value in (None, "", "C", "a"):
                out = self.route(value)
                self.assertEqual((out["decision"], out["missing_field"]), ("CLARIFY", "grupa"))
                self.assertEqual(out["options"], ["A", "B"])
                self.assertEqual(out["steps"], [])
            self.assertEqual(self.route(day=None)["missing_field"], "day")
            with self.assertRaises(ValueError):
                self.route(foo="C")
            with self.assertRaises(ValueError):
                self.route(day="2027-02-29")

    def test_no_second_step_after_first_conflict(self):
        self.mutate("zmiana.csv", lambda t: t + "X,B,sala,ceramika,*,2027-01-12,2027-01-12,12,text,\n")
        out = self.route()
        self.assertEqual(out["decision"], "CONFLICT")
        self.assertEqual(len(out["steps"]), 1)
        self.assertEqual([r["claim_id"] for r in out["steps"][0]["evidence"]], ["B7", "X"])
        self.assertIsNone(out["value"])

    def test_missing_or_conflicting_second_step_keeps_both_receipts(self):
        self.mutate("dojazd.csv", lambda t: t + "X,B,przystanek,7,*,,,Port,text,\n")
        out = self.route()
        self.assertEqual([step["decision"] for step in out["steps"]], ["HIT", "CONFLICT"])
        self.assertIsNone(out["value"])
        self.mutate("dojazd.csv", lambda t: "".join(row for row in t.splitlines(True)
                                                     if not row.startswith(("X,", "SB7,"))))
        out = self.route()
        self.assertEqual([step["decision"] for step in out["steps"]], ["HIT", "ASK"])
        self.assertIsNone(out["value"])

    def test_enum_boundaries_and_field_diagnostics(self):
        self.mutate("zmiana.csv", lambda t: t.replace(",7,text", ",file.txt,text"))
        with self.assertRaisesRegex(ValueError, "wiersz 6.*B7"):
            facts.validate(self.path)
        result = self.route()
        self.assertEqual((result["decision"], result["reason"]), ("ASK", "UNKNOWN_KEY"))
        self.assertEqual(len(result["steps"]), 1)
        self.mutate("zmiana.csv", lambda t: t.replace(",file.txt,text", ",7 ,text"))
        with self.assertRaisesRegex(ValueError, "wiersz 6.*B7"):
            facts.validate(self.path)

    def test_omitting_a_condition_is_not_a_default_answer(self):
        self.mutate("dojazd.csv", lambda t: t.replace("SB7,B,przystanek,7,*", "SB7,B,przystanek,7,rano"))
        with self.assertRaisesRegex(ValueError, "wiersz 7.*SB7"):
            facts.validate(self.path)
        self.assertEqual(self.route()["reason"], "UNDECLARED_CONDITION")

    def test_version_change_during_either_step_discards_result(self):
        run = source_api.query
        for file in (self.path, self.manifest, self.directory / "dojazd.csv"):
            before = file.read_bytes()
            for at in (1, 2):
                calls = []
                def swap(*args, **kwargs):
                    result = run(*args, **kwargs)
                    calls.append(result)
                    if len(calls) == at:
                        file.write_bytes(b"broken")
                    return result

                with self.subTest(file=file.name, step=at), patch.object(source_api, "query", swap):
                    try:
                        out = self.route()
                    finally:
                        file.write_bytes(before)
                    self.assertEqual((out["decision"], out["reason"]), ("ASK", "SOURCE_CHANGED"))
                    self.assertIsNone(out["value"])
                    self.assertEqual(out["steps"], [])
                    self.assertEqual(len(calls), at)

    def test_explicit_condition_dictionary_needed_for_wildcards(self):
        text = self.path.read_text("utf8")
        text = text.replace("field numer", "field pora: [rano, noc]\n    field numer")
        text = text.replace('"przystanek", sala)', '"przystanek", sala, pora)')
        write(self.path, text.encode())
        with self.assertRaisesRegex(ValueError, "wiersz 8.*conditions.przystanek"):
            facts.validate(self.path)
        self.assertEqual(self.route(pora="rano")["reason"], "CONDITION_MISMATCH")
        manifest = read(self.manifest)
        manifest["conditions"] = {"przystanek": ["rano"]}
        write(self.manifest, manifest)
        with self.assertRaisesRegex(ValueError, "wiersz 8.*pora"):
            facts.validate(self.path)
        manifest["conditions"]["przystanek"].append("noc")
        write(self.manifest, manifest)
        self.assertTrue(facts.validate(self.path)["ready"])
        self.assertEqual(self.route()["missing_field"], "pora")
        self.assertEqual(self.route(pora="rano")["value"], "Stawowa")

    def test_incomplete_or_expired_sources_do_not_pass(self):
        (self.directory / "zmiana.csv").unlink()
        with self.assertRaisesRegex(ValueError, "zmiana.*UNREAD_SOURCE"):
            facts.validate(self.path)
        self.assertEqual(self.route()["reason"], "UNREAD_SOURCE")
        self.assertEqual(self.route("A")["value"], "Ratusz")
        manifest = read(self.manifest)
        manifest["sources"][0]["expires"] = "2026-01-01"
        write(self.manifest, manifest)
        self.assertEqual(self.route("A")["reason"], "STALE_SOURCE")


class AddSourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root / "assistant"
        self.directory.mkdir()
        self.path = self.directory / "dojazd.aim"
        self.manifest = self.directory / "sources.json"
        shutil.copyfile(DEMO / "dojazd.aim", self.path)
        self.file = self.root / "plan.csv"
        shutil.copyfile(DEMO / "plan.csv", self.file)

    def test_add_from_scratch_after_preview_and_change(self):
        before = files(self.directory)
        self.assertFalse(facts.validate(self.path)["ready"])
        self.assertEqual(facts.resolve(self.path, "sala", dict(grupa="B"), day=DAY)["reason"], "NO_SOURCES")
        preview = facts.add_source(self.path, "plan", self.file)
        self.assertFalse(preview["saved"])
        self.assertEqual(preview["sha256"], sha256(self.file.read_bytes()).hexdigest())
        self.assertEqual(preview["source"]["scopes"], ["A", "B"])
        self.assertEqual([x["id"] for x in preview["rows"]], ["A12", "B12"])
        self.assertIsNone(preview["changes"][0]["before"])
        self.assertEqual(files(self.directory), before)
        new_data = self.file.read_bytes().replace(b",12,text,", b",7,text,")
        for changed in (dict(rank=2), dict(days=8), dict(scopes=["B", "A"])):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "potwierdzenie"):
                facts.add_source(self.path, "plan", self.file, **changed, confirm=preview["token"])
        self.file.write_bytes(new_data)
        with self.assertRaisesRegex(ValueError, "potwierdzenie"):
            facts.add_source(self.path, "plan", self.file, confirm=preview["token"])
        self.assertEqual(files(self.directory), before)
        self.file.write_bytes((DEMO / "plan.csv").read_bytes())
        out = facts.add_source(self.path, "plan", self.file, confirm=preview["token"])
        self.assertTrue(out["saved"])
        copied = self.directory / out["source"]["path"]
        self.assertEqual(copied.read_bytes(), self.file.read_bytes())
        self.assertTrue(facts.validate(self.path)["ready"])
        self.file.write_bytes(new_data)
        changes = facts.add_source(self.path, "plan", self.file)
        self.assertEqual(changes["previous"], out["source"])
        self.assertEqual(changes["changes"][0]["before"]["value"], "12")
        self.assertEqual(changes["changes"][0]["after"]["value"], "7")
        self.assertEqual(facts.resolve(self.path, "sala", dict(grupa="B"), day=DAY)["value"], "12")
        facts.add_source(self.path, "plan", self.file, confirm=changes["token"])
        self.assertEqual(facts.resolve(self.path, "sala", dict(grupa="B"), day=DAY)["value"], "7")
        self.assertEqual(copied.read_bytes(), (DEMO / "plan.csv").read_bytes())

    def test_add_source_fills_condition_dictionary_and_validates_input(self):
        write(self.path, SAMPLE.encode())
        file = self.root / "zwrot.json"
        record = dict(id="R1", scope="rynek", intent="instrukcja", subject="wrzutnia",
                      condition="*", start="", end="", value="Przed wejściem", unit="text", replaces="")
        before = files(self.directory)
        for changes in (dict(scope="obca"), dict(subject="błąd"), dict(value=1),
                        dict(condition="wieczorem"), dict(unit="days"), dict(extra="ukryty")):
            write(file, [record | changes])
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                facts.add_source(self.path, "instrukcja", file)
        write(file, [record])
        for flags in (dict(scopes=["park"]), dict(rank=-1), dict(days=True), dict(days=366)):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                facts.add_source(self.path, "instrukcja", file, **flags)
        self.assertEqual(files(self.directory), before)
        token = facts.add_source(self.path, "instrukcja", file)["token"]
        facts.add_source(self.path, "instrukcja", file, confirm=token)
        self.assertEqual(read(self.manifest)["conditions"], {"instrukcja": ["w_godzinach", "po_zamknieciu"]})
        self.assertTrue(facts.validate(self.path)["ready"])

    def test_correction_requires_rights_and_preview_seals_other_documents(self):
        preview = facts.add_source(self.path, "plan", self.file)
        facts.add_source(self.path, "plan", self.file, confirm=preview["token"])
        before = files(self.directory)
        with self.assertRaises(ValueError):
            facts.add_source(self.path, "zmiana", DEMO / "zmiana.csv")
        self.assertEqual(before, files(self.directory))
        valid = facts.add_source(self.path, "trasy", DEMO / "dojazd.csv")
        raw = self.manifest.read_bytes() + b"\n"
        write(self.manifest, raw)
        with self.assertRaisesRegex(ValueError, "potwierdzenie"):
            facts.add_source(self.path, "trasy", DEMO / "dojazd.csv", confirm=valid["token"])
        self.assertEqual(self.manifest.read_bytes(), raw)

    def test_add_source_catches_invalid_enum_and_faulty_csv(self):
        for before, after in ((b",12,text", b",7 ,text"), (b",12,text", b",01,text"),
                              (b",12,text", b",123,text"), (b",12,text", b",7"),
                              (b",*,", b",rano,"), (b"id,", b"foo,"), (b",A,", b",C,")):
            self.file.write_bytes((DEMO / "plan.csv").read_bytes().replace(before, after))
            with self.subTest(after=after), self.assertRaises(ValueError):
                facts.add_source(self.path, "plan", self.file)
        self.assertFalse(self.manifest.exists())


class MigrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.old = self.root / "old"
        self.new = self.root / "new"
        self.path = self.new / "assistant.aim"
        initialize(self.old)

    def publish(self):
        token = facts.migrate(self.old, output=self.new)["token"]
        return facts.migrate(self.old, output=self.new, confirm=token)

    def update(self, mode, text, intent=None):
        opts = dict(scope="B", texts=[text], intent=intent)
        project = Project(self.old)
        project.update(mode, **opts, confirm=project.update(mode, **opts)["confirm"])

    def test_scoped_private_questions_only_and_removal(self):
        prompt = "Gdzie mamy warsztaty?"
        inbox = "Czy mam przyjść w fartuchu?"
        self.update("learn", prompt, "sala")
        self.update("note", inbox)
        original = files(self.old)
        preview = facts.migrate(self.old)
        self.assertIsNone(preview["token"])
        self.assertFalse(preview["saved"])
        self.assertEqual(preview["lessons"], {"A": 3, "B": 4})
        self.assertEqual(preview["plan"]["goals"]["koszt"]["label"], "Koszt kursu")
        self.assertEqual(preview["plan"]["goals"]["koszt"]["subject_kind"], "literal")
        self.assertNotIn(prompt, str(preview))
        self.assertNotIn(inbox, str(preview))
        result = self.publish()
        self.assertTrue(result["saved"])
        self.assertEqual(facts.load(self.path), result["plan"])
        self.assertEqual(read(self.new / "lexicon.json")["goals"], {})
        self.assertEqual(sorted(f.name for f in self.new.iterdir()), result["files"])
        self.assertNotIn("nowa-sala.json", result["files"])
        for name, raw in files(self.new).items():
            self.assertNotIn(inbox.encode(), raw)
            if name.name != ".aim-migrated.json":
                self.assertNotIn(prompt.encode(), raw)
        self.assertEqual(facts.private_lexicon(self.path, None), dict(goals={}, guards=[]))
        self.assertNotIn(prompt, str(facts.private_lexicon(self.path, "A")))
        private = facts.private_lexicon(self.path, "B")
        self.assertIn(prompt, private["goals"]["sala"])
        self.assertIn("Nie pytam o miejsce.", private["guards"])
        for goal, value, unit in (("sala", "Sala 7", "text"), ("koszt", "49.50", "PLN"),
                                  ("termin", "2027-01-11", "date")):
            answer = facts.resolve(self.path, goal, {"grupa": "B"}, day="2027-01-11", today=DAY)
            self.assertEqual((answer["value"], answer["unit"]), (value, unit))
        with self.assertRaises(ValueError):
            facts.forget_migrated(self.path, "B", "Nie pytam o miejsce.")
        token = facts.forget_migrated(self.path, "B", prompt)["token"]
        with self.assertRaises(ValueError):
            facts.forget_migrated(self.path, "B", "Gdzie jest pracownia?", confirm=token)
        self.assertEqual(private, facts.private_lexicon(self.path, "B"))
        facts.forget_migrated(self.path, "B", prompt, confirm=token)
        self.assertNotIn(prompt, str(facts.private_lexicon(self.path, "B")))
        self.assertEqual(original, files(self.old))
        self.path.write_bytes(self.path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "innego programu"):
            facts.private_lexicon(self.path, "A")

    def test_migration_binds_preview_to_project_and_exact_target(self):
        preview = facts.migrate(self.old, output=self.new)
        with self.assertRaisesRegex(ValueError, "potwierdzenie"):
            facts.migrate(self.old, output=self.root / "other", confirm=preview["token"])
        with self.assertRaises(ValueError):
            facts.migrate(self.old, output=self.old / "inside")
        original = self.old / "assistant.json"
        original.write_bytes(original.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "potwierdzenie"):
            facts.migrate(self.old, output=self.new, confirm=preview["token"])
        self.assertFalse(self.new.exists())
        self.new.mkdir()
        with self.assertRaises(ValueError):
            facts.migrate(self.old, output=self.new)
        (self.old / "cennik.json").write_bytes(b"[]")
        with self.assertRaisesRegex(ValueError, "odtwórz"):
            facts.migrate(self.old)

    def test_migration_fills_missing_dictionary_and_preserves_no_exception(self):
        schedule = self.old / "cennik.json"
        rows = read(schedule)
        rows.append(rows[0] | dict(id="war", condition="ulgowy", value="49.50"))
        source = self.old / "sources.json"
        manifest = read(source)
        spec = next(s for s in manifest["sources"] if s["path"] == schedule.name)
        spec["sha256"] = write(schedule, rows)
        write(source, manifest)
        # Migrate the config and verified documents without a stored model.
        (self.old / "memory.aimzip").unlink()
        before = files(self.old)
        out = self.publish()
        self.assertEqual(before, files(self.old))
        self.assertIn("memory.aimzip", str(out["warnings"]))
        self.assertIn("conditions.koszt", str(out["warnings"]))
        field = out["plan"]["goals"]["koszt"]["condition"]
        self.assertEqual(out["plan"]["fields"][field], ["ulgowy", "none"])
        self.assertEqual(read(self.new / "sources.json")["conditions"], {"koszt": ["ulgowy"]})
        result = facts.resolve(self.path, "koszt", dict(grupa="B"), day=DAY, today=DAY)
        self.assertEqual((result["decision"], result["missing_field"]), ("CLARIFY", field))
        for option in ("ulgowy", "none"):
            row = facts.resolve(self.path, "koszt", {"grupa": "B", field: option}, day=DAY, today=DAY)
            self.assertEqual(row["value"], "49.50")


if __name__ == "__main__":
    unittest.main()
