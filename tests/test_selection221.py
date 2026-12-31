"""Widoczne skutki wyboru wpisów w sources ask i bind (AIM 22.1)."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

from aim_lang.assistant import binding
from aim_lang.assistant import sources
from aim_lang.assistant import sources_cli as cli


DAY = "2027-01-15"
PLACE = "Rynek 8"
DEMO = Path(__file__).resolve().parents[1] / "demos" / "dojazd221"


def term(key, clock="18:30", **extra):
    value = "!cancel" if clock == "!cancel" else f"{DAY} {clock} Europe/Warsaw"
    return dict(id=key, scope="miasto", intent="termin", subject="paczka-a", condition=PLACE,
                start=DAY, end=DAY, value=value, unit="text", replaces="") | extra


def ids(rows):
    return [row["claim_id"] for row in rows]


class SelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("binding.json", "dojazd.aim"):
            copyfile(DEMO / name, self.root / name)
        self.path = self.root / "binding.json"
        self.manifest = self.root / "manifest.json"
        self.meta = json.loads((DEMO / "manifest.json").read_bytes())
        self.meta["sources"] = []
        self.add("plan", [
            term("P1", intent="punkt", condition="*", value=PLACE),
            term("R1", "09:00", intent="otwarcie", condition="*", subject=PLACE),
            term("R2", "19:00", intent="zamkniecie", condition="*", subject=PLACE)
        ])

    def add(self, source, rows, *, rank=5, replaces=(), expires="2099-12-31"):
        raw = json.dumps(rows).encode()
        name = source + ".json"
        (self.root / name).write_bytes(raw)
        digest = sha256(raw).hexdigest()
        self.meta["sources"].append(dict(id=source, rank=rank, path=name, scopes=["miasto", "inne"],
                                        checked="2025-01-01", expires=expires,
                                        can_replace=list(replaces), sha256=digest))
        self.manifest.write_bytes(json.dumps(self.meta).encode())
        return digest

    def ask(self, **kw):
        fields = dict(scope="miasto", intent="termin", subject="paczka-a", condition=PLACE, day=DAY, today=DAY)
        return sources.query(self.manifest, **(fields | kw))

    def bind(self):
        return binding.bind(self.path, {"wyjscie": "17:40", "dojazd": "35"}, today=DAY)

    def outputs(self, *, as_json=False):
        options = ["--json"] if as_json else []
        for command, args in (
            (cli.main, ["ask", str(self.manifest), "--scope", "miasto", "--intent", "termin",
                        "--subject", "paczka-a", "--condition", PLACE, "--day", DAY]),
            (binding.main, [str(self.path), "--set", "wyjscie=17:40", "--set", "dojazd=35", "--today", DAY])
        ):
            with redirect_stdout(StringIO()) as out:
                status = command(args + options)
            self.assertEqual(status, 0)
            yield json.loads(out.getvalue()) if as_json else out.getvalue()

    def partition(self, result, eligible):
        all_ids = []
        for key in ("evidence", "omitted", "replaced"):
            actual = ids(result[key])
            self.assertEqual(actual, sorted(actual))
            all_ids.extend(actual)
        self.assertCountEqual(all_ids, eligible)

    def test_chain_and_two_direct_successors_keep_original_proofs(self):
        v1 = self.add("pierwsza", [term("A", "15:00"), term("OLD", end="2027-01-14", start=""),
                                  term("SCOPE", scope="inne"), term("PACK", subject="paczka-b"),
                                  term("OTHER", condition="Lipowa 4")])
        v2 = self.add("druga", [
            term("B", "16:00", replaces="A@"+v1),
            term("Z", replaces="A@"+v1+" OLD@"+v1),
            term("NOT_YET", start="2027-01-16", end="", replaces="A@"+v1),
        ], replaces=["pierwsza"])
        self.add("trzecia", [term("C", replaces="B@"+v2)], replaces=["druga"])
        result = self.ask()
        self.partition(result, ["A", "B", "C", "Z"])
        self.assertEqual(result["decision"], "HIT")
        self.assertEqual(ids(result["evidence"]), ["C", "Z"])
        self.assertEqual([r["by"] for r in result["replaced"]], [["B", "Z"], ["C"]])
        old = result["replaced"][0]
        self.assertEqual(old["source_sha256"], v1)
        self.assertEqual(old["fields"]["value"]["value"], term("A", "15:00")["value"])
        self.assertEqual(json.loads(old["quote"])["id"], "A")
        for text in self.outputs():
            self.assertIn("15:00 Europe/Warsaw · zastąpiony przez B, Z", text)
            self.assertIn("16:00 Europe/Warsaw · zastąpiony przez C", text)
            self.assertNotIn("NOT_YET", text)

    def test_explanation_uses_first_priority_difference_and_matches_both_clis(self):
        self.add("niska", [term("X", "15:00", condition="*", start="")], rank=2)
        self.add("wysoka", [term("W"), term("Z", "17:00", condition="*"),
                            term("Y", "16:00", condition="*", start="2027-01-14")])
        answer = self.ask()
        self.partition(answer, ["W", "X", "Y", "Z"])
        self.assertEqual(answer["omitted"], [
            dict(claim_id=key, source_id=src, value=term(key, time)["value"], reason=reason, conflicting=True)
            for key, src, time, reason in [
                ("X", "niska", "15:00", "LOWER_RANK"), ("Y", "wysoka", "16:00", "EARLIER_START"),
                ("Z", "wysoka", "17:00", "GENERAL_RULE")]])
        source, result = self.outputs(as_json=True)
        proof = result["evidence"]["termin"]
        self.assertEqual(result["output"], [1, 1])
        self.assertEqual(proof["claims"], source["evidence"])
        self.assertEqual(proof["omitted"], source["omitted"])
        self.assertEqual(proof["replaced"], source["replaced"])
        self.assertEqual(result["evidence"]["dojazd"], {"origin": "user"})
        for text in self.outputs():
            for key, time, reason in [("X", "15:00", "niższa ranga"),
                                      ("Y", "16:00", "wcześniejszy początek"),
                                      ("Z", "17:00", "reguła ogólna")]:
                self.assertIn(f"/ {key} · {DAY} {time} Europe/Warsaw · {reason}", text)

    def test_absent_condition_has_no_preference_for_specific_rules(self):
        self.add("jedna", [term("B", "17:00", condition="*"), term("A"), term("C", start="")])
        answer = self.ask(condition="?")
        self.partition(answer, ["A", "B", "C"])
        self.assertEqual((answer["decision"], answer["reason"]), ("CLARIFY", "MISSING_FIELD"))
        self.assertEqual(ids(answer["evidence"]), ["A", "B"])
        self.assertEqual([r["reason"] for r in answer["omitted"]], ["EARLIER_START"])

    def test_partial_agreement_with_conflict_still_counts_as_conflicting(self):
        self.add("starsza", [term("A")], rank=1)
        self.add("nowsza", [term("C", "17:30"), term("B")])
        result = self.ask()
        self.partition(result, ["A", "B", "C"])
        self.assertEqual(result["decision"], "CONFLICT")
        self.assertEqual(ids(result["evidence"]), ["B", "C"])
        self.assertIs(result["omitted"][0]["conflicting"], True)
        self.assertIsNone(self.bind()["output"])

    def test_same_value_omission_is_json_only(self):
        self.add("wczoraj", [term("SAME")], rank=1)
        self.add("teraz", [term("CURRENT")])
        source, result = self.outputs(as_json=True)
        self.assertEqual(ids(source["omitted"]), ["SAME"])
        self.assertIs(result["evidence"]["termin"]["omitted"][0]["conflicting"], False)
        for text in self.outputs():
            self.assertNotIn("SAME", text)

    def test_cancellation_can_win_or_lose(self):
        self.add("pierwsza", [term("A")], rank=1)
        self.add("druga", [term("B", "!cancel")], rank=2)
        first = self.ask()
        self.partition(first, ["A", "B"])
        self.assertEqual((first["decision"], first["reason"]), ("ASK", "CANCELLED"))
        self.assertIs(first["omitted"][0]["conflicting"], True)
        self.add("trzecia", [term("C")], rank=3)
        second = self.ask()
        self.partition(second, ["A", "B", "C"])
        self.assertEqual(second["decision"], "HIT")
        self.assertEqual([(r["value"], r["conflicting"]) for r in second["omitted"]],
                         [(term("A")["value"], False), ("!cancel", True)])

    def test_general_rule_cannot_satisfy_an_explicit_when(self):
        self.add("miejscowy", [term("LOCAL")], rank=4)
        self.add("ogolny", [term("GENERAL", "17:00", condition="*")], rank=5)
        result = self.bind()
        self.assertEqual((result["decision"], result["reason"], result["field"], result["output"]),
                         ("ASK", "NO_CLAIM", "termin", None))
        self.assertEqual(ids(result["evidence"]["termin"]["claims"]), ["GENERAL"])
        self.assertEqual(ids(result["evidence"]["termin"]["omitted"]), ["LOCAL"])

    def test_overflow_preserves_replacements_and_reports_all_slot_ids(self):
        first = self.add("pierwsza", [term("PREV")])
        self.add("druga", [term("N5", replaces="PREV@"+first)] +
                 [term(f"N{i}") for i in range(4, 0, -1)], replaces=["pierwsza"])
        answer = self.ask()
        self.assertEqual((answer["decision"], answer["reason"]), ("ASK", "TOO_MANY_CLAIMS"))
        self.assertEqual((answer["evidence"], answer["omitted"]), ([], []))
        self.assertEqual(ids(answer["replaced"]), ["PREV"])
        self.assertEqual(answer["replaced"][0]["by"], ["N5"])
        self.assertEqual(answer["slots"], ["N1", "N2", "N3", "N4", "N5"])
        self.assertEqual(self.bind()["evidence"]["termin"]["slots"], answer["slots"])
        _, text = self.outputs()
        for key in answer["slots"]:
            self.assertIn(key, text)
        self.assertNotIn("brak potwierdzenia", text)

    def test_no_selection_means_no_omissions(self):
        self.add("tylko", [term("A"), term("B", "17:00", start="")])
        for changes, reason in [({"condition": "nieznany"}, "UNKNOWN_CONDITION"),
                                ({"subject": ""}, "MISSING_FIELD"),
                                ({"subject": "paczka-b"}, "NO_CLAIM"),
                                ({"today": "2100-01-01"}, "STALE_SOURCE")]:
            answer = self.ask(**changes)
            self.assertEqual(answer["reason"], reason)
            self.partition(answer, [])
        path = self.root / "tylko.json"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        changed = self.ask()
        self.assertEqual(changed["reason"], "CHANGED_SOURCE")
        self.partition(changed, [])
        path.unlink()
        missing = self.ask()
        self.assertEqual(missing["reason"], "UNREAD_SOURCE")
        self.partition(missing, [])
        path.write_bytes(original)
        note = self.root / "notatka.txt"
        note.write_bytes(b"Brak zmian.")
        self.meta["sources"].append(dict(id="notatka", path=note.name, scopes=["miasto"], rank=5,
                                         sha256=sha256(note.read_bytes()).hexdigest(),
                                         checked="2025-01-01", expires="2099-12-31", claims=[],
                                         absent=[dict(scope="miasto", intent="termin", subject="paczka-a")]))
        self.manifest.write_bytes(json.dumps(self.meta).encode())
        unconfirmed = self.ask()
        self.assertEqual(unconfirmed["reason"], "UNCONFIRMED_CLAIM")
        self.partition(unconfirmed, [])


if __name__ == "__main__":
    unittest.main()
