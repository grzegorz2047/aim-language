"""Czas trwania, gotowość źródeł i testy wiązań w AIM 22.1."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aim_lang.assistant import binding
from aim_lang.assistant import binding_tests as suite


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demos" / "dojazd221"
DAY = "2027-01-15"
TRIP = {"wyjscie": "17:40", "dojazd": "35"}


def write(path, obj):
    path.write_bytes(json.dumps(obj, ensure_ascii=False).encode())


class ProjectTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        for name in ("dojazd.aim", "binding.json", "manifest.json", "przypadki.json",
                     "punkt.csv", "przesylka.csv", "zmiany.csv"):
            copyfile(DEMO / name, self.folder / name)
        self.path = self.folder / "binding.json"
        self.file = self.folder / "przypadki.json"
        self.manifest = self.folder / "manifest.json"
        self.first = json.loads(self.file.read_bytes())["tests"][0]

    def snapshot(self):
        return {p.name: p.read_bytes() for p in self.folder.iterdir()}

    def ask(self, **kw):
        return binding.bind(self.path, TRIP | kw, today=DAY)

    def test_demo_outputs_and_typed_fields(self):
        before = self.snapshot()
        result = suite.run(self.path, self.file)
        self.assertEqual((result["ok"], result["passed"], result["total"]), (True, 12, 12))
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(result["tests"][0]["actual"]["claims"], self.first["expect"]["claims"])
        self.assertEqual(result["tests"][0]["actual"]["omitted"]["zamkniecie"], ["R2"])
        self.assertEqual(result["tests"][0]["actual"]["replaced"]["termin"], ["T1"])
        self.assertEqual(result["tests"][-1]["actual"]["claims"], {"punkt": []})
        values = self.ask()["fields"]
        self.assertEqual(values["wyjscie"], dict(original="17:40", value=1060, unit="min"))
        self.assertEqual(values["dojazd"], dict(original="35", value=35, unit="min"))
        self.assertEqual(self.ask(dojazd="0")["output"], [1, 1])
        self.assertEqual(self.ask(wyjscie="08:29", dojazd="600")["output"], [1, 1])
        self.assertEqual(self.ask(wyjscie="08:30", dojazd="600")["output"], [4, 1])

    def test_prepare_only_uses_same_checked_fields_and_proofs(self):
        executed = self.ask()
        with patch.object(binding, "_run") as run:
            ready = binding.bind(self.path, TRIP, today=DAY, prepare_only=True)
            self.assertEqual((ready["decision"], ready["reason"], ready["output"]), ("READY", "PREPARED", None))
            for key in ("models", "field", "fields", "evidence", "manifest_sha256"):
                self.assertEqual(ready[key], executed[key])
            self.assertEqual(binding.bind(self.path, {}, today=DAY, prepare_only=True)["reason"], "MISSING_FIELD")
            (self.folder / "punkt.csv").unlink()
            self.assertEqual(binding.bind(self.path, TRIP, today=DAY, prepare_only=True)["reason"], "UNREAD_SOURCE")
            run.assert_not_called()

    def test_integer_does_not_accept_a_clock_or_add_units(self):
        with patch.object(binding, "_run") as run:
            for bad in ("17:40", "00:35", "35 min", "035", " 35", "35 ", "3.5", "-1", "+0", "00",
                        "０", "٣٥", "2e1", "1_0", "35\n"):
                with self.subTest(value=bad):
                    r = self.ask(dojazd=bad)
                    self.assertEqual((r["decision"], r["reason"], r["field"], r["output"]),
                                     ("CLARIFY", "INVALID_INTEGER", "dojazd", None))
            for large in ("601", "999999999", "9" * 5000):
                self.assertEqual(self.ask(dojazd=large)["reason"], "OUT_OF_RANGE")
            self.assertEqual(self.ask(wyjscie="35")["reason"], "INVALID_TIME")
            self.assertEqual(self.ask(dojazd="")["reason"], "MISSING_FIELD")
            run.assert_not_called()

    def test_no_integer_source_in_minutes(self):
        config = json.loads(self.path.read_bytes())
        config["fields"]["dojazd"] = {"intent": "czas", "type": "integer"}
        write(self.path, config)
        meta = json.loads(self.manifest.read_bytes())
        meta["units"]["czas"] = "days"
        write(self.manifest, meta)
        with self.assertRaisesRegex(ValueError, "dojazd"):
            binding.bind(self.path, {"wyjscie": "17:40"}, today=DAY)
        with self.assertRaisesRegex(ValueError, "dojazd"):
            binding.check(self.path)

    def test_check_without_matching_rows_and_without_execution(self):
        config = json.loads(self.path.read_bytes())
        config["item"] = "inne"
        write(self.path, config)
        before = self.snapshot()
        with patch.object(binding, "_run") as model, patch.object(binding.sources, "query") as query:
            with redirect_stdout(StringIO()) as out:
                status = binding.main([str(self.path), "--check", "--json", "--today", DAY])
            self.assertEqual(status, 0)
            result = json.loads(out.getvalue())
            self.assertEqual(result["status"], "READY_TO_READ")
            self.assertFalse({"decision", "output"} & result.keys())
            self.assertEqual(len(result["sources"]), 3)
            self.assertEqual(result["manifest_sha256"], sha256(self.manifest.read_bytes()).hexdigest())
            self.assertTrue(result["simulated_today"])
            model.assert_not_called()
            query.assert_not_called()
        self.assertEqual(self.ask()["reason"], "NO_CLAIM")
        self.assertEqual(before, self.snapshot())

    def test_check_all_sources_even_outside_scope(self):
        other = self.folder / "dodatkowy.csv"
        other.write_bytes(b"inna wersja")
        note = self.folder / "opis.txt"
        note.write_bytes(b"Brak zmian.")
        meta = json.loads(self.manifest.read_bytes())
        spec = dict(rank=1, checked="2025-01-01", expires="2099-12-31")
        meta["sources"].extend([
            dict(spec, id="obcy", scopes=["obcy"], path=other.name, sha256="0"*64),
            dict(spec, id="oczekuje", scopes=["miasto"], path=note.name, sha256=sha256(note.read_bytes()).hexdigest(),
                 claims=[], absent=[dict(scope="miasto", intent="punkt", subject="paczka-a")])])
        write(self.manifest, meta)
        (self.folder / "punkt.csv").unlink()
        before = self.snapshot()
        with redirect_stdout(StringIO()) as out:
            status = binding.main([str(self.path), "--check", "--json", "--today", DAY])
        self.assertEqual(status, 2)
        error = json.loads(out.getvalue())["error"]
        for key in ("obcy", "oczekuje", "punkt", "CHANGED_SOURCE", "UNCONFIRMED_CLAIM", "UNREAD_SOURCE"):
            self.assertIn(key, error)
        self.assertEqual(before, self.snapshot())
        with self.assertRaisesRegex(ValueError, "STALE_SOURCE"):
            binding.check(self.path, today="2100-01-01")
        with self.assertRaises(ValueError):
            binding.check(self.path, today="2027-02-29")

    def test_check_invalid_replacement_even_if_it_would_never_be_read(self):
        changes = self.folder / "zmiany.csv"
        row = b"Z9,miasto,zamkniecie,Lipowa 4,*,2100-01-01,,wartosc,text,X@" + b"0"*64 + b"\n"
        changes.write_bytes(changes.read_bytes() + row)
        meta = json.loads(self.manifest.read_bytes())
        meta["sources"][-1]["sha256"] = sha256(changes.read_bytes()).hexdigest()
        write(self.manifest, meta)
        with self.assertRaisesRegex(ValueError, "Z9"):
            binding.check(self.path, today=DAY)

    def test_check_rejects_bad_configuration_before_a_missing_input(self):
        config = json.loads(self.path.read_bytes())
        config["fields"]["termin"] = {"intent": "inny", "type": "minute"}
        write(self.path, config)
        with self.assertRaisesRegex(ValueError, "termin"):
            binding.check(self.path)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
            binding.main([str(self.path), "--set", "dojazd=35", "--check"])
        self.assertEqual(exc.exception.code, 2)

    def cli(self, *, match=None, as_json=True):
        args = SimpleNamespace(source=self.path, extra_paths=[self.file], match=match, json=as_json)
        with redirect_stdout(StringIO()) as output:
            status = suite.command(args)
        return status, json.loads(output.getvalue()) if as_json else output.getvalue()

    def test_filter_and_failed_report(self):
        status, report = self.cli(match="tErMiN")
        self.assertEqual(status, 0)
        self.assertEqual(report["total"], 2)
        self.assertEqual(self.cli(match="nieznany")[0], 2)
        self.assertEqual(self.cli(match="  ")[0], 2)
        bad = deepcopy(self.first)
        bad.update(name="Pomyłka", inputs=dict(wyjscie="17:55", dojazd="35"))
        write(self.file, {"tests": [self.first, bad, dict(self.first, name="Jeszcze raz")]})
        status, report = self.cli()
        self.assertEqual(status, 1)
        self.assertEqual([r["ok"] for r in report["tests"]], [True, False, True])
        self.assertEqual(report["tests"][1]["expected"], bad["expect"])
        self.assertEqual(report["tests"][1]["actual"]["output"], [4, 1])
        status, text = self.cli(as_json=False)
        self.assertEqual(status, 1)
        for name in ("Pomyłka", "[1, 1]", "[4, 1]"):
            self.assertIn(name, text)

    def test_all_claims_but_only_requested_omitted_and_replaced(self):
        for key, expectation, code in [
                ("omitted", {}, 0), ("replaced", {}, 0), ("replaced", {"punkt": []}, 0),
                ("omitted", {"zamkniecie": []}, 1), ("replaced", {"termin": []}, 1),
                ("claims", {"punkt": ["P1"]}, 1), ("field", "wyjscie", 1),
                ("decision", "ASK", 1), ("reason", "NO_CLAIM", 1), ("output", [1], 1)]:
            test = deepcopy(self.first)
            test["expect"][key] = expectation
            write(self.file, {"tests": [test]})
            with self.subTest(key=key, expected=expectation):
                self.assertEqual(self.cli()[0], code)
        stale = json.loads((DEMO / self.file.name).read_bytes())["tests"][-1]
        stale["expect"]["omitted"] = {"termin": []}
        write(self.file, {"tests": [stale]})
        status, report = self.cli()
        self.assertEqual(status, 1)
        self.assertNotIn("termin", report["tests"][0]["actual"]["omitted"])

    def test_validate_entire_file_before_filter_or_first_execution(self):
        bad = dict(self.first, name="Odrzucony")
        entries = [dict(bad, inputs={"punkt": "Rynek 8"}), dict(bad, inputs={"wyjscie": 1740}),
                   dict(bad, today="15.01.2027"), dict(bad, name=""), dict(bad, dodatkowe=True), self.first]
        for key in ("decision", "field", "reason", "output", "claims"):
            test = deepcopy(bad)
            del test["expect"][key]
            entries.append(test)
        for key, value in [("output", [True, 1]), ("output", [1.0, 1]), ("output", [256]),
                           ("field", []), ("field", "brak"), ("wynik", []), ("claims", {"dojazd": []}),
                           ("omitted", {"punkt": ["Z", "A"]}), ("replaced", {"termin": ["T", "T"]})]:
            entries.append(dict(bad, expect=bad["expect"] | {key: value}))
        with patch.object(binding, "bind") as run:
            for row in entries:
                with self.subTest(row=row):
                    write(self.file, {"tests": [self.first, row]})
                    status, report = self.cli(match="po pracy")
                    self.assertEqual(status, 2)
                    self.assertNotIn("tests", report)
            raw = json.dumps(self.first).encode()
            for data in (b'{"tests":[]}', b'{"tests":[],"tests":['+raw+b']}',
                         b'{"tests":['+raw.replace(b'"name":', b'"name":"a","name":')+b']}',
                         b'{"tests":['+raw+b']} x', b'{"tests":['+raw+b'],"x":1}'):
                self.file.write_bytes(data)
                self.assertEqual(self.cli()[0], 2)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
