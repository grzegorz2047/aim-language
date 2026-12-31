"""Spójność potwierdzonych faktów, rekord AIM i decyzje z dwóch eksportów."""
import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from aim_lang.assistant import binding
from aim_lang.records.schema import Schema
from demos.paczka22.build import collect
from demos.paczka22.scenarios import DAY, HERE, scenario


class BindingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        scenario(self.folder, 0, 0)
        self.path = self.folder / "binding.json"
        self.manifest = self.folder / "manifest.json"
        self.program = self.folder / "odbior.aim"

    def ask(self, time="18:15", **kw):
        return binding.bind(self.path, {"przyjazd": time}, today=kw.get("today", DAY))

    def edit(self, name, old, new, *, sign=True):
        path = self.folder / (name + ".csv")
        raw = path.read_bytes()
        self.assertIn(old.encode(), raw)
        raw = raw.replace(old.encode(), new.encode())
        path.write_bytes(raw)
        if sign:
            data = json.loads(self.manifest.read_bytes())
            source = next(s for s in data["sources"] if s["id"] == name)
            source["sha256"] = sha256(raw).hexdigest()
            self.manifest.write_bytes(json.dumps(data).encode())

    def config(self, **kw):
        cfg = json.loads(self.path.read_bytes())
        cfg.update(kw)
        self.path.write_bytes(json.dumps(cfg).encode())

    def test_scenarios_cli_and_both_exports(self):
        snapshots = list(collect())
        self.assertEqual(len(snapshots), 30 * 4)
        self.assertEqual(sum(r["decision"] == "HIT" for r in snapshots), 90)
        for i in range(0, 120, 4):
            base, changed, other, withheld = snapshots[i:i+4]
            self.assertNotEqual(base["fields"], changed["fields"])
            self.assertEqual(base["fields"], other["fields"])
            self.assertNotEqual(base["manifest"], other["manifest"])
            self.assertIn(withheld["decision"], {"ASK", "CONFLICT"})

    def test_minute_boundaries_for_both_weight_formats(self):
        pair = binding.models(self.program.read_text("utf8"))
        arrival = np.arange(1440, dtype=np.uint16)
        # Compare closed-open intervals, including a tie, an empty window,
        # the last representable closing time and a one-minute window.
        windows = [(1, 540, 1200, 1170), (2, 540, 1080, 1170), (1, 540, 1200, 540),
                   (1, 540, 1200, 1200), (2, 0, 1439, 1439), (2, 0, 1, 1)]
        for point, start, close, limit in windows:
            records = np.zeros((1440, 9), dtype=np.uint8)
            records[:, 0] = point
            for i, minute in enumerate((start, close, limit, arrival)):
                records[:, 2*i+1] = minute & 255
                records[:, 2*i+2] = minute >> 8
            expected = np.where(arrival < min(close, limit), 1, 3 if close <= limit else 4)
            expected[arrival < start] = 2
            if limit <= start:
                expected[:] = 6
            for model in pair:
                with self.subTest(model=model.digest, window=(point, start, close, limit)):
                    out, n, status = model.run(records)
                    self.assertTrue(np.all(status == 0) and np.all(n == 2))
                    np.testing.assert_array_equal(out[:, 0], expected)
                    self.assertTrue(np.all(out[:, 1] == point))

    def test_schema_and_provenance(self):
        result = self.ask()
        schema = Schema(self.program.read_text("utf8"))
        self.assertEqual(set(result["fields"]), set(schema.json_schema()["required"]))
        self.assertEqual(result["fields"]["przyjazd"], dict(value=1095, original="18:15", unit="min"))
        self.assertEqual(result["evidence"]["przyjazd"], dict(origin="user"))
        self.assertEqual(result["evidence"]["otwarcie"]["query"]["subject"], "Rynek 8")
        self.assertEqual(result["evidence"]["termin"]["query"]["subject"], "paczka-a")
        self.assertEqual(result["evidence"]["termin"]["query"]["condition"], "Rynek 8")
        self.assertIsNone(result["field"])
        self.assertEqual(result["output"], [1, 1])
        self.assertEqual(set(result["models"]), {".onnx", ".safetensors"})
        self.assertEqual(self.ask("00:00")["output"], [2, 1])
        self.assertEqual(self.ask("08:59")["output"], [2, 1])
        self.assertEqual(self.ask("09:00")["output"], [1, 1])
        self.assertEqual(self.ask("19:29")["output"], [1, 1])
        self.assertEqual(self.ask("19:30")["output"], [4, 1])
        self.assertEqual(self.ask("23:59")["output"], [4, 1])
        self.edit("paczka", "19:30", "20:00")
        self.assertEqual(self.ask("20:00")["output"], [3, 1])

    def test_untrusted_or_missing_input(self):
        with patch.object(binding, "_run") as run:
            for value in (None, "", 0, False, "ab:cd", "7:20", "00:60", "24:00", "09:00:00", "０９:00"):
                with self.subTest(value=value):
                    result = self.ask(value)
                    self.assertEqual(result["decision"], "CLARIFY")
                    self.assertIsNone(result["output"])
            with self.assertRaises(ValueError):
                binding.bind(self.path, {"punkt": "Lipowa 4", "przyjazd": "09:00"})
            run.assert_not_called()

    def test_invalid_facts_never_run(self):
        with patch.object(binding, "_run") as run:
            for src, old, new, expected in [
                ("paczka", "Rynek 8,text", "inne,text", "UNKNOWN_KEY"),
                ("paczka", "paczka-a", "paczka-b", "NO_CLAIM"),
                ("paczka", "2027-01-15 19:30", "2027-01-16 19:30", "WRONG_DAY_OR_ZONE"),
                ("paczka", "Europe/Warsaw", "UTC", "WRONG_DAY_OR_ZONE"),
                ("paczka", "19:30", "24:00", "INVALID_TIME"),
                ("punkty", "20:00", "08:00", "INVALID_INTERVAL"),
                ("punkty", "20:00", "09:00", "INVALID_INTERVAL"),
                ("punkty", "Rynek 8", "Rynek 18", "NO_CLAIM"),
            ]:
                with self.subTest(new=new):
                    scenario(self.folder, 0, 0)
                    self.edit(src, old, new)
                    result = self.ask()
                    self.assertEqual(result["reason"], expected)
                    self.assertIsNone(result["output"])
            run.assert_not_called()

    def test_unit_and_schema_rejections(self):
        base = self.program.read_text("utf8")
        with patch.object(binding, "_run") as run:
            for program in (base.replace('"min"', '"kg"'), base.replace("punkt: u8", "numer: u8"),
                            base.replace("..=2,", "..=1,")):
                self.program.write_bytes(program.encode())
                with self.assertRaises(ValueError):
                    self.ask()
            self.program.write_bytes(base.replace("1439.0", "1200.0").encode())
            self.assertEqual(self.ask("23:59")["reason"], "OUT_OF_RANGE")
            self.program.write_bytes(base.encode())
            self.edit("paczka", "2027-01-15 19:30 Europe/Warsaw,text", "12,days")
            data = json.loads(self.manifest.read_bytes())
            data["units"]["termin"] = "days"
            self.manifest.write_bytes(json.dumps(data).encode())
            self.assertEqual(self.ask()["reason"], "WRONG_UNIT")
            run.assert_not_called()

    def test_other_record_with_integer_and_days(self):
        program = '''record Dni {
            ile: u16le scale 1 unit "days" in 0.0..=30.0
        }
        frame p: Dni output 1 {
            if p.ile >= 10.0 { emit 1 } else { emit 0 }
        }'''
        self.program.write_bytes(program.encode())
        self.edit("paczka", "2027-01-15 19:30 Europe/Warsaw,text", "12,days")
        self.edit("paczka", "termin,paczka-a,Rynek 8,", "termin,paczka-a,*,")
        data = json.loads(self.manifest.read_bytes())
        data["units"]["termin"] = "days"
        self.manifest.write_bytes(json.dumps(data).encode())
        cfg = json.loads(self.path.read_bytes())
        del cfg["interval"], cfg["results"]
        cfg["fields"] = {"ile": dict(type="integer", intent="termin")}
        self.path.write_bytes(json.dumps(cfg).encode())
        self.assertEqual(binding.bind(self.path, {}, today=DAY)["output"], [1])
        self.edit("paczka", "12,days", "31,days")
        self.assertEqual(binding.bind(self.path, {}, today=DAY)["reason"], "OUT_OF_RANGE")

    def test_reroute_requires_deadline_for_new_location(self):
        scenario(self.folder, 0, 1)
        proof = self.ask()["evidence"]["termin"]
        self.assertEqual(proof["query"]["condition"], "Lipowa 4")
        self.assertEqual([r["claim_id"] for r in proof["claims"]], ["T2"])
        with patch.object(binding, "_run") as run:
            scenario(self.folder, 2, 3)
            for value in ("Rynek 8", "*"):
                if value == "*":
                    self.edit("paczka", "termin,paczka-a,Rynek 8,", "termin,paczka-a,*,")
                result = self.ask("17:30")
                self.assertEqual(result["evidence"]["termin"]["query"]["condition"], "Lipowa 4")
                self.assertEqual((result["decision"], result["reason"], result["field"], result["output"]),
                                 ("ASK", "NO_CLAIM", "termin", None))
            run.assert_not_called()

    def test_conditions_and_interval_require_confirmed_fields(self):
        fields = json.loads(self.path.read_bytes())["fields"]
        del fields["termin"]["when"]
        self.config(fields=fields)
        result = self.ask()
        self.assertEqual((result["decision"], result["reason"]), ("ASK", "UNSUPPORTED_CONDITION"))
        for bad in ("przyjazd", "otwarcie", "termin", "nieznany"):
            fields["termin"]["when"] = bad
            self.config(fields=fields)
            with self.assertRaises(ValueError):
                self.ask()
        fields["termin"] = {"user": True, "type": "minute"}
        self.config(fields=fields, interval=["przyjazd", "termin"])
        with self.assertRaisesRegex(ValueError, "potwierdzonych"):
            self.ask()

    def test_cancellation_and_replacement_permissions(self):
        scenario(self.folder, 0, 1)
        source_hash = sha256((self.folder / "paczka.csv").read_bytes()).hexdigest()
        # P2 anuluje P1. Odwołanie musi wskazywać właściwą wersję i mieć uprawnienia.
        self.edit("zmiany", "Lipowa 4,text,", "!cancel,text,P1@brak")
        with patch.object(binding, "_run") as run:
            with self.assertRaises(binding.sources.SourceError):
                self.ask()
            self.edit("zmiany", "P1@brak", "P1@" + source_hash)
            self.assertEqual(self.ask()["reason"], "INVALID_SOURCE")
            manifest = json.loads(self.manifest.read_bytes())
            manifest["sources"][-1]["can_replace"] = ["paczka"]
            self.manifest.write_bytes(json.dumps(manifest).encode())
            result = self.ask()
            self.assertEqual((result["decision"], result["reason"], result["field"]), ("ASK", "CANCELLED", "punkt"))
            self.assertEqual(result["evidence"]["punkt"]["replaced"][0]["claim_id"], "P1")
            self.edit("zmiany", source_hash, "0" * 64)
            self.assertEqual(self.ask()["reason"], "INVALID_SOURCE")
            run.assert_not_called()

    def test_history_and_explicit_test_clock(self):
        result = self.ask(today="2027-01-16")
        self.assertTrue(result["historical"] and result["simulated_today"])
        self.assertEqual(result["decision"], "HIT")
        text = binding.describe(result)
        for label in ("Symulacja historyczna", "--today", "(day) 2027-01-15", "(today) 2027-01-16"):
            self.assertIn(label, text)
        self.assertFalse(self.ask()["historical"])
        self.assertFalse(binding.bind(self.path, {"przyjazd": "18:15"})["simulated_today"])

    def test_binding_symlink_checked_before_resolve(self):
        with patch.object(Path, "is_symlink", return_value=True), patch.object(Path, "resolve") as resolve:
            with self.assertRaisesRegex(ValueError, "dowiązaniem"):
                self.ask()
            resolve.assert_not_called()

    def test_clock_changes_and_zone(self):
        for day in ("2027-03-28", "2027-10-31"):
            self.config(day=day)
            self.assertEqual(self.ask()["reason"], "CLOCK_CHANGE")
        self.config(day="2027-02-29")
        with self.assertRaises(ValueError):
            self.ask()
        self.config(day=DAY, zone="Bad/Zone")
        with self.assertRaises(ValueError):
            self.ask()
        self.config(zone="UTC")
        for sid in ("paczka", "punkty"):
            self.edit(sid, "Europe/Warsaw", "UTC")
        self.assertEqual(self.ask()["output"], [1, 1])

    def test_new_version_between_reads_and_after_last_read(self):
        query = binding.sources.query
        for moment in (1, 4):
            scenario(self.folder, 0, 0)
            calls = []

            def swap(*args, **kw):
                answer = query(*args, **kw)
                calls.append(answer)
                if len(calls) == moment:
                    self.edit("paczka", "Rynek 8", "Lipowa 4")
                return answer

            with patch.object(binding.sources, "query", swap), patch.object(binding, "_run") as run:
                result = self.ask()
                self.assertEqual(result["reason"], "VERSION_CHANGED")
                self.assertIsNone(result["output"])
                run.assert_not_called()

    def test_document_changed_during_execution_discards_old_result(self):
        execute = binding._run

        def new_notice(pair, raw):
            result = execute(pair, raw)
            self.edit("paczka", "Rynek 8", "Lipowa 4")
            return result

        with patch.object(binding, "_run", new_notice):
            stale = self.ask()
        self.assertEqual((stale["decision"], stale["reason"], stale["output"]),
                         ("ASK", "VERSION_CHANGED", None))
        self.assertEqual(self.ask()["output"], [3, 2])

    def test_document_statuses_and_first_step_conflict(self):
        with patch.object(binding, "_run") as run:
            self.assertEqual(self.ask(today="2100-01-01")["reason"], "STALE_SOURCE")
            self.edit("paczka", "Rynek 8", "Lipowa 4", sign=False)
            self.assertEqual(self.ask()["reason"], "CHANGED_SOURCE")
            scenario(self.folder, 0, 0)
            original = (self.folder / "paczka.csv").read_text("utf8").splitlines()[1]
            self.edit("paczka", original, original + "\n" + original.replace("P1", "P9").replace("Rynek 8", "Lipowa 4"))
            result = self.ask()
            self.assertEqual(result["decision"], "CONFLICT")
            self.assertEqual(list(result["evidence"]), ["punkt"])
            self.assertEqual(len(result["evidence"]["punkt"]["claims"]), 2)
            (self.folder / "punkty.csv").unlink()
            self.assertEqual(self.ask()["reason"], "UNREAD_SOURCE")
            run.assert_not_called()

    def test_external_dependencies_rejected_before_loading_schema(self):
        original = self.program.read_text("utf8")
        for declaration in ('model net from "net.safetensors"', 'adapter net', 'import "other.aim"',
                            'action a', 'decide d'):
            # No newline between '}' and declaration. A line-based check would miss this.
            self.program.write_text(original.replace("}", "} " + declaration, 1), encoding="utf8")
            with self.subTest(declaration=declaration), patch.object(binding, "Schema") as schema, \
                    redirect_stderr(io.StringIO()) as err:
                self.assertEqual(binding.main([str(self.path), "--set", "przyjazd=18:15"]), 2)
                self.assertIn("samodzielnego programu", err.getvalue())
                schema.assert_not_called()
        binding._standalone('# model net from "model"\nrecord R { model: u8 } frame p: R output 1 { emit p.model }')
        self.program.write_text("# model adapter import action decide\n" + original, encoding="utf8")
        self.assertEqual(self.ask()["output"], [1, 1])

    def test_bad_configuration_and_cli(self):
        for bad in (dict(program="../odbior.aim"), dict(day="wczoraj"),
                    dict(fields={}), dict(interval=["punkt", "zamkniecie"])):
            self.config(**bad)
            with self.assertRaises(ValueError):
                self.ask()
            scenario(self.folder, 0, 0)
        cfg = json.loads(self.path.read_bytes())
        for via in ("termin", "nieznany", "otwarcie"):
            cfg["fields"]["otwarcie"]["via"] = via
            self.config(**cfg)
            with self.assertRaises(ValueError):
                self.ask()
        args = [str(HERE / "binding.json"), "--today", DAY, "--set", "przyjazd=18:15"]
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(binding.main(args), 0)
        self.assertIn("Tak, zdążysz", out.getvalue())
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(binding.main(args + ["--set", "przyjazd=16:00"]), 2)
        self.assertIn("POLE=WARTOŚĆ", err.getvalue())


if __name__ == "__main__":
    unittest.main()
