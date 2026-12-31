"""AIM 18.2–18.3. All sources are synthetic and use an explicit clock."""
import copy
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from aim_lang.assistant.sources import COLUMNS, SourceError, confirm, evaluate_prepared, query, review
from aim_lang.assistant.sources_model import policy_pair, policy_row
from aim_lang.tools.wasm import compile_plan
from aim_lang.frames.program import FrameProgram

DEMO = Path(__file__).resolve().parents[1] / "demos" / "zrodla19"
TODAY = "2026-12-28"


class SourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for file in DEMO.iterdir():
            if file.is_file():
                shutil.copyfile(file, self.root / file.name)
        self.cal = self.root / "kalendarz.json"
        self.shop = self.root / "sklep.json"

    def ask(self, **kw):
        fields = dict(scope="lipowa", intent="odbior", subject="papier", day="2027-01-01", today=TODAY)
        return query(self.cal, **(fields | kw))

    def limit(self, **kw):
        fields = dict(scope="sklep", intent="limit", subject="elektronika", day="2026-05-01", today=TODAY)
        return query(self.shop, **(fields | kw))

    def read(self, path):
        return json.loads(path.read_text("utf8"))

    def write(self, path, data):
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf8", newline="\n")

    def approve(self):
        before = review(self.shop)
        after = confirm(self.shop, before["confirm"])
        self.assertEqual(after["pending"], [])
        self.assertIsNone(after["confirm"])
        return before["confirm"]

    def add_table(self, lines, *, name="nowa", rank=5, scopes=("lipowa",), authority=()):
        raw = (",".join(COLUMNS) + "\n" + "\r\n".join(lines) + "\r\n").encode()
        dst = self.root / (name + ".csv")
        dst.write_bytes(raw)
        spec = dict(id=name, scopes=list(scopes), rank=rank, sha256=sha256(raw).hexdigest(),
                    path=dst.name, checked="2026-01-01", expires="2027-01-01",
                    can_replace=list(authority))
        data = self.read(self.cal)
        data["sources"].append(spec)
        self.write(self.cal, data)
        return spec

    def test_calendar_changes_and_all_four_decisions(self):
        original = self.read(self.cal)
        after = self.ask()
        self.assertEqual((after["decision"], after["value"]), ("HIT", "2027-01-11"))
        self.assertEqual([e["claim_id"] for e in after["replaced"]], ["G01"])
        self.assertEqual(self.ask(scope=None)["options"], ["lipowa", "sosnowa"])
        self.assertEqual(self.ask(subject="")["decision"], "CLARIFY")
        self.assertEqual(self.ask(day=None)["missing_field"], "day")
        self.assertEqual(self.ask(subject="bio")["decision"], "CONFLICT")
        self.assertEqual(self.ask(subject="bio")["mask"], 3)
        self.assertEqual(self.ask(subject="szklo", scope="sosnowa")["reason"], "CANCELLED")
        self.assertEqual(self.ask(scope="sosnowa")["mask"], 3)
        self.assertEqual(self.ask(day="2027-02-01")["decision"], "ASK")
        self.assertEqual(self.ask(intent="ile")["reason"], "UNKNOWN_INTENT")
        self.write(self.cal, original | {"sources": original["sources"][0:1]})
        before = self.ask()
        self.assertEqual(before["value"], "2027-01-04")
        self.assertEqual(before["policy_sha256"], after["policy_sha256"])
        self.assertNotEqual(before["manifest_sha256"], after["manifest_sha256"])

    def test_manifest_digest_includes_negative_evidence_and_scopes(self):
        old = self.ask()
        other = self.ask(scope="sosnowa")
        spec = self.add_table(["N01,lipowa,odbior,bio,*,,,2027-01-15,date,"])
        new = self.ask()
        self.assertNotEqual(new["manifest_sha256"], old["manifest_sha256"])
        self.assertEqual(new["value"], old["value"])
        self.assertIn("REVIEWED_NO_CLAIM", [c["state"] for c in new["coverage"]])
        self.assertEqual(other, self.ask(scope="sosnowa"))
        (self.root / spec["path"]).unlink()
        self.assertEqual(self.ask()["reason"], "UNREAD_SOURCE")
        self.assertEqual(other, self.ask(scope="sosnowa"))

    def test_latest_check_date_and_changed_revision(self):
        self.assertEqual(self.ask(today="2100-01-01")["reason"], "STALE_SOURCE")
        self.assertEqual(self.ask(today="2024-12-31")["reason"], "STALE_SOURCE")
        (self.root / "firma.json").write_text("[]", "utf8")
        answer = self.ask()
        self.assertEqual(answer["reason"], "CHANGED_SOURCE")
        self.assertIsNone(answer["value"])
        self.assertEqual(answer["coverage"][0]["actual_sha256"], sha256(b"[]").hexdigest())

    def test_raw_prose_requires_review_and_exact_revision(self):
        self.assertEqual(self.limit()["reason"], "UNCONFIRMED_CLAIM")
        result = review(self.shop)
        self.assertEqual(result["pending"], ["aneks"])
        token = result["confirm"]
        with self.assertRaises(SourceError):
            confirm(self.shop, "NIE")
        self.assertEqual(self.approve(), token)
        with self.assertRaises(SourceError):
            confirm(self.shop, token)
        self.assertEqual(self.limit()["decision"], "CLARIFY")
        self.assertEqual(self.limit(condition="*")["decision"], "CLARIFY")
        for day, expected in (("2025-12-31", "14"), ("2026-01-01", "30"),
                              ("2026-12-31", "30"), ("2027-01-01", "14")):
            self.assertEqual(self.limit(day=day, condition="plomba")["value"], expected)
        self.assertEqual(self.limit(condition="otwarte")["value"], "14")
        self.assertEqual(self.limit(intent="koszt", subject="zwrot")["value"], "15.00")
        self.assertEqual(self.limit(intent="koszt", subject="ekspertyza")["value"], "49.50")
        self.assertEqual(self.limit(intent="koszt", subject="inne")["reason"], "UNREAD_SOURCE")
        data = self.read(self.shop)
        # Keep the second service only. Its approval must not unlock the first service.
        data["sources"][-1]["absent"].pop(0)
        self.write(self.shop, data)
        self.assertEqual(self.limit(intent="koszt", subject="zwrot")["reason"], "UNCONFIRMED_CLAIM")
        self.approve()
        self.assertEqual(self.limit(intent="koszt", subject="zwrot")["reason"], "UNREAD_SOURCE")
        self.assertEqual(self.limit(intent="koszt", subject="ekspertyza")["value"], "49.50")

    def test_empty_prose_never_counts_as_reviewed(self):
        data = self.read(self.shop)
        del data["sources"][-1]["claims"], data["sources"][-1]["absent"]
        self.write(self.shop, data)
        self.assertIsNone(review(self.shop)["confirm"])
        self.assertEqual(self.limit()["reason"], "UNCONFIRMED_CLAIM")

    def test_changed_prose_cannot_reuse_old_token(self):
        original = review(self.shop)["confirm"]
        (self.root / "aneks.txt").write_text("Zmieniono treść", "utf8")
        with self.assertRaises(SourceError):
            confirm(self.shop, original)
        self.assertIsNone(review(self.shop)["confirm"])
        self.assertEqual(self.limit()["reason"], "CHANGED_SOURCE")

    def test_bad_field_value_condition_date_unit_and_proof(self):
        original = self.read(self.shop)
        for key, value in (("start", "2025-01-01"), ("unit", "bool"), ("value", "3"),
                           ("condition", "*"), ("end", "2026-02-29"), ("scope", "inny")):
            data = copy.deepcopy(original)
            data["sources"][-1]["claims"][0][key] = value
            self.write(self.shop, data)
            with self.subTest(key=key), self.assertRaises(SourceError):
                self.limit()
        del original["sources"][-1]["claims"][0]["proof"]["condition"]
        self.write(self.shop, original)
        with self.assertRaises(SourceError):
            self.limit()

    def test_literal_utf8_evidence_for_each_field_in_all_readers(self):
        for manifest in (self.cal, self.shop):
            files = {s["id"]: self.root / s["path"] for s in self.read(manifest)["sources"]}
            for row in review(manifest)["claims"]:
                evidence = row["evidence"]
                raw = files[row["source_id"]].read_bytes()
                self.assertEqual(sha256(raw).hexdigest(), evidence["source_sha256"])
                for span in (evidence, *evidence["fields"].values()):
                    if span["span"] is not None:
                        a, b = span["span"]
                        self.assertEqual(raw[a:b].decode("utf8"), span["quote"])
                for field in COLUMNS[1:]:
                    self.assertEqual(evidence["fields"][field]["value"], row[field])

    def test_escaped_csv_and_json_strings(self):
        data = self.read(self.cal)
        data["units"]["opis"] = "text"
        self.write(self.cal, data)
        self.add_table(['D1,lipowa,opis,papier,*,,,"Łódź, ""papier""",text,'])
        out = self.ask(intent="opis")
        self.assertEqual(out["value"], 'Łódź, "papier"')
        self.assertEqual(out["evidence"][0]["fields"]["value"]["quote"], '"Łódź, ""papier"""')
        data = self.read(self.cal)
        value = 'Łódź, "papier" {łamane}'
        spec = data["sources"][1]
        path = self.root / spec["path"]
        items = self.read(path) + [dict(zip(COLUMNS, ("D2", "lipowa", "opis", "bio", "*", "", "",
                                                     value, "text", "")))]
        raw = json.dumps(items, ensure_ascii=True).encode()
        path.write_bytes(raw)
        spec["sha256"] = sha256(raw).hexdigest()
        self.write(self.cal, data)
        out = self.ask(intent="opis", subject="bio")
        self.assertEqual(out["value"], value)
        self.assertEqual(json.loads(out["evidence"][0]["fields"]["value"]["quote"]), value)


    def test_limit_is_applied_after_date_and_key_and_before_precedence(self):
        def row(n, day, *, start="2027-01-01", subject="papier"):
            return f"N{n},lipowa,odbior,{subject},*,{start},,2027-01-{day:02},date,"
        self.add_table([row(1, 5), row(2, 6), row(3, 7), row(4, 8, start="2027-01-02"),
                        row(5, 9, subject="szklo")])
        four = self.ask()
        self.assertEqual(four["decision"], "CONFLICT")
        self.assertEqual(four["mask"], 15)
        self.assertEqual(len(four["evidence"]), 4)
        five = self.ask(day="2027-01-02")
        self.assertEqual((five["decision"], five["reason"]), ("ASK", "TOO_MANY_CLAIMS"))
        self.assertEqual(five["count"], 5)
        self.assertEqual(five["slots"], ["N1", "N2", "N3", "N4", "W01"])

    def test_only_named_claim_is_replaced(self):
        digest = self.read(self.cal)["sources"][1]["sha256"]
        self.add_table([f"N,lipowa,odbior,bio,*,2027-01-01,2027-01-31,2027-01-15,date,W02@{digest}"], authority=["firma"])
        result = self.ask(subject="bio")
        self.assertEqual(result["decision"], "CONFLICT")
        self.assertEqual(result["slots"], ["G03", "N"])
        self.assertEqual([e["claim_id"] for e in result["replaced"]], ["W02"])
        # The file order cannot change either the mask or receipt.
        data = self.read(self.cal)
        data["sources"].reverse()
        self.write(self.cal, data)
        self.assertEqual(self.ask(subject="bio"), result)

    def test_invalid_revision_or_permission_or_target(self):
        data = self.read(self.cal)
        digest = data["sources"][0]["sha256"]
        for target, version, auth in (("G01", "0" * 64, ["gmina"]), ("G01", digest, []),
                                      ("G04", digest, ["gmina"]), ("G02", digest, ["gmina"]),
                                      ("E01", digest, ["gmina"])):
            self.write(self.cal, data)
            self.add_table([f"N,lipowa,odbior,papier,*,,,2027-01-15,date,{target}@{version}"],
                           authority=auth)
            with self.subTest(target=target), self.assertRaises(SourceError):
                self.ask()

    def test_revision_cycle(self):
        # The literal sources name claim IDs. Sidecar metadata binds their hashes.
        data = self.read(self.shop)
        sources = []
        for name, target in (("A", "B"), ("B", "A")):
            source = copy.deepcopy(data["sources"][-1])
            raw = (self.root / "aneks.txt").read_bytes() + f"Przepis zastępuje wpis {target}.".encode()
            (self.root / f"{name}.txt").write_bytes(raw)
            source.update(id=name, path=f"{name}.txt", sha256=sha256(raw).hexdigest(),
                          can_replace=[target])
            claim = source["claims"][0]
            claim["id"] = name
            claim["proof"]["replaces"] = "Przepis zastępuje wpis " + target
            sources.append(source)
        for src, dst in zip(sources, reversed(sources)):
            src["claims"][0]["replaces"] = dst["id"] + "@" + dst["sha256"]
        self.write(self.shop, data | {"sources": sources})
        with self.assertRaisesRegex(SourceError, "Cykl"):
            review(self.shop)

    def test_key_and_windows_are_strict(self):
        data = self.read(self.cal)
        first = data["sources"][0]
        for field, value in (("rank", 128), ("rank", True), ("expires", "2024-01-01"),
                             ("path", "../plik.csv"), ("path", "C:/file.csv"), ("sha256", None),
                             ("path", "firma.json"), ("path", "https://example.test/x.csv")):
            bad = [first | {field: value}] + data["sources"][1:]
            self.write(self.cal, data | {"sources": bad})
            with self.subTest(field=field), self.assertRaises(SourceError):
                self.ask()

    def test_malformed_snapshot_fails_without_an_answer(self):
        data = self.read(self.cal)
        file = self.root / "firma.json"
        for raw in (b'[{"id":"a","id":"b"}]', b'[{"id":"a"}]', b'{"value":NaN}',
                    b"[\xff]", b"[] []", b" " * ((1 << 20) + 1)):
            data["sources"][1]["sha256"] = sha256(raw).hexdigest()
            file.write_bytes(raw)
            self.write(self.cal, data)
            with self.assertRaises(SourceError):
                self.ask()

    def test_winner_ordering_rank_start_and_condition(self):
        self.add_table([
            "N1,lipowa,odbior,papier,*,2027-01-01,,2027-01-22,date,",
            "N2,lipowa,odbior,papier,wolne,2027-01-01,,2027-01-23,date,",
            "N3,lipowa,odbior,papier,*,2026-01-01,,2027-01-24,date,",
            "N4,lipowa,odbior,bio,*,2025-01-01,,2027-01-25,date,",
        ], rank=127)
        self.assertEqual(self.ask()["decision"], "CLARIFY")
        self.assertEqual(self.ask(condition="wolne")["value"], "2027-01-23")
        self.assertEqual(self.ask(condition="none")["value"], "2027-01-22")
        self.assertEqual(self.ask(subject="bio")["value"], "2027-01-25")


    def test_unknown_condition_never_gets_a_default_answer(self):
        self.approve()
        options = self.limit()["options"]
        self.assertEqual(options, ["otwarte", "plomba", "none"])
        for condition in ("Plomba", "plombaa", "plomba nienaruszona"):
            out = self.limit(condition=condition)
            self.assertEqual((out["decision"], out["reason"]), ("CLARIFY", "UNKNOWN_CONDITION"))
            self.assertEqual(out["options"], options)
            self.assertIsNone(out["value"])
        self.assertEqual(self.limit(condition="none")["value"], "14")
        data = self.read(self.shop)
        del data["conditions"]
        self.write(self.shop, data)
        self.approve()
        self.assertEqual(self.limit()["options"], ["plomba", "none"])
        self.assertEqual(self.limit(condition="inne")["reason"], "UNKNOWN_CONDITION")
        data["conditions"] = {"limit": ["plombaa"]}
        self.write(self.shop, data)
        with self.assertRaises(SourceError):
            review(self.shop)

    def test_normalize_polish_evidence_and_preserve_the_original_quote(self):
        for literal, value, unit, unit_quote, bad in (
            ("6 zł", "6.00", "PLN", "zł", "60.00"),
            ("12,30 zł", "12.30", "PLN", "zł", "12.00"),
            ("1 000 zł", "1000.00", "PLN", "zł", "1.00"),
            ("1\u00a0234,50 zł", "1234.50", "PLN", "zł", "234.50"),
            ("1\u202f000\u202f000 zł", "1000000.00", "PLN", "zł", "1.00"),
            ("11 stycznia 2027 r.", "2027-01-11", "date", "stycznia", "2027-01-01"),
            ("1 dnia", "1", "days", "dnia", "11"),
        ):
            with self.subTest(literal=literal):
                data = self.read(self.shop)
                src = data["sources"][-1]
                row = src["claims"][0]
                text = "Sklep Mewa. Od 1 września 2026 r. do 31 grudnia 2026 r.\n"
                text += "Na zwrot elektroniki wyłącznie wtedy, gdy plomba jest nienaruszona. " + literal
                raw = text.encode("utf8")
                (self.root / src["path"]).write_bytes(raw)
                src["sha256"] = sha256(raw).hexdigest()
                row.update(start="2026-09-01", value=value, unit=unit)
                row["proof"].update(start="Od 1 września 2026 r.", end="do 31 grudnia 2026 r.",
                                    value=literal, unit=unit_quote)
                data["units"]["limit"] = unit
                data["sources"] = [src]
                self.write(self.shop, data)
                self.approve()
                out = self.limit(condition="plomba", day="2026-09-01")
                self.assertEqual(out["value"], value)
                self.assertEqual(out["evidence"][0]["quote"], literal)
                self.assertEqual(self.limit(condition="plomba", day="2026-08-31")["decision"], "ASK")
                row["value"] = bad
                self.write(self.shop, data)
                with self.assertRaises(SourceError):
                    self.limit()

    def test_duplicate_or_renamed_service_column_is_rejected(self):
        manifest = self.read(self.shop)
        spec = manifest["sources"][1]
        path = self.root / spec["path"]
        old = path.read_bytes()
        for header in (b"service", b"scope", b"intent", b"subject_alias"):
            raw = old.replace(b"subject", header)
            spec["sha256"] = sha256(raw).hexdigest()
            path.write_bytes(raw)
            self.write(self.shop, manifest)
            with self.assertRaises(SourceError):
                self.limit(intent="koszt", subject="zwrot")

    def test_truncated_number_cannot_be_a_quote(self):
        data = self.read(self.shop)
        claim = data["sources"][-1]["claims"][0]
        claim.update(value="0")
        claim["proof"]["value"] = "0 dni"  # appears only as a suffix of "30 dni"
        self.write(self.shop, data)
        with self.assertRaisesRegex(SourceError, "cytatu"):
            review(self.shop)

    def test_partial_amounts_are_not_evidence(self):
        data = self.read(self.shop)
        src = data["sources"][-1]
        data["sources"] = [src]
        data["units"]["limit"] = "PLN"
        claim = src["claims"][0]
        original = (self.root / src["path"]).read_text("utf8")
        for full, fragment, value in (
                ("1 234 zł", "234 zł", "234.00"),
                ("1\u00a0234 zł", "1", "1.00"),
                ("1\u202f000 zł", "000 zł", "0.00"),
                ("- 6 zł", "6 zł", "6.00"),
                ("3/7 zł", "7 zł", "7.00"),
                ("3 ÷ 7 zł", "7 zł", "7.00"),
                ("3/7 zł", "3", "3.00"),
                ("6 zł 50 gr", "6 zł", "6.00"),
                ("6 zł i 50 groszy", "6", "6.00"),
                ("12,30 zł", "30 zł", "30.00"),
                ("12,30 zł", "12", "12.00"),
                ("1 23 zł", "1 23 zł", "1.00")):
            raw = original.replace("30 dni", full).encode()
            (self.root / src["path"]).write_bytes(raw)
            src["sha256"] = sha256(raw).hexdigest()
            claim.update(value=value, unit="PLN")
            claim["proof"].update(value=fragment, unit="zł")
            self.write(self.shop, data)
            with self.subTest(full=full, fragment=fragment), self.assertRaises(SourceError):
                review(self.shop)

    def test_external_link_cannot_be_exposed_by_review(self):
        with tempfile.TemporaryDirectory() as external:
            private = Path(external) / "aneks.txt"
            secret = "Nie wolno pokazać tego tekstu."
            private.write_text(secret, "utf8")
            alias = self.root / "skrot"
            try:
                alias.symlink_to(external, target_is_directory=True)
            except OSError:
                if os.name != "nt":
                    self.skipTest("Brak możliwości utworzenia dowiązania katalogu.")
                subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                                "$ErrorActionPreference='Stop'; New-Item -ItemType Junction "
                                "-Path $env:AIM_ALIAS -Target $env:AIM_SOURCE | Out-Null"],
                               env=dict(os.environ, AIM_ALIAS=str(alias), AIM_SOURCE=external),
                               check=True, timeout=30)
            try:
                data = self.read(self.shop)
                data["sources"][-1].update(path="skrot/aneks.txt", sha256=sha256(secret.encode()).hexdigest())
                self.write(self.shop, data)
                with self.assertRaisesRegex(SourceError, "dowiązań"):
                    review(self.shop)
            finally:
                if alias.is_symlink():
                    alias.unlink()
                else:
                    alias.rmdir()


    def test_calendar_days_cannot_hide_ranges_or_business_days(self):
        data = self.read(self.shop)
        src = data["sources"][-1]
        claim = src["claims"][0]
        original = (self.root / src["path"]).read_text("utf8")
        for full, fragment in (("8–14 dni", "14 dni"), ("8 — 14 dni", "14 dni"),
                               ("8–14 dni", "8"), ("14 dni roboczych", "14 dni"),
                               ("1 dnia roboczego", "1 dnia")):
            raw = original.replace("30 dni", full).encode()
            (self.root / src["path"]).write_bytes(raw)
            src["sha256"] = sha256(raw).hexdigest()
            claim["value"] = fragment.split()[0]
            claim["proof"].update(value=fragment, unit=full)
            self.write(self.shop, data)
            with self.subTest(full=full, fragment=fragment), self.assertRaises(SourceError):
                review(self.shop)

    def test_signed_on_and_valid_from_require_separate_proofs(self):
        data = self.read(self.shop)
        src = data["sources"][-1]
        original = (self.root / src["path"]).read_text("utf8")
        text = "Podpisano 10 grudnia 2025 r. " + original
        raw = text.encode("utf8")
        (self.root / src["path"]).write_bytes(raw)
        src["sha256"] = sha256(raw).hexdigest()
        claim = src["claims"][0]
        for start, quote in (("2026-01-01", "Podpisano 10 grudnia 2025 r."),
                             ("2026-12-31", "od 2026-01-01 do 2026-12-31")):
            claim["start"] = start
            claim["proof"]["start"] = quote
            self.write(self.shop, data)
            with self.subTest(quote=quote), self.assertRaises(SourceError):
                review(self.shop)

    def test_invalid_claim_for_another_service_blocks_inconsistent_file(self):
        self.approve()
        data = self.read(self.shop)
        source = data["sources"][1]
        path = self.root / source["path"]
        raw = path.read_bytes().replace(b"49.50,PLN", b"49.50,days")
        path.write_bytes(raw)
        source["sha256"] = sha256(raw).hexdigest()
        self.write(self.shop, data)
        with self.assertRaises(SourceError):
            self.limit(intent="koszt", subject="zwrot")

    def test_replacement_cannot_silently_change_the_condition(self):
        data = self.read(self.cal)
        digest = data["sources"][0]["sha256"]
        self.add_table([f"N,lipowa,odbior,bio,wyjatek,2027-01-01,,2027-01-15,date,G03@{digest}"],
                       authority=["gmina"])
        # A specific exception and a general rule can coexist, but the
        # exception is not authorized to suppress the rule for everyone.
        with self.assertRaisesRegex(SourceError, "innego faktu lub warunku"):
            self.ask(subject="bio", condition="none")

    def test_supersession_chain_and_expiry(self):
        digest = self.read(self.cal)["sources"][0]["sha256"]
        mid = self.add_table([f"M,lipowa,odbior,szklo,*,2027-01-01,2027-01-03,2027-01-15,date,G02@{digest}"],
                             name="mid", authority=["gmina"])
        self.add_table([f"N,lipowa,odbior,szklo,*,2027-01-01,2027-01-05,2027-01-16,date,M@{mid['sha256']}"],
                       authority=["mid"])
        self.assertEqual(self.ask(subject="szklo")["slots"], ["N"])
        self.assertEqual(self.ask(subject="szklo", day="2027-01-04")["decision"], "CONFLICT")
        self.assertEqual(self.ask(subject="szklo", day="2027-01-06")["value"], "2027-01-13")

    def test_disputed_cancellation(self):
        self.add_table(["N,sosnowa,odbior,szklo,*,2027-01-01,2027-01-31,2027-01-16,date,"],
                       scopes=("sosnowa",))
        result = self.ask(scope="sosnowa", subject="szklo")
        self.assertEqual(result["decision"], "CONFLICT")
        self.assertEqual(result["slots"], ["N", "W03"])
        self.assertEqual(result["mask"], 3)


class PolicyTests(unittest.TestCase):
    def test_prepared_track_a_without_expected_answers(self):
        self.check_track("tor-a.json", 19, "e4c491b485dcb03d9bad672146535a8a20975747ebeb341d93b5bdb97244d9c6")

    def test_prepared_track_b_after_unblinding(self):
        self.check_track("tor-b.json", 39, "39978a533304931fd255346ed64b87b4b92f3566111170c954f6a012e7ec99ee")

    def check_track(self, filename, count, checksum):
        raw = (DEMO / filename).read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), checksum)
        cases = json.loads(raw)["przypadki"]
        self.assertEqual(len(cases), count)
        for case in cases:
            expected = case["oczekiwane"]
            clean = {k: case[k] for k in ("dzien", "dokumenty", "dokumenty_bez_faktu",
                                           "klucz_pytania", "twierdzenia")}
            with self.subTest(case=case["id"]):
                for permutation in itertools.permutations(case["twierdzenia"]):
                    actual = evaluate_prepared(clean | {"twierdzenia": permutation})
                    self.assertEqual(actual["kod"], expected["kod"])
                    self.assertEqual(actual["dokumenty"], expected["dokumenty"])
                self.assertEqual(evaluate_prepared({"dzien": case["dzien"], "dokumenty": case["dokumenty"]})
                                 ["powod"], "UNCONFIRMED_CLAIM")
        broken = copy.deepcopy(cases[0])
        broken["twierdzenia"][0]["zakres_bajtow"][0] += 1
        with self.assertRaises(SourceError):
            evaluate_prepared(broken)

    @staticmethod
    def reference(data, missing):
        if not data:
            return [0, 0]
        def priority(r):
            return r["rank"], r["start"], not missing and r["condition"] != "*"
        top = max(map(priority, data))
        best = [r for r in data if priority(r) == top]
        mask = sum(1 << i for i, r in enumerate(data) if priority(r) == top)
        if missing and any(r["condition"] != "*" for r in best):
            return [2, mask]
        if len({r["value"] for r in best}) > 1:
            return [3, mask]
        return [4 if best[0]["value"] == "!cancel" else 1, mask]

    def test_policy_model_matches_independent_reference(self):
        rng = random.Random(1903)
        rows, expected = [], []
        for i in range(4000):
            options = [dict(value=rng.choice(("!cancel", "42", "31", "42")),
                            rank=rng.choice((0, 1, 127) if i % 2 else (1,)),
                            start=rng.choice(("", "2025-01-01", "2026-01-01") if i % 3 else ("",)),
                            condition=rng.choice(("*", "wyjatek"))) for _ in range(i % 5)]
            missing = rng.choice((True, False))
            rows.append(policy_row(options, missing))
            expected.append(self.reference(options, missing))
        self.assertEqual({y[0] for y in expected}, set(range(5)))
        self.assertIn([3, 15], expected)
        for blob, ext in zip(policy_pair(), (".safetensors", ".onnx")):
            program = FrameProgram(blob, ext)
            out, size, status = program.run(np.array(rows + [[0, 128] + [0] * 15], dtype=np.uint8))
            self.assertTrue((status[:-1] == 0).all() and (size[:-1] == 2).all())
            self.assertEqual((status[-1], size[-1]), (1, 0))
            self.assertEqual(out[:-1].tolist(), expected)
        if shutil.which("node"):
            self.check_wasm(rows, expected)

    def check_wasm(self, rows, expected):
        program = FrameProgram(policy_pair()[0], ".safetensors")
        wasm, meta = compile_plan(program.plan, program.networks)
        js = """
const data=JSON.parse(require('fs').readFileSync(0,'utf8'));
const mod = new WebAssembly.Module(new Uint8Array(data.wasm));
const {run,memory} = new WebAssembly.Instance(mod).exports;
const bytes = new Uint8Array(memory.buffer);
const outputs = data.rows.map(row => {
  bytes.set(row);
  if(run()!==2) throw Error('Wasm row rejected');
  return [bytes[data.at],bytes[data.at+1]];
});
console.log(JSON.stringify(outputs));
"""
        proc = subprocess.run(["node", "-e", js], input=json.dumps(dict(rows=rows, wasm=list(wasm), at=meta["at"])),
                              capture_output=True, text=True, timeout=30, check=True)
        self.assertEqual(json.loads(proc.stdout), expected)
