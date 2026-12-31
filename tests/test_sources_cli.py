"""18.4 • publiczny format przypadków i komunikaty użytkownika."""
from pathlib import Path
import tempfile
import unittest
import json

from aim_lang.assistant.sources_cli import main, check_cases, describe

ROOT = Path(__file__).resolve().parents[1]
CALENDAR = ROOT / "demos/zrodla19/kalendarz.json"
SAMPLES = ROOT / "demos/odbior19/pytania.json"


class SourcesCli(unittest.TestCase):
    def test_calendar(self):
        suite = check_cases(CALENDAR, SAMPLES)
        self.assertEqual(suite["passed"], 4, suite)

    def test_printed_proof(self):
        from aim_lang.assistant.sources import query
        got = query(CALENDAR, scope="lipowa", intent="odbior", subject="papier", day="2027-01-01")
        visible = describe(got)
        self.assertIn("2027-01-11", visible)
        self.assertTrue(got["evidence"])
        for proof in got["evidence"]:
            self.assertIn(proof["claim_id"], visible)

    def test_wrong_expected_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "proba.json"
            row = json.loads(SAMPLES.read_text("utf8"))[0]
            row["expect"]["value"] = "2027-01-04"
            sample.write_text(json.dumps([row]), "utf8")
            self.assertEqual(check_cases(CALENDAR, sample)["passed"], 0)
            for value in ([], [{}], [{"query": {}, "expect": {}}]):
                sample.write_text(json.dumps(value), "utf8")
                with self.assertRaises(ValueError):
                    check_cases(CALENDAR, sample)
