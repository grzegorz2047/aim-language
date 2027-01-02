"""Source preview must cover date boundaries and conditions even before the first lesson."""
from datetime import date
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.assistant.core import MANIFEST, Project, digest, encode, initialize
from aim_lang.assistant.refresh import refresh


class PreviewTests(unittest.TestCase):
    def setUp(self):
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        self.root = Path(tree.name) / "Kurs"
        initialize(self.root)
        self.project = Project(self.root)
        self.file = self.root / "propozycja.json"

    def test_future_and_end_boundaries_and_proof_only(self):
        old = json.loads((self.root / "zmiany.json").read_bytes())[0]
        self.file.write_bytes(encode([old, dict(old, id="ZB2", value="Sala 99",
                                                start="2027-01-12", end="2027-01-31")]))
        result = refresh(self.project, "zmiany", file=self.file)
        self.assertEqual(result["added"][0]["id"], "ZB2")
        self.assertEqual({(d["day"], d["before"]["value"], d["after"]["value"])
                          for d in result["changes"]}, {("2027-01-12", "Sala 12", "Sala 99")})
        self.assertEqual({d["day"] for d in result["proof_changes"]}, {"2027-01-11"})
        refresh(self.project, "zmiany", file=self.file, confirm=result["confirm"])
        self.file.write_bytes(encode([old]))
        removed = refresh(self.project, "zmiany", file=self.file)
        self.assertEqual(removed["removed"][0]["id"], "ZB2")
        self.assertEqual(removed["changes"][0]["after"]["value"], "Sala 12")

    def test_named_condition_without_lesson_and_expiry(self):
        rows = json.loads((self.root / "cennik.json").read_bytes())
        discount = dict(rows[0], id="S", value="10.00", condition="student")
        self.file.write_bytes(encode(rows + [discount]))
        args = dict(file=self.file)
        class January(date):
            @classmethod
            def today(cls):
                return cls(2027, 1, 1)
        with patch("aim_lang.assistant.refresh.date", January), patch("aim_lang.assistant.sources.date", January):
            confirmed = refresh(self.project, "cennik", **args)
            refresh(self.project, "cennik", **args, confirm=confirmed["confirm"])
            self.file.write_bytes(encode(rows + [dict(discount, value="500.00")]))
            new = refresh(self.project, "cennik", **args)
        self.assertIn("2027-01-11", new["warnings"][0])
        self.assertEqual(new["changed"][0]["before"]["value"], "10.00")
        self.assertIn(("student", "10.00", "500.00"), {
            (d["condition"], d["before"]["value"], d["after"]["value"]) for d in new["changes"]})

    def test_retry_after_disk_error_and_incomplete_file(self):
        file = self.root / "nowa-sala.json"
        old = (self.root / MANIFEST).read_bytes()
        target = self.root / ("aktualizacja-" + digest(file.read_bytes()) + ".json")
        target.write_bytes(b"[")
        code = refresh(self.project, "zmiany", file=file)["confirm"]
        with patch("aim_lang.assistant.core.os.replace", side_effect=OSError("dysk")):
            with self.assertRaises(OSError):
                refresh(self.project, "zmiany", file=file, confirm=code)
        self.assertEqual((self.root / MANIFEST).read_bytes(), old)
        refresh(self.project, "zmiany", file=file, confirm=code)
        self.assertEqual(target.read_bytes(), file.read_bytes())

    def test_moving_a_claim_between_publishers_is_a_removal_and_addition(self):
        prices = json.loads((self.root / "cennik.json").read_bytes())
        changed = self.root / "dodatkowy.json"
        moved = prices.pop()
        # Both selected sources cover B. Keep the claim ID and all fields unchanged.
        self.file.write_bytes(encode(prices))
        changes = json.loads((self.root / "zmiany.json").read_bytes())
        changed.write_bytes(encode(changes + [moved]))
        preview = refresh(self.project, "cennik", file=self.file, also=[f"zmiany={changed}"])
        self.assertEqual(preview["removed"][0]["source_id"], "cennik")
        self.assertEqual(preview["added"][0]["source_id"], "zmiany")
        self.assertEqual(preview["changed"], [])

    def test_two_in_place_edits_name_the_other_document(self):
        for name in ("zmiany.json", "cennik.json"):
            file = self.root / name
            file.write_bytes(file.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "zmiany.*--also"):
            refresh(self.project, "cennik", file=file)
