"""Synthetic fixtures only. No human sessions are reported by this test."""
import json
from pathlib import Path
import tempfile
import unittest

from aim_lang.chat import study


def uid(k):
    return f"{k:032x}"


def row(i):
    item = dict(group=uid(i), consent=True, human=True, chat_ms=2300, form_ms=3200,
                chat_edits=0, form_edits=1, form_ok=1)
    for k in (*study.BASES, "candidate"):
        item[k] = dict.fromkeys(("ok", *study.ERRORS), 0)
    item["candidate"]["ok"] = 1
    return item


class Study(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "ledger.db"
        self.path = self.db.with_suffix(".json")
        models = dict(zip(study.BASES, map(uid, range(4, 8))))
        self.plan = dict(train=[uid(1)], comparison=[uid(2)], final=[uid(3)], models=models,
                         candidates=[uid(8), uid(9)])

    def save(self, data):
        self.path.write_text(json.dumps(data))
        return self.path

    def look(self, i, j):
        data = dict(models=self.plan["models"], candidate=uid(j), rows=[row(i)])
        stage = "comparison" if i == 2 else "final"
        return study.evaluate(self.db, stage, self.save(data))

    def test_limit_survives_rename_and_final_freezes_both(self):
        study.prepare(self.db, self.save(self.plan))
        with self.assertRaises(FileExistsError):
            study.prepare(self.db, self.path)
        with self.assertRaises(ValueError):
            self.look(3, 8)
        with self.assertRaises(ValueError):
            self.look(2, 9)
        self.assertFalse(self.look(2, 8)["sufficient"])
        self.path = self.db.with_name("copy.json")
        with self.assertRaises(ValueError):
            self.look(2, 8)
        self.assertEqual(self.look(2, 9)["disclosures"], 2)
        with self.assertRaises(ValueError):
            self.look(2, 9)
        self.assertEqual(self.look(3, 8)["disclosures"], 3)
        with self.assertRaises(ValueError):
            self.look(3, 9)

    def test_leakage_and_undeclared_inputs(self):
        for k in ("train", "comparison", "final"):
            with self.assertRaises(ValueError):
                study.check_plan({**self.plan, k:self.plan[k]+[uid(1)]})
        for extra in (dict(human=False), dict(consent=1), dict(transcript="secret"),
                      dict(group=uid(2)), dict(chat_ms=0), dict(form_ok=2)):
            with self.assertRaises(ValueError):
                study.score([{**row(1), **extra}], [uid(1)])
        with self.assertRaises(ValueError):
            study.score([row(1), row(1)], [uid(1), uid(2)])
        self.path.write_text('{"consent":false,"consent":true}')
        with self.assertRaises(ValueError):
            study.read(self.path)

    def test_12_saved_30_lost(self):
        rows = [row(i) for i in range(240)]
        for i, r in enumerate(rows):
            r["active"]["ok"] = int(i >= 40)
            r["candidate"]["ok"] = int(i < 12 or i >= 70)
        report = study.score(rows, list(map(uid, range(240))))
        pair = report["comparisons"]["active"]
        self.assertEqual((pair["fixed"], pair["broken"]), (12, 30))
        self.assertLess(pair["lower_gain"], 0)
        self.assertFalse(report["sufficient"])
        self.assertEqual(report["median_chat_minus_form_ms"], -900)

    def test_no_promotion_even_with_gain_and_no_hidden_regression(self):
        rows = [row(i) for i in range(2000)]
        ids = list(map(uid, range(len(rows))))
        result = study.score(rows, ids)
        self.assertTrue(result["sufficient"])
        self.assertFalse(result["promotion"])
        for r in rows:
            r["candidate"]["unnecessary"] = 1
        self.assertFalse(study.score(rows, ids)["sufficient"])
