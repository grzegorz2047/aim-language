from hashlib import sha256
import json
from pathlib import Path
import unittest

from tools.text9_score import FIELDS, damage, measure, interval, evaluate
from aim_lang.text.editor import Editor
from aim_lang.text.profile import words


class Evaluation9(unittest.TestCase):
    def test_external_report_follows_frozen_protocol(self):
        path = Path(__file__).resolve().parents[1] / "examples/evaluation9"
        raw = (path/"protocol.json").read_bytes()
        plan = json.loads(raw)
        report = json.loads((path/"results.json").read_bytes())
        self.assertEqual(report["lock"], sha256(raw).hexdigest())
        self.assertGreaterEqual(plan["plan"]["splits"]["target"]["n"],500)
        for key,d in report["profiles"].items():
            self.assertEqual(d["reference"], plan["reference"][key])
            self.assertGreaterEqual(d["all"]["n"],2000)
            for m, r in d["all"]["scores"].items():
                self.assertLessEqual(r["hit"],r["need"])
                self.assertLessEqual(r["harm"],r["correct"])
                self.assertEqual(r["accuracy"], r["hit"]/max(1,r["need"]))
                self.assertEqual(r["false_change"], r["harm"]/r["correct"])
                self.assertLessEqual(r["whole"],d["all"]["n"])

    def test_input_and_evaluation(self):
        s = "W piątek sąd. #żółw ą@ć.pl"
        self.assertEqual(damage(s, 0), s)
        self.assertEqual(damage(s, 1), "W piatek sad. #żółw ą@ć.pl")
        self.assertEqual(damage(s, .4),damage(s, .4))
        reference = Editor()
        rows = reference.scan(damage(s,1))
        measurement = dict(zip(FIELDS,measure(words(s),rows)))
        self.assertEqual(measurement["need"],2)
        with self.assertRaises(ValueError):
            measure(words(s), rows[:-1])
        table = evaluate(reference,[s,s],1)
        self.assertEqual(interval(table,"network","network","hit","need"),[0,0,0])
        self.assertIsNone(interval(evaluate(reference,[s],0),"ngram","dictionary","hit","need"))
