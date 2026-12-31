from pathlib import Path
import tempfile
import unittest

import numpy as np

from aim_lang.records.extensions import compile_pair
from tests.test_pipeline import BASE, models, row


class NamedPorts(unittest.TestCase):
    def test_71_match(self):
        pair = models((BASE / "ticket.aim").read_text("utf8"))
        for model in pair:
            ok = model.run(np.frombuffer(row(), np.uint8))
            self.assertEqual((ok[2], ok[4][4]), (0, 6))
            denied = model.run(np.frombuffer(row([3,3,4], 5), np.uint8))
            self.assertEqual((denied[2], denied[4][0], denied[6]), (6, 2, 1))
            self.assertEqual(denied[1], 0)
            self.assertFalse(denied[5].any())

    def test_71_match_total_and_typed(self):
        text = (BASE / "ticket.aim").read_text("utf8")
        for old, new in [("UNKNOWN => review", ""), ("UNKNOWN", "FEASIBLE"),
                         ("UNKNOWN", "OPTIMAL"), ("UNKNOWN => review", "UNKNOWN => continue"),
                         ("schedule.finish", "schedule.cost"), ("continue", "bogus")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                compile_pair(text.replace(old, new), BASE)

    def test_71_decide(self):
        source = '''pipeline Pack input 28 {
            step d from "../decisions/crate.aim" (input)
            match d.verdict { UNKNOWN => review FEASIBLE => review
                              INFEASIBLE => refuse OPTIMAL => continue }
            step t from "../decisions/order.aim" (input[0:6], d.cost as u16le)
            return t report d
        }'''
        data = np.loadtxt(BASE.parent / "decisions/crate.csv", delimiter=",", dtype=np.uint8)[0]
        for model in models(source):
            self.assertEqual(model.run(data)[2], 0)
        with self.assertRaises(ValueError):
            models(source.replace(" FEASIBLE => review", ""))
        for model in models(source.replace("OPTIMAL => continue", "OPTIMAL => review")):
            result = model.run(data)
            self.assertEqual((result[2], result[1]), (7, 0))

    def test_72_lengths_utf8(self):
        src = (BASE / "variable.aim").read_text("utf8")
        for m in models(src):
            for i, out in enumerate(("", "A", "ł")):
                self.assertEqual(m.test(bytes([i])), out.encode("utf8"))
        for bad in ["letter[0:3]", "letter.length", "letter.length as u8", "letter.typo"]:
            with self.assertRaises(ValueError):
                compile_pair(src.replace("letter.length as u16le", bad), BASE)
        for m in models(src.replace(".padded", "")):
            self.assertEqual(m.test(b"\0"), 5)

    def test_72_length_cannot_wrap(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "long.aim").write_text(
                "record F {n:u8} frame f:F output 256 {" + "emit 0 " * 256 + "}")
            (root / "echo.aim").write_text("record E {n:u8} frame e:E output 1 { emit e.n }")
            src = '''pipeline L input 1 {
                step a from "long.aim" (input)
                step b from "echo.aim" (a.length as u8)
                return b
            }'''
            for m in models(src, root):
                self.assertEqual(m.test(b"\0"), 5)
