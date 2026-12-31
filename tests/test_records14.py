"""AIM 13.1 — składnia, pełne bufory, 24 bity, źródłowe klucze CSV."""
from pathlib import Path
import unittest

import numpy as np

from aim_lang.tools.csv_lookup import inspect_csv, load
from aim_lang.learn.diff import compare
from aim_lang.records.extensions import compile_pair
from aim_lang.records.source import Record
from aim_lang.records.resolve import resolve
from aim_lang.core.contracts import save_tensors
from aim_lang.core.compiler import compile_source
from aim_lang.frames.compiler import compile_frames
from aim_lang.frames.program import FrameProgram

SHOP = Path(__file__).resolve().parents[1]/"demos"/"shopify"


def programs(source):
    return [FrameProgram(raw, ext) for raw, ext in zip(compile_pair(source), (".safetensors", ".onnx"))]


class Records14(unittest.TestCase):
    def test_else_if_all_256_inputs_include_padding_and_short_circuit(self):
        a = 'if r.x == 0 { print "zero" } '
        b = 'if 100 / r.x > 3 { print "a" } '
        c = 'if r.x <= 250 { print "OK" } else { print "!" }'
        prefix = "record R { x:u8 } frame r:R output 5 { "
        short = prefix + a+"else "+b+"else "+c+' print "." }'
        nested = prefix + a+"else { "+b+"else { "+c+' } } print "." }'
        data = np.arange(256, dtype=np.uint8).reshape(-1, 1)
        for compact, explicit in zip(programs(short), programs(nested), strict=True):
            actual = compact.run(data)
            for x, y in zip(actual, explicit.run(data), strict=True):
                np.testing.assert_array_equal(x, y)
            self.assertFalse(actual[2].any())
            self.assertEqual(actual[0].shape, (256, 5))
            self.assertEqual([bytes(x[:n]) for x, n in zip(actual[0], actual[1])],
                             [b"zero." if not i else b"a." if 100//i > 3 else b"OK." if i <= 250
                              else b"!." for i in range(256)])
        with self.assertRaises(ValueError):
            compile_pair(short.replace("output 5", "output 4"))

    def test_else_if_in_sequence_and_plain_frame(self):
        a = 'if x < 42 { print "a" } else if x < 99 { print "bb" } else { print "c" }'
        b = a.replace("else if", "else { if")+" }"
        frame = "frame row:[u8;1] output 3 { let x = row[0] "
        self.assertEqual(compile_frames(frame+a+' print "!" }'), compile_frames(frame+b+' print "!" }'))
        self.assertEqual(save_tensors(compile_source("for x in input { "+a+' print "!" }')),
                         save_tensors(compile_source("for x in input { "+b+' print "!" }')))
        with self.assertRaises(ValueError):
            compile_pair("record R { x:u8 } frame r:R output 1 { if true {} else if {} }")

    def test_u24le_scalar_arrays_layout_and_range(self):
        code = ("record R { p:u8 t:[u24le;2] y:u16le } frame r:R output 16 "
                "{ print r.t[0] print r.t[1] }")
        limits = (0, 255, 256, 65535, 65536, 16777215)
        rows = np.array([list(b'\x11'+v.to_bytes(3, 'little')+v.to_bytes(3, 'little')+b'\xaa\xff')
                         for v in limits], np.uint8)
        self.assertEqual(Record(code, ".").layout()["y"]["offset"], 7)
        for model in programs(code):
            out, count, status = model.run(rows)
            self.assertFalse(status.any())
            self.assertEqual([bytes(x[:n]) for x, n in zip(out, count)], [str(v).encode()*2 for v in limits])
        for bad in ("u24", "u24be", "[u24le;1366]"):
            with self.assertRaises(ValueError):
                compile_pair(code.replace("u24le", bad))

    def test_high_byte_controls_domain_and_diff_without_materializing_it(self):
        code = """record R { t:u24le? in 65535..65538 }
        decide r:R { propose i from 0..2 check i + 65535 >= r.t minimize i else infeasible }"""
        r = resolve(code, {}, variants=True)
        self.assertEqual([v["choices"] for v in r["variants"]], [[0], [1], []])
        with self.assertRaises(ValueError):
            resolve(code, {"t": 65534})
        top = code.replace("65535..65538", "16777214..16777216").replace("+ 65535", "+ 16777214")
        self.assertEqual(resolve(top, {"t": 16777215})["choices"], [1])
        frame = "record R { q:u24le } frame r:R output 1 { emit 0 }"
        pair = compile_pair(frame)
        self.assertEqual(compare(pair, pair, limit=1)["total"], 16777216)
        changed = compile_pair(frame.replace("emit 0", "if r.q == 16777215 { emit 1 } else { emit 0 }"))
        report = compare(pair, changed, domain={"q": [16777214, 16777216]})
        self.assertEqual(report["changed"], 1)
        self.assertEqual(report["runs"][0]["start"], 1)


class CsvCheck(unittest.TestCase):
    def setUp(self):
        self.base = load(SHOP/"przed.csv")
        self.roles = dict(key="SKU", read=["Stan"], write=["Nowy"])

    def test_only_read_column_changed(self):
        r = inspect_csv(self.base, load(SHOP/"odczyt.csv"), **self.roles)
        self.assertEqual(r["changed"], 0)
        self.assertEqual(r["ignored"], [dict(key="000154", column="Stan", reason="read")])
        self.assertIn("Nowy", r["message"])
        self.assertIn("Zero zmian", r["message"])

    def test_sort_stable_keys_equal_quantities_and_changed_revision(self):
        after = load(SHOP/"poprawka.csv")
        r = inspect_csv(self.base, after, **self.roles)
        self.assertEqual(r["changes"], [dict(key="000154", column="Nowy", before="", after="3")])
        self.assertNotEqual(r["revision"], inspect_csv(self.base, after.replace("Spodnie", "Test"), **self.roles)["revision"])
        self.assertEqual(inspect_csv(self.base, after.replace(",3", ",0"), **self.roles)["changed"], 1)
        for model in programs((SHOP/"zmiana.aim").read_text("utf8")):
            out, n, status = model.run(np.array([[8, 0, 0, 3, 0, 0], [8, 0, 0, 8, 0, 0]], np.uint8))
            self.assertEqual(out.tolist(), [[1], [0]])
            self.assertTrue((n == 1).all() and not status.any())

    def test_bom_quoted_newline_and_empty_is_not_zero(self):
        original = '\ufeffSKU;Nazwa;Stan;Nowy\r\n"001";"typ;\r\nA";9;5\r\n'
        r = inspect_csv(original, original.replace(";9;5", ";9;"), delimiter=";", **self.roles)
        self.assertEqual(r["changed"], 0)
        self.assertEqual(r["ignored"][0]["reason"], "empty")

    def test_duplicates_bad_headers_bad_key_and_shape_are_not_silent(self):
        for after in (self.base.replace("000154", "154"), self.base.replace("000154", "00154"),
                      self.base.replace("000154", ""), self.base.replace("Stan", "Nowy"),
                      self.base.replace("8,", "8,0,0"), self.base + '"oops'):
            with self.assertRaises(ValueError):
                inspect_csv(self.base, after, **self.roles)
        with self.assertRaisesRegex(ValueError, "rozłączne"):
            inspect_csv(self.base, self.base, key="SKU", read=["Stan"], write=["Stan"])
