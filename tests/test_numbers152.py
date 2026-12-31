"""Signed record inputs and exact conversion from a decimal JSON literal."""
import unittest
from pathlib import Path
import numpy as np
from aim_lang.learn.diff import compare
from aim_lang.records.extensions import compile_pair
from aim_lang.tools.page import fields
from aim_lang.records.schema import Schema
from aim_lang.tools.tool import Tool
from aim_lang.frames.program import FrameProgram

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = "record R { t: i16le } frame r:R output 6 { print r.t }"


class Signed(unittest.TestCase):
    def test_entire_domain_both_engines_and_schema(self):
        pair = compile_pair(PROGRAM)
        self.assertTrue(fields(pair[0],2)[0]["signed"])
        incoming = np.arange(-32768,32768,dtype="<i2").view(np.uint8).reshape(-1,2)
        for raw, ext in zip(pair,(".safetensors",".onnx")):
            model = FrameProgram(raw,ext)
            for batch in np.array_split(incoming,16):
                out,size,status = model.run(batch)
                self.assertFalse(status.any())
                self.assertEqual([bytes(r[:n]) for r,n in zip(out,size)],
                                 [str(n).encode() for n in batch.view("<i2").reshape(-1)])
        schema = Schema(PROGRAM)
        self.assertEqual(schema.encode({"t":-23}),b"\xe9\xff")
        self.assertEqual(schema.read_csv("t\n-32768\n0\n32767"),[b"\0\x80",b"\0\0",b"\xff\x7f"])
        self.assertEqual(schema.json_schema()["properties"]["t"]["minimum"],-32768)
        self.assertIn('"-"',schema.grammar())
        for value in (True,32768,-32769,1.3):
            with self.assertRaises(ValueError):
                schema.encode({"t":value})

    def test_signed_arrays_diff_and_invalid_action(self):
        schema = Schema("record R { t:[i16le;2] } frame r:R output 7 {print abs(r.t[1])}")
        self.assertEqual(schema.encode({"t":[-5,25]}),bytes([251,255,25,0]))
        old = compile_pair(PROGRAM)
        new = compile_pair(PROGRAM.replace("print r.t","print abs(r.t)"))
        self.assertEqual(compare(old,new,domain={"t":[-2,3]})["checked"],5)
        for effect in ("changes","reads"):
            with self.assertRaises(ValueError):
                compile_pair(PROGRAM.replace("frame",f"action op(t:0..=2) {effect} frame"))

    def test_temperature_and_exact_scale(self):
        folder = ROOT/"demos/mroz"
        tool = Tool(folder/"settings.json")
        raw = (folder/"przyklad.json").read_bytes()
        def run(number):
            return tool.evaluate(raw.replace(b"-2.3",number.encode()),at=None,mode="fixture")
        self.assertEqual(run("-2.3")["input_bytes"],[233,255])
        self.assertEqual(run("-23e-1")["output_text"],"-2,3 °C · poniżej zera")
        for value in ("-2.31","-2.3000000000000000000000000000000001","-100.1","71","true","null",'"-2.3"',"1e9999999"):
            with self.assertRaises(ValueError, msg=value):
                run(value)
        self.assertEqual(run("0.0")["fields"],{"t":0})

    def test_rate_no_silent_rounding(self):
        folder = ROOT/"demos/kurs"
        tool = Tool(folder/"settings.json")
        raw = (folder/"przyklad.json").read_bytes()
        def run(value):
            return tool.evaluate(raw.replace(b"4.2305",value),at=None,mode="fixture")
        self.assertEqual(run(b"4.2305")["output_text"], "100 EUR = 423,05 PLN")
        for amount in (b"4.23051", b"4.2305000000000000000001", b"-1", b"100.0001"):
            with self.assertRaises(ValueError):
                run(amount)
