"""AIM 17.5–18.0. Typ pola z zakresem, progi i jawny dostęp przez raw()."""
import json
from pathlib import Path
import re
import unittest

import numpy as np

from aim_lang.records.extensions import Artifact, compile_pair, FORMATS
from aim_lang.records.measures import parse_decimal, validate_measure
from aim_lang.records.source import Record


TEMP = 't: i16le scale 10 unit "°C" in -60.0..=60.0'
MASS = 'm: u16le scale 1000 unit "kg" also "g" 1 in 0.001..=10.000'


def program(fields, body='print "OK"', declarations=""):
    return f"record R {{ {fields} }} {declarations} frame p:R output 32 {{ {body} }}"


class MeasureTests(unittest.TestCase):
    def run_pair(self, source, samples):
        data = np.array([list(row) for row, _ in samples], dtype=np.uint8)
        for raw, ext in zip(compile_pair(source), FORMATS, strict=True):
            with self.subTest(format=ext):
                artifact = Artifact(raw, ext)
                out, length, status = artifact.run(data)
                self.assertEqual(status.tolist(), [0] * len(samples))
                self.assertEqual([bytes(row[:n]) for row, n in zip(out, length)],
                                 [expected.encode() for _, expected in samples])

    def test_exact_decimal_conversion_and_length(self):
        for text, scale, raw in (("4", 10000, 40000), ("-7.40", 10, -74),
                                 ("0.520", 1000, 520), ("-0.00", 1, 0),
                                 ("0.000001", 1000000, 1), ("1." + "0"*62, 1, 1)):
            self.assertEqual(parse_decimal(text, scale), raw)
        for value in (1, True, 2.0, None, "", "1,2", "1.01", " 1", "1 ", "1e2", ".1", "0.",
                      "+1", "-00.0", "０.０", "1\n", "1."+"0"*63, "1."+"0"*60+"1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_decimal(value, 10)
        for scale in (None, True, 0, -1, 2, 20, 1.0, 10000000):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                parse_decimal("0", scale)

    def test_reject_incomplete_inconsistent_or_untyped_measure_metadata(self):
        spec = dict(low=1, high=10000, unit="kg", scale=1000, units={"kg": 1000, "g": 1})
        validate_measure("m", spec, 0, 65535)
        validate_measure("m", dict(low=0, high=0), 0, 65535)
        for change in (dict(low=True), dict(high=999999), dict(low=10001), dict(low=-1),
                       dict(unit=None), dict(unit="mg"), dict(units={"kg": 10}),
                       dict(units={"kg": 1000, "g": True}), dict(units={"kg": 1000, "": 1}),
                       dict(units={"kg": 1000, "kg\n": 1}), dict(units=[1000]), dict(extra=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_measure("m", {**spec, **change}, 0, 65535)
        for key in spec:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                validate_measure("m", {k: v for k, v in spec.items() if k != key}, 0, 65535)

    def test_layout_unchanged_and_every_declaration_checked_once(self):
        source = program(f"{MASS}, {TEMP}, x:u24le in 0..=1234567, v:[u8;2]",
                         "print raw(p.t) print raw(p.t)")
        parsed = Record(source, ".")
        plan = parsed.parse()
        self.assertEqual(plan.version, 3)
        self.assertEqual(parsed.measures, {
            "m": {"low": 1, "high": 10000, "scale": 1000, "unit": "kg",
                  "units": {"kg": 1000, "g": 1}},
            "t": {"low": -600, "high": 600, "scale": 10, "unit": "°C", "units": {"°C": 10}},
            "x": {"low": 0, "high": 1234567},
        })
        self.assertEqual([node[2:] for node in plan.ops if node[0] == "bound"],
                         [(1, 10000), (-600, 600), (0, 1234567)])
        self.assertEqual(parsed.layout()["t"], dict(offset=2, size=2, element="i16le", shape=()))
        for raw, ext in zip(compile_pair(source), FORMATS, strict=True):
            meta = Artifact(raw, ext).meta
            self.assertEqual(meta["aim.format"], "18")
            self.assertEqual(json.loads(meta["aim.measures"]), parsed.measures)
            self.assertEqual(json.loads(meta["aim.layout"]), json.loads(json.dumps(parsed.layout())))

    def test_invalid_declarations_even_when_unused(self):
        for field in ("x:u8 in 1..2", "x:u8 in -1..=10", "x:u8 in 10..=9", "x:u8 in 0..=256",
                      "x:i16le in -32769..=32767", "x:u16le in 1.0..=2.0",
                      "x:u24le in 1..=16777216", "x:[u8;1] in 1..=2",
                      TEMP.replace("i16le", "[i16le;2]"), TEMP.replace("i16le", "u16le"),
                      TEMP.replace("unit", ""), TEMP.replace("60.0", "60.01"),
                      TEMP.replace("60.0", "60"), TEMP.replace("60.0", "60 .0"),
                      TEMP.replace("60.0", "60. 0"), TEMP.replace("60.0", "60e0"),
                      TEMP.replace("10 unit", "5 unit"), TEMP.replace("10 unit", "0 unit"),
                      TEMP.replace("10 unit", "10000000 unit"), TEMP.split(" in ")[0],
                      TEMP.replace("°C", ""), TEMP.replace("°C", "x"*33),
                      TEMP.replace("°C", "°C °F"), TEMP.replace("°C", "\\u0000"),
                      MASS.replace('"g"', '"kg"'), MASS.replace('"g" 1', '"g" 9'),
                      MASS.replace(" in ", ' also "g" 10 in '), MASS.replace("10.000", "100.0"),
                      MASS.replace(" in ", " " + " ".join(f'also "u{i}" 1' for i in range(31))+" in ")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                Record(program(field), ".").parse()

    def test_action_and_decide_do_not_accept_new_range_syntax(self):
        for source in ("record R {x:u8 in 0..=1} action f(x:0..=1) reads frame p:R output 1 {ask x}",
                       "record R {x:u8 in 0..=1} decide p:R {propose n from 0..2 check true minimize n else infeasible}",
                       "record R {a:u8? in 0..2, x:u8 in 0..=1} decide p:R {propose n from 0..2 check true minimize n else infeasible}"):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "frame"):
                compile_pair(source)

    def test_comparison_does_not_depend_on_storage_precision(self):
        for scale in (10, 100):
            for op, predicate in (("<", int.__lt__), ("<=", int.__le__), ("==", int.__eq__),
                                  (">", int.__gt__), (">=", int.__ge__), ("!=", int.__ne__)):
                source = program(TEMP.replace("10 unit", f"{scale} unit"),
                                 f'if (p.t) {op} (2.00) {{print "T"}} else {{print "F"}} '
                                 f'if -2.0 {op} p.t {{print "T"}} else {{print "F"}}')
                self.run_pair(source, [
                    ((n * scale // 10).to_bytes(2, "little", signed=True),
                     ("T" if predicate(n, 20) else "F") + ("T" if predicate(-20, n) else "F"))
                    for n in (-600, -21, -20, -19, 0, 15, 20, 21, 600)])

    def test_comparisons_and_raw_on_same_field(self):
        source = program(TEMP + ", " + TEMP.replace("t:", "u:"),
                         'let a=raw(p.t) let ok=p.t < p.u && p.t >= -2.0 '
                         'if ok { print a } else { print raw(p.u) }')
        self.run_pair(source, [(b"\xf1\xff\x14\x00", "-15"), (b"\x14\x00\x0f\x00", "15")])

    def test_scale_does_not_leak_to_integer_expressions(self):
        decl = 'immutable fn id(x:i16)->i16 { return x }'
        for body in ("print p.t", "emit (p.t)", "let x=p.t", "let x:i16=(p.t)", "let x=id(p.t)",
                     "if p.t {}", "if p.t <= 2 {}", "if 2 >= p.t {}", "if p.t <= 2.05 {}",
                     "if p.t == raw(p.t) {}", "if 1.0 == 1.0 {}", "if 1.0 < p.v {}",
                     "if (p.t) && true {}", "if true || p.t {}", "if false && p.t == 0 {}",
                     "print 1+p.t", "print (p.t-1)", "print 1/p.t", "print p.t % 10",
                     "print p.t * 0", "print -p.t", "print abs(p.t)", "print bit(p.t,1)",
                     "print sum(i in 0..2,p.t)", "let x=raw(p.t) print p.t",
                     "print raw(raw(p.t))", "print raw(p.v)", "print raw(p.t+1)",
                     "print raw(1)", "print p.d[p.t]", "print 1.0"):
            with self.subTest(body=body), self.assertRaises(ValueError):
                Record(program(TEMP + ", v:u8, d:[u8;3]", body, decl), ".").parse()
        self.run_pair(program(TEMP, "print id(raw(p.t))", decl), [(b"\xb6\xff", "-74")])
        with self.assertRaisesRegex(ValueError, "text"):
            Record(program(TEMP, "print id(raw(p.t))", decl.replace("i16", "text")), ".").parse()

    def test_scaled_arithmetic_explains_raw_and_the_risk_of_different_scales(self):
        fields = MASS + ', b: u16le scale 100 unit "kg" in 0.01..=10.00'
        for expression, scale in (("p.m + p.b", 1000), ("p.b - p.m", 100)):
            with self.subTest(expression=expression), self.assertRaises(ValueError) as error:
                Record(program(fields, "print " + expression), ".").parse()
            message = str(error.exception)
            field = expression.split()[0]
            self.assertIn(f"Pole {field} ma skalę {scale} i jednostkę kg", message)
            self.assertIn(f"raw({field})", message)
            self.assertIn("bez jednostki i informacji o skali", message)
            self.assertIn("tę samą skalę i jednostkę", message)
        # 1 kg + 1 kg. Jawne raw pozostawia odpowiedzialność za skale autorowi.
        self.run_pair(program(fields, 'print raw(p.m) + raw(p.b)'), [(b"\xe8\x03\x64\0", "1100")])
        self.run_pair(program(fields.replace("scale 100 ", "scale 1000 "),
                              'print raw(p.m) + raw(p.b)'), [(b"\xe8\x03\xe8\x03", "2000")])

    def test_raw_in_immutable_explains_where_to_pass_the_value(self):
        wrong = "immutable fn stopnie(x:i16)->i16 { return raw(p.t) }"
        with self.assertRaisesRegex(ValueError, r"Przekaż raw\(p\.t\) jako argument funkcji stopnie"):
            Record(program(TEMP, "print stopnie(0)", wrong), ".").parse()
        fixed = wrong.replace("return raw(p.t)", "return x")
        self.run_pair(program(TEMP, "print stopnie(raw(p.t))", fixed), [(b"\xb6\xff", "-74")])

    def test_reject_incompatible_units_or_scales(self):
        for other in (TEMP.replace("°C", "°F"), TEMP.replace("10 unit", "100 unit"),
                      TEMP.replace("°C", "°c")):
            with self.subTest(other=other), self.assertRaisesRegex(ValueError, "jednostki.*skali"):
                Record(program(TEMP+", "+other.replace("t:", "u:"), "if p.u == p.t {}"), ".").parse()

    def test_contextual_words_and_raw_collisions(self):
        decl = "immutable fn raw(x:u8)->u8 { return x }"
        legacy = program("scale:u8 unit:u8 also:u8 raw:u8", "print raw(p.raw)", decl)
        self.run_pair(legacy, [(b"\0\0\0\x07", "7")])
        self.assertFalse(Record(legacy, ".").measures)
        self.run_pair(program(MASS.replace("m:", "raw:"), "print raw(p.raw)"), [(b"\x08\x02", "520")])
        for decl in (decl, 'model raw from "bad"', 'adapter raw from "bad" policy suggest'):
            with self.subTest(decl=decl), self.assertRaisesRegex(ValueError, "raw"):
                Record(program(TEMP, declarations=decl), ".")

    def test_guide_sources_with_independent_bytes(self):
        guide = (Path(__file__).resolve().parents[1] / "docs/miary-18.md").read_text("utf-8")
        count, weather, parcel, _ = re.findall(r"```text\n(record .*?)\n```", guide, re.S)
        self.run_pair(count, [(b"\xf4\x01", "500")])
        self.run_pair(weather, [(b"\x0f\x00", "do 2 °C"), (b"\x14\x00", "do 2 °C"),
                                (b"\x15\x00", "ponad 2 °C")])
        self.run_pair(parcel, [(b"\x08\x02", "520 g"), (b"\xee\x02", "750 g")])

    def test_meter_1234_500_to_1234_567_kwh_guide(self):
        guide = (Path(__file__).resolve().parents[1] / "docs/miary-18.md").read_text("utf-8")
        meter, = re.findall(r"```text\n(record Odczyty .*?)\n```", guide, re.S)
        morning = bytes([68, 214, 18])
        evening = bytes([135, 214, 18])
        self.run_pair(meter, [(morning+evening, "67 Wh"), (evening+morning, "Sprawdź odczyty"),
                              (evening+evening, "0 Wh"), (b"\0"*3 + b"\xff"*3, "16777215 Wh")])
        with self.assertRaisesRegex(ValueError, "jednostki.*skali"):
            Record(meter.replace("scale 1000", "scale 100", 1)
                   .replace("16777.215", "16777.210", 1), ".").parse()
