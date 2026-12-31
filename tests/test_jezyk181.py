"""Tests for 18.1 record modules, array bounds and exact scaled schema exports."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aim_lang.records.extensions import Artifact, compile_pair, FORMATS
from aim_lang.records.measures import parse_decimal
from aim_lang.records.source import Record
from aim_lang.records.schema import Question, Schema, _decimal_pattern, _decimal_rule
from aim_lang.records.values import record_layout
from aim_lang.frames.program import frame_spec
from aim_lang.core.program_tests import run_program


DEMO = Path(__file__).resolve().parents[1] / "demos" / "jezyk181"
SOURCE = (DEMO / "wysylka.aim").read_text("utf8")
FIELDS = json.loads((DEMO / "paczka.json").read_text("utf8"))


def check_rows(test, source, inputs, outputs, root="."):
    batch = np.array(inputs, np.uint8)
    for blob, ext in zip(compile_pair(source, root), FORMATS, strict=True):
        model = Artifact(blob, ext)
        data, lengths, status = model.run(batch)
        actual = [int(s) if s else bytes(row[:n]) for row, n, s in zip(data, lengths, status)]
        test.assertEqual(actual, outputs, ext)
        for row, n, s in zip(data, lengths, status):
            if s:
                test.assertEqual(int(n), 0)
                test.assertFalse(row.any())


class RecordLanguage(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve()
        self.lib = self.root / "lib.aim"
        self.lib.write_text("immutable fn id(x:u8)->u8 { return x }", "utf8")
        self.source = 'import "lib.aim" as reg record R { x:u8 } frame p:R output 1 { emit reg.id(p.x) }'

    def test_shipping_module_guide(self):
        guide = (DEMO.parents[1] / "docs/jezyk-18-1.md").read_text("utf8")
        library, main = re.findall(r"```aim-module\n(.*?)\n```", guide, re.S)
        (self.root / "taryfy.aim").write_text(library, "utf8")
        source = self.root / "wysylka.aim"
        source.write_text(main, "utf8")
        passed, total, errors = run_program(source, DEMO / "wysylka.test.csv")
        self.assertEqual((passed, total), (5, 5), errors)

    def test_example_with_named_inputs(self):
        passed, total, errors = run_program(DEMO/"wysylka.aim", DEMO/"wysylka.test.csv")
        self.assertEqual((passed, total), (5, 5), errors)
        table = Schema(SOURCE, DEMO)
        self.assertEqual(table.read_csv((DEMO/"paczki.csv").read_text("utf8")), [table.encode(FIELDS)] * 2)
        for blob, ext in zip(compile_pair(SOURCE, DEMO), FORMATS):
            p = Artifact(blob, ext)
            self.assertEqual(p.spec["minimum_reader"], "18.1")
            self.assertEqual(p.test(record_layout(p.meta).encode(FIELDS)), b"1200 gr")
        with self.assertRaisesRegex(ValueError, "format rekordu"):
            frame_spec({"aim.kind":"record", "aim.format":"99"})

    def test_nested_imports_do_not_capture_callers_or_leak_into_them(self):
        folder = self.root / "local"
        folder.mkdir()
        helper = folder / "base.aim"
        helper.write_text("immutable fn id(p:u8)->u8 {return min(p+1, 255)}", "utf-8-sig")
        self.lib.write_text('import "local/base.aim" as sub;\n'
                            "immutable fn id(x:u8)->u8 {return sub.id(x)}", "utf8")
        source = self.source.replace("frame", "immutable fn id(x:u8)->u8 {return 1} frame")
        check_rows(self, source, [[0], [255], [6]], [b"\1", b"\xff", b"\7"], self.root)
        with self.assertRaisesRegex(ValueError, "zależność"):
            compile_pair(source, self.root, targets=(helper,))
        self.lib.write_text("immutable fn inny(x:u8)->u8 {return id(x)}", "utf8")
        with self.assertRaisesRegex(ValueError, r"lib\.aim:1:"):
            compile_pair(source.replace("reg.id", "reg.inny"), self.root)

    def test_forbidden_imports_recursion_and_reserved_aliases(self):
        for other in ("../lib.aim", "/root/lib.aim", "C:/lib.aim", "https://host/lib.aim", "dir\\lib.aim"):
            source = self.source.replace('"lib.aim"', json.dumps(other))
            with self.subTest(path=other), self.assertRaisesRegex(ValueError, "w projekcie"):
                compile_pair(source, self.root)
        for source in (self.source.replace("as reg", "as p"), 'import "lib.aim" as reg ' + self.source,
                       self.source.replace("frame", "immutable fn reg(x:u8)->u8 {return x} frame"),
                       self.source.replace("emit", "let reg=0 emit"),
                       self.source.replace("reg.id", "reg.typo")):
            with self.subTest(source=source), self.assertRaises(ValueError):
                compile_pair(source, self.root)
        for content in ('import "lib.aim" as again', 'model m from "x.onnx"',
                        'import "model:qwen3.5-2b"', "fn id(x:u8)->u8 {return x}",
                        "immutable fn id(x:u8)->u8 {return id(x)}",
                        "immutable fn id(x:u8)->u8 {return p.x}",
                        "immutable fn id(x:u8)->u8 {return 2.0}"):
            self.lib.write_text(content, "utf8")
            with self.subTest(content=content), self.assertRaises(ValueError):
                compile_pair(self.source, self.root)

    def test_rest_rejects_before_opening_module(self):
        from aim_lang.tools.serve import _schema
        from aim_lang.tools.tool import program
        (self.root/"main.aim").write_text(self.source, "utf8")
        with patch("aim_lang.records.source.ModuleLoader.load", side_effect=AssertionError("module was read")):
            with self.assertRaisesRegex(ValueError, "samodziel"):
                program(self.root, "main.aim")
            with self.assertRaisesRegex(ValueError, "import"):
                _schema(self.source, self.root, {}, {})

    def test_array_guards_apply_also_to_unread_signed_elements(self):
        source = ("record R { a:[[i16le in -2..=2;2];2], b:[u8 in 1..=4;2] } "
                  "frame p:R output 1 {emit p.a[0][1]+2+p.b[1]}")
        s = Schema(source)
        self.assertEqual(s.json_schema()["properties"]["a"]["items"]["items"]["minimum"], -2)
        ok = list(s.encode({"a":[[-2, 1],[0,2]],"b":[4,3]}))
        bad = ok[:]
        bad[6] = 3
        check_rows(self, source, [ok, bad, ok[:-2]+[0,3]], [b"\6", 1, 1])
        with self.assertRaisesRegex(ValueError, "Pole a"):
            s.encode({"a":[[-2, 1],[0,3]],"b":[4,3]})
        for altered in ("1..=256", "-1..=2", "2..=1"):
            with self.assertRaises(ValueError):
                Schema(source.replace("1..=4", altered))

    def test_if_is_typed_and_only_active_division_can_fail(self):
        source = """
          record R { d:u8 }
          immutable fn safe(x:u8)->u8 { return if x>0 { 24/x } else { 42 } }
          immutable fn condition(x:u8)->bool {return if x==0 { true } else { x<2 }}
          frame p:R output 2 {
            let a = safe(p.d)
            emit a
            emit if condition(p.d) { a } else { 10/(p.d%2) }
          }
        """
        check_rows(self, source, [[0],[1],[2],[3]], [bytes([42,42]), bytes([24,24]), 3, bytes([8,10])])
        for bad in ("if true {1} else {false}", "if 1 {1} else {0}", "if true {1}",
                    "min(1)", "max(true,false)", "min(1,2,3)"):
            with self.subTest(expr=bad), self.assertRaises(ValueError):
                Record(source.replace("24/x", bad), ".").parse()

    def test_scalar_clamping_retains_vector_min_and_max(self):
        source = """
          record R { a:i16le, b:[u8;2] }
          immutable fn clamp(x:i16)->u8 { return min(max(0,x),255) }
          frame p:R output 3 { emit clamp(p.a) emit min(p.b) emit max(p.b) }
        """
        check_rows(self, source, [[255,255,1,7],[0,1,9,3],[48,0,9,9]],
                   [bytes([0,1,7]),bytes([255,3,9]),bytes([48,9,9])])


class ExactSchema(unittest.TestCase):
    def test_scaled_choices_and_exact_csv(self):
        schema = Schema(SOURCE, DEMO)
        choices = schema.json_schema()["properties"]["masa"]["oneOf"]
        choices = {c["properties"]["unit"]["const"]: c["properties"]["value"] for c in choices}
        kg, g = (choices[u]["pattern"] for u in ("kg", "g"))
        self.assertEqual(choices["kg"]["maxLength"], 64)
        self.assertRegex("0.00100", kg)
        self.assertNotRegex("50.0001", kg)
        self.assertRegex("50000", g)
        self.assertNotRegex("0.001", g)
        grammar = schema.grammar()
        self.assertIn('d0 ::= ', grammar)
        self.assertIn('d1 ::= ', grammar)
        csv = (DEMO/"paczki.csv").read_text("utf8")
        for value in ("0.75100000000000001", "5e-2", "00.7", "0", "50.001", "0,75"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                schema.read_csv(csv.replace("0.751", value))
        with self.assertRaises(Question):
            schema.read_csv(csv.replace(",kg,", ",,"))

    def test_decimal_patterns_agree_with_parser_for_both_signs(self):
        for low, high in ((0,0), (-120,-2), (-10,7), (0,65535), (1,16777215)):
            for factor in (1, 10, 1000, 1000000):
                pattern = re.compile(_decimal_pattern(low, high, factor))
                for n in (low-1, low, high, high+1, -2, 0, 3):
                    for digits in range(7):
                        raw = str(abs(n)).zfill(digits+1)
                        if digits:
                            raw = raw[:-digits] + "." + raw[-digits:]
                        raw = ("-" if n<0 else "") + raw
                        try:
                            expected = low <= parse_decimal(raw, factor) <= high
                        except ValueError:
                            expected = False
                        self.assertEqual(bool(pattern.search(raw)), expected, (raw, low, high, factor))
                for bad in ("1\n", "+1", "", "０", "02", "1.0e2", ".1"):
                    self.assertIsNone(pattern.search(bad))

    def test_canonical_gbnf_decimals_have_no_out_of_bounds_spellings(self):
        for lo, hi in ((-17,12), (0,0), (1,208), (-900,-101)):
            rule = _decimal_rule(lo, hi, 100)
            quote = json.dumps('"')
            self.assertTrue(rule.startswith(quote + " (") and rule.endswith(") " + quote))
            grammar = rule[len(quote)+2:-len(quote)-2]
            token = re.compile(r'"[^"]+"|\[0-9\]')
            patterns = ["".join(t if t=="[0-9]" else re.escape(json.loads(t)) for t in token.findall(choice))
                        for choice in grammar.split(" | ")]
            regex = re.compile("|".join(patterns))
            for n in range(-910, 220):
                s = ("-" if n < 0 else "") + f"{abs(n)//100}.{abs(n)%100:02d}"
                self.assertEqual(bool(regex.fullmatch(s)), lo<=n<=hi)
            for s in ("-0.00", "1e2", "0.001", "00.99"):
                self.assertIsNone(regex.fullmatch(s))

    @unittest.skipUnless(shutil.which("node"), "Formularz wymaga Node")
    def test_browser_encoding_uses_exact_unit_conversion(self):
        schema = Schema(SOURCE, DEMO)
        script = schema.form().split("<script>")[1].split("</script>")[0]
        check = """
const dom=Object.create(null), get=id=>dom[id]??={value:"",textContent:""};
new Function("document",require("fs").readFileSync(0,"utf8"))({getElementById:get});
get("q1").value="[750,2000]";get("q2").value="[950,1200]";
const rows=[];
for(const [v,u] of [["0.751","kg"],["751.000","g"],["0.75101","kg"],["1e2","kg"],["751","x"]]){
 get("q0").value=v;get("u0").value=u;
 get("record").onsubmit({preventDefault(){}});
 rows.push([get("result").textContent,get("payload").textContent]);
}
console.log(JSON.stringify(rows));
"""
        proc = subprocess.run(["node","-e",check], input=script, text=True, encoding="utf8",
                              capture_output=True, check=True, timeout=30)
        rows = json.loads(proc.stdout)
        for encoded, payload in rows[:2]:
            self.assertEqual(bytes(map(int, encoded.split())), schema.encode(FIELDS))
            self.assertEqual(schema.encode(json.loads(payload)), schema.encode(FIELDS))
        self.assertTrue(all(not p for _,p in rows[2:]))
