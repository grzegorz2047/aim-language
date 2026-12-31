"""Jeden zapis pól w źródle, w obu formatach wag i w tabeli testów."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from aim_lang.records.extensions import Artifact, compile_pair, FORMATS
from aim_lang.records.schema import Question, Schema
from aim_lang.records.values import record_layout
from aim_lang.frames.program import frame_spec, metadata
from aim_lang.core.program_tests import run_program


ROOT = Path(__file__).resolve().parents[1]
PROGRAM = """
record Towar {
    masa: u16le scale 1000 unit "kg" also "g" 1 in 0.001..=10.000,
    sztuki: u16le in 1..=10000
}
frame r: Towar output 32 {
    print raw(r.masa) print " g x " print r.sztuki
}
"""
VALUES = {"sztuki": 7, "masa": {"value": "0.750", "unit": "kg"}}
ALIAS = {"masa": {"unit": "g", "value": "750"}, "sztuki": 7}
PATTERN = bytes([238, 2, 7, 0])


class MeasuredValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pair = compile_pair(PROGRAM)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def cli(self, *args, status=0):
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", ROOT / "aim.py", *args],
            cwd=self.root, capture_output=True, timeout=90,
        )
        self.assertNotIn(b"Traceback", proc.stderr)
        self.assertEqual(proc.returncode, status, (proc.stderr, proc.stdout))
        return proc.stdout, proc.stderr

    def test_cli_and_schema_use_only_declared_units(self):
        (self.root / "stare.json").write_text('{"masa":{"base":"kg"}}', encoding="utf8")
        (self.root / "dane.json").write_text(json.dumps(ALIAS), encoding="utf8")
        for raw, suffix in zip(self.pair, FORMATS):
            name = "towar" + suffix
            (self.root / name).write_bytes(raw)
            self.assertEqual(self.cli("run", name, "--values", "@dane.json")[0], b"750 g x 7")
            self.assertEqual(self.cli("run", name, "--values", json.dumps(VALUES))[0],
                             self.cli("run", name, "--bytes", *map(str, PATTERN))[0])
            out, err = self.cli("run", name, "--values", "@dane.json", "--units", "stare.json",
                                status=1)
            self.assertEqual(out, b"")
            self.assertIn(b"--units", err)
        (self.root / "towar.aim").write_text(PROGRAM, encoding="utf8")
        result = json.loads(self.cli("schema", "towar.aim", "--values", "@dane.json")[0])
        self.assertEqual(result, {"status": "OK", "bytes": list(PATTERN)})
        self.cli("schema", "towar.aim", "--values", "@dane.json", "--units", "stare.json", status=1)

    def test_validation_from_source_and_model(self):
        source = Schema(PROGRAM)
        model = record_layout(metadata(self.pair[0], FORMATS[0]))
        for layout in source, model:
            self.assertEqual(layout.encode(VALUES), PATTERN)
            self.assertEqual(layout.encode(ALIAS), PATTERN)
            for value, expected in (("0.001", [1, 0]), ("10.000", [16, 39])):
                obj = dict(VALUES, masa=dict(value=value, unit="kg"))
                self.assertEqual(layout.encode(obj), bytes(expected + [7, 0]))
            for value in (0, 750, 0.75, "750", False, [], {"unit": "g", "value": "750", "x": 1}):
                with self.assertRaisesRegex(ValueError, "masa"):
                    layout.encode(dict(VALUES, masa=value))
            for value in ("0", "10.001", "-0.001", "0.0011", "1,23", "1e-3", 1, 1.0, False):
                obj = dict(VALUES, masa=dict(value=value, unit="kg"))
                with self.assertRaisesRegex(ValueError, "masa") as error:
                    layout.encode(obj)
                self.assertNotIsInstance(error.exception, Question)
            for value in (None, {}, {"value": "750"}, {"unit": "g"}, {"unit": "oz", "value": "1"}):
                with self.assertRaises(Question) as error:
                    layout.encode(dict(VALUES, masa=value))
                self.assertEqual(error.exception.field, "masa")
            for value in (0, 10001, 1.0, "2", True, {"value": "2", "unit": "x"}):
                with self.assertRaisesRegex(ValueError, "sztuki"):
                    layout.encode(dict(VALUES, sztuki=value))

    def test_negative_temperature_and_different_precision(self):
        for scale, raw in ((10, [182, 255]), (100, [28, 253])):
            source = (
                f'record P {{ t:i16le scale {scale} unit "°C" in -60.0..=60.0 }}'
                'frame p:P output 4 { if p.t <= 2.0 {print "tak"} else {print "nie"} }'
            )
            for blob, suffix in zip(compile_pair(source), FORMATS):
                artifact = Artifact(blob, suffix)
                layout = record_layout(artifact.meta)
                def encode(text):
                    return layout.encode({"t": {"value": text, "unit": "°C"}})

                self.assertEqual(encode("-7.40"), bytes(raw))
                self.assertEqual(artifact.test(encode("1.5")), b"tak")
                self.assertEqual(artifact.test(encode("2.0")), b"tak")
                self.assertEqual(artifact.test(encode("2.1")), b"nie")
                with self.assertRaisesRegex(ValueError, "60.*°C"):
                    encode("-60.1")
                if scale == 10:
                    with self.assertRaisesRegex(ValueError, "dokładnie"):
                        encode("1.51")

    def test_range_only_remains_integer_and_scaled_fields_use_their_own_units(self):
        with self.assertRaisesRegex(ValueError, "--units"):
            Schema(PROGRAM, units={})
        schema = Schema(PROGRAM)
        self.assertIn("kg", schema.form())
        self.assertIn("d0 ::=", schema.grammar())
        self.assertEqual(len(schema.json_schema()["properties"]["masa"]["oneOf"]), 2)
        self.assertEqual(schema.read_csv("masa,masa_unit,sztuki\n0.750,kg,7\n750,g,7\n"),
                         [PATTERN, PATTERN])
        bounded = Schema("record X { n:i16le in -2..=2 } frame r:X output 16 {print r.n}")
        self.assertEqual(bounded.json_schema()["properties"]["n"],
                         {"type": "integer", "minimum": -2, "maximum": 2})
        self.assertEqual(bounded.read_csv("n\n-2\n2\n"), [bytes([254, 255]), bytes([2, 0])])
        with self.assertRaisesRegex(ValueError, "Pole n"):
            bounded.read_csv("n\n3\n")

    def test_no_implicit_or_double_conversion_in_cases(self):
        program, cases = self.root / "t.aim", self.root / "t.test.csv"
        program.write_text(PROGRAM, encoding="utf8")
        cases.write_text(
            json.dumps(VALUES) + ',"750 g x 7"\n' + json.dumps(ALIAS) + ',"750 g x 7"\n'
            '238 2 7 0,"750 g x 7"\n0 0 7 0,!1\n'
            '{"masa":{"unit":"kg","value":"0.7501"},"sztuki":7},!1\n'
            '{"masa":{"unit":"kg","value":"0.000"},"sztuki":7},!1\n',
            encoding="utf8",
        )
        passed, total, errors = run_program(program, cases)
        self.assertEqual((passed, total), (4, 6), errors)
        self.assertIn("wiersz 5: Pole masa", errors[0])
        self.assertIn("wiersz 6: Pole masa", errors[1])

    def test_frame_loader_checks_non_empty_and_well_formed_measure_metadata(self):
        for raw, suffix in zip(self.pair, FORMATS):
            meta = metadata(raw, suffix)
            self.assertEqual(meta["aim.format"], "18")
            missing = dict(meta)
            missing.pop("aim.measures")
            with self.assertRaises(ValueError):
                frame_spec(missing)
            with self.assertRaises(ValueError):
                record_layout(missing)
            layout = json.loads(meta["aim.layout"])
            layout["masa"].update(shape=[1])
            for change in (
                {"aim.layout": json.dumps(layout)}, {"aim.measures": "{}"},
                {"aim.measures": "null"}, {"aim.measures": '[{"masa":0}]'},
                {"aim.measures": '{"nieznane":{"low":1,"high":2}}'},
                {"aim.measures": '{"masa":{"low":0,"high":65536}}'},
                {"aim.measures": '{"masa":{"low":true,"high":10}}'},
                {"aim.measures": '{"masa":{"low":1,"high":2,"scale":10}}'},
                {"aim.measures": '{"masa":{},"masa":{"low":0,"high":1}}'},
                {"aim.format": "6"}, {"aim.action": "{}"}, {"aim.resolve": "{}"},
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    frame_spec({**meta, **change})

    def test_copyable_example_from_schema_documentation(self):
        guide = (ROOT / "docs/schemat.md").read_text(encoding="utf8")
        program, = re.findall(r"^```text\n(record Towar .*?)\n```", guide, re.M | re.S)
        self.assertEqual(Schema(program).encode(VALUES), PATTERN)
        for raw, suffix in zip(compile_pair(program), FORMATS):
            self.assertEqual(Artifact(raw, suffix).test(PATTERN), b"750 g x 7")
