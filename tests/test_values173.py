"""CLI 17.3. Wzorce bajtów są celowo niezależne od kodera modelu."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from aim_lang.records.extensions import Artifact, compile_pair, FORMATS
from aim_lang.records.schema import Question, Schema, decode
from aim_lang.records.values import MAX_JSON_BYTES, read_json, record_layout
from aim_lang.core.compiler import compile_source, CompileError, Program
from aim_lang.frames.program import metadata
from aim_lang.core.program_tests import _sequential, run_units


ROOT = Path(__file__).resolve().parents[1]
PROGRAM = """
record R { a:u8, b:u16le, c:i16le, d:u24le, t:[u8;2], s:[i16le;2] }
frame r:R output 64 {
    print r.a print "/" print r.b print "/" print r.c print "/" print r.d
    print "/" print r.t[0] print "/" print r.t[1] print "/" print r.s[0] print "/" print r.s[1]
}
"""
VALUES = dict(s=[-1, 300], t=[7, 8], d=66051, c=-2, b=258, a=5)
RAW = bytes([5, 2, 1, 254, 255, 3, 2, 1, 7, 8, 255, 255, 44, 1])
OUT = b"5/258/-2/66051/7/8/-1/300"


class NamedValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pair = compile_pair(PROGRAM)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for raw, suffix in zip(self.pair, FORMATS):
            (self.root / ("model" + suffix)).write_bytes(raw)

    def cli(self, *args, status=0):
        proc = subprocess.run([sys.executable, "-X", "utf8", ROOT / "aim.py", *args], cwd=self.root,
                              capture_output=True, timeout=90)
        err = proc.stderr.decode("utf8")
        self.assertNotIn("Traceback", err)
        self.assertEqual(proc.returncode, status, (err, proc.stdout))
        return proc.stdout, err

    def test_reference_layout_in_both_formats_and_source(self):
        self.assertEqual(Schema(PROGRAM).encode(VALUES), RAW)
        for raw, suffix in zip(self.pair, FORMATS):
            model = Artifact(raw, suffix)
            self.assertEqual(model.test(RAW), OUT)
            meta = model.meta.copy()
            spec = json.loads(meta["aim.layout"])
            meta["aim.layout"] = json.dumps(dict(reversed(spec.items())))
            layout = record_layout(meta)
            self.assertEqual(layout.encode(VALUES), RAW)
            for name, low, high in (("a", 0, 255), ("b", 0, 65535), ("c", -32768, 32767), ("d", 0, 16777215)):
                for value in (low, high):
                    self.assertEqual(layout.encode(dict(VALUES, **{name: value})),
                                     Schema(PROGRAM).encode(dict(VALUES, **{name: value})))
                for value in (low - 1, high + 1, 0.1, "7", True):
                    with self.assertRaisesRegex(ValueError, "Pole " + name):
                        layout.encode(dict(VALUES, **{name: value}))

    def test_input_from_command_or_file_without_matching_source(self):
        (self.root / "model.aim").write_text("print input", "utf8")
        data = self.root / "dane testowe.json"
        for suffix in FORMATS:
            for enc in ("utf-8-sig", "utf-16"):
                data.write_text(json.dumps(VALUES), enc)
                self.assertEqual(self.cli("run", "model" + suffix, "--values", "@" + data.name)[0], OUT)
            self.assertEqual(self.cli("run", "model" + suffix, "--values", json.dumps(VALUES))[0], OUT)

    def test_missing_arrays_unknown_fields_and_invalid_file(self):
        layout = record_layout(metadata(self.pair[0], FORMATS[0]))
        for source in (layout, Schema(PROGRAM)):
            for change in (dict(t=None), dict(t=[7, None]), dict(s=None)):
                with self.assertRaises(Question) as error:
                    source.encode(dict(VALUES, **change))
                self.assertEqual(error.exception.field, next(iter(change)))
            for change in (dict(s=0), dict(s=[1]), dict(t=[256, 0]), dict(extra=1)):
                with self.assertRaises(ValueError) as error:
                    source.encode(dict(VALUES, **change))
                self.assertNotIsInstance(error.exception, Question)
        output, error = self.cli("run", "model.onnx", "--values", json.dumps(dict(VALUES, t=None)), status=3)
        self.assertEqual(output, b"")
        self.assertIn("ASK (t)", error)
        for option in ("--json", "--rows-json"):
            output, _ = self.cli("run", "model.onnx", "--values", "{}", option, status=3)
            self.assertEqual(json.loads(output)["field"], "a")
        self.cli("run", "model.onnx", "--values", "{}", "--bytes", "0", status=2)
        self.cli("run", "model.onnx", "--units", "x.json", status=2)
        file = self.root / "dane.json"
        for value in ('{"a":1,"a":2}', "["*5000 + "]"*5000, "0"*(MAX_JSON_BYTES + 1), "9"*10000, "NaN"):
            file.write_text(value, "utf8")
            with self.assertRaises(ValueError):
                read_json(file)
        with self.assertRaisesRegex(ValueError, "Powtórzony"):
            decode('{"a":{"unit":"m","unit":"mm"}}')
        file.write_text('{"a":{"base":"m","base":"mm"}}', encoding="utf-16")
        output, error = self.cli("run", "model.onnx", "--values", "{}", "--units", file, status=1)
        self.assertEqual(output, b"")
        self.assertIn("Powtórzony", error)

    def test_wrong_metadata_offsets_lengths_and_domains(self):
        meta = metadata(self.pair[0], FORMATS[0])
        for change in (dict(size=True), dict(offset=1), dict(shape=[True]), dict(shape=[1]*5),
                       dict(element=["u8"]), dict(offset=-1), dict(element="i8")):
            fields = json.loads(meta["aim.layout"])
            fields["a"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                record_layout({**meta, "aim.layout": json.dumps(fields)})
        for change in ({"aim.frames": '{"width":13}'}, {"aim.layout": "{}"},
                       {"aim.resolve": '{"x":[1,3]}'}, {"aim.layout": '{"a":{},"a":{}}'}):
            with self.assertRaises(ValueError):
                record_layout({**meta, **change})

    def test_action_and_decide_run_as_bytes_without_any_effect(self):
        for source, values, pattern in (
            ("demos/grocy/dostawa.aim", {"quantity": 500}, bytes([244, 1, 0])),
            ("demos/tabela/wybor.aim", {"cena": 300, "dostawa": 50}, bytes([44, 1, 50, 0])),
        ):
            for blob, ext in zip(compile_pair((ROOT / source).read_text("utf8")), FORMATS):
                artifact = Artifact(blob, ext)
                layout = record_layout(artifact.meta)
                self.assertEqual(layout.encode(values), pattern)
                if "dostawa" in values:
                    with self.assertRaisesRegex(ValueError, "dostawa"):
                        layout.encode(dict(values, dostawa=101))
                else:
                    units = read_json(ROOT / "demos/grocy/units.json")
                    layout = record_layout(artifact.meta, units=units)
                    self.assertEqual(layout.encode(dict(quantity=dict(value=1, unit="pack"))), pattern)
                    with self.assertRaises(Question):
                        layout.encode(dict(quantity=dict(value=1, unit="oz")))
                name = "dane" + ext
                (self.root / name).write_bytes(blob)
                result = self.cli("run", name, "--values", json.dumps(values), "--json")[0]
                self.assertEqual(result, self.cli("run", name, "--bytes", *map(str, pattern), "--json")[0])
                if "quantity" in values:
                    args = ("run", name, "--units", ROOT / "demos/grocy/units.json", "--values")
                    pack = "@" + str(ROOT / "demos/grocy/pack.json")
                    self.assertEqual(self.cli(*args, pack, "--json")[0], result)
                    unknown = "@" + str(ROOT / "demos/grocy/unknown.json")
                    ask, _ = self.cli(*args, unknown, "--json", status=3)
                    self.assertEqual(json.loads(ask)["field"], "quantity")
        self.assertFalse(any(self.root.glob("*.db")))

    def test_test_paths_filter_and_csv_warnings(self):
        folder = self.root / "k"
        folder.mkdir()
        good = 'import "std:text" test "kod" { assert remove_spaces("a b") == "ab" }'
        (folder / "a.test.aim").write_text(good, "utf8")
        (folder / "Zly.Test.aim").write_text(good.replace('"ab"', '"a"'), "utf8")
        for paths in (["k"], ["k/a.test.aim", "k/Zly.Test.aim"], ["k", "k/a.test.aim"],
                      ["k/../k/a.test.aim", "k", "k/Zly.Test.aim"]):
            report = json.loads(self.cli("test", *paths, "--json", status=1)[0])
            self.assertEqual((report["passed"], report["total"]), (1, 2))
            self.assertIn("Zly.Test.aim", report["errors"][0])
        report = json.loads(self.cli("test", "k/a.test.aim", "brak.test.aim", "k/Zly.Test.aim",
                                  "--json", status=1)[0])
        self.assertEqual((report["passed"], report["total"]), (1, 2))
        self.assertIn("brak.test.aim", report["errors"][0])
        (folder / "pusty").mkdir()
        report = json.loads(self.cli("test", "k/pusty", "k/brak", "--json", status=1)[0])
        self.assertEqual(len(report["errors"]), 2)
        for path, error in zip(("k/pusty", "k/brak"), report["errors"]):
            self.assertTrue(error.startswith(path + ":"), report)
        (self.root / "w.aim").write_text("let n=0 for b in input { n=wrap(n+1) } print n", "utf8")
        (self.root / "w.csv").write_text('"a","1"\n', "utf8")
        report = json.loads(self.cli("test", "w.aim", "w.csv", "--json")[0])
        self.assertIn("Ostrzeżenie", report["warnings"][0])
        self.assertEqual(report["warnings"], report["files"][0]["warnings"])

    def test_frame_warnings_with_csv_and_legacy_txt_cases(self):
        (self.root / "ramka.aim").write_text("frame w:[u8;1] output 3 { print １ }", "utf8")
        for filename in ("ramka.csv", "przypadki.txt"):
            (self.root / filename).write_text('0,"1"\n', "utf8")
            report = json.loads(self.cli("test", "ramka.aim", filename, "--json")[0])
            self.assertEqual((report["passed"], report["total"]), (1, 1))
            self.assertIn("ASCII", report["warnings"][0])
            self.assertEqual(report["warnings"], report["files"][0]["warnings"])

    def test_text_diagnostics_and_indirect_index(self):
        lib = """
fn dl(s:text)->u16 { let n:u16=0 for b in s {n=wrap(n+1)} return n }
fn opis(s:text,n:u16)->text { if n>3 {return "duży"} return s }
"""
        for src, detail in (('print opis("kot",dl(input))', "let"),
                            ('fn f(s:string){}', "text"),
                            ('let t=input if t=="X" {}', "Porównanie"),
                            ('let t=input if "X"==t {}', "Porównanie"),
                            ('fn o(s:text)->text {return s} if o(input)=="a" {}', "Porównanie"),
                            ('if opis(opis(input,1),2)=="a" {}', "Porównanie"),
                            ('if true { for b in "abc" {} }', "poza if")):
            with self.assertRaisesRegex(CompileError, detail):
                compile_source(lib + src)
        nested = 'fn w(s:text)->text { return opis("kot",dl(s)) } print w(input)'
        with self.assertRaisesRegex(CompileError, "nie może wykonywać pętli") as error:
            compile_source(lib + nested)
        self.assertNotIn("let", str(error.exception))
        (self.root / "lib.aim").write_text(lib, "utf8")
        tests = self.root / "opis.test.aim"
        tests.write_text('import "lib.aim" test "opis" { assert opis("kot",dl("abc")) == "kot" }', "utf8")
        passed, total, errors = run_units(tests)
        self.assertEqual((passed, total), (0, 1))
        self.assertIn("osobną asercją", errors[0])
        self.assertNotIn("instrukcji let", errors[0])
        tests.write_text('import "lib.aim" test "opis" { assert dl("abc") == 3 '
                         'assert opis("kot",3) == "kot" }', "utf8")
        self.assertEqual(run_units(tests), (2, 2, []))
        notes = []
        compile_source("let t=input for b in input { print b }", warnings_out=notes)
        self.assertNotIn("dodaj print t", notes[0])
        src = """
fn segmenty(s:text)->u8 {
    let wagi:[u8;10]=[6,2,5,5,4,5,6,3,7,6]
    for b in s { if b >= "0" && b <= "9" {return wagi[b - 48]} }
    return 0
}
print segmenty("Ł-08") print segmenty(input)
"""
        _, safe, onnx = _sequential(Program(src))
        for model in (safe, onnx):
            self.assertEqual(model(b"8"), b"67")
