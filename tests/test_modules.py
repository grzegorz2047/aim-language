from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import load, save

from aim_lang.core.compiler import CompileError, Program, compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer, infer_onnx


ROOT = Path(__file__).resolve().parents[1]


class ModuleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def put(self, name, text):
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def check(self, source, expected, data=b"", base=None):
        for optimized in (False, True):
            with self.subTest(optimized=optimized):
                weights = compile_source(source, base_dir=base or self.dir, optimize=optimized)
                self.assertEqual(infer(load(save(weights)), data), expected)
                self.assertEqual(infer_onnx(export_onnx(weights), data), expected)

    def test_diamond_import_including_bom_and_relative_paths(self):
        common = self.put("lib/common.aim", "\ufefffn common() -> u8 {return 21}")
        left = self.put("lib/nested/left.aim", 'import "../common.aim" fn l() -> u8 {return common()}')
        right = self.put("lib/right.aim", 'fn r() -> u8 {return common()} import "./common.aim";')
        source = 'import "lib/right.aim" import "lib/nested/left.aim" print l()+r()'
        self.check(source, b"42")
        program = Program(source, self.dir)
        self.assertEqual(program.dependencies, {p.resolve() for p in (common, left, right)})
        with self.assertRaisesRegex(CompileError, "Kolizja"):
            program.check_outputs([common])

    def test_imported_classifier_and_functions_detach_from_sources(self):
        (self.dir / "lib").mkdir()
        model = self.dir / "lib" / "net.safetensors"
        model.write_bytes(save({"weight": np.eye(2, dtype=np.float32),
                                "bias": np.zeros(2, np.float32)}))
        library = self.put("lib/code.aim", """
            model cmp from "net.safetensors"
            fn decide(data: [u8; 2]) -> u1 { return cmp(data) }
        """)
        entry = self.put("app.aim", 'import "lib/code.aim" let a: [u8; 2] = [1, 2] print decide(a)')
        subprocess.run([sys.executable, ROOT / "aim.py", "build", entry], cwd=self.dir.parent,
                       capture_output=True, check=True, timeout=60)
        for p in (model, library, entry):
            p.unlink()
        self.assertEqual(infer(load(entry.with_suffix(".safetensors").read_bytes())), b"1")
        self.assertEqual(infer_onnx(entry.with_suffix(".onnx"), b""), b"1")

    def test_imported_training_paths_are_relative_to_the_library(self):
        self.put("lib/training.aim", """
            model gate { input 1 output 2 }
            train gate from "train.csv" { epochs 20 learning_rate 0.3 validate "test.csv" }
        """)
        self.put("lib/train.csv", "x,label\n0,0\n255,1\n")
        self.put("lib/test.csv", "x,label\n1,0\n254,1\n")
        self.check('import "lib/training.aim" let a: [u8; 1] = [255] print gate(a)', b"1")

    def test_array_parameters_preserve_type_order_and_updated_values(self):
        self.check("""
            fn get(a: [i8; 2], i: u8) -> i8 { return a[i] }
            fn pass(index: u8, a: [i8; 2], flags: [bool; 2]) {
                if index < len(a) && flags[index] { print get(a, index) }
            }
            let a: [i8; 2] = [-8, 10]
            let flags: [bool; 2] = [true, false]
            for b in input {
                pass(b, a, flags)
                flags[1] = true
                a[0] = 7
            }
        """, b"-8107", bytes([0, 1, 0, 255]))

    def test_dynamic_index_error_in_read_only_parameter(self):
        source = """
            fn read(x: [u8; 2], i: u8) -> u8 { return x[i] }
            let pixels: [u8; 2] = [3, 5]
            for i in input { print read(pixels, i) }
        """
        weights = compile_source(source)
        for method, model in ((infer, weights), (infer_onnx, export_onnx(weights))):
            with self.assertRaisesRegex(ValueError, "indeks"):
                method(model, bytes([0, 2]))

    def test_full_vector_for_ensemble_and_prediction_pair(self):
        source = """
            model a from "examples/models/color.onnx"
            model b from "examples/models/color_alt.safetensors"
            ensemble colors = [a, b]
            fn show(rgb: [u8; 3]) {
                let (id, score) = colors(rgb)
                print id print " " print score
            }
            let rgb: [u8; 3] = [230, 32, 55]
            show(rgb)
        """
        self.check(source, b"2 98", base=ROOT)
        vector = compile_source(source, base_dir=ROOT)
        explicit = compile_source(source.replace("colors(rgb)", "colors(rgb[0],rgb[1],rgb[2])"),
                                  base_dir=ROOT)
        self.assertEqual(vector.keys(), explicit.keys())
        for name in vector:
            np.testing.assert_array_equal(vector[name], explicit[name])

    def test_64_pixels_pass_through_without_copy(self):
        name = self.dir / "image.safetensors"
        w = np.zeros((2, 64), np.float32)
        w[0, 0] = w[1, 63] = 1
        name.write_bytes(save({"weight": w, "bias": np.zeros(2, np.float32)}))
        source = """
            model reader from "image.safetensors"
            fn recognize(x: [u8; 64]) -> u1 { return reader(x) }
            let frame: [u8; 64] = [0; 64]
            frame[63] = 255
            print recognize(frame)
            frame[0] = 255
            print recognize(frame)
        """
        weights = compile_source(source, base_dir=self.dir)
        self.assertLess(weights["h0"].size, 700)
        self.check(source, b"10")

    def test_cycle_collision_missing_file_and_invalid_module(self):
        self.put("a.aim", 'import "b.aim"')
        self.put("b.aim", 'import "a.aim"')
        self.put("c.aim", 'fn show() {}')
        self.put("d.aim", 'model show from "unknown.onnx"')
        self.put("script.aim", 'print "unexpected"')
        self.put("entry.aim", 'fn main() {}')
        for source, expected in (
            ('import "a.aim"', "Cykl importów"),
            ('import "c.aim" import "d.aim"', "Kolizja"),
            ('import "c.aim" fn show() {}', "Kolizja"),
            ('import "missing.aim"', "odczytać"),
            ('import "c.txt"', "rozszerzeniem"),
            ('import "script.aim"', "tylko definicje"),
            ('import "entry.aim"', "bez main"),
            ('if true { import "c.aim" }', "najwyższym poziomie"),
        ):
            with self.subTest(source=source), self.assertRaisesRegex(CompileError, expected):
                compile_source(source, base_dir=self.dir)

    def test_diagnostics_name_the_right_source_even_for_unused_functions(self):
        self.put("lib.aim", "fn invalid(x: [u8; 3]) {\n  x[1] = 0\n}")
        with self.assertRaisesRegex(CompileError, r"lib\.aim:2:3 .*tylko do odczytu"):
            compile_source('import "lib.aim"', base_dir=self.dir)
        self.put("lib.aim", "fn f() {\n")
        with self.assertRaisesRegex(CompileError, r"lib\.aim:2:1 .*zamknięcia"):
            compile_source('import "lib.aim"', base_dir=self.dir)

    def test_wrong_kind_length_and_mutation(self):
        fn = "fn f(x: [u8; 2]) {} "
        model = 'model rgb from "examples/models/color.onnx" '
        for source in (
            fn + "let x: [u8; 3] = [1; 3] f(x)",
            fn + "let x: [u4; 2] = [1; 2] f(x)",
            fn + "let x: [bool; 2] = [true; 2] f(x)",
            fn + "let x: [u8; 2] = [1; 2] f(x[0])",
            fn + "f(42)", "fn f(x: [u8; 0]) {}", "fn f(x: [u8; 257]) {}",
            "fn f(x: [u8; 2], i: u8) { x[i] = 0 } let x: [u8; 2] = [0; 2] f(x, 0)",
            "fn len(x: [u8; 1]) -> u8 { return 0 }",
            model + "let v: [u8; 2] = [0; 2] print rgb(v)",
            model + "let v: [u1; 3] = [1; 3] print rgb(v)",
            model + "let v: [u8; 3] = [1; 3] print rgb(v, 0)",
        ):
            with self.subTest(source=source), self.assertRaises(CompileError):
                compile_source(source, base_dir=ROOT)

    def test_import_keeps_legacy_identifier(self):
        self.check("let import = 2 print import", b"2")

    def test_example_reads_two_complete_frames_and_reports_short_tail(self):
        path = ROOT / "examples" / "modules" / "reader.aim"
        self.check(path.read_text(encoding="utf-8"), b"2\n4\nBrakuje danych RGB\n",
                   bytes([230, 32, 55, 42, 71, 238, 128]), base=path.parent)
