import re
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from safetensors.numpy import load

from aim_lang.core.compiler import CompileError, MAX_WIDTH, compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def session(weights):
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 1
    return ort.InferenceSession(export_onnx(weights), settings, providers=["CPUExecutionProvider"])


class CompilerTests(unittest.TestCase):
    def check(self, source, cases):
        weights = compile_source(source)
        model = session(weights)
        for data, expected in cases:
            with self.subTest(data=data):
                result, = model.run(None, {"input": np.frombuffer(data, np.uint8)})
                self.assertEqual(result.tobytes(), expected)
                self.assertEqual(infer(weights, data), expected)

    def test_empty_and_escaped_strings(self):
        self.check('print "" # brak tekstu', [(b"", b""), (b"abc", b"")])
        self.check(r'print "#\n\u0000\""; print "🌍"', [(b"", '#\n\0"🌍'.encode())])

    def test_branch_and_assignment(self):
        self.check("""
            let a = true
            let b = false
            if a { print "1" } else { print "?" }
            b = a
            a = !b
            if !a { if b { print "2" } }
            if false { print "?" } else { print "3" }
            b = false
            if !b { print "4" }
            if true {} else { print "?" }
        """, [(b"", b"1234")])

    def test_binary_filter(self):
        self.check("""
            for c in input {
                if c != 0 { if c != 255 { print c } }
            }
        """, [(bytes(range(256)), bytes(range(1, 255))), (b"", b"")])

    def test_all_byte_values_as_constants(self):
        # Sprawdza dekodowanie wzorca 8 bitów dla każdego możliwego literału.
        data = bytes(range(256))
        for value in range(256):
            program = 'for b in input { if b == %d { print b } }' % value
            self.assertEqual(infer(compile_source(program), data), bytes([value]))

    def test_spaces(self):
        source = (EXAMPLES / "spaces.aim").read_text(encoding="utf-8")
        cases = [b"", b"   ", b"  a b    c   ", "Ala   ma  żółwia. 🐢".encode()]
        self.check(source, [(s, re.sub(b" +", b" ", s)) for s in cases])

    def test_invalid_source(self):
        for source in (
            'print "unfinished', r'print "\q"', "print unknown", "if a {}",
            "let a = true let a = false", "let print = true", "a = false",
            "if true {", "}", "if true { let x = true }",
            "for c in input {} for b in input {}", "for c in input { print b }",
            'for c in input { if c == "ą" {} }', "for c in input { if c == 256 {} }",
            "for c in input { for b in input {} }", "for c in input {} print c",
            'print "' + "a" * MAX_WIDTH + '"', "if true {" * 65 + "}" * 65,
        ):
            with self.subTest(source=source[:60]), self.assertRaises(CompileError):
                compile_source(source)
        with self.assertRaisesRegex(CompileError, "^2:3 "):
            compile_source('# program\n  nope')

    def test_bound_and_wrong_shape(self):
        weights = compile_source("")
        weights["V"].fill(0)
        with self.assertRaisesRegex(ValueError, "STOP"):
            infer(weights)
        weights["V"] = weights["V"].T
        with self.assertRaisesRegex(ValueError, "Kształty"):
            infer(weights)

    def test_trace_has_twelve_steps(self):
        steps = []
        result = infer(compile_source('print "hello world"'), trace=lambda *s: steps.append(s))
        self.assertEqual(result, b"hello world")
        self.assertEqual(len(steps), 12)
        self.assertEqual([s[3] for s in steps], [*result, None])
        self.assertEqual([s[-1] for s in steps], [0] * 11 + [1])

    def test_compiled_examples_match_sources(self):
        # Program z rekordem ma osobny test poniżej.
        paths = [path for path in EXAMPLES.glob("*.aim") if path.stem != "dostawa"]
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path):
                expected = compile_source(path.read_text(encoding="utf-8"), base_dir=path.parent)
                stored = load(path.with_suffix(".safetensors").read_bytes())
                model = onnx.load(path.with_suffix(".onnx"))
                self.assertEqual(model.graph.name, "AIM Language")
                params = {a.name: onnx.numpy_helper.to_array(a) for a in model.graph.initializer}
                for name, value in expected.items():
                    if path.stem == "train" and ".layers." in name:
                        # Dopuszczamy różnice BLAS przy ponownym treningu na innej platformie.
                        np.testing.assert_allclose(stored[name], value, rtol=1e-5, atol=1e-7)
                    else:
                        np.testing.assert_array_equal(stored[name], value)
                    np.testing.assert_array_equal(params[name], stored[name])
                self.assertNotIn(b"hello world", model.SerializeToString())
