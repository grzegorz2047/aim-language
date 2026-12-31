import unittest

import numpy as np
import onnxruntime as ort

from aim_lang.core.compiler import CompileError, compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer


class FunctionTests(unittest.TestCase):
    def check(self, source, expected, data=b""):
        weights = compile_source(source)
        self.assertEqual(infer(weights, data), expected)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        model = ort.InferenceSession(
            export_onnx(weights), options, providers=["CPUExecutionProvider"]
        )
        output, = model.run(["output"], {"input": np.frombuffer(data, np.uint8)})
        self.assertEqual(output.tobytes(), expected)

    def test_numeric_result_in_expression(self):
        self.check("""
            fn add(a: u8, b: u8) -> u9 { return a + b }
            let total = add(255, 255)
            print total - 10
        """, b"500")

    def test_forward_reference_and_distinct_call_results(self):
        self.check("""
            fn diff(a: u8, b: u8) -> i9 { return a - b }
            fn next(x: u8) -> u8 { return step(x) }
            fn step(x: u8) -> u8 { return wrap(x + 1) }
            print diff(next(255), next(41))
        """, b"-42")

    def test_parameters_are_copies(self):
        self.check("""
            fn inc(x: u8) -> u8 {
                x = wrap(x + 1)
                return x
            }
            let x: u8 = 255
            print inc(x)
            print ","
            print x
        """, b"0,255")

    def test_fresh_locals_on_each_loop_iteration(self):
        self.check("""
            fn local(x: u8) -> u8 {
                let n: u8 = 0
                let active = false
                if x == 1 { n = 9 active = true }
                if active { return 7 }
                return n
            }
            for b in input { print local(b) }
        """, b"07070", bytes([0, 1, 0, 1, 0]))

    def test_main_boolean_calls_and_returns_in_both_branches(self):
        self.check("""
            fn main() {
                for b in input {
                    if negate(is_small(b)) { print b }
                }
            }
            fn is_small(x: u8) -> bool {
                if x < 128 { return true } else { return false }
            }
            fn negate(flag: bool) -> bool { return !flag }
        """, bytes([128, 255]), bytes([127, 128, 0, 255]))

    def test_early_return_resumes_at_caller(self):
        self.check("""
            fn choose(flag: bool, value: i8) -> i8 {
                if flag { return value }
                return -1
            }
            let enabled = false
            for b in input {
                enabled = b == "Y"
                print choose(enabled, 42)
                print ","
            }
        """, b"42,-1,42,", b"YNY")

    def test_procedure_calls(self):
        self.check("""
            fn show(x: u8) { print x print "!" }
            show(42)
            show(0)
        """, b"42!0!")

    def test_return_without_value_and_input_loop_exit(self):
        self.check("""
            fn show(b: u8) {
                if b == 0 { return }
                print b
            }
            fn main() {
                for b in input {
                    if b == 255 { return }
                    show(b)
                }
                print "!"
            }
        """, b"34", bytes([3, 0, 4, 255, 7]))

    def test_nested_calls_once_in_source_order(self):
        self.check("""
            fn mark(n: u4) -> u4 { print n return n }
            fn diff(a: u4, b: u4) -> i5 { return a - b }
            print diff(mark(3), mark(5))
            print mark(mark(4))
        """, b"35-2444")

    def test_boolean_results_and_variable_values(self):
        self.check("""
            fn less(x: u8, y: u8) -> bool { return x < y }
            fn flip(x: bool) -> bool { x = !x return x }
            let ok = less(0, 1)
            for b in input {
                ok = flip(less(b, 128))
                if !ok { print b }
            }
        """, bytes(range(128)), bytes(range(256)))

    def test_legacy_identifiers_and_forward_declaration_after_script(self):
        self.check("for fn in input { print fn }", b"ABC", b"ABC")
        self.check('let fn = 1 print fn print "z"', b"1z")
        self.check('let return = 1 return = 0 print return', b"0")
        self.check('print value() fn value() -> u8 { return 7 } print "!"', b"7!")
        self.check('fn f() { print "!" } let fn = 1 print fn f()', b"1!")
        self.check('let fn = 2 print fn show(fn) fn show(x: u8) { print x }', b"22")

    def test_unicode_identifiers(self):
        self.check("""
            fn zwiększ(źródło: u8) -> u9 { return źródło + 1 }
            let żółty = 42
            print zwiększ(żółty)
        """, b"43")

    def test_unused_function_has_no_runtime_cost(self):
        plain = compile_source('print "ok"')
        extra = compile_source('fn hidden() { print "hidden" } print "ok"')
        for key in plain:
            np.testing.assert_array_equal(plain[key], extra[key])

    def test_call_diagnostics_and_combined_depth(self):
        with self.assertRaisesRegex(CompileError, "^2:7 .*'b'"):
            compile_source("fn f(a: u8, b: u8) -> u9 { return a + b }\nprint f(1,)")
        with self.assertRaisesRegex(CompileError, "^3:10 .*zakresie"):
            compile_source("fn bad() -> u8 {\n  print 1\n  return 256\n}")
        source = "print f0() "
        for i in range(10):
            expr = f"f{i+1}()" if i < 9 else "1"
            source += f"fn f{i}() -> u1 {{ return {'(' * 55}{expr}{')' * 55} }}"
        with self.assertRaisesRegex(CompileError, "64"):
            compile_source(source)

    def test_invalid_calls(self):
        for source in (
            "print missing(1)",
            "fn f(x: u8) {} f()",
            "fn f(x: u8) {} f(1, 2)",
            "fn f(x: u8) {} f(-1)",
            "fn f(x: u8) {} f(256)",
            "fn f(x: u8) {} f(true)",
            "fn f(x: bool) {} f(1)",
            "fn f(x: u8) {} let x: u9 = 1 f(x)",
            'fn show() { print "ok" } print show()',
            "fn f() {} let x = f()",
            "fn f() -> u8 { return 1 } f()",
            "fn f() -> bool { return true } print f()",
            "fn main() { main() }",
            "fn a() { a() } a()",
            "fn a() { b() } fn b() { a() } a()",
            "fn f() -> u8 { return x } let x: u8 = 1 print f()",
            "fn f() -> u8 { return x } fn g(x: u8) -> u8 { return f() } print g(1)",
        ):
            with self.subTest(source=source), self.assertRaises(CompileError):
                compile_source(source)

    def test_invalid_definitions_even_if_unused(self):
        for source in (
            "return 42",
            "fn f() {} fn f() {}",
            "fn f(x: u8, x: bool) {}",
            "fn f(x) {}",
            "fn f() -> u8 {}",
            "fn f(x: bool) -> u8 { if x { return 1 } }",
            "fn f() -> bool { return 1 }",
            "fn f() -> u8 { return false }",
            "fn f(x: u8) -> u8 { return x + 1 }",
            "fn f() { return 42 }",
            "fn f() { unknown() }",
            "fn f() { for b in input { print b } }",
            "fn f() { fn g() {} }",
            "fn f() { f() }",
            "fn f() {} fn g() { f(1) }",
            "fn f() -> u8 { return 7",
            "fn wrap() {}",
            "fn main() -> u8 { return 0 }",
            "fn main(x: u8) {}",
            'fn main() {} print "outside"',
        ):
            with self.subTest(source=source), self.assertRaises(CompileError):
                compile_source(source)
