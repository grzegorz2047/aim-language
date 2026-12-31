import operator
from pathlib import Path
import unittest

import numpy as np
import onnxruntime as ort

from aim_lang.core.compiler import CompileError, compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer


class NumberTests(unittest.TestCase):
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

    def test_decimal_boundaries(self):
        for kind, value in (("u1", 1), ("i2", -2), ("i8", -128), ("u8", 255),
                            ("u64", 2**64 - 1), ("i64", -(2**63)), ("i64", 2**63 - 1)):
            with self.subTest(kind=kind, value=value):
                self.check(f"let x: {kind} = {value} print x", str(value).encode())
        self.check('print -42 print "," print 0', b"-42,0")

    def test_expressions_and_inferred_width(self):
        self.check("let x: u8 = 10 let y = x + 20 print y", b"30")
        self.check("let x: u8 = 10 let neg = x - 255 print neg", b"-245")
        self.check("let x: u8 = 10 print x - 3 - 2", b"5")
        self.check("let x: u8 = 10 print x - (3 - 2)", b"9")
        self.check("let x: u8 = 255 let y: u8 = x + 0 print y", b"255")
        self.check("let x: i8 = -128 let y: u8 = 255 print x + y", b"127")
        self.check("let x: i8 = -128 let y: i8 = -127 print x + y", b"-255")
        # Inference uses the full declared ranges, even for zero-initialized variables.
        self.check("let x: u8 = 0 let y: u8 = 0 let z = x + y z = 511 print z", b"511")
        self.check("let x: u8 = 0 let y: u8 = 0 let z = x - y z = -256 print z", b"-256")

    def test_raw_byte_and_decimal_expression(self):
        data = bytes([0, 9, 99, 127, 255])
        expected = b"".join(bytes([b]) + str(b + 1).encode() + b"," for b in data)
        self.check('for b in input { print b print b + 1 print "," }', expected, data)

    def test_carry_and_borrow_between_input_bytes(self):
        data = bytes([0, 255, 255, 0, 128, 127, 1, 0])
        for symbol, op in (("+", operator.add), ("-", operator.sub)):
            with self.subTest(symbol=symbol):
                source = f"""
                    let prev: u8 = 0
                    for b in input {{ print b {symbol} prev print "," prev = b }}
                """
                expected = "".join(f"{op(b, a)}," for a, b in zip(b"\0" + data, data))
                self.check(source, expected.encode(), data)

    def test_wrap_and_in_place_updates(self):
        self.check("let x: u8 = wrap(256) print x", b"0")
        self.check("let x: u8 = 0 x = wrap(x - 1) print x", b"255")
        self.check("let x: i8 = -128 x = wrap(x - 1) print x", b"127")
        self.check("""
            let x: i8 = 126
            for b in input { x = wrap(x + b) print x print "," }
        """, b"127,-128,-1,0,", bytes([1, 1, 127, 1]))

    def test_signed_comparisons_and_flag_assignment(self):
        data = bytes([0, 126, 127, 128, 255])
        for symbol, op in (("==", operator.eq), ("!=", operator.ne), ("<", operator.lt),
                           ("<=", operator.le), (">", operator.gt), (">=", operator.ge)):
            with self.subTest(symbol=symbol):
                source = f"""
                    let flag = false
                    for b in input {{
                        flag = b - 127 {symbol} 0
                        if flag {{ print "1" }} else {{ print "0" }}
                    }}
                """
                expected = b"".join(b"1" if op(b - 127, 0) else b"0" for b in data)
                self.check(source, expected, data)
        self.check("""
            let x: i8 = -1
            for b in input { if x < b { print b } x = wrap(b) }
        """, bytes([0, 255, 1]), bytes([0, 0, 255, 1]))

    def test_invalid_numbers_and_types(self):
        for source in (
            "let x: u0 = 0", "let x: i1 = 0", "let x: i65 = 0", "let x: u65 = 0",
            "let x: u8 = -1", "let x: u8 = 256", "let x: i8 = -129", "let x: i8 = 128",
            "let x: u64 = 18446744073709551616", "let x: i64 = -9223372036854775809",
            "let x: u8 = 0 x = x + 1", "let x: u8 = 0 let y: u8 = x + x",
            "let x: u8 = 0 let y: u8 = 0 let z = x + y z = 512",
            "let x: u8 = 0 let y: u8 = 0 let z = x - y z = 256",
            "let x = wrap(10)", "print wrap(42)", "let x: u8 = true",
            "let x = 1 x = false", "let x = true x = 1", "let x = false print x + 1",
            "if true { let x = 1 }", "let x = 1 if x {}", "let x = 1 let x = true",
            "print (2 + 1", "print 1 +", "let x: = 3", "let x: u8 = wrap()",
        ):
            with self.subTest(source=source), self.assertRaises(CompileError):
                compile_source(source)

    def test_negation_and_typed_flags(self):
        self.check("""
            let x: i8 = -128
            let negative: bool = x < 0
            let same = x == -128
            if negative { if same { print -x } }
        """, b"128")
        self.check('let a: u8 = 5 print -(a + 9)', b"-14")
        self.check('let x: u8 = 0 for b in input { x = b if x >= 10 { print x } }',
                   b"10100255", bytes([9, 10, 100, 255]))

    def test_no_loss_of_precision_above_float32(self):
        self.check("let x: u32 = 4294967295 print x + 1", b"4294967296")
        self.check("let x: u64 = 18446744073709551615 print x + x",
                   b"36893488147419103230")
        self.check("let x: i64 = -9223372036854775808 print x - 1",
                   b"-9223372036854775809")

    def test_example_with_wrapping_counter(self):
        source = (Path(__file__).resolve().parents[1] / "examples" / "count.aim")
        self.check(source.read_text(encoding="utf-8"), b"1", b"A" * 256 + b"abA")

    def test_wrap_can_still_be_an_identifier(self):
        self.check("let x: u8 = 0 for wrap in input { x = wrap print x }", b"42", b"*")
        self.check("let wrap: u8 = 255 wrap = wrap(wrap + 1) print wrap", b"0")
        self.check('let wrap = true if wrap { print "ok" }', b"ok")

    def test_narrowing_error_points_at_the_expression(self):
        with self.assertRaisesRegex(CompileError, "^2:5 .*wrap"):
            compile_source("let x: u8 = 255\nx = x + 1\nprint x")

    def test_inferred_counter_does_not_suggest_silent_wrap(self):
        source = "let n = 0 for b in input { n = n + 1 } print n"
        with self.assertRaisesRegex(CompileError, "0…1.*jawny typ") as error:
            compile_source(source)
        self.assertNotIn("wrap", str(error.exception))
        warnings = []
        compile_source(source.replace("n + 1", "wrap(n + 1)"), warnings_out=warnings)
        self.assertIn("0…1", warnings[0])
