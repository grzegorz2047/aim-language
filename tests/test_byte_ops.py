import operator
from pathlib import Path
import unittest

import numpy as np
import onnxruntime as ort
from safetensors.numpy import load, save

from compiler import CompileError, compile_source
from onnx_export import export_onnx
from runtime import infer


class ByteOperations(unittest.TestCase):
    def check(self, source, expected, data=b"", status=0):
        for optimized in (False, True):
            with self.subTest(optimized=optimized):
                weights = load(save(compile_source(source, optimize=optimized)))
                if status:
                    with self.assertRaisesRegex(ValueError, "zero" if status == 3 else "indeks"):
                        infer(weights, data)
                else:
                    self.assertEqual(infer(weights, data), expected)
                options = ort.SessionOptions()
                options.intra_op_num_threads = options.inter_op_num_threads = 1
                graph = ort.InferenceSession(export_onnx(weights), options,
                                             providers=["CPUExecutionProvider"])
                output, *code = graph.run(None, {"input": np.frombuffer(data, np.uint8)})
                self.assertEqual((output.tobytes(), code[0].item() if code else 0),
                                 (expected, status))

    def test_precedence_and_left_associativity(self):
        self.check('print 100 - 3 * 20 + 9 / 4 print "," print (2 + 3) * 10', b"42,50")
        self.check('print 33 % 10 * 4 print "," print 24 / 3 / 2', b"12,4")
        self.check('let a = (12 + 5) * 2 let b = a % 5 == 4 && a / 2 == 17 if b {print a}', b"34")

    def test_full_product_width_and_reset(self):
        data = bytes([255, 0, 3, 5, 1, 200, 201, 202, 7, 0, 255])
        self.check('for b in input { print b * b print "," }',
                   b"65025,0,9,25,1,40000,40401,40804,49,0,65025,", data)
        self.check('let x: u8 = 255 let y: u16 = x * x x = wrap(y) print x', b"1")
        self.check('let a: u8 = 255 let b: u8 = 255 let c = a*b c = 65535 print c', b"65535")

    def test_all_byte_values_and_repeated_division(self):
        for symbol, op in (("*", operator.mul), ("/", operator.floordiv), ("%", operator.mod)):
            with self.subTest(symbol=symbol):
                data = bytes([255, 255, 1, 255, 7, 1, 1, *range(1, 256)])
                expected = "".join(f"{op(a, b)}," for a, b in zip(b"\0" + data, data))
                self.check(f'let a: u8 = 0 for b in input {{print a {symbol} b print "," a = b}}',
                           expected.encode(), data)

    def test_zero_discarding_output_and_distinct_status(self):
        for operator in ("/", "%"):
            self.check(f'print "lost" print 0 {operator} 0', b"", status=3)
            self.check(f'for b in input {{ print 255 {operator} b }}', b"", b"\1\0", status=3)
        self.check('let a: [u8; 1] = [1] for b in input { print a[b] / 0 }', b"", b"\1", status=1)

    def test_static_ranges(self):
        self.check('let a: u8 = 255 let x: u4 = a % 16 let y: u4 = a / 16 print x print y',
                   b"1515")
        for source in ("let x: u8 = 255 let y: u8 = x * 2", "print 1 / -1", "print 256 * 1",
                       "let x: i8 = 3 print x % 2", "print 20 * 20 / 4", "print 2 % true",
                       "print 8 // 2", "print 1 *", "let x = true * 2"):
            with self.subTest(source=source), self.assertRaises(CompileError):
                compile_source(source)

    def test_short_circuit_skips_side_effects_and_errors(self):
        self.check("""
            fn mark(x: u8) -> bool { print x return x > 0 }
            if mark(1) || mark(2) && mark(3) { print "A" }
            if mark(0) && mark(4) || mark(5) { print "B" }
            if !(true || 7/0 == 0) { print "!" }
            if false && 7%0 == 0 { print "!" }
        """, b"1A05B")
        self.check("""
            let a: [u8; 2] = [0, 1]
            for b in input {
                if b < len(a) && a[b] > 0 { print "A" }
                if b >= len(a) || a[b] == 0 { print "B" }
            }
        """, b"BABB", bytes([0, 1, 2, 255]))
        self.check('if false || 0 / 0 == 0 {}', b"", status=3)

    def test_boolean_grouping_arguments_and_while(self):
        self.check("""
            fn check(b: bool) -> bool { return (b && !false) || false }
            let a = true || true && false
            let b = (true || true) && false
            let i: u8 = 0
            while check(a && !b) && (i + 1) <= 2 limit 2 {
                print i
                i = wrap(i + 1)
            }
        """, b"01")
        for source in ("if 1 && true {}", "if true || 1 {}", "if true || missing() {}",
                       "if false && 256*2 == 0 {}", "if true & false {}", "let x = 1 || true",
                       "if (true || false {}", "if " + "(" * 65 + "true" + ")" * 65 + " {}"):
            with self.subTest(source=source), self.assertRaises(CompileError):
                compile_source(source)

    def test_calculator(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "arithmetic" / "byte_ops.aim"
        self.check(path.read_text(encoding="utf-8"),
                   b"65025 1 0\n85 3 2\n0 brak dzielenia\nBrakuje drugiego bajtu\n",
                   bytes([255, 255, 17, 5, 7, 0, 4]))
