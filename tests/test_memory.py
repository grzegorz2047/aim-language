import unittest

import numpy as np
import onnxruntime as ort

from aim_lang.core.compiler import CompileError, compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer


class MemoryTests(unittest.TestCase):
    def check(self, source, cases, *, guarded=True, exhaust=False):
        """Each case expects output bytes on success or an integer error status."""
        weights = compile_source(source)
        if exhaust:
            weights["steps_per_token"] = np.ones_like(weights["steps_per_token"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        model = ort.InferenceSession(
            export_onnx(weights), options, providers=["CPUExecutionProvider"]
        )
        for data, expected in cases:
            with self.subTest(data=data, expected=expected):
                result, *extra = model.run(None, {"input": np.frombuffer(data, np.uint8)})
                self.assertEqual(result.dtype, np.uint8)
                self.assertEqual(result.ndim, 1)
                failed = isinstance(expected, int)
                self.assertEqual(len(extra), int(guarded))
                if guarded:
                    self.assertEqual(extra[0].shape, ())
                    self.assertEqual(extra[0].dtype, np.int64)
                    self.assertEqual(extra[0].item(), expected if failed else 0)
                self.assertEqual(result.tobytes(), b"" if failed else expected)
                if failed:
                    with self.assertRaises(ValueError):
                        infer(weights, data)
                else:
                    self.assertEqual(infer(weights, data), expected)

    def test_constant_indices_signed_values_and_length(self):
        self.check("""
            let a: [i8; 2] = [-1; 2]
            a[1] = -128
            print len(a) print "," print a[0] print "," print a[1]
        """, [(b"", b"2,-1,-128")], guarded=False)

    def test_dynamic_reads_and_no_partial_output_on_failure(self):
        self.check("""
            let a: [u8; 3] = [10, 20, 30]
            print ">"
            for b in input { print a[b] }
        """, [(b"", b">"), (bytes([2, 0, 1]), b">301020"),
              (bytes([0, 3]), 1), (bytes([4]), 1), (bytes([255]), 1)])

    def test_signed_read_and_wide_write_do_not_alias(self):
        self.check("""
            let a: [u8; 2] = [3, 5]
            let i: i16 = 0
            for b in input { i = b - 2 print a[i] }
        """, [(bytes([2, 3]), b"35"), (bytes([0]), 1), (bytes([1]), 1)])
        self.check("""
            let a: [u8; 2] = [0; 2]
            print ">"
            for b in input { a[b + 1] = 9 }
            print a[1]
        """, [(bytes([0]), b">9"), (bytes([1]), 1), (bytes([255]), 1)])

    def test_repeated_writes_only_change_selected_element(self):
        self.check("""
            let a: [u8; 3] = [255, 10, 20]
            for b in input {
                a[b] = wrap(a[b] + 1)
                print a[b] print ","
            }
        """, [(bytes([0, 2, 0, 1, 2]), b"0,21,1,11,22,")])

    def test_boolean_array(self):
        self.check("""
            let seen: [bool; 4] = [false; 4]
            for b in input {
                if seen[b] { print b }
                seen[b] = true
            }
        """, [(bytes([3, 0, 3, 2, 0, 0]), bytes([3, 0, 0])), (bytes([4]), 1)])

    def test_full_byte_address_space(self):
        self.check("""
            let seen: [bool; 256] = [false; 256]
            for b in input { seen[b] = true }
            print len(seen)
            if seen[0] { print "a" }
            if seen[255] { print "z" }
        """, [(b"", b"256"), (bytes([255]), b"256z"), (bytes([255, 0]), b"256az")])

    def test_large_loop_limit_keeps_the_same_network_size(self):
        source = 'while false limit {} {{ print "x" }} print "ok"'
        small = compile_source(source.format(1))
        large = compile_source(source.format(65535))
        for key in ("h0", "W", "b", "V"):
            self.assertEqual(small[key].shape, large[key].shape)
        self.assertGreater(large["steps_per_token"].item(), small["steps_per_token"].item())
        self.check(source.format(65535), [(b"", b"ok")])

    def test_local_array_is_initialized_at_every_call(self):
        self.check("""
            fn lookup(i: u8) -> i8 {
                let a: [i8; 2] = [-1; 2]
                a[i] = 7
                return a[0]
            }
            for b in input { print lookup(b) print "," }
        """, [(bytes([0, 1, 0, 1]), b"7,-1,7,-1,")])

    def test_final_condition_call_after_exact_limit(self):
        self.check("""
            fn active(i: u2) -> bool { print "?" return i < 2 }
            let i: u2 = 0
            while active(i) limit 2 { print "x" i = wrap(i + 1) }
        """, [(b"", b"?x?x?")])

    def test_traversal_stops_before_index_equals_length(self):
        self.check("""
            let a: [i8; 3] = [-8, 0, 7]
            let i: u8 = 0
            while i < len(a) limit 3 {
                print a[i] print ","
                i = wrap(i + 1)
            }
        """, [(b"", b"-8,0,7,")])

    def test_nested_counters_reset_on_reentry(self):
        self.check("""
            let i: u2 = 0
            let j: u2 = 0
            for b in input {
                i = 0
                while i < b limit 2 {
                    j = 0
                    while j < 2 limit 2 { print "x" j = wrap(j + 1) }
                    i = wrap(i + 1)
                }
                print "."
            }
        """, [(bytes([2, 0, 1]), b"xxxx..xx."), (bytes([1, 3]), 2)])

    def test_final_condition_does_not_repeat_nested_body_in_budget(self):
        source = ("let active = true " + "while active limit 1 {" * 21
                  + "active = false" + "}" * 21 + 'print "ok"')
        self.check(source, [(b"", b"ok")])
        self.assertLess(compile_source(source)["steps_per_token"].item(), 200)

    def test_early_return_skips_remaining_iterations(self):
        self.check("""
            fn select(x: u8) -> u8 {
                while x > 0 limit 1 { return x }
                return 0
            }
            for b in input { print select(b) }
        """, [(bytes([5, 0, 9]), b"509")])

    def test_default_and_zero_limits(self):
        self.check("""
            let n: u9 = 0
            for b in input {
                while n < b + 2 { n = wrap(n + 1) }
                print n
            }
        """, [(bytes([254]), b"256"), (bytes([255]), 2)])
        self.check('while false limit 0 {} print "ok"', [(b"", b"ok")])
        self.check('print "!" while true limit 0 {}', [(b"", 2)])

    def test_exhausted_step_budget_is_distinct_from_loop_limit(self):
        self.check('print "!" while true limit 3 {}', [(b"", -1)], exhaust=True)

    def test_malformed_step_budgets_are_rejected(self):
        weights = compile_source("while false {}")
        for bad in (0, -1, 10_000_001, 3.5, [3], np.int32(3)):
            weights["steps_per_token"] = np.asarray(bad)
            with self.subTest(budget=bad):
                with self.assertRaisesRegex(ValueError, "steps_per_token"):
                    infer(weights)
                with self.assertRaisesRegex(ValueError, "steps_per_token"):
                    export_onnx(weights)

    def test_signed_write_and_index_smaller_than_array(self):
        self.check("""
            let a: [i8; 5] = [7, 9, 5, 6, 8]
            let i: u1 = 0
            for b in input {
                i = wrap(b)
                a[i] = -1
                print a[i] print ","
            }
            print a[2] print a[3] print a[4]
        """, [(bytes([0, 1]), b"-1,-1,568")])
        self.check("""
            let a: [u8; 4] = [10, 20, 30, 40]
            let i: i2 = 0
            for b in input { i = wrap(b) a[i] = 7 print a[i] }
        """, [(bytes([0, 1]), b"77"), (bytes([2]), 1), (bytes([3]), 1)])

    def test_boolean_assignment_and_aliasing(self):
        self.check("""
            let a: [bool; 3] = [false; 3]
            let yes = true
            for b in input {
                a[b] = !a[b]
                yes = a[b]
                if yes { print "1" } else { print "0" }
                a[b] = b == 1
            }
        """, [(bytes([1, 1, 2, 2]), b"1011")])
        self.check("""
            let a: [u8; 3] = [1, 2, 0]
            for b in input { a[a[b]] = a[b] print a[b] }
        """, [(bytes([0, 1, 2]), b"110")])

    def test_single_evaluation_and_loop_inside_condition(self):
        self.check("""
            fn init() -> u4 { print "!" return 3 }
            fn more(x: u4) -> bool {
                while x > 0 limit 1 { return true }
                return false
            }
            let a: [u4; 2] = [init(); 2]
            while more(a[0]) limit 3 {
                print a[0]
                a[0] = wrap(a[0] - 1)
            }
            print a[1]
        """, [(b"", b"!3213")])

    def test_old_identifiers_remain_available(self):
        self.check("""
            fn len(x: u8) -> u8 { return x }
            let while: u8 = 5
            let limit = true
            if limit { while = len(7) }
            print while
        """, [(b"", b"7")], guarded=False)
        self.check("""
            fn len(x: u8) -> bool { return x == 0 }
            let while: [u8; 1] = [1]
            let return: [u8; 1] = [0]
            let size = len(while)
            while[0] = 0
            return[0] = size
            if len(while[0]) { print return[0] }
        """, [(b"", b"1")], guarded=False)

    def test_invalid_programs(self):
        array = "let a: [u8; 2] = [1, 2] "
        for source in (
            "let a: [u8; 2] = [1]", "let a: [u8; 2] = [0; 3]",
            "let a: [u8; 2] = [0, 256]", "let a: [bool; 2] = [false, 0]",
            array + "print a[-1]", array + "a[2] = 1",
            array + "let i = true print a[i]", array + "a[false] = 1",
            array + "a[0] = true", array + "a[0] = a[1] + 1",
            "let x = 1 print len(x)", "let x = 1 print x[0]",
            "while 1 {}", "while true limit -1 {}", "while true limit 65536 {}",
            "let n = 1 while false limit n {}",
            "fn f(b: bool) -> u8 { while b limit 1 { return 1 } }",
            "let a: [u8; 0] = [0; 0]", "let a: [u1; 257] = [0; 257]",
            "let a: [u8; 2] = [1, 2, 3]", "let a: [u64; 256] = [0; 256]",
            "let a: [u8; 2] = [0; 2] let a = 1",
            "while true limit 65535 { while true limit 65535 {} }",
            "while false { for b in input {} }",
        ):
            with self.subTest(source=source), self.assertRaises(CompileError):
                compile_source(source)
