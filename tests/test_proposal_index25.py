"""Candidate reads lower to ordinary, range-checked decision plans."""

import tempfile
import unittest

import numpy as np

from aim_lang.records.source import Record, compile_record
from aim_lang.records.resolve import Resolver
from aim_lang.records.why import explain
from aim_lang.records.decisions import compile_decision
from tests.test_records import compare, weights
from tests.test_resolve import artifacts


def rule(length=3, *, k=None, element="u8", check="true", goal="maximize 255 - p.fp[i]"):
    return (f"record Item {{ tag:u8 fp:[{element};{length}] }} "
            f"decide p:Item {{ propose i from 0..{length if k is None else k} "
            f"check {check} {goal} else infeasible }}")


class ProposalIndexTests(unittest.TestCase):
    def test_selects_only_declared_prefix_and_keeps_byte_bounds(self):
        source = rule(5, k=3, check="p.fp[i] >= p.tag")
        rows = np.array([[0, 7, 7, 10, 0, 0], [8, 1, 5, 250, 9, 0],
                         [50, 0, 1, 49, 255, 0], [1, 255, 2, 15, 1, 1]], np.uint8)
        answers, status = compare(source, rows)
        self.assertEqual(answers.tolist(), [[2, 0, 248], [2, 2, 5], [3, 0, 0], [2, 1, 253]])
        self.assertFalse(status.any())
        parser = Record(source, ".")
        compile_decision(parser, safe_only=True)
        interval = parser.plan.type(parser.proposal_fields["fp"])
        self.assertEqual((interval.low, interval.high), (0, 255))
        self.assertFalse(any(s[0] == "field" and s[1] in (4, 5) for s in parser.plan.ops))

    def test_singleton_and_full_byte_domain_both_backends(self):
        out, _ = compare(rule(1), np.array([[9, 255], [3, 0]], np.uint8))
        self.assertEqual(out.tolist(), [[2, 0, 0], [2, 0, 255]])
        rows = np.full((3, 257), 200, np.uint8)
        rows[0, 1], rows[1, 129], rows[2, 256] = 0, 1, 2
        out, _ = compare(rule(256), rows)
        self.assertEqual(out.tolist(), [[2, 0, 255], [2, 128, 254], [2, 255, 253]])

    def test_wide_and_signed_fields_preserve_offset_stride_and_limits(self):
        for element, values, goal, expected in (
                ("u16le", [256, 1, 65535], "minimize p.fp[i]", [2, 1, 1]),
                ("u24le", [1, 65535, 16777215], "maximize p.fp[i]", [2, 2, 16777215]),
                ("i16le", [32767, -32768, 0], "minimize 32768 + p.fp[i]", [2, 1, 0])):
            size = 3 if element == "u24le" else 2
            data = b"\x7f" + b"".join(v.to_bytes(size, "little", signed=element == "i16le") for v in values)
            answer, _ = compare(rule(element=element, goal=goal), np.frombuffer(data, np.uint8)[None])
            self.assertEqual(answer.tolist(), [expected])

    def test_indexed_argument_immutable_function_and_static_iterator(self):
        source = rule(goal="maximize sum(j in 0..3, if j == i { f(p.fp[i]) } else { 0 })")
        source = source.replace("decide", "immutable fn f(x:u8)->u8 { return x } decide")
        out, _ = compare(source, np.array([[0, 7, 11, 1]], np.uint8))
        self.assertEqual(out.tolist(), [[2, 1, 11]])

    def test_large_batched_keys_and_rejected_candidates(self):
        # A single row misses the CPU ReduceMax(INT64) failure in ORT 1.24.4.
        values = [[1, 1, 1, 8388609], [0, 0, 0, 0], [0, 0, 0, 16777215],
                  [8388609, 8388609, 0, 1], [1, 0, 0, 1], [8388607, 8388608, 8388609, 0],
                  [0, 16777215, 16777215, 0], [0, 1, 0, 0]]
        rows = np.array([list(b"\0" + b"".join(v.to_bytes(3, "little") for v in row))
                         for row in values], np.uint8)
        for objective, best in (("maximize", max), ("minimize", min)):
            for suffix in ("", " % 8388608"):
                with self.subTest(objective=objective, suffix=suffix):
                    source = rule(4, element="u24le", check="p.fp[i] > 0", goal=f"{objective} p.fp[i]{suffix}")
                    out, status = compare(source, rows)
                    expected = []
                    for row in values:
                        costs = {i: v % 8388608 if suffix else v for i, v in enumerate(row) if v}
                        winner = best(costs, key=costs.get, default=None)
                        expected.append([3, 0, 0] if winner is None else [2, winner, costs[winner]])
                    self.assertEqual(out.tolist(), expected)
                    self.assertFalse(status.any())

    def test_reject_out_of_bounds_slices_dimensions_and_other_dynamic_ids(self):
        for source in (rule(k=4), rule(k=4, check="i < 3"), rule(element="[u8;2]"),
                       rule().replace("[i]", "[i:2]"), rule().replace("[i]", "[i+1]"),
                       rule().replace("[i]", "[tag]"), rule().replace("[i]", "[p.tag]"),
                       rule().replace("[i]", "[3]")):
            with self.subTest(source=source), self.assertRaises(ValueError):
                compile_record(source)
        with self.assertRaisesRegex(ValueError, r"p\.fp\[i\].*0\.\.4.*0…2"):
            compile_record(rule(k=4))
        with self.assertRaisesRegex(ValueError, r"jednowymiarowej tablicy.*p\.fp\[i\]"):
            compile_record(rule().replace("[i]", "[i][0]"))
        with self.assertRaisesRegex(ValueError, "4096 operacji"):
            fields = " ".join(f"{name}:[u8;256]" for name in "abcdefgh")
            total = "+".join(f"r.{name}[i]" for name in "abcdefgh")
            compile_record(f"record R {{ {fields} }} decide r:R {{ propose i from 0..256 "
                           f"check true maximize {total} else infeasible }}")

    def test_require_cannot_use_proposal_but_can_use_its_own_iterator(self):
        source = rule().replace("check true", "require p.fp[i] > 0 check true")
        with self.assertRaisesRegex(ValueError, r"require.*propose.*p\.fp\[i\].*check.*maximize/minimize"):
            compile_record(source)
        explicit = source.replace("require p.fp[i]", "require sum(i in 0..3, p.fp[i])")
        out, status = compare(explicit, np.array([[0, 4, 1, 0], [0, 0, 0, 0]], np.uint8))
        self.assertEqual(out.tolist(), [[2, 2, 255], [0, 0, 0]])
        self.assertEqual(status.tolist(), [0, 1])

    def test_shortlists_are_not_index_ranges_and_hint_is_executable(self):
        source = ("record R { choices:[u8;2] v:[u8;3] } decide p:R { propose i from p.choices limit 2 "
                  "check true maximize p.v[i] else unknown }")
        with self.assertRaisesRegex(ValueError, r"p\.v\[i\].*propose.*check.*i < 3.*stałego iteratora.*sum.*if"):
            compile_record(source)
        with self.assertRaisesRegex(ValueError, "nie jest dostępne"):
            compile_record(source.replace("p.v[i]", "p.choices[i]"))
        explicit = source.replace("check true", "check i < 3").replace(
            "p.v[i]", "sum(j in 0..3, if i == j { p.v[j] } else { 0 })")
        out, _ = compare(explicit, np.array([[255, 2, 1, 2, 17], [9, 8, 1, 2, 3]], np.uint8))
        self.assertEqual(out.tolist(), [[1, 2, 17], [0, 0, 0]])
        with tempfile.TemporaryDirectory() as root:
            weights(root)
            proposal = ('record R { data:u8 v:[u8;3] } model net from "p.safetensors" '
                        'decide p:R { propose i from top(net(p.data), 2) '
                        'check i < 3 maximize p.v[i] else unknown }')
            with self.assertRaisesRegex(ValueError, r"p\.v\[i\].*top.*sum.*if"):
                compile_record(proposal, root)

    def test_cost_interval_and_objective_advice_without_loosening_validation(self):
        for goal, alternative in (("maximize", "minimize"), ("minimize", "maximize")):
            with self.assertRaisesRegex(ValueError, rf"{goal}.*nieujemną.*low=-255, high=0.*255.*{alternative} x"):
                compile_record(rule(goal=f"{goal} 0 - p.fp[i]"))
        with self.assertRaisesRegex(ValueError, "low=-32768, high=32767"):
            compile_record(rule(element="i16le", goal="maximize p.fp[i]"))
        with self.assertRaisesRegex(ValueError, "przekroczy limit"):
            compile_record(rule(goal="minimize if i==1 { -2147483647 } else { 2147483647 }"))
        with self.assertRaisesRegex(ValueError, "nieujemną"):
            compile_record(rule(goal="maximize true"))

    def test_why_and_resolve_keep_original_check_and_ties(self):
        source = rule(check="p.fp[i] >= p.tag")
        details, = explain(source, np.array([[10, 1, 9, 3]], np.uint8))
        condition, = details["conditions"]
        self.assertEqual(condition["condition"], "p.fp[i] >= p.tag")
        self.assertEqual((condition["closest"], condition["missing"]), (1, 1))
        for program in artifacts(source.replace("tag:u8", "tag:u8? in 0..4")):
            out, status, ties = program.run(np.array([[2, 3, 1, 3]], np.uint8))
            self.assertEqual(out.tolist(), [[2, 0, 252]])
            self.assertFalse(status.any())
            self.assertEqual(ties.tolist(), [[True, False, True]])

    def test_resolve_indexed_field_against_full_python_search(self):
        source = ("record R { tag:u8? in 0..256 v:[u8;5] } "
                  "decide p:R { propose i from 0..5 check p.v[i] > 0 && p.v[i] >= p.tag "
                  "maximize 255 - p.v[i] else infeasible }")
        engine = Resolver(source, backend="both")
        for values, status in (([0, 0, 0, 0, 0], "INFEASIBLE"),
                               ([255, 0, 255, 255, 0], "SURE"),
                               ([0, 42, 42, 0, 42], "SPLIT"),
                               ([5, 0, 3, 5, 255], "ASK"),
                               ([255, 127, 0, 127, 255], "SPLIT")):
            with self.subTest(values=values):
                expected = []
                for tag in range(256):
                    eligible = [i for i, v in enumerate(values) if v and v >= tag]
                    lowest = min((values[i] for i in eligible), default=None)
                    winners = [i for i in eligible if values[i] == lowest]
                    cost = None if lowest is None else 255 - lowest
                    expected.append(dict(values=dict(tag=tag), choices=winners, cost=cost))
                report = engine.resolve({"v": values}, variants=True)
                self.assertEqual(report["pairs"], 256 * len(values))
                self.assertEqual(report["variants"], expected)
                self.assertEqual(report["status"], status)
