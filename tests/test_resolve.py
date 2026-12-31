"""Wspólne optimum, stabilny próg i pytanie rozstrzygające pełnego decide."""
import argparse
from contextlib import redirect_stdout
import io
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aim_lang.records.extensions import Artifact
from aim_lang.records.source import compile_record
from aim_lang.records.resolve import (Resolver, command, compile_resolve, has_unknowns, register, resolve)
from examples.roadmap10.progi import SOURCE as BASE_MEAL


OFFER = """record Offers { current: u16le, proposed: u16le, months: u8, activation: u16le, router: u16le? in 0..16384, monthly: u8? in 0..2 }
decide b: Offers {
    propose x from 0..2
    require b.months > 0
    check x < 2
    minimize (1 - bit(x,0)) * b.current * b.months +
         bit(x,0) * (b.proposed * b.months + b.activation +
                     b.router * (1 - bit(b.monthly,0) + bit(b.monthly,0) * b.months))
    else infeasible
}"""
NIGHT = """record Shift {
    start: u16le, finish: u16le, pause_start: u16le, end_clock: u16le,
    day: u8? in 0..2, taken: u8? in 0..2
}
decide b: Shift {
    propose x from 0..2
    require b.start < 1440 && b.finish > b.start && b.finish < b.start + 1440 &&
            b.pause_start < 2880 && b.end_clock < 1440 &&
            (b.taken == 0 || (b.start <= b.pause_start &&
             b.pause_start < b.end_clock + 1440 * b.day &&
             b.end_clock + 1440 * b.day <= b.finish))
    check x == b.taken
    minimize (b.finish + 2880 - b.start % 1440 -
              bit(x, 0) * ((b.end_clock + 1440 - b.pause_start % 1440) % 1440)) % 1440
    else infeasible
}"""
MEAL = BASE_MEAL.replace("minutes: u8", "minutes: u8? in 15..121").replace("oven: u8", "oven: u8? in 0..2")


def program(fields="value: u8? in 0..3", *, k=3, require="", check="true", goal="minimize 0"):
    return (f"record Item {{ {fields} }} decide r: Item {{ propose i from 0..{k} "
            f"{require} check {check} {goal} else infeasible }}")


def artifacts(source):
    return [Artifact(blob, suffix) for blob, suffix in
            zip(compile_resolve(source), (".safetensors", ".onnx"), strict=True)]


class ResolveTests(unittest.TestCase):
    def test_safetensors_only_path_skips_onnx(self):
        from unittest.mock import patch
        from aim_lang.records.why import explain
        with patch("aim_lang.records.decisions.export", side_effect=AssertionError("unexpected ONNX")):
            answer = resolve(program(), {}, backend="safetensors")
            self.assertEqual(answer["choices"], [0, 1, 2])
            self.assertEqual(explain(program(), np.array([[0]], np.uint8))[0]["reason"], "found")

    def test_why_reports_validity_and_keeps_ties(self):
        from aim_lang.records.why import explain
        source = program("x: u16le? in 256..260", require="require r.x != 257",
                         check="i + 256 >= r.x")
        rows = np.array([[255, 0], [1, 1], [0, 1], [3, 1]], np.uint8)
        results = explain(source, rows)
        self.assertEqual([x["reason"] for x in results], ["require", "require", "found", "check"])
        self.assertEqual(results[2]["choices"], [0, 1, 2])
        self.assertEqual(results[3]["conditions"][0]["missing"], 1)

    def test_offer_at_budget(self):
        engine = Resolver(OFFER)
        values = dict(current=7900, proposed=6900, activation=4900, months=24)
        both = engine.resolve(values)
        self.assertEqual((both["status"], both["field"], both["largest_group"]), ("ASK", "router", 2))
        self.assertEqual(both["pairs"], 65536)
        monthly = engine.resolve(dict(values, monthly=1))
        self.assertEqual((monthly["status"], monthly["threshold"]), ("SPLIT", 796))
        self.assertEqual(monthly["intervals"], [
            dict(low=0, high=795, choice=1, choices=[1], cost_min=170500, cost_max=189580),
            dict(low=796, high=16383, choice=0, choices=[0], cost_min=189600, cost_max=189600),
        ])
        for fee, cost, choice in ((795, 189580, 1), (796, 189600, 0)):
            known = engine.resolve(dict(values, monthly=1, router=fee))
            self.assertEqual((known["status"], known["choice"], known["cost_min"], known["pairs"]),
                             ("SURE", choice, cost, 2))
        old = engine.resolve(dict(values, proposed=8900))
        self.assertEqual((old["status"], old["choice"], old["cost_max"]), ("SURE", 0, 189600))

    def test_night_require_filters_without_asking(self):
        values = dict(start=1320, finish=1800, pause_start=1425, end_clock=15)
        outputs = []
        for backend in ("onnx", "safetensors", "both"):
            engine = Resolver(NIGHT, backend=backend)
            yes = engine.resolve(dict(values, taken=1, day=None))
            self.assertEqual((yes["status"], yes["cost_min"], yes["excluded"]), ("SURE", 450, 1))
            unknown = engine.resolve(values, variants=True)
            self.assertEqual((unknown["status"], unknown["field"]), ("SPLIT", "taken"))
            self.assertEqual([x["cost"] for x in unknown["variants"]], [480, 480, 450])
            with self.assertRaisesRegex(ValueError, "require"):
                engine.resolve(dict(values, taken=1, day=0))
            outputs.append(unknown)
        self.assertEqual(outputs[1:], outputs[:2])

    def test_full_ties_crossing_and_infeasible(self):
        # Pierwszy wybór z remisu byłby błędny dla pozostałych uzupełnień.
        report = resolve(program(check="i == 1 || r.value == 0"), {}, variants=True)
        self.assertEqual((report["status"], report["choices"]), ("SURE", [1]))
        self.assertEqual(report["variants"][0]["choices"], [0, 1, 2])
        for goal in ("maximize 83", "minimize 83"):
            result = resolve(program(k=256, goal=goal), {})
            self.assertEqual(result["choices"], list(range(256)))
            self.assertEqual(result["cost_max"], 83)
        split = resolve(program(check="i == 1 && r.value > 0"), {})
        self.assertEqual((split["threshold"], split["intervals"][0]["choice"]), (1, None))
        self.assertIsNone(split["intervals"][0]["cost_min"])
        none = resolve(program(check="false"), {})
        self.assertEqual((none["status"], none["choice"], none["cost_max"]),
                         ("INFEASIBLE", None, None))

    def test_threshold_tie_longest_prefix_and_require_gaps(self):
        source = program("value: u8? in 4..12", require="require r.value != 8",
                         check="(i == 1 && r.value <= 7) || (i == 0 && r.value >= 7)")
        report = resolve(source, {}, variants=True)
        self.assertEqual((report["status"], report["threshold"], report["excluded"]), ("SPLIT", 9, 1))
        self.assertEqual([(i["low"], i["high"], i["choice"]) for i in report["intervals"]],
                         [(4, 7, 1), (9, 11, 0)])
        self.assertEqual(report["variants"][3]["choices"], [0, 1])

    def test_multiple_unknowns_minimax_and_irrelevant_fields(self):
        source = program("noise: u8? in 0..7, a: u8? in 0..2, b: u8? in 0..2", k=2,
                         check="i == (r.a + r.b) % 2")
        report = resolve(source, {})
        self.assertEqual((report["status"], report["field"], report["largest_group"]),
                         ("ASK", "a", 14))
        self.assertIn("a", report["question"])
        report = resolve(source.replace("b: u8? in 0..2", "b: u8? in 0..3"), {})
        self.assertEqual((report["status"], report["field"], report["largest_group"]),
                         ("ASK", "b", 14))
        known = resolve(source, {"a": 0})
        self.assertEqual((known["status"], known["field"]), ("SPLIT", "b"))

    def test_require_cannot_make_irrelevant_question_more_important(self):
        source = program("dummy: u8? in 0..7, x: u8? in 0..3",
                         require="require r.dummy > 0", check="r.x == i")
        result = resolve(source, {})
        self.assertEqual((result["status"], result["field"], result["largest_group"]), ("ASK", "x", 6))
        # Żadnego z dwóch równych pól nie da się zmienić przy drugim
        # ustalonym. Ich znajomość wciąż wyznacza wynik, w odróżnieniu od dummy.
        linked = source.replace("x: u8?", "x: u8? in 0..3, y: u8?").replace(
            "r.dummy > 0", "r.dummy > 0 && r.x == r.y")
        self.assertEqual(resolve(linked, {})["field"], "x")

    def test_meal_independent_full_enumeration(self):
        # Maska optymalna dla pojedynczego pełnego wiersza pochodzi z porównania
        # ośmiu dań w Pythonie, bez korzystania z osi, wag lub reguły AIM.
        engine = Resolver(MEAL)
        rng = np.random.default_rng(9210)
        seen = set()
        for trial in range(24):
            people = trial % 4 + 1
            cost = rng.integers(1, 30, 8).tolist()
            time = rng.choice([12, 21, 40, 60, 75, 120], 8).tolist()
            needs = rng.integers(0, 2, 8).tolist()
            liked = rng.integers(1, 6, 8).tolist()
            record = dict(budget=trial*3, people=people, cost=cost, time=time, needs=needs, liked=liked)
            report = engine.resolve(record, variants=True)
            expected = []
            for minutes, oven in product(range(15, 121), range(2)):
                dishes = [j for j in range(8) if cost[j]*people <= trial*3
                          and time[j] <= minutes and needs[j] <= oven]
                best = max((liked[j] for j in dishes), default=None)
                winners = [1 << j for j in dishes if liked[j] == best]
                expected.append(dict(values=dict(minutes=minutes, oven=oven), choices=winners, cost=best))
            self.assertEqual(report["variants"], expected)
            self.assertEqual(report["pairs"], 54272)
            groups = [set(v["choices"]) or {None} for v in expected]
            together = set.intersection(*groups)
            if together:
                status = "INFEASIBLE" if None in together else "SURE"
                self.assertEqual(report["choice"], min(together))
            else:
                status = "ASK"
                # Niezależnie przejdź po każdym progu. Rozstrzygnięcie ma być
                # prawdziwe dla wszystkich wartości pozostałego pola.
                for field, cuts in (("minutes", range(120, 15, -1)), ("oven", [1])):
                    for cut in cuts:
                        low, high = [], []
                        for row, options in zip(expected, groups):
                            (low if row["values"][field] < cut else high).append(options)
                        left, right = set.intersection(*low), set.intersection(*high)
                        if left and right:
                            status = "SPLIT"
                            self.assertEqual((report["field"], report["threshold"]), (field, cut))
                            self.assertEqual([v["choice"] for v in report["intervals"]],
                                             [min(left), min(right)])
                            break
                    if status == "SPLIT":
                        break
            self.assertEqual(report["status"], status)
            seen.add(status)
        self.assertEqual(seen, {"SURE", "SPLIT", "ASK", "INFEASIBLE"})

    def test_raw_ports_guard_ties_and_status(self):
        source = program("x: u16le? in 255..258", check="i < 2", goal="maximize 257 / (r.x % 256)")
        data = np.array([[254, 0], [255, 0], [0, 1], [1, 1], [0, 2]], np.uint8)
        for model in artifacts(source):
            self.assertEqual(json.loads(model.meta["aim.resolve"]), {"x": [255, 258]})
            out, status, ties = model.run(data)
            self.assertEqual(status.tolist(), [1, 0, 3, 0, 1])
            self.assertEqual(out[:, 2].tolist(), [0, 1, 0, 257, 0])
            self.assertEqual(ties.dtype, np.uint8)
            self.assertEqual(ties.tolist(), [[0]*3, [1, 1, 0], [0]*3, [1, 1, 0], [0]*3])
        with self.assertRaisesRegex(ValueError, "arytmetyczny.*x.*256"):
            resolve(source, {})
        filtered = resolve(source.replace("check", "require r.x != 256 check"), {})
        self.assertEqual((filtered["status"], filtered["accepted"]), ("SURE", 2))

    def test_cli_and_duplicate_keys(self):
        parser = argparse.ArgumentParser()
        register(parser.add_subparsers(dest="command"))
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "choose.aim"
            path.write_text(program(check="i == r.value"), encoding="utf-8")
            args = parser.parse_args(["resolve", str(path), "--values", "{}", "--json", "--variants"])
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(command(args), 0)
            report = json.loads(output.getvalue())
            self.assertEqual((report["status"], len(report["variants"])), ("ASK", 3))
            args.values = '{"value":1, "value":2}'
            with self.assertRaisesRegex(ValueError, "Powtórzone"):
                command(args)


class InputTests(unittest.TestCase):
    def test_no_domain_marker_keeps_existing_two_ports(self):
        plain = program("value: u8") + " # u8? in 0..4"
        self.assertFalse(has_unknowns(plain))
        self.assertTrue(has_unknowns(program()))
        for data, fmt in zip(compile_record(plain), (".safetensors", ".onnx")):
            result = Artifact(data, fmt).run(np.array([[7]], np.uint8))
            self.assertEqual(len(result), 2)

    def test_type_validation_and_limits(self):
        for fields in ("x: u8? in 3..3", "x: u8? in 0..257", "x: u16le? in 1..65537",
                       "x: u8? in -1..1", "x: [u8? in 0..2; 3]", "x: [u8; 3]? in 0..2"):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                compile_resolve(program(fields))
        with self.assertRaisesRegex(ValueError, "65538.*65536.*Zawęź"):
            compile_resolve(program("x: u16le? in 0..32769", k=2))
        with self.assertRaisesRegex(ValueError, "Bufory.*limit"):
            compile_resolve(program("x: u16le? in 0..65536, rest: [u8; 1000]", k=1))
        with self.assertRaisesRegex(ValueError, "pełnego zakresu"):
            compile_resolve(program("x: u8? in 0..2, ids: [u8; 2]")
                            .replace("0..3", "r.ids limit 2").replace("else infeasible", "else unknown"))
        with self.assertRaisesRegex(ValueError, "pełnego decide"):
            compile_resolve("record R { x: u8? in 0..2 } frame r: R output 1 { emit 0 }")

    def test_exact_input_and_array_shape(self):
        source = program("a: [[u16le; 2]; 2], x: u8? in 0..2", goal="maximize r.a[0][1] + r.x")
        engine = Resolver(source)
        known = {"a": [[1, 65535], [5, 6]]}
        for data in ({}, {"a": []}, {"a": [1, 2, 3, 4]}, {"a": [[1, 65536], [1, 2]]},
                     {**known, "extra": 0}, *({**known, "x": x} for x in (2, -1, True, 1., "1"))):
            with self.subTest(data=data), self.assertRaises(ValueError):
                engine.resolve(data)
        result = engine.resolve(known)
        self.assertEqual((result["cost_min"], result["cost_max"]), (65535, 65536))

    def test_u16_full_range_and_last_value(self):
        source = program("x: u16le? in 0..65536", k=1, check="r.x == 65535")
        r = resolve(source, {})
        self.assertEqual((r["accepted"], r["threshold"], r["field"]), (65536, 65535, "x"))
        self.assertEqual([p["choice"] for p in r["intervals"]], [None, 0])
