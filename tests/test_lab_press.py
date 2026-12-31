"""Sprawdź model drukarni, granice partii i demonstrację offline."""
import json
from math import comb
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import load

from aim_lang.core.compiler import compile_source
from examples.lab import bench, demo, planner
from aim_lang.core.runtime import infer, infer_onnx
from aim_lang.core.sparse import output_pair
from aim_lang.core.streaming import Stream


HERE = planner.HERE
MODEL = HERE / "press.opt.stream.onnx"
SAFE = HERE / "press.opt.stream.safetensors"


class PressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = planner.tails()
        cls.limits = planner.frontiers(cls.table)

    def test_exact_probability_with_independent_small_shift(self):
        # Inna metoda. Śledź bezpośrednio wszystkie stany (ruch, liczba wydruków).
        slots, machines, r = 5, 3, 11
        states = {(True, 0): 1}
        for _ in range(slots):
            new = {}
            for (on, n), weight in states.items():
                p = (128 - r) if on else 8
                for k in range(machines + 1):
                    for working, transition in ((True, p), (False, 128 - p)):
                        key = working, n + k * int(on)
                        new[key] = new.get(key, 0) + weight * comb(machines, k) * transition
            states = new
        total = (128 * 2**machines)**slots
        self.assertEqual(sum(states.values()), total)
        dist = planner.active_slots(r, slots)
        table = planner.tails(slots)
        for q in range(slots * machines + 2):
            successes = sum(w for (_, n), w in states.items() if n >= q)
            numerator = sum(p * table[a*machines][q] for a, p in enumerate(dist))
            self.assertEqual(numerator * total, successes * (128**slots) * table[0][0])
            self.assertEqual(planner.meets(dist, table, machines, q), 20 * successes >= 19 * total)

    def test_all_integer_thresholds_and_relu(self):
        self.assertEqual(self.limits[0], [70, 145, 222, 255])
        self.assertEqual(self.limits[7], [23, 48, 72, 96])
        for r, row in enumerate(self.limits):
            self.assertEqual(row, sorted(row))
            dist = planner.active_slots(r)
            self.assertEqual(sum(dist), 128**160)
            for m, n in enumerate(row, start=1):
                self.assertTrue(planner.meets(dist, self.table, m, n))
                if n < 255:
                    self.assertFalse(planner.meets(dist, self.table, m, n+1))
        (w, b), (a, c) = planner.layers(self.limits)
        pairs = [(q, r) for r in range(16) for q in range(1, 256)]
        logits = np.maximum(0, np.array(pairs, np.float32) @ w.T + b) @ a.T + c
        answers = [planner.lookup(self.limits, *p) for p in pairs]
        self.assertEqual(logits.argmax(axis=1).tolist(), answers)
        ranked = np.sort(logits, axis=1)
        self.assertTrue(np.all(ranked[:, -1] > ranked[:, -2]))

    def test_rebuild_and_shipped_models(self):
        original = load((HERE / "capacity.safetensors").read_bytes())
        fresh = load(planner.encode(self.limits))
        for key in original:
            np.testing.assert_array_equal(original[key], fresh[key])
        source = (HERE / "press.aim").read_text("utf8")
        w = compile_source(source, base_dir=HERE, layout="sparse", optimize=True)
        data = bytes([100,0,100,5,100,7,0,15,0,16,1,255,255,0,42])
        result = b"2\n4\n0\n-\n?\n?\n4\n!\n"
        self.assertEqual(infer(w, data), result)
        self.assertEqual(infer_onnx(output_pair(w, stream=True)[1], data), result)
        for path in (MODEL, SAFE):
            stream = Stream.open(path)
            for cut in (0, 1, 2, 5, 12, len(data)):
                stream.reset()
                self.assertEqual(stream.feed(data[:cut]) + stream.feed(data[cut:], final=True), result)
            stream.reset()
            self.assertEqual(stream.feed(final=True), b"")

    def test_browser_limits_round_trip_through_onnx(self):
        plan = demo.Planner(MODEL)
        with tempfile.TemporaryDirectory() as work:
            page = Path(work) / "preview.html"
            page.write_bytes((HERE / "press.html").read_bytes())
            text = page.read_text("utf-8")
            self.assertIn(json.dumps(self.limits), text)
            demo.refresh(plan, page)
            self.assertEqual(text, page.read_text("utf-8"))
        self.assertIn("zapas 16", plan.report(100, 5))
        self.assertIn("co najmniej 4", plan.report(100, 7))
        self.assertIn("Pusta", plan.report(0, 15))
        self.assertEqual(plan.ask(96, 7), 4)
        self.assertEqual(plan.ask(97, 7), 0)

    def test_bad_parameters_and_benchmark(self):
        plan = demo.Planner(MODEL)
        for q, r in [(-1, 0), (256, 1), (12, 16), (12, -1)]:
            with self.assertRaises(ValueError):
                plan.ask(q, r)
            with self.assertRaises(ValueError):
                planner.solve(q, r, self.table)
        with self.assertRaises(ValueError):
            bench.measure(0, False)
        result = bench.measure(8, False)
        self.assertEqual(result["requests"], 8)
        self.assertEqual(result["checked_each"], {})
        self.assertGreater(result["query"]["aim_onnx"]["median_us"], 0)
