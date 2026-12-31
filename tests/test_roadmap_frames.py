"""Test ręcznego grafu planisty na pełnych dwubajtowych ramkach."""
import unittest

import numpy as np
import onnx

from examples.roadmap import frames
from aim_lang.core.streaming import Stream


class FrameStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = frames.graph_bytes()
        cls.runtime = frames.open_graph(cls.raw)
        cls.table = frames.make_table()
        cls.lookup = np.frombuffer(cls.table, np.uint8).reshape(65536, 2)

    def test_graph_is_static_and_standalone(self):
        graph = onnx.load_model_from_string(self.raw).graph
        self.assertEqual([x.name for x in graph.input], ["input"])
        self.assertEqual([x.name for x in graph.output], ["output"])
        self.assertTrue(all(node.domain == "" and node.op_type not in {"Loop", "If", "Scan"}
                            for node in graph.node))
        self.assertTrue(all(not t.external_data for t in graph.initializer))
        self.assertEqual(sum(node.op_type == "Gemm" for node in graph.node), 2)

    def test_edges_and_aim_program(self):
        data = bytes([0, 0, 0, 16, 1, 255, 255, 15, 96, 7, 97, 7, 100, 5, 100, 0])
        expected = b"-\n?\n?\n0\n4\n0\n4\n2\n"
        self.assertEqual(frames.predict(self.runtime, data), expected)
        self.assertEqual(frames.lookup_bytes(self.table, data), expected)
        self.assertEqual(frames.lookup_numpy(self.lookup, data), expected)
        self.assertEqual(Stream.open(frames.FULL).feed(data, final=True), expected)
        for i in range(0, len(data), 2):
            pair = data[i:i+2]
            self.assertEqual(frames.predict(self.runtime, pair), expected[i:i+2])
            self.assertEqual(frames.lookup_bytes(self.table, pair), expected[i:i+2])

    def test_empty_and_malformed_input(self):
        for fn, arg in ((frames.predict, self.runtime), (frames.lookup_bytes, self.table),
                        (frames.lookup_numpy, self.lookup)):
            self.assertEqual(fn(arg, b""), b"")
            for bad in (b"\x07", b"\x60\x07\x01", [96, 7], "ab"):
                with self.subTest(method=fn.__name__, data=bad), self.assertRaises(ValueError):
                    fn(arg, bad)
        # Specjalizacja wymaga kompletnych ramek. AIM 3.0 zachowuje obsługę EOF.
        self.assertEqual(Stream.open(frames.FULL).feed(b"\x60\x07\x01", final=True), b"4\n!\n")

    def test_all_pairs_and_benchmark_shape(self):
        for n in (0, 513):
            with self.assertRaises(ValueError):
                frames.measure(n)
        report = frames.measure(2)  # Sprawdza też 65 536 par z niezależnym rachunkiem.
        self.assertEqual(report["verified_pairs"], 65536)
        self.assertEqual(report["bytes"]["table"], 131072)
        self.assertEqual(report["aim3_probe_pairs"], 8)
        self.assertEqual(report["aim3_timed_pairs"], 2)
        for n in (1, 32, 1024):
            timings = report["timings_by_batch"][n]
            names = {"prototype_onnx", "python_table", "numpy_table"}
            if n == 1:
                names.add("aim3_onnx_stream")
            self.assertEqual(set(timings), names)
            for summary in timings.values():
                self.assertGreaterEqual(summary["p95_us"], summary["p50_us"])
                self.assertAlmostEqual(summary["p50_us"] / n, summary["p50_us_per_pair"], places=3)


if __name__ == "__main__":
    unittest.main()
