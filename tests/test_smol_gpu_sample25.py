"""Synthetic supervisor clocks and PDH handles. No GPU or Windows required."""

from contextlib import contextmanager, nullcontext
import json
from threading import Event
import unittest
from unittest.mock import Mock, patch

from tools.qwen4 import smol_gpu_sample as gpu


def report(values=(None, 0, 100, 210, 170), delta=25_000_000):
    rows = [dict(perf_counter_ns=10 + i * delta, bytes=b) for i, b in enumerate(values)]
    return gpu._report(42, 25, 11, rows[-1]["perf_counter_ns"] - 1, rows, [])


class SharedGpuTests(unittest.TestCase):
    def test_summary_is_observed_peak_and_final_not_sum_or_last_nonzero(self):
        data = json.loads(json.dumps(report()))
        self.assertTrue(data["complete"])
        self.assertEqual(data["valid_samples"], 4)  # Zero is distinct from an absent PID.
        self.assertEqual(data["peak_gpu_shared_bytes"], 210)
        self.assertEqual(data["gpu_shared_bytes"], 170)
        self.assertEqual(data["max_gap_ns"], 25_000_000)
        self.assertEqual(gpu.validate(data, 42), data)
        self.assertTrue(gpu.validate(report(delta=75_000_000), 42)["complete"])
        self.assertEqual(report((123, None))["gpu_shared_bytes"], None)

    def test_gaps_disappearance_and_failed_last_read_invalidate(self):
        for data in (report(delta=75_000_001), report((0, 0, None)), report((None, 0, 9)),
                     report((1, 0, 3)), report((1, None, 2)), report((1, 2, None)),
                     report((1, 2, 0))):
            with self.subTest(data=data):
                self.assertFalse(data["complete"])
                self.assertTrue(data["errors"])
                with self.assertRaises(ValueError):
                    gpu.validate(data, 42)
                data.update(complete=True, errors=[])
                with self.assertRaises(ValueError):
                    gpu.validate(data, 42)

    def test_recompute_rejects_tampered_aggregates_and_window_boundaries(self):
        for key, value in (("complete", 1), ("pid", 42.0), ("interval_ms", 50),
                           ("valid_samples", 3), ("max_gap_ns", 1), ("gap_limit_ns", 100_000_000),
                           ("gpu_shared_bytes", 210), ("peak_gpu_shared_bytes", 210.0),
                           ("peak_gpu_shared_bytes", 211), ("start_ns", 9),
                           ("end_ns", 300_000_000), ("samples", []), ("errors", ["failed"])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                gpu.validate(dict(report(), **{key: value}), 42)
        for key, value in (("bytes", -1), ("bytes", True), ("bytes", 1.5),
                           ("perf_counter_ns", 10), ("perf_counter_ns", False)):
            data = report()
            data["samples"][1][key] = value
            with self.assertRaises(ValueError):
                gpu.validate(data, 42)
        for pid, interval in ((43, 25), (42, 20)):
            with self.assertRaises(ValueError):
                gpu.validate(report(), pid, interval)
        for pid, interval in ((True, 25), (0, 25), (42, True), (42, -1), (42, 1.5)):
            with self.assertRaises(ValueError):
                gpu.SharedGpuSampler(pid, interval)

    def test_one_worker_and_synchronous_boundary_reads(self):
        seen, closed = Event(), Event()
        values = []

        @contextmanager
        def fake(pid):
            def read():
                values.append(pid)
                if len(values) >= 2:
                    seen.set()
                return 100 * len(values)
            try:
                yield read
            finally:
                closed.set()

        sampler = gpu.SharedGpuSampler(42, 25)
        with patch.object(gpu, "_counter", fake), sampler:
            self.assertTrue(values)
            with self.assertRaises(RuntimeError):
                sampler.result()
            self.assertTrue(seen.wait(2))
            self.assertFalse(closed.is_set())
        self.assertTrue(closed.is_set())
        data = sampler.result()
        self.assertGreaterEqual(len(values), 3)
        self.assertEqual(values, [42] * len(data["samples"]))
        self.assertEqual(data["gpu_shared_bytes"], len(values) * 100)
        self.assertLessEqual(data["samples"][0]["perf_counter_ns"], data["start_ns"])
        self.assertGreaterEqual(data["samples"][-1]["perf_counter_ns"], data["end_ns"])
        data["samples"].clear()
        self.assertTrue(sampler.result()["samples"])
        with self.assertRaises(RuntimeError), sampler:
            self.fail("sampler reused")

    def test_counter_errors_and_aborted_measurements_cannot_pass(self):
        with patch.object(gpu, "_counter", side_effect=OSError("no PDH")), gpu.SharedGpuSampler(1) as s:
            pass
        self.assertFalse(s.result()["complete"])
        self.assertIn("no PDH", s.result()["errors"][0])
        failed = Mock(side_effect=OSError("read failed"))
        with patch.object(gpu, "_counter", return_value=nullcontext(failed)), gpu.SharedGpuSampler(1) as s:
            pass
        self.assertFalse(s.result()["complete"])
        self.assertIn("read failed", s.result()["errors"][0])
        self.assertIsNone(s.result()["gpu_shared_bytes"])
        with patch.object(gpu, "_counter", return_value=nullcontext(lambda: 123)):
            with self.assertRaisesRegex(RuntimeError, "child"), gpu.SharedGpuSampler(1) as s:
                raise RuntimeError("child died")
        self.assertIn("Measurement aborted", s.result()["errors"])
        self.assertFalse(s.result()["complete"])

    def test_single_wildcard_counter_is_closed_even_if_add_fails(self):
        for status in (0, 1):
            dll = Mock()
            dll.PdhOpenQueryW.return_value = dll.PdhCollectQueryData.return_value = 0
            dll.PdhAddEnglishCounterW.return_value = status
            dll.PdhCloseQuery.return_value = 0
            with patch.object(gpu.c, "WinDLL", create=True, return_value=dll), \
                    patch.object(gpu.ram, "_gauge", return_value=123) as gauge:
                if status:
                    with self.assertRaises(OSError), gpu._counter(42):
                        self.fail("invalid counter accepted")
                else:
                    with gpu._counter(42) as read:
                        self.assertEqual(read(), 123)
                    dll.PdhCollectQueryData.assert_called_once()
                    self.assertEqual(gauge.call_args.args[-1], 42)
                dll.PdhAddEnglishCounterW.assert_called_once()
                self.assertEqual(dll.PdhAddEnglishCounterW.call_args.args[1],
                                 r"\GPU Process Memory(*)\Shared Usage")
                dll.PdhCloseQuery.assert_called_once()
