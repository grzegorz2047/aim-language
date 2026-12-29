"""Synthetic PID samples and clocks only. No PDH, ONNX or GPU access."""

from contextlib import contextmanager, nullcontext
import json
import unittest
from unittest.mock import Mock, patch

from tools.qwen4 import smol_series_gpu as series


MS = 1_000_000
WORKER = dict(start_ns=10*MS, session_start_ns=40*MS, session_end_ns=90*MS,
              ttft_ns=100*MS, end_ns=140*MS)


def memory(values=(None, 0, 100, 210, 170, 160, 150)):
    samples = [dict(perf_counter_ns=(2+25*i)*MS, bytes=v) for i, v in enumerate(values)]
    return dict(series.gpu._report(42, 25, 3*MS, 151*MS, samples, []), mode="memory")


def timing():
    rows = [dict(perf_counter_ns=t*MS, bytes=v) for t, v in ((151, 210), (176, 150))]
    return series._timing_report(42, 150*MS, 177*MS, rows, [])


def validate(report, mode="memory", worker=WORKER, pid=42, launch=MS, exit_time=200*MS):
    return series.validate(report, pid, mode, worker, launched_ns=launch, exited_ns=exit_time)


class SeriesGpuTests(unittest.TestCase):
    def test_timing_no_pdh_until_after_all_requests_and_no_peak(self):
        events = []
        readings = iter([210, 150])

        @contextmanager
        def counter(pid):
            events.append(("open", pid))
            yield lambda: events.append("read") or next(readings)
            events.append("close")

        ticks = [150*MS, 151*MS, 176*MS, 177*MS]
        with (patch.object(series.gpu, "_counter", counter),
              patch.object(series.gpu, "SharedGpuSampler", side_effect=AssertionError("unexpected sampling")),
              patch.object(series, "perf_counter_ns", side_effect=ticks),
              patch.object(series, "sleep", side_effect=lambda s: events.append(s))):
            with series.Sampler(42, "timing") as sampler:
                events.extend(range(7))
                with self.assertRaises(RuntimeError):
                    sampler.result()
            events.append("finish")
        self.assertEqual(events, [*range(7), ("open", 42), "read", .025, "read", "close", "finish"])
        data = json.loads(json.dumps(sampler.result()))
        self.assertEqual(validate(data, "timing"), data)
        self.assertEqual(data["gpu_shared_bytes"], 150)
        self.assertNotIn("peak_gpu_shared_bytes", data)
        data["samples"].clear()
        self.assertEqual(sampler.result(), timing())
        with self.assertRaises(RuntimeError), sampler:
            self.fail("reused sampler")

    def test_timing_stops_at_first_positive_pair_and_keeps_all_attempts(self):
        for value in (0, None, OSError("PDH failed")):
            read = Mock(side_effect=[value, 123, 456])
            with (self.subTest(value=value), patch.object(series.gpu, "_counter", return_value=nullcontext(read)),
                  patch.object(series, "perf_counter_ns", side_effect=[150*MS, 151*MS, 176*MS, 201*MS, 202*MS]),
                  patch.object(series, "sleep"), series.Sampler(42, "timing") as sampler):
                pass
            data = sampler.result()
            self.assertEqual(read.call_count, 3)
            self.assertEqual(validate(data, "timing", exit_time=203*MS), data)
            self.assertEqual(data["samples"][1]["bytes"], 123)
            self.assertEqual(data["gpu_shared_bytes"], 456)
            data["samples"][0] = dict(perf_counter_ns=151*MS, bytes=123)
            with self.assertRaisesRegex(ValueError, "positive"):
                validate(data, "timing", exit_time=203*MS)
        read = Mock(side_effect=[100, 0]*20)
        with (patch.object(series.gpu, "_counter", return_value=nullcontext(read)),
              patch.object(series, "sleep"), series.Sampler(42, "timing") as sampler):
            pass
        self.assertEqual(read.call_count, 40)
        self.assertFalse(sampler.result()["complete"])
        with patch.object(series.gpu, "_counter", side_effect=OSError("PDH missing")):
            with series.Sampler(42, "timing") as sampler:
                pass
        with self.assertRaisesRegex(ValueError, "PDH missing"):
            validate(sampler.result(), "timing")

    def test_aborted_timing_does_not_open_counter(self):
        with (patch.object(series.gpu, "_counter") as counter, self.assertRaisesRegex(RuntimeError, "aborted"),
              series.Sampler(42, "timing") as sampler):
            raise RuntimeError("aborted")
        counter.assert_not_called()
        with self.assertRaises(RuntimeError):
            sampler.result()

    def test_memory_wraps_whole_window_and_preserves_every_sample(self):
        data = memory()
        data.pop("mode")
        with patch.object(series.gpu, "SharedGpuSampler") as factory:
            factory.return_value.result.return_value = data
            with series.Sampler(42, "memory") as sampler:
                factory.assert_called_once_with(42, interval_ms=25)
                factory.return_value.__enter__.assert_called_once()
                factory.return_value.__exit__.assert_not_called()
            factory.return_value.__exit__.assert_called_once_with(None, None, None)
            report = sampler.result()
        result = validate(report)
        self.assertEqual(result["peak_gpu_shared_bytes"], 210)
        self.assertEqual(result["gpu_shared_bytes"], 150)
        self.assertEqual(result["coverage"], dict(first_positive_ns=52*MS, first_session_positive_ns=52*MS,
                         peak_ns=77*MS, first_token_ns=110*MS, session_samples=2, session_positive=2,
                         samples_by_half=[1, 1], positive_by_half=[1, 1]))
        self.assertEqual(validate(json.loads(json.dumps(result))), result)
        result["coverage"]["first_positive_ns"] += 1
        with self.assertRaisesRegex(ValueError, "coverage"):
            validate(result)

    def test_memory_enforces_creation_coverage_without_rise_or_peak_selection(self):
        with self.assertRaisesRegex(ValueError, "creation"):
            validate(memory((0, 0, 0, 0, 100, 110, 150)))  # First positive before token, after session.
        with self.assertRaisesRegex(ValueError, "first token"):
            validate(memory((0, 0, 0, 0, 0, 100, 150)))
        flat = validate(memory((0, 0, 0, 123, 123, 123, 123)))
        self.assertEqual(flat["coverage"]["positive_by_half"], [0, 1])
        late = validate(memory((0, 0, 1, 1, 10, 100, 999)))
        self.assertEqual(late["peak_gpu_shared_bytes"], 999)
        self.assertEqual(late["coverage"]["peak_ns"], 152*MS)

    def test_modes_pid_worker_and_lifetime_must_match(self):
        for mode, make in (("timing", timing), ("memory", memory)):
            for change in (dict(pid=43), dict(start_ns=1.5), dict(session_start_ns=True),
                           dict(session_start_ns=WORKER["start_ns"]), dict(session_end_ns=111*MS),
                           dict(ttft_ns=0), dict(end_ns=110*MS)):
                with self.subTest(mode=mode, change=change), self.assertRaises(ValueError):
                    validate(make(), mode, dict(WORKER, **change))
            for kw in (dict(pid=43), dict(exit_time=150*MS),
                       dict(mode="timing" if mode == "memory" else "memory")):
                with self.subTest(mode=mode, kwargs=kw), self.assertRaises(ValueError):
                    validate(make(), **dict({"mode": mode}, **kw))
            for change in (dict(pid=42.0), dict(complete=1), dict(samples=[]), dict(interval_ms=50),
                           dict(gpu_shared_bytes=210), dict(max_gap_ns=1), dict(peak_gpu_shared_bytes=999)):
                with self.subTest(mode=mode, change=change), self.assertRaises(ValueError):
                    validate(dict(make(), **change), mode)
        for pid, mode in ((0, "memory"), (True, "memory"), (42, "pilot")):
            with self.assertRaises(ValueError):
                series.Sampler(pid, mode)

    def test_memory_gap_and_counter_boundaries(self):
        with self.assertRaisesRegex(ValueError, "cover"):
            validate(dict(memory(), start_ns=11*MS))
        with self.assertRaisesRegex(ValueError, "cover"):
            validate(dict(memory(), end_ns=139*MS))
        data = memory()
        del data["samples"][1:4]
        with self.assertRaisesRegex(ValueError, "gap"):
            validate(data)
        with self.assertRaisesRegex(ValueError, "after all requests"):
            validate(dict(timing(), start_ns=139*MS), "timing")
        data = timing()
        data["samples"][1]["perf_counter_ns"] -= 1
        with self.assertRaisesRegex(ValueError, "25 ms"):
            validate(data, "timing")
