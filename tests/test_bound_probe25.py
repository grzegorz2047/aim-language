"""CPU graphs and controlled timings for the DirectML bound-constant probe."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import count
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from weakref import ref

import numpy as np
import onnxruntime as ort

from tools.qwen4 import probe_bound_expert as probe


def cpu(blob, constants=None):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    held = probe.external_expert.bind(opt, constants) if constants is not None else None
    return ort.InferenceSession(blob, opt, providers=["CPUExecutionProvider"],
                                enable_fallback=False, read_config_from_model=False), held


class BoundGraphTests(unittest.TestCase):
    def test_sixteen_columns_match_embedded_bits_on_cpu(self):
        rng = np.random.default_rng(25)
        weights = {role: rng.standard_normal((4, 3) if role == "down" else (3, 4), dtype=np.float32)
                   for role in probe.expert.ROLES}
        embedded = probe.expert.graph(weights, True)
        external = probe.external_expert.external_graph(weights)
        for blob in (embedded, external):
            self.assertEqual(probe.columns(blob, 1), blob)
        original, _ = cpu(probe.columns(embedded, 16))
        candidate, held = cpu(probe.columns(external, 16), weights)
        self.assertIsNotNone(held)
        for s in (original, candidate):
            self.assertEqual([(p.name, p.shape) for p in s.get_inputs()], [("x", [4, 16])])
            self.assertEqual([(p.name, p.shape) for p in s.get_outputs()], [("output", [4, 16])])
        for _ in range(4):
            x = rng.standard_normal((4, 16), dtype=np.float32)
            a, _ = probe.step(original, x)
            b, _ = probe.step(candidate, x)
            np.testing.assert_array_equal(a.view("u4"), b.view("u4"))

    def test_step_rejects_wrong_shape_type_and_nonfinite_results(self):
        x = np.zeros((4, 16), np.float32)
        for y in (x.T, x.view("u4"), x + np.float32(np.nan)):
            s = Mock()
            s.run.return_value = [y]
            with self.subTest(shape=y.shape, dtype=y.dtype), self.assertRaisesRegex(ValueError, "Invalid output"):
                probe.step(s, x)


class BoundCommandTests(unittest.TestCase):
    def invoke(self, comparisons):
        weights = {role: np.zeros((4, 3) if role == "down" else (3, 4), dtype=np.float32)
                   for role in probe.expert.ROLES}
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()),
              patch.object(probe, "recorded_trace"), patch.object(probe.expert, "build_engine"),
              patch.object(probe, "ctypes"),
              patch.object(probe, "weights", return_value=(weights, weights, 17, {})),
              patch.object(probe, "compare", side_effect=comparisons)):
            path = Path(tmp) / "report.json"
            code = probe.main([str(Path(tmp) / "source"), "--output", str(path)])
            return code, json.loads(path.read_text("utf-8"))

    def test_partial_report_keeps_last_completed_layer(self):
        code, report = self.invoke([dict(status="no_warm_regression", different=0)] * 2
                                   + [RuntimeError("session setup")])
        self.assertEqual(code, 2)
        self.assertFalse(report["complete"])
        self.assertEqual([(r["layer"], r["batch"]) for r in report["runs"]], [(0, 1), (0, 16)])
        self.assertEqual((report["error"]["layer"], report["error"]["batch"]), (8, 1))

    def test_bit_mismatch_is_a_completed_diagnostic(self):
        code, report = self.invoke([dict(status="mismatch", different=1)] * 6)
        self.assertEqual(code, 1)
        self.assertTrue(report["complete"])
        self.assertEqual(len(report["runs"]), 6)


class BoundComparisonTests(unittest.TestCase):
    def setUp(self):
        self.samples = np.arange(12, dtype=np.float32).reshape(3, 4, 1)
        self.configs = [(b"embedded", None, 0), (b"bound", {}, 0)]

    def test_first_session_released_even_when_second_setup_raises(self):
        live = []

        def create(*args):
            if live:
                raise RuntimeError("session setup")
            session = np.zeros(1)
            live.append(ref(session))
            return session, None

        with (patch.object(probe, "profile", return_value=(self.samples, ["test"])),
              patch.object(probe, "create", create)):
            try:
                probe.compare(self.configs, self.samples, None)
            except RuntimeError as exc:
                self.assertEqual(str(exc), "session setup")
                # The traceback still holds compare's frame. Its dictionary must be empty.
                self.assertIsNone(live[0]())
            else:
                self.fail("Expected session setup failure")

    def test_profile_signed_zero_mismatch_prevents_all_timing(self):
        other = self.samples.copy()
        other[0, 0, 0] = -0.0
        profiles = [(self.samples, ["reference"]), (other, ["candidate"])]
        with patch.object(probe, "profile", side_effect=profiles), patch.object(probe, "create") as create, \
                patch.object(probe, "step") as step:
            result = probe.compare(self.configs, self.samples, None)
        create.assert_not_called()
        step.assert_not_called()
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(result["kernels"], [["reference"], ["candidate"]])
        self.assertNotEqual(result["reference_sha256"], result["candidate_sha256"])
        self.assertEqual((result["different"], result["compared"]), (1, self.samples.size))
        self.assertEqual((result["measured_runs"], result["series"]), (0, []))

    def compare(self, bound_ns, failure=None):
        order = []

        def create(blob, constants, device):
            i = int(blob == b"bound")
            session = SimpleNamespace(i=i, series=len(order) // 2, run=-1)
            order.append(i)
            return session, None

        def step(session, x):
            run = session.run
            session.run += 1
            y = x.copy()
            if (session.series, session.i, run) == failure:
                y.view("u4")[-1, 0] ^= 1
            elapsed = bound_ns[session.series] if session.i else 100
            return y, elapsed if run >= 0 else 9999

        with patch.object(probe, "profile", return_value=(self.samples, ["test"])), \
                patch.object(probe, "create", create), patch.object(probe, "step", step), \
                patch.object(probe, "perf_counter_ns", count(0, 13).__next__):
            result = probe.compare(self.configs, self.samples, None)
        return result, order

    def test_late_single_bit_change_disqualifies_either_session_and_warmup(self):
        for series, i, run in ((3, 1, 2), (2, 0, 1), (0, 1, -1)):
            with self.subTest(series=series, session=i, run=run):
                result, _ = self.compare([90] * 4, (series, i, run))
                self.assertEqual(result["status"], "unstable")
                self.assertEqual(result["first_failure"],
                                 dict(session=i, series=series, run=run, sample=max(0, run)))
                self.assertEqual(len(result["series"]), series)
                self.assertEqual(result["measured_runs"], series * len(self.samples) + max(0, run))

    def test_classification_uses_all_series_and_excludes_setup_and_warmup(self):
        for times, status in (([100, 90, 90, 100], "no_warm_regression"),
                              ([101, 110, 108, 104], "slower"),
                              ([90, 91, 112, 90], "inconclusive"),
                              ([101, 100, 101, 101], "inconclusive")):
            with self.subTest(times=times):
                result, order = self.compare(times)
                self.assertEqual(result["status"], status)
                self.assertEqual(order, [0, 1, 1, 0] * 2)
                self.assertEqual(result["measured_runs"], 4 * len(self.samples))
                for elapsed, row in zip(times, result["series"], strict=True):
                    self.assertEqual(row["setup_ns"], [13, 13])
                    self.assertEqual(row["pairs_ns"], [[100, elapsed]] * len(self.samples))
                    self.assertEqual(row["ratio"], elapsed / 100)
