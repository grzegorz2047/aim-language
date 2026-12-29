"""Layer orchestration with host fakes, a deterministic clock and no model."""

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools.qwen4 import probe_smol_layer as probe


def sample(table, token, context):
    x = np.full(probe.layer.WIDTH, token, "f4")
    k = np.ones((3, context+1, 64), "f4")
    k[:, -1] = 0
    return x, k, k.copy()


class Fake:
    device = "Synthetic adapter"

    def __init__(self, state, arm, context, profile=None, *, diagnostic=False, fp32=False):
        self.state, self.arm, self.context = state, arm, context
        self.profiled, self.diagnostic = profile is not None, diagnostic
        assert diagnostic == fp32
        assert not diagnostic or self.profiled
        self.configured = arm == "A"
        self.calls, self.done = [], False
        state["instances"].append(self)

    def modes(self, values):
        assert not self.configured
        self.configured = True
        self.state["modes"].append(values)

    def reset(self, k, v, position=None):
        assert self.configured and not self.done
        assert position == (self.context if self.arm == "B" else None)
        assert k.shape == v.shape == (3, self.context+1, 64)
        self.k, self.v = k.copy(), v.copy()

    def run(self, x, *, diagnostic=False):
        state, fault = self.state, self.state["fault"]
        assert hasattr(self, "k") and not self.done
        if self.arm == "A":
            diagnostic = self.diagnostic
        self.calls.append((int(x[0]), diagnostic))
        if fault == "raise":
            raise RuntimeError("original driver failure")
        # A step at the same position overwrites a previous value.
        self.k[:, -1], self.v[:, -1] = x[0], -x[0]
        if diagnostic:
            data = np.zeros(probe.layer.OUT, "f4")
            pos = 0
            for name, width in zip(probe.layer.STAGES, probe.layer.WIDTHS, strict=True):
                if name in ("k_rot", "v", "hidden"):
                    data[pos:pos+width] = -x[0] if name == "v" else x[0]
                pos += width
            if fault == "stage" and self.arm == "B":
                data[1] = -0.0
            if fault == "kv" and self.arm == "B":
                self.v[0, -1, 0] = 1
            if fault == "both":
                self.k[0, 0, 0] += 1
            return data, self.k.copy(), self.v.copy()
        y = x.copy()
        if self.arm == "A" and fault == "optimized" and self.profiled:
            y[0] += 1
        if self.arm == "A" and fault == "warm" and not self.profiled and len(self.calls) == 1:
            y[0] += 1
        state["time"] += 100 if self.arm == "A" else state["cost"]
        if self.arm == "B" and fault == "tail" and len(self.calls) >= 27:
            state["time"] += 1000
        return y

    def finish(self):
        assert not self.done
        self.done = True
        if self.profiled and self.state["fault"] == "raise":
            raise RuntimeError("no events to profile")
        if self.profiled:
            return dict(heavy_on_gpu=self.state["fault"] != "placement")

    close = finish


class ProbeLayerTests(unittest.TestCase):
    def test_scan_checks_every_mode_and_restores_original_arithmetic(self):
        class Arithmetic:
            def modes(self, values):
                self.selected = values

            def run(self, x, *, diagnostic):
                data = x.copy()
                if self.selected[-1] != 33:
                    data[sum(probe.layer.WIDTHS[:6])] = -0.0
                return data, None, None

        gpu = Arithmetic()
        expected = np.zeros(probe.layer.OUT, "f4")
        modes = [0, 0, 0, 1, 0]
        result = probe._scan_attention(gpu, modes, expected, expected)
        self.assertEqual(gpu.selected, modes)
        self.assertEqual(result["matching_modes"], [33])
        self.assertEqual(len(result["different_per_mode"]), 256)
        broken = expected.copy()
        broken[0] = 1.0
        with self.assertRaisesRegex(ValueError, "upstream"):
            probe._scan_attention(gpu, modes, broken, expected)
        self.assertEqual(gpu.selected, modes)

    def invoke(self, *, fault=None, cost=100, contexts=(0, 4)):
        state = dict(fault=fault, cost=cost, time=0, instances=[], modes=[])

        def direct(model, matrices, context, profile, **kw):
            return Fake(state, "A", context, profile, **kw)

        def shader(path, digest, weights, capacity):
            return Fake(state, "B", capacity-1)

        with (TemporaryDirectory() as tmp, redirect_stderr(StringIO()),
              patch.object(probe, "load", return_value=(None, {}, None, {"source": {}})),
              patch.object(probe.layer, "prepare", return_value=(None, ())),
              patch.object(probe.layer, "sample", sample),
              patch.object(probe.layer, "DirectML", direct), patch.object(probe, "Layer", shader),
              patch.object(probe, "perf_counter_ns", side_effect=lambda: state["time"])):
            path = Path(tmp)/"report.json"
            args = ["--mapped", "test.aimmap", "--mapped-sha256", "a"*64, "--dll", "test.dll",
                    "--sha256", "f"*64, "--output", str(path), "--contexts", *map(str, contexts),
                    "--modes", "1", "2", "3", "1", "0"]
            code = probe.main(args)
            report = json.loads(path.read_text("utf8"))
        self.assertTrue(all(obj.done for obj in state["instances"]))
        self.assertFalse(report["optimization_accepted"])
        return code, report, state

    def test_isolate_profiles_and_reuse_the_same_position_in_balanced_pairs(self):
        code, result, state = self.invoke(cost=101)
        self.assertEqual(code, 0)
        self.assertTrue(result["complete"] and result["same_bits"] and result["within_margin"])
        self.assertEqual([row["context"] for row in result["cases"]], [0, 4])
        self.assertEqual(state["modes"], [[1, 2, 3, 1, 0]]*2)
        for case in result["cases"]:
            self.assertEqual([r["token"] for r in case["inputs"]], [19556, 28])
            self.assertEqual(set(case["profiles"]), {"diagnostic", "optimized"})
            t = case["timing"]
            self.assertEqual(t["A"]["samples_ns"], [100]*20)
            self.assertEqual(t["B"]["samples_ns"], [101]*20)
            self.assertEqual(t["order"], ["AB", "AB", "BA", "BA"]*5)
            self.assertEqual(t["tokens"], [19556, 28]*10)
        for engine in state["instances"]:
            if engine.arm == "A":
                self.assertEqual(len(engine.calls), 2 if engine.profiled else 24)
            else:
                self.assertEqual(len(engine.calls), 28)
                self.assertEqual(sum(diagnostic for _, diagnostic in engine.calls), 2)

    def test_diagnostic_signed_zero_kv_or_residual_drift_blocks_success(self):
        for fault in ("stage", "kv", "both", "optimized", "warm"):
            code, result, _ = self.invoke(fault=fault, contexts=(2,))
            with self.subTest(fault=fault):
                self.assertEqual(code, 1)
                self.assertTrue(result["complete"])
                self.assertFalse(result["same_bits"])
                row = result["cases"][0]["inputs"][0]
                if fault == "stage":
                    self.assertEqual(row["diagnostic"]["first_drift"], "norm")
                if fault == "kv":
                    self.assertEqual(row["diagnostic"]["kv"]["value"]["different"], 1)
                if fault == "both":
                    self.assertFalse(row["dml_kv_valid"] or row["shader_kv_valid"])
                if fault == "optimized":
                    self.assertEqual(row["optimized"]["different"], 1)

    def test_p95_can_fail_even_if_median_and_outputs_match(self):
        code, result, _ = self.invoke(fault="tail", contexts=(0,))
        self.assertEqual(code, 1)
        self.assertTrue(result["same_bits"])
        self.assertFalse(result["within_margin"])
        metrics = result["cases"][0]["timing"]["B"]
        self.assertEqual((metrics["p50_ns"], metrics["p95_ns"]), (100, 1100))

    def test_unverified_placement_and_failure_during_profile_are_technical_errors(self):
        for fault, message in (("placement", "placement"), ("raise", "original driver failure")):
            code, result, _ = self.invoke(fault=fault)
            self.assertEqual(code, 2)
            self.assertFalse(result["complete"])
            self.assertIn(message, result["error"]["message"])

    def test_reject_duplicate_and_oversized_contexts_before_loading(self):
        for contexts in ((0, 0), (8192,), (-1,)):
            with self.assertRaises(SystemExit):
                self.invoke(contexts=contexts)
