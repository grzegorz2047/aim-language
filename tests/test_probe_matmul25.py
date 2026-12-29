"""CPU-only controls for the DirectML projection diagnostic, using tiny synthetic weights."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort

from tools.qwen4 import probe_matmul as probe


FUSED = ["DmlFusedNode_0_0_kernel_time"]
SEPARATE = [name + "_kernel_time" for name in
            ("MatMul_0", "MatMul_1", "Sigmoid_2", "Mul_3", "Mul_4", "MatMul_5")]


def cpu_run(blob, feeds, *, output_shape):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(blob, opts, providers=["CPUExecutionProvider"])
    outputs = [session.run(None, feed)[0] for feed in feeds]
    if any(v.shape != output_shape for v in outputs):
        raise AssertionError("Unexpected ONNX output layout")
    return np.stack(outputs), ["cpu"]


class MainTests(unittest.TestCase):
    def invoke(self, edit=lambda i, result: None, *, stability=True):
        calls = 0

        def worker(cmd):
            nonlocal calls
            mask = int(cmd[cmd.index("--mask") + 1])
            self.assertEqual("--stability" in cmd, stability)
            batches = []
            for role, fixed, transpose in product(probe.expert.ROLES, (True, False), (False, True)):
                digest = sha256(f"{mask}-{role}-{transpose}".encode()).hexdigest()
                batches.append(dict(role=role, fixed=fixed, transpose=transpose,
                                    digests=[digest] * 8, changed_vs_first=[0] * 7))
            stable = dict(sha256="a" * 64, changed_vs_paired_fixed=0, repeat_changed=0)
            result = dict(disable_metacommands=bool(mask & 1), disable_graph_fusion=bool(mask & 2),
                          batches=batches, swiglu=[dict(stable, fixed=f) for f in (True, False)],
                          projection=[] if stability else [dict(stable, changed_vs_original=0)])
            edit(calls, result)
            calls += 1
            return json.dumps(result).encode()

        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()),
              patch.object(probe.subprocess, "check_output", worker)):
            output = Path(tmp) / "probe.json"
            args = [str(Path(tmp) / "source"), "--output", str(output)]
            code = probe.main(args + (["--stability"] if stability else []))
            return code, json.loads(output.read_text("utf-8"))

    def test_stability_keys_include_both_switches_and_ignore_process_order(self):
        code, report = self.invoke()
        self.assertEqual(code, 0)
        self.assertTrue(report["complete"])
        self.assertEqual(report["processes"], 20)
        self.assertEqual(report["batch_stability"], dict(configurations=48, repeatable=48, nonrepeatable=0))

    def test_all_processes_repeat_locally_but_one_pair_drifts_between_processes(self):
        def drift(i, result):
            if i == 7:  # trial 1 reverses the order, so this repeats mask 0
                for b in result["batches"]:
                    if b["role"] == "gate" and not b["transpose"]:
                        b["digests"] = ["0" * 64] * 8
                result["batches"].reverse()

        code, report = self.invoke(drift)
        self.assertEqual(code, 1)
        self.assertTrue(report["complete"])
        self.assertEqual(report["batch_stability"]["nonrepeatable"], 2)
        rows = report["runs"][7]["batches"]
        self.assertTrue(all(b["matches_paired_fixed"] for b in rows))
        self.assertEqual(sum(not b["matches_first_process"] for b in rows), 2)

    def test_differences_against_original_or_fixed_alone_fail(self):
        def original(i, result):
            result["projection"][0]["changed_vs_original"] = 1

        def pair(i, result):
            result["batches"][-1]["digests"] = ["b" * 64] * 8

        self.assertEqual(self.invoke(original, stability=False)[0], 1)
        code, report = self.invoke(pair)
        self.assertEqual(code, 1)
        self.assertEqual(report["batch_stability"]["nonrepeatable"], 0)
        self.assertFalse(report["runs"][0]["batches"][-1]["matches_paired_fixed"])

    def test_worker_failure_preserves_completed_results(self):
        def fail(i, result):
            if i == 5:
                raise probe.subprocess.CalledProcessError(2, "worker")

        code, report = self.invoke(fail)
        self.assertEqual(code, 2)
        self.assertFalse(report["complete"])
        self.assertEqual(len(report["runs"]), 5)
        self.assertEqual(report["processes"], 5)
        self.assertEqual((report["error"]["trial"], report["error"]["mask"]), (1, 2))
        self.assertNotIn("batch_stability", report)

    def test_missing_configuration_in_repeat_is_not_stable(self):
        def drop(i, result):
            if i == 7:
                result["batches"].pop()

        code, report = self.invoke(drop)
        self.assertEqual(code, 2)
        self.assertEqual(report["processes"], 7)
        self.assertFalse(report["complete"])


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.w = np.arange(-25, 26, dtype="f4").reshape(3, 17)
        self.x = np.arange(16*17, dtype="f4").reshape(16, 17)

    def test_graph_placement_and_projection_layouts(self):
        for batch, transposed, fixed in product((1, 16), (False, True), (False, True)):
            with self.subTest(batch=batch, transpose=transposed, fixed=fixed):
                blob, weight, shape = probe.graph(self.w, batch, transposed, fixed)
                g = onnx.ModelProto.FromString(blob).graph
                self.assertEqual(len(g.node), 1)
                self.assertEqual(g.node[0].op_type, "MatMul")
                self.assertEqual(list(g.node[0].input), ["x", "w"] if transposed else ["w", "x"])
                self.assertEqual([x.name for x in g.input], ["x"] if fixed else ["x", "w"])
                self.assertEqual([x.name for x in g.initializer], ["w"] if fixed else [])
                self.assertEqual(shape, (batch, 3) if transposed else (3, batch))
                self.assertTrue(weight.flags.c_contiguous)
                np.testing.assert_array_equal(weight, self.w.T if transposed else self.w)
                if fixed:
                    np.testing.assert_array_equal(onnx.numpy_helper.to_array(g.initializer[0]), weight)
                actual, kernels = probe.projection(self.w, self.x, batch, transposed, fixed, cpu_run)
                self.assertEqual(kernels, ["cpu"])
                self.assertTrue(actual.flags.c_contiguous)
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_array_equal(actual, self.x.astype("i8") @ self.w.astype("i8").T)

    def test_projection_rejects_incomplete_batch_and_wrong_width(self):
        for x in (self.x[:-1], self.x[:, :-1]):
            with self.assertRaisesRegex(ValueError, "shape|batch"):
                probe.projection(self.w, x, 16, False, False, cpu_run)

    def test_independent_references_and_deterministic_inputs(self):
        cases = list(probe.cases(self.w))
        self.assertEqual([c[0] for c in cases], ["integers", "unit", "real_weights"])
        for (case, w, x, ref), repeat in zip(cases, probe.cases(self.w), strict=True):
            for value, repeated in zip((w, x, ref), repeat[1:], strict=True):
                np.testing.assert_array_equal(value, repeated)
            self.assertEqual((w.dtype, x.dtype, ref.dtype), (np.float32, np.float32, np.float64))
            self.assertEqual((w.shape, x.shape, ref.shape), ((3, 17), (16, 17), (16, 3)))
            if case == "integers":
                self.assertEqual(ref[0, 0], 17 * 64)
                np.testing.assert_array_equal(ref, x.astype("i8") @ w.astype("i8").T)
            elif case == "unit":
                np.testing.assert_array_equal(np.count_nonzero(x, axis=1), np.ones(16))
                np.testing.assert_array_equal(x.sum(axis=1), np.ones(16))
                np.testing.assert_array_equal(ref, self.w[:, x.argmax(axis=1)].T)
            else:
                np.testing.assert_array_equal(w, self.w)
                self.assertLessEqual(np.abs(x).max(), .25)
                np.testing.assert_array_equal(ref, np.einsum("ij,kj->ik", x, w, dtype="f8"))

    def test_matrix_tracks_paired_baseline_original_and_repeat_separately(self):
        # A controlled one-bit change per condition. Accumulate in FP64 so layout
        # changes alone cannot introduce extra differences for these small inputs.
        calls = 0

        def run(blob, feeds, *, output_shape):
            nonlocal calls
            calls += 1
            g = onnx.ModelProto.FromString(blob).graph
            transposed = g.node[0].input[0] == "x"
            fixed = bool(g.initializer)
            rows = []
            for feed in feeds:
                x = feed["x"]
                w = onnx.numpy_helper.to_array(g.initializer[0]) if fixed else feed["w"]
                left, right = (x, w) if transposed else (w, x)
                rows.append(np.einsum("ij,jk->ik", left, right, dtype="f8").astype("f4"))
            output = np.stack(rows)
            self.assertEqual(output.shape, (len(feeds), *output_shape))
            bits = output.view("u4").reshape(-1)
            if transposed and len(feeds) == 1:
                bits[0] ^= 1
            if not fixed:
                bits[1] ^= 1
            if calls % 2 == 0:
                bits[2] ^= 1
            return output, ["MatMul_0_kernel_time"]

        results = probe.run_matrix({"gate": self.w}, run)
        self.assertEqual((len(results), calls), (24, 48))
        for row in results:
            dynamic = int(not row["fixed"])
            baseline = int(row["transpose"] and row["batch"] == 16)
            self.assertEqual(row["role"], "gate")
            self.assertEqual(row["compared"], 48)
            self.assertEqual(row["repeat_changed"], 1)
            self.assertEqual(row["changed_vs_paired_fixed"], dynamic)
            self.assertEqual(row["changed_vs_original"], baseline + dynamic)
            self.assertEqual(row["exact_control_mismatches"],
                             None if row["case"] == "real_weights" else baseline + dynamic)
            if row["case"] == "integers" and baseline + dynamic:
                self.assertGreater(row["vs_fp64"]["max_abs"], 0)

    def test_same_session_repeats_identical_feeds_and_detects_one_bit(self):
        def fake(blob, feeds, *, output_shape):
            self.assertEqual(len(feeds), 4)
            for feed in feeds[1:]:
                for k, v in feed.items():
                    np.testing.assert_array_equal(v, feeds[0][k])
            result = np.zeros((4, *output_shape), "f4")
            result[2, 1, 0] = -0.0
            return result, ["MatMul_0_kernel_time"]

        rows = probe.repeat_batches({"gate": self.w}, fake, repeats=4)
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row["changed_vs_first"], [0, 1, 0])
            self.assertEqual(len(set(row["digests"])), 2)

    def test_signed_zero_is_a_bit_change(self):
        z = np.zeros(2, dtype="f4")
        self.assertEqual(probe.differences(z, -z), 2)
        for other in (z.reshape(1, 2), z.astype("f8")):
            with self.assertRaises(ValueError):
                probe.differences(z, other)


class SwiGLUTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.weights = {name: rng.normal(size=shape).astype("f4") for name, shape in
                        (("gate", (3, 5)), ("up", (3, 5)), ("down", (5, 3)))}

    def test_rejects_missing_fusion_wrong_state_and_wrong_operator_labels(self):
        bad = ["MatMul_0_kernel_time", "SigmoidWrong_2_kernel_time", "Mul_3_kernel_time"]
        for off, kernels in ((False, []), (False, SEPARATE), (True, FUSED), (True, bad),
                             (False, ["notDmlFusedNode_0_kernel_time"]),
                             (False, ["DmlFusedNodeWrong_0_kernel_time"]),
                             (True, SEPARATE[:-3]), (True, SEPARATE + FUSED)):
            with self.subTest(fusion_off=off, kernels=kernels), self.assertRaises(RuntimeError):
                probe.run_swiglu(self.weights, lambda *_: (np.zeros((16, 5, 1), "f4"), kernels), off)

    def test_bad_profile_on_repeat_even_if_all_output_bits_match(self):
        for off, valid, invalid in ((False, FUSED, SEPARATE), (True, SEPARATE, FUSED),
                                    (True, SEPARATE, SEPARATE[:-3])):
            for wrong_call in (1, 3):  # repeat of fixed and repeat of dynamic
                labels = [valid] * 4
                labels[wrong_call] = invalid
                with self.subTest(off=off, invalid=invalid, wrong_call=wrong_call), self.assertRaises(RuntimeError):
                    probe.run_swiglu(self.weights, lambda *_: (np.ones((16, 5, 1), "f4"), labels.pop(0)), off)

    def test_swiglu_separate_fused_and_repeat_bits(self):
        for off, labels in ((True, SEPARATE), (False, FUSED)):
            runs = []

            def run(blob, feeds):
                self.assertEqual(len(feeds), 16)
                dynamic = "gate" in feeds[0]
                self.assertEqual(dynamic, len(runs) >= 2)
                out, _ = cpu_run(blob, feeds, output_shape=(5, 1))
                if runs:
                    np.testing.assert_allclose(out, runs[0], rtol=2e-6, atol=1e-7)
                    out = runs[0].copy()  # isolate injected differences from CPU kernel choices
                if dynamic:
                    out.view("u4")[0, 0, 0] ^= 1
                if len(runs) == 3:
                    out.view("u4")[1, 1, 0] ^= 1
                runs.append(out)
                return out, labels

            fixed, dynamic = probe.run_swiglu(self.weights, run, off)
            self.assertEqual(len(runs), 4)
            self.assertEqual([r["fixed"] for r in (fixed, dynamic)], [True, False])
            self.assertEqual([r["repeat_changed"] for r in (fixed, dynamic)], [0, 1])
            self.assertEqual([r["changed_vs_paired_fixed"] for r in (fixed, dynamic)], [0, 1])
            for row, output in ((fixed, runs[0]), (dynamic, runs[2])):
                self.assertEqual(row["kernels"], labels)
                self.assertEqual(row["compared"], 80)
                self.assertEqual(row["sha256"], sha256(output).hexdigest())
                self.assertLess(row["vs_fp64"]["relative_rms"], 1e-5)
