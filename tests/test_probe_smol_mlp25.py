"""Bit comparisons and the synthetic D3D11 MLP call contract. No DLL or GPU."""

from hashlib import sha256
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.qwen4 import probe_smol_mlp as probe


class StageChecks(unittest.TestCase):
    def test_signed_zero_at_end_of_each_stage_has_zero_error_but_distinct_bits(self):
        names = ("gate", "up", "sigmoid", "silu", "product", "down")
        expected = np.zeros((2, 5*1536 + 576), "f4")
        same = probe.stages(expected, expected.copy())
        self.assertEqual(tuple(same["stages"]), names)
        self.assertTrue(same["same_bits"])
        self.assertIsNone(same["first_drift"])
        for i, stage in enumerate(names):
            width = 576 if stage == "down" else 1536
            cols = slice(i*1536, i*1536 + width)
            actual = expected.copy()
            actual[1, cols.stop-1] = -0.
            result = probe.stages(expected, actual)
            with self.subTest(stage=stage):
                self.assertFalse(result["same_bits"])
                self.assertEqual(result["first_drift"], stage)
                row = result["stages"][stage]
                self.assertEqual(row["elements"], 2 * width)
                self.assertEqual((row["different"], row["rows_different"], row["max_abs"]), (1, 1, 0.))
                self.assertEqual(row["first"], dict(row=1, col=width-1, dml_bits=0, shader_bits=0x80000000))
                self.assertEqual(row["shader_sha256"], sha256(actual[:, cols].tobytes()).hexdigest())
                self.assertEqual(sum(r["different"] for r in result["stages"].values()), 1)

    def test_first_drift_is_by_stage_then_row_then_column(self):
        reference = np.zeros((3, probe.OUT), "f4")
        shader = reference.copy()
        shader[0, -1] = 9
        shader[1, probe.H + 4:probe.H + 6] = [1., -8.]
        shader[2, probe.H] = 7.
        result = probe.stages(reference, shader)
        self.assertEqual(result["first_drift"], "up")
        up = result["stages"]["up"]
        self.assertEqual((up["different"], up["rows_different"], up["max_abs"]), (3, 2, 8.))
        self.assertEqual((up["first"]["row"], up["first"]["col"]), (1, 4))
        self.assertIsNone(result["stages"]["gate"]["first"])

    def test_nonfinite_values_and_malformed_outputs_are_rejected(self):
        ref = np.ones((1, probe.OUT), "f4")
        for value in (np.nan, np.inf, -np.inf):
            bad = ref.copy()
            bad[0, -1] = value
            for a, b in ((bad, ref), (ref, bad), (bad, bad)):
                with self.assertRaises(ValueError):
                    probe.stages(a, b)
        for a, b in ((ref, ref[:, :-1]), (ref[:, :-1], ref[:, :-1]), (ref[0], ref[0]),
                     (ref[:0], ref[:0]), (ref, ref.astype("f8"))):
            with self.assertRaises(ValueError):
                probe.stages(a, b)


class SyntheticShader(unittest.TestCase):
    def setUp(self):
        dims = patch.multiple(probe, D=3, H=5, OUT=28)
        dims.start()
        self.addCleanup(dims.stop)
        self.x = np.arange(6, dtype="f4").reshape(2, 3)
        self.y = np.arange(56, dtype="f4").reshape(2, 28)
        self.weights = tuple(np.ones(s, "u2") for s in ((3, 5), (3, 5), (5, 3)))
        self.dll = Mock()
        self.dll.aim_create.return_value = 81
        self.dll.aim_adapter.return_value = b"simulation"
        self.dll.aim_error.return_value = b"failed shader"

    def test_replay_reads_original_product_and_modes_are_reported_separately(self):
        # Resolve only known destination addresses. A bad pointer in the
        # wrapper should fail a test without letting the mock write through it.
        dests = {}

        def capture(factory):
            def allocate(*args, **kwargs):
                array = factory(*args, **kwargs)
                dests.update((row.ctypes.data, row) for row in array)
                return array
            return allocate

        products = {row.ctypes.data: i for i, row in enumerate(self.y[:, 20:25])}
        inputs = {row.ctypes.data: i for i, row in enumerate(self.x)}

        def replay(handle, product, dest):
            self.assertEqual(handle, 81)
            dests[dest][:] = self.y[products[product], 25:]
            return 0

        def run(handle, x, dest, mode):
            self.assertEqual(handle, 81)
            dests[dest][:] = self.y[inputs[x]]
            if mode != 0:
                dests[dest][2 * probe.H] += 1.
            return 0

        self.dll.aim_down.side_effect = replay
        self.dll.aim_run_mode.side_effect = run
        report = {}
        with (patch.object(probe.np, "full", capture(np.full)),
              patch.object(probe.np, "full_like", capture(np.full_like))):
            probe.run(self.dll, self.x, self.y, self.weights, report)
        self.dll.aim_create.assert_called_once_with(*(w.ctypes.data for w in self.weights))
        self.dll.aim_destroy.assert_called_once_with(81)
        self.assertEqual(self.dll.aim_down.call_count, 2)
        self.assertEqual(self.dll.aim_run_mode.call_count, 2 * len(probe.MODES))
        self.assertEqual(report["down_from_reference"]["different"], 0)
        self.assertEqual(report["matching_modes"], [probe.MODES[0]])
        for name in probe.MODES[1:]:
            self.assertEqual(report["variants"][name]["first_drift"], "sigmoid")

    def test_failure_and_unwritten_nan_sentinel_both_release_handle(self):
        for status, error in ((1, RuntimeError), (0, ValueError)):
            self.dll.reset_mock()
            self.dll.aim_down.return_value = status
            with self.assertRaises(error):
                probe.run(self.dll, self.x, self.y, self.weights, {})
            self.dll.aim_destroy.assert_called_once_with(81)
            self.dll.aim_run_mode.assert_not_called()

    def test_malformed_tensors_fail_before_handle_creation(self):
        x, y, w = self.x, self.y, self.weights
        for args in ((x[:, :-1], y, w), (x, y[:, :-1], w), (x[:0], y[:0], w),
                     (x, y[:, ::-1], w), (x.astype("f8"), y, w), (x, np.full_like(y, np.nan), w),
                     (x, y, w[:2]), (x, y, w[::-1]), (x, y, (w[0].astype("f2"), *w[1:])),
                     (x, y, (w[0][:, ::-1], *w[1:]))):
            with self.assertRaises(ValueError):
                probe.run(self.dll, *args, {})
        self.dll.aim_create.assert_not_called()
