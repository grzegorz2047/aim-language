"""Exercise the complete parity schedule with two fake cache tensors."""

from contextlib import contextmanager, redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.qwen4 import probe_smol_parity as parity


class IO:
    def __init__(self, path, capacity, fault):
        self.external = path == "external.onnx"
        self.capacity = capacity
        self.fault = fault
        self.requests = []
        self.decode = None
        self.cache = [Mock(), Mock()]

    def reset(self):
        self.pos = 0
        self.requests.append([])
        for value in self.cache:
            value.numpy.return_value = np.zeros((1, 3, self.capacity, 64), "f4")

    def step(self, feed):
        ids = feed["input_ids"][0]
        end = self.pos + len(ids)
        assert end <= self.capacity
        assert np.array_equal(feed["position_ids"][0], np.arange(self.pos, end))
        assert np.array_equal(feed["attention_mask"][0], np.arange(self.capacity) < end)
        self.requests[-1].extend(ids.tolist())
        for j, tensor in enumerate(self.cache):
            tensor.numpy.return_value[:, :, self.pos:end] = ids[None, None, :, None] + j
        y = np.zeros((1, len(ids), 4), "f4")
        y[0, :, 3] = ids
        if self.fault != "history":
            y[0, :, 1] = -sum(self.requests[-1])
        if len(ids) == 1:
            if self.decode is None:
                self.decode = (None, None, Mock())
            elif not self.control:
                sentinel = self.decode[2].update_inplace.call_args.args[0]
                assert sentinel.shape == y.shape and sentinel.dtype == y.dtype and np.isnan(sentinel).all()
                if self.fault == "partial":
                    y[0, 0, 0] = sentinel[0, 0, 0]
        if self.external and self.capacity == 7 and len(self.requests) == 1:
            if self.fault == "prefix" and end == 7:
                self.cache[1].numpy.return_value[0, 0, 0, 0] += 1
            if self.fault == "last" and end == 7:
                self.cache[0].numpy.return_value[0, 2, 6, 63] += 1
            if self.fault == "hidden" and not self.pos:
                y[0, 0, 0] = -0.0
            if self.fault == "argmax" and not self.pos:
                y[0, 2, 1] = 100000
            if self.fault == "nan":
                y[0, 0, 2] = np.nan
        if self.capacity == 7 and len(self.requests) == 3 and self.fault == "stale":
            y[0, 0, 2] = 1
        self.pos = end
        return y


class ParityTests(unittest.TestCase):
    def invoke(self, fault=None):
        instances = []
        locked = False

        @contextmanager
        def verify(path, expected):
            nonlocal locked
            self.assertEqual((path, expected), (Path("bundle"), "a"*64))
            if fault == "sha":
                raise ValueError("Wrong digest")
            locked = True
            try:
                yield "external.onnx", {"sha256": expected}
            finally:
                locked = False

        def bind(path, capacity):
            self.assertTrue(locked)
            instance = IO(path, capacity, fault)
            instances.append(instance)
            return instance

        with (TemporaryDirectory() as tmp, redirect_stderr(StringIO()),
              patch.object(parity, "pin") as pin,
              patch.object(parity, "verified", verify),
              patch.object(parity, "StableIO", bind),
              patch.object(parity.gc, "collect"),
              patch.object(parity.smol, "_session", side_effect=lambda path, device, capture: path) as session,
              patch.object(parity.smol, "VOCAB", 4), patch.object(parity.smol, "STATE", ["0.key", "0.value"])):
            path = Path(tmp)/"report.json"
            args = ["--model", "native.onnx", "--external", "bundle", "--external-sha256", "a"*64,
                    "--output", str(path)]
            code = parity.main(args)
            report = json.loads(path.read_text("utf8"))
            if code != 2:
                self.assertEqual(pin.call_count, 2)
                self.assertEqual(session.call_count, 9)
                for call in session.call_args_list:
                    self.assertEqual(call.args[1], 0)
                    self.assertEqual(call.kwargs, {"capture": True})
            saved = path.read_bytes()
            with self.assertRaises(SystemExit):
                parity.main(args)
            self.assertEqual(path.read_bytes(), saved)
        self.assertFalse(locked or report["optimization_accepted"])
        return code, report, instances

    def test_exact_schedule_and_three_fresh_sessions_per_capacity(self):
        code, result, instances = self.invoke()
        self.assertEqual(code, 0)
        self.assertTrue(result["same_bits"] and result["complete"])
        self.assertIsNone(result["first_drift"])
        self.assertEqual([x.control for x in instances], [True]*3 + [False]*6)
        self.assertEqual([x.external for x in instances], [False]*6 + [True]*3)
        self.assertEqual([x.capacity for x in instances], [7, 128, 256]*3)
        for x in instances:
            self.assertEqual(x.requests[-3], x.requests[-1])
            self.assertNotEqual(len(x.requests[-7]), len(x.requests[-6]))
            self.assertEqual(len(x.requests[-3]), len(x.requests[-2]))
            self.assertNotEqual(x.requests[-3][0], x.requests[-2][0])
            self.assertEqual(x.requests[-3][-1], x.requests[-2][-1])
            self.assertNotEqual(x.requests[-5][-1], x.requests[-4][-1])
        self.assertEqual(result["poisoned_calls"], dict(native_control=0, native_replay=245, external_replay=245))
        report = result["comparisons"]
        orig = report["external_replay_vs_native_control_original_cases"]
        self.assertEqual((orig["calls"], orig["positions"]), (215, 489))
        full = report["external_replay_vs_native_replay_all_cases"]
        self.assertEqual((full["calls"], full["positions"], full["kv_tensors"]), (275, 1060, 56))
        self.assertEqual(full["identical_top1"], 1060)
        self.assertEqual(full["identical_last_slots"], 56)
        self.assertTrue({63, 64, 65, 255} <= {r["prefill"] for r in result["cases"]})

    def test_prefill_bit_drift_detected_with_and_without_top1_change(self):
        for fault, position in (("hidden", None), ("argmax", 2)):
            code, result, _ = self.invoke(fault)
            self.assertEqual(code, 1)
            self.assertEqual(result["first_drift"]["kind"], "logits")
            self.assertEqual(result["first_drift"]["first_top1_change"], position)
            self.assertEqual(result["first_drift"]["length"], 5)

    def test_prefix_and_last_slot_are_audited_independently(self):
        for fault, tensor in (("prefix", "0.value"), ("last", "0.key")):
            code, result, _ = self.invoke(fault)
            self.assertEqual(code, 1)
            mismatch = result["first_drift"]
            self.assertEqual((mismatch["kind"], mismatch["tensor"]), ("kv", tensor))
            self.assertEqual(mismatch["last_slot"], fault == "last")

    def test_bad_reset_shared_by_all_three_arms_still_rejects(self):
        code, result, _ = self.invoke("stale")
        self.assertEqual(code, 1)
        self.assertTrue(result["comparisons"]["external_replay_vs_native_control_all_cases"]["same_bits"])
        self.assertEqual(result["first_drift"]["comparison"], "native_control_reset")

    def test_same_token_with_changed_history_must_affect_output(self):
        code, result, _ = self.invoke("history")
        self.assertEqual(code, 1)
        self.assertEqual(result["first_drift"]["kind"], "history")
        self.assertTrue(result["first_drift"]["kv_changed"])
        self.assertFalse(result["first_drift"]["final_logits_changed"])

    def test_invalid_source_or_nonfinite_input_fails_without_claiming_parity(self):
        for fault in ("sha", "nan", "partial"):
            code, result, instances = self.invoke(fault)
            self.assertEqual(code, 2)
            self.assertFalse(result["complete"])
            self.assertNotIn("same_bits", result)
            if fault == "sha":
                self.assertEqual(instances, [])
