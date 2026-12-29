"""Synthetic CPU and shared-buffer controls. No model or runtime session."""

from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.qwen4 import probe_smol_context as probe


class ContextTests(unittest.TestCase):
    def test_write_failure_returns_two(self):
        def fake_probe(blob, device, report, **kwargs):
            report.update(same_top1=True, capacity_same_bits=True)
        with TemporaryDirectory() as tmp, patch.object(probe.smol, "_read", return_value=b""), \
                patch.object(probe, "_probe", fake_probe), \
                patch.object(probe, "write_report", side_effect=OSError("disk full")), \
                redirect_stderr(StringIO()) as errors:
            path = Path(tmp) / "context.json"
            self.assertEqual(probe.main(["--model", "unused", "--output", str(path)]), 2)
            self.assertIn("disk full", errors.getvalue())

    def invoke(self, change=None):
        allocated, positions = [], []

        def allocate(a, provider, device):
            self.assertEqual((provider, device, a.dtype), ("dml", 2, np.float32))
            self.assertEqual(a.shape, (1, 3, a.shape[2], 64))
            self.assertFalse(a.any())
            state = [a.shape[2], 0]
            allocated.append(state)
            return state

        def output(feed, start, capacity=None):
            ids = feed["input_ids"]
            n = ids.shape[1]
            end = start + n
            expected = [probe.IDS[i % len(probe.IDS)] for i in range(start, end)]
            self.assertEqual(ids.tolist(), [expected])
            self.assertEqual(feed["position_ids"].tolist(), [list(range(start, end))])
            self.assertEqual(feed["attention_mask"].tolist(), [[1]*end + [0]*((capacity or end)-end)])
            for name in ("input_ids", "position_ids", "attention_mask"):
                self.assertEqual(feed[name].dtype, np.int64)
            scores = np.zeros((1, n, 12), "f4")
            scores[0, :-1, 11] = 100
            scores[0, -1, 3] = 2.
            return scores, end

        def cpu_run(names, feed):
            self.assertEqual(names, probe.smol.OUTPUTS)
            start = feed["past_key_values.0.key"].shape[2]
            for name in probe.smol.STATE:
                self.assertEqual(feed["past_key_values." + name].shape, (1, 3, start, 64))
            logits, end = output(feed, start)
            return [logits] + [np.zeros((1, 3, end, 64), "f4")] * len(probe.smol.STATE)

        def shared(session, feed, states, *, head=None):
            self.assertIsNone(head)
            self.assertIs(session, sentinel)
            self.assertEqual(len({id(state) for state in states}), 60)
            capacity, start = states[0]
            self.assertEqual(len(feed), 3)
            logits, end = output(feed, start, capacity)
            for state in states:
                self.assertEqual(state, [capacity, start])
                state[1] = end
            positions.append((capacity, start, end))
            if change:
                change(logits, capacity, start)
            return logits

        sentinel = object()
        with (TemporaryDirectory() as tmp, patch.object(probe.smol, "VOCAB", 12),
              patch.object(probe.smol, "_read", return_value=b"synthetic"),
              patch.object(probe.smol, "_session", return_value=sentinel) as gpu,
              patch.object(probe.ort, "InferenceSession", return_value=Mock(run=cpu_run)) as cpu,
              patch.object(probe.smol, "_shared_step", shared),
              patch.object(probe.ort.OrtValue, "ortvalue_from_numpy", allocate)):
            path = Path(tmp) / "report.json"
            code = probe.main(["--model", "unused.onnx", "--device", "2", "--output", str(path)])
            cpu.assert_called_once()
            self.assertEqual(cpu.call_args.kwargs["providers"], [probe.smol.CPU])
            gpu.assert_called_once_with(b"synthetic", 2, fp32=True, priority=False, external=None)
            self.assertEqual(len(allocated), len(probe.CASES)*60)
            return code, json.loads(path.read_text("utf8")), positions

    def test_one_session_per_device_and_reset_for_each_case(self):
        code, result, positions = self.invoke()
        self.assertEqual(code, 0)
        self.assertTrue(result["complete"] and result["same_top1"] and result["capacity_same_bits"])
        self.assertTrue(result["undersized_rejected"])
        self.assertEqual(positions[:200], [(256, i, i+1) for i in range(200)])
        self.assertEqual(positions[200:], [(c, start, end) for n, c in
                         ((5, 7), (5, 128), (5, 256), (64, 256), (200, 256))
                         for start, end in ((0, n), (n, n+1), (n+1, n+2))])
        last = np.zeros(12, "f4")
        last[3] = 2
        for case in result["cases"]:
            self.assertEqual(case["max_abs"], 0.)
            for row in case["steps"]:
                self.assertEqual(row["gpu"], row["cpu"])
                self.assertEqual(row["gpu"]["top1"], 3)
                self.assertEqual(row["gpu"]["sha256"], sha256(last).hexdigest())

    def test_priority_applies_to_both_sessions_and_half_post_is_compared(self):
        _, reference, _ = self.invoke()
        def fake_probe(blob, device, report, **kwargs):
            report.update(cases=reference["cases"], same_top1=True, capacity_same_bits=False)
        with (TemporaryDirectory() as tmp,
              patch.object(probe.smol, "_read", return_value=b"native"),
              patch.object(probe, "_probe", side_effect=fake_probe) as run,
              patch("tools.qwen4.smol_resident.build", return_value=(b"half", {"x": 1}, {})) as build):
            path = Path(tmp) / "paired.json"
            code = probe.main(["--model", "unused", "--output", str(path), "--priority", "--half-post"])
            self.assertEqual(code, 0)
            build.assert_called_once_with(Path("unused"), "half", 0, external=True, post=True)
            self.assertEqual([x.kwargs for x in run.call_args_list],
                             [dict(priority=True), dict(priority=True, variant=b"half", external={"x": 1})])
            report = json.loads(path.read_text("utf8"))
            self.assertEqual(report["settings"]["execution_order"], "PRIORITY_BASED")
            self.assertEqual(report["paired"]["identical"], 215)
            self.assertIn("half_post", report)

    def test_archive_head_includes_all_prefill_outputs_and_counts(self):
        _, reference, _ = self.invoke()
        def fake_probe(blob, device, report, **kwargs):
            report.update(cases=reference["cases"], same_top1=True, capacity_same_bits=False)
        head = Mock(info={"device": "Arc"}, calls=dict(lookup=215, project=215))
        with (TemporaryDirectory() as tmp,
              patch.object(probe.smol, "_read", return_value=b"native"),
              patch.object(probe, "_probe", side_effect=fake_probe),
              patch("tools.qwen4.smol_d3d11.Head", return_value=head),
              patch("tools.qwen4.smol_body.build", return_value=(b"body", {}, b"table", {})) as build):
            p = Path(tmp) / "context.json"
            args = ["--model", "native", "--archive", "packed", "--d3d11-head", "local.dll",
                    "--sha256", "a"*64, "--output"]
            self.assertEqual(probe.main([*args, str(p)]), 0)
            build.assert_called_once_with(Path("native"), archive=Path("packed"))
            report = json.loads(p.read_text("utf8"))
            self.assertEqual(report["paired"]["positions"], 489)
            self.assertEqual(report["d3d11_head"]["d3d11_calls"]["lookup"], 215)
            head.calls["project"] = 214
            with redirect_stderr(StringIO()):
                self.assertEqual(probe.main([*args, str(p.with_name("incomplete.json"))]), 2)

    def test_equal_capacity_comparison_checks_bits_and_rejects_mismatched_cases(self):
        from copy import deepcopy
        _, reference, _ = self.invoke()
        original = reference["cases"]
        other = deepcopy(original)
        result = probe.compare_cases(original, other)
        self.assertEqual(result["identical"], 215)
        self.assertEqual(result["positions"], 489)
        other[-1]["steps"][0]["gpu_all_sha256"] = "0"*64
        result = probe.compare_cases(original, other)
        self.assertEqual((result["identical"], result["full_calls_identical"], result["same_bits"]),
                         (215, 214, False))
        other = deepcopy(original)
        other[0]["steps"][-1]["gpu"]["sha256"] = "0"*64
        self.assertFalse(probe.compare_cases(original, other)["same_bits"])
        other[-1]["capacity"] -= 1
        with self.assertRaises(ValueError):
            probe.compare_cases(original, other)

    def test_capacity_comparison_catches_signed_zero_despite_same_top1(self):
        def change(scores, capacity, start):
            if capacity == 128 and start == 0:
                scores[0, -1, 0] = -0.

        with patch.object(probe, "CASES", probe.CASES[1:4]):
            code, result, _ = self.invoke(change)
        self.assertEqual(code, 1)
        self.assertTrue(result["same_top1"])
        self.assertFalse(result["capacity_same_bits"])
        check, other = result["capacity_checks"]
        self.assertEqual(check["steps"][0], dict(different=1, max_abs=0.))
        self.assertTrue(other["same_bits"])

    def test_bad_values_and_wrong_argmax_do_not_change_next_inputs(self):
        def change(scores, capacity, start):
            if not start:
                scores[0, -1, :2] = [np.nan, np.inf]
            elif start == 5:
                scores[0, -1, 7] = -3.
                scores[0, -1, 8] = 6.

        with patch.object(probe, "CASES", ((5, 2, 7),)):
            code, result, seen = self.invoke(change)
        self.assertEqual((code, len(seen)), (1, 3))
        first, second, last = result["cases"][0]["steps"]
        self.assertIsNone(first["max_abs"])
        self.assertIsNone(first["gpu"]["top1"])
        self.assertEqual((first["gpu"]["nans"], first["gpu"]["infs"]), (1, 1))
        self.assertEqual((second["gpu"]["min"], second["gpu"]["max"]), (-3., 6.))
        self.assertEqual((second["gpu"]["top1"], second["max_abs"]), (8, 6.))
        self.assertTrue(last["same_top1"])

    def test_reject_undersized_before_allocation_and_bad_hash_before_session(self):
        with patch.object(probe.ort.OrtValue, "ortvalue_from_numpy") as allocate:
            with self.assertRaises(BufferError):
                probe._case(None, None, 2, 5, 2, 6)
            allocate.assert_not_called()
        with (TemporaryDirectory() as tmp, redirect_stderr(StringIO()),
              patch.object(probe.smol, "_read", side_effect=ValueError("Bad SHA")),
              patch.object(probe.ort, "InferenceSession") as cpu, patch.object(probe.smol, "_session") as gpu):
            path = Path(tmp) / "failed.json"
            self.assertEqual(probe.main(["--model", "unused", "--output", str(path)]), 2)
            self.assertFalse(json.loads(path.read_text("utf8"))["complete"])
            cpu.assert_not_called()
            gpu.assert_not_called()
