"""Verify the synthetic replay probe without creating a GPU session."""

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort

from tools.qwen4 import probe_smol_binding as probe


class _Buffer:
    def __init__(self, value, device, index):
        if (device, index) != ("dml", 0):
            raise AssertionError("Unexpected device")
        self.data = value.copy()

    def update_inplace(self, value):
        self.data[...] = value

    def numpy(self):
        return self.data


class _Binding:
    def bind_ortvalue_input(self, name, value):
        self.x = value

    def bind_ortvalue_output(self, name, value):
        self.y = value


class _Session:
    def __init__(self, behavior):
        self.first = None
        self.behavior = behavior
        self.ids = []

    def io_binding(self):
        return _Binding()

    def run_with_iobinding(self, binding, options):
        graph_id = options.get_run_config_entry("gpu_graph_id")
        self.ids.append(graph_id)
        if graph_id == "0" and self.first is None:
            self.first = binding
        if len(self.ids) == 4 and self.behavior == "bad_replay":
            return
        if len(self.ids) == 6:
            if self.behavior == "replay_old":
                binding = self.first
            elif self.behavior == "no_write":
                return
            elif self.behavior == "bad_bits":
                binding.y.data.fill(42)
                return
        x = binding.x.data
        binding.y.data[...] = 2 * x + np.roll(x, 1, axis=1)


def _fake_report(case, behavior="replay_old", nonce="test"):
    session = _Session(behavior)
    with patch.object(ort.OrtValue, "ortvalue_from_numpy", _Buffer):
        test = probe._Trial(session, case)
        values = test.run()
    if session.ids != ["-1", "-1", "0", "0", "0", "0"]:
        raise AssertionError("Wrong order of graph IDs")
    if ((test.original.x is test.changed.x) != (case == "output")
            or (test.original.y is test.changed.y) != (case == "input")):
        raise AssertionError("Expected exactly one changed binding")
    return dict(case=case, nonce=nonce, provider="DmlExecutionProvider", device=0, ort="test",
                outputs_sha256=values, placement=dict(controls=list(probe.CONTROLS),
                    node_counts=[1, 1, 1, 0, 0, 0], heavy_on_gpu=True))


class BindingProbeTests(unittest.TestCase):
    def test_cpu_projection_matches_independent_oracle(self):
        model = probe._model()
        onnx.checker.check_model(model)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(model.SerializeToString(), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        seen = set()
        for i in range(6):
            a, b, y, z = probe._sample(i)
            for x, expected in zip((a, b), probe._expected("input", i)[:2], strict=True):
                result, = session.run(None, {"X": x})
                self.assertEqual(probe._hash(result), expected[0])
                seen.add(expected[0])
            seen.update([probe._hash(y), probe._hash(z)])
        self.assertEqual(len(seen), 24)

    def test_differentiates_old_binding_changed_binding_and_missing_writes(self):
        for case in probe.CASES:
            for behavior, outcome in (("replay_old", "original_" + case), ("fresh", "requested_binding"),
                                      ("no_write", "no_write"), ("bad_bits", "unexpected")):
                with self.subTest(case=case, behavior=behavior):
                    data = _fake_report(case, behavior)
                    result = probe._classify(data, case, "test")
                    self.assertEqual(result["outcome"], outcome)
                    self.assertTrue(result["stable_io_verified"])
                    self.assertTrue(result["switch_without_nodes"])
            data["placement"]["node_counts"][-1] = 1
            self.assertFalse(probe._classify(data, case, "test")["switch_without_nodes"])

    def test_corrupt_stable_replay_stops_before_rebinding(self):
        session = _Session("bad_replay")
        with patch.object(ort.OrtValue, "ortvalue_from_numpy", _Buffer):
            test = probe._Trial(session, "input")
            with self.assertRaisesRegex(ValueError, "call 3"):
                test.run()
        self.assertEqual(len(session.ids), 4)

    def test_parent_revalidates_origin_control_bits_and_replay_signature(self):
        for key, value in (("nonce", "old"), ("case", "output"), ("provider", "CPUExecutionProvider"),
                           ("device", 1), ("ort", ""), ("heavy_on_gpu", False),
                           ("node_counts", [1, 1, 1, 1, 0, 0]), ("node_counts", [1, 1, 0, 0, 0, 0]),
                           ("node_counts", [1, 0, 1, 0, 0, 0]), ("controls", [False]*6)):
            data = _fake_report("input")
            (data if key in data else data["placement"])[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe._classify(data, "input", "test")
        for i in range(5):
            data = _fake_report("input")
            data["outputs_sha256"][i][0] = "0"*64
            with self.assertRaisesRegex(ValueError, "output mismatch"):
                probe._classify(data, "input", "test")

    def test_distinct_workspaces_and_validated_reports(self):
        launches = []

        def fake_child(cmd, **kwargs):
            self.assertIn("-I", cmd)
            self.assertFalse(kwargs["shell"])
            self.assertTrue(kwargs["close_fds"])
            self.assertLessEqual(kwargs["timeout"], 60)
            case, nonce, path = (cmd[cmd.index(k)+1] for k in ("--worker", "--nonce", "--output"))
            launches.append((case, nonce, kwargs["cwd"]))
            self.assertEqual(Path(path).parent, Path(kwargs["cwd"]))
            probe.write_report(path, _fake_report(case, nonce=nonce))
            return subprocess.CompletedProcess(cmd, 0)

        with TemporaryDirectory() as tmp, patch.object(probe.subprocess, "run", fake_child):
            dst = Path(tmp) / "probe.json"
            self.assertEqual(probe.main(["--output", str(dst)]), 0)
            data = json.loads(dst.read_text("utf8"))
            self.assertTrue(data["complete"] and data["stable_io_verified"])
            self.assertFalse(data["optimization_accepted"])
            self.assertEqual([x[0] for x in launches], ["input", "output"])
            self.assertNotEqual(launches[0][1], launches[1][1])
            self.assertNotEqual(launches[0][2], launches[1][2])
            self.assertEqual(list(Path(tmp).iterdir()), [dst])

    def test_crash_timeout_or_absent_report_stops_the_second_worker(self):
        for error, code in ((subprocess.TimeoutExpired("probe", 60), 2),
                            (subprocess.CompletedProcess([], 0xc0000005), 2),
                            (subprocess.CompletedProcess([], 0), 1)):
            with (TemporaryDirectory() as tmp, redirect_stderr(StringIO()),
                  patch.object(probe.subprocess, "run", side_effect=[error]) as launch):
                dst = Path(tmp) / "probe.json"
                self.assertEqual(probe.main(["--output", str(dst)]), code)
                launch.assert_called_once()
                data = json.loads(dst.read_text("utf8"))
                self.assertFalse(data["complete"] or data["stable_io_verified"])
                self.assertEqual(data["error"]["case"], "input")
