"""Tiny synthetic MatMul graphs and simulated ORT profiling, no GPU."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import onnx

from tools.qwen4 import probe_subspace_gpu as probe


class SubspaceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.target = np.array([[1e-10, 1., 3.], [2., -3., -0.]], "f4")
        q = 2 ** -.5
        self.basis = np.array([[q, q, 0.], [0., 0., 1.]], "f4")
        self.runs = []
        self.flip = None
        self.bad_provider = self.omit_step = False
        for key, value in (("get_available_providers", lambda: [probe.gpu.PROVIDER]),
                           ("SessionOptions", Mock), ("InferenceSession", self.session)):
            change = patch.object(probe.ort, key, value)
            change.start()
            self.addCleanup(change.stop)

    def session(self, blob, *, sess_options, providers, enable_fallback, read_config_from_model):
        self.assertFalse(enable_fallback or read_config_from_model)
        self.assertEqual(providers, [(probe.gpu.PROVIDER, {"device_id": "2", "disable_metacommands": "false"})])
        sess_options.add_session_config_entry.assert_any_call("session.disable_cpu_ep_fallback", "1")
        self.assertTrue(sess_options.enable_profiling)
        self.assertFalse(sess_options.enable_mem_pattern)
        graph = onnx.ModelProto.FromString(blob).graph
        self.assertEqual([x.name for x in graph.input], ["x"])
        weights = {}
        for tensor in graph.initializer:
            if tensor.data_location == onnx.TensorProto.EXTERNAL:
                self.assertEqual(tensor.name, "w")
                self.assertFalse(tensor.raw_data)
                names, values = sess_options.add_external_initializers.call_args.args
                self.assertEqual(names, ["w"])
                weights["w"] = values[0].numpy()
            else:
                weights[tensor.name] = onnx.numpy_helper.to_array(tensor)
        position = len(self.runs)
        session = Mock()
        session.get_providers.return_value = [probe.gpu.PROVIDER]
        outputs = []
        self.runs.append((graph, weights, outputs, session))

        def run(_, feed):
            session.disable_fallback.assert_called_once()
            self.assertEqual(feed["x"].shape, (3, 1))
            data = weights | feed
            for node in graph.node:
                a, b = [data[k] for k in node.input]
                self.assertIn(node.op_type, ("MatMul", "Add"))
                data[node.output[0]] = a @ b if node.op_type == "MatMul" else a + b
            y = data["y"]
            if self.flip == position and not outputs:
                y.view("u4")[0, 0] ^= 1
            outputs.append(y.copy())
            return [y]

        def end():
            path = Path(sess_options.profile_file_prefix + ".json")
            events = []
            for i in range(len(outputs)):
                events.append(dict(cat="Session", name="model_run", ts=i*10, dur=8))
                if self.omit_step and position == 4 and i == 7:
                    continue
                provider = "CPUExecutionProvider" if self.bad_provider and position == 4 else probe.gpu.PROVIDER
                events.append(dict(cat="Node", name="MatMul_kernel_time", ts=i*10+1, dur=4,
                                   args=dict(provider=provider)))
            path.write_text(json.dumps(events), encoding="utf-8")
            return str(path)

        session.run.side_effect = run
        session.end_profiling.side_effect = end
        return session

    def invoke(self):
        return probe.gpu_control(self.target, self.basis, 2, self.directory)

    def test_graph_shapes_residual_and_exact_dense_correction(self):
        report = self.invoke()
        json.dumps(report, allow_nan=False)
        self.assertEqual(len(self.runs), 5)
        self.assertEqual([[n.op_type for n in g.node] for g, *_ in self.runs],
                         [["MatMul"], ["MatMul"], ["MatMul", "MatMul"],
                          ["MatMul", "MatMul", "MatMul", "Add"], ["MatMul"]])
        c = self.target @ self.basis.T
        residual = self.target - c @ self.basis
        self.assertNotEqual((residual + c @ self.basis)[0, 0], self.target[0, 0])
        self.assertGreater(report["weight_corrections"], 0)
        self.assertEqual(report["dense_xor_bytes"], self.target.nbytes)
        self.assertFalse(report["optimization_accepted"])
        np.testing.assert_array_equal(self.runs[2][1]["w"], c)
        np.testing.assert_array_equal(self.runs[3][1]["basis"], self.basis)
        np.testing.assert_array_equal(self.runs[3][1]["residual"], residual)
        restored = self.runs[-1][1]["w"]
        self.assertFalse(np.shares_memory(restored, self.target))
        np.testing.assert_array_equal(restored.view("u4"), self.target.view("u4"))
        self.assertEqual(report["target_sha256"], report["exact_sha256"])
        self.assertTrue(report["reference_stable"] and report["exact_verified"])
        self.assertEqual(report["exact"]["different"], 0)
        self.assertGreater(report["projected"]["different"], 0)
        reference = np.stack(self.runs[0][2])
        for name, (_, _, outputs, _) in zip(("original", "repeat", "projected", "residual", "exact"),
                                             self.runs, strict=True):
            actual = np.stack(outputs)
            self.assertEqual(actual.shape, (16, 2, 1))
            self.assertEqual(report[name]["sha256"], sha256(actual).hexdigest())
            self.assertEqual(report[name]["compared"], 32)
            expected = np.linalg.norm(actual.astype("f8") - reference) / np.linalg.norm(reference.astype("f8"))
            self.assertAlmostEqual(report[name]["relative_l2"], expected)

    def test_repeat_or_exact_one_bit_change_disqualifies(self):
        for self.flip in (1, 4):
            self.runs.clear()
            report = self.invoke()
            self.assertFalse(report["exact_verified"])
            self.assertEqual(report["reference_stable"], self.flip == 4)
            self.assertEqual(report["repeat" if self.flip == 1 else "exact"]["different"], 1)

    def test_external_profile_must_show_gpu_work_for_all_steps(self):
        for self.bad_provider, self.omit_step in ((True, False), (False, True)):
            self.runs.clear()
            with self.assertRaisesRegex(RuntimeError, "GPU"):
                self.invoke()
            self.assertEqual(len(self.runs), 5)
            self.assertEqual(list(self.directory.iterdir()), [])

    def test_reject_invalid_geometry_type_and_nonfinite_data_before_session(self):
        for basis in (self.basis.T, self.basis.astype("f8"), self.basis[:0], self.basis * 2,
                      np.zeros((4, 3), "f4"), np.full_like(self.basis, np.nan)):
            with self.assertRaises(ValueError):
                probe.gpu_control(self.target, basis, 2, self.directory)
        for device in (True, -1):
            with self.assertRaises(ValueError):
                probe.gpu_control(self.target, self.basis, device, self.directory)
        self.assertEqual(self.runs, [])
