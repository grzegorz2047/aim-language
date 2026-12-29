"""Verify DirectML option plumbing and placement checks without starting a GPU."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.qwen4 import dml_options as dml, probe_expert_gpu as probe


class DirectMLSwitchTests(unittest.TestCase):
    def setUp(self):
        self.blob = probe.graph({key: np.eye(2, dtype="f4") for key in probe.ROLES}, True)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.feeds = [{"x": np.array([[i], [i + 1]], "f4")} for i in range(2)]
        for attr in ("get_available_providers", "InferenceSession"):
            p = patch.object(dml.ort, attr)
            self.addCleanup(p.stop)
            setattr(self, attr, p.start())
        self.get_available_providers.return_value = [dml.gpu.PROVIDER, "CPUExecutionProvider"]
        self.s = Mock()
        self.s.get_providers.return_value = self.get_available_providers.return_value
        self.InferenceSession.return_value = self.s
        self.s.run.side_effect = lambda _, feed: [feed["x"]]

    def profile(self, name, providers):
        def finish():
            opts = self.InferenceSession.call_args.kwargs["sess_options"]
            path = Path(opts.profile_file_prefix + ".json")
            events = []
            for i, provider in enumerate(providers):
                events.append(dict(cat="Session", name="model_run", ts=i*10, dur=8))
                if provider:
                    events.append(dict(cat="Node", name=name+"_kernel_time", ts=i*10+1, dur=2,
                                       args=dict(provider=provider)))
            path.write_text(json.dumps(events), encoding="utf-8")
            return str(path)
        self.s.end_profiling.side_effect = finish

    def test_matrix_checks_every_feed_on_the_same_session(self):
        for meta in (False, True):
            for fusion in (False, True):
                with self.subTest(disable_metacommands=meta, disable_graph_fusion=fusion):
                    self.InferenceSession.reset_mock()
                    self.s.reset_mock()
                    node = "MatMul_0" if fusion else "DmlFusedNode_0_0"
                    self.profile(node, [dml.gpu.PROVIDER] * 2)
                    y, kernels = dml.evaluate_graph(self.blob, iter(self.feeds), 2, self.folder,
                                                    disable_metacommands=meta, disable_graph_fusion=fusion)
                    np.testing.assert_array_equal(y, np.stack([f["x"] for f in self.feeds]))
                    self.assertEqual(kernels, [node+"_kernel_time"])
                    self.InferenceSession.assert_called_once()
                    self.s.disable_fallback.assert_called_once_with()
                    self.s.end_profiling.assert_called_once_with()
                    self.assertEqual(self.s.run.call_count, 2)
                    args = self.InferenceSession.call_args.kwargs
                    self.assertIs(args["enable_fallback"], False)
                    self.assertIs(args["read_config_from_model"], False)
                    self.assertEqual(args["providers"], [(dml.gpu.PROVIDER, {
                        "device_id": "2", "disable_metacommands": str(meta).lower()})])
                    opts = args["sess_options"]
                    self.assertTrue(opts.enable_profiling)
                    self.assertFalse(opts.enable_mem_pattern)
                    self.assertEqual(opts.graph_optimization_level, dml.ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
                    self.assertEqual(opts.get_session_config_entry("session.disable_cpu_ep_fallback"), "1")
                    self.assertEqual(opts.get_session_config_entry("ep.dml.enable_graph_capture"), "0")
                    self.assertEqual(opts.get_session_config_entry("ep.dml.disable_graph_fusion"),
                                     "1" if fusion else "0")
                    self.assertEqual(list(self.folder.iterdir()), [])

    def test_exact_matrix_output_shape(self):
        self.profile("MatMul", [dml.gpu.PROVIDER] * 2)
        for shape in ((2048, 16), (16, 2048)):
            feeds = [{"x": np.zeros(shape, "f4")}] * 2
            result, _ = dml.evaluate_graph(self.blob, feeds, 0, self.folder, output_shape=shape)
            self.assertEqual(result.shape, (2, *shape))
            for other in (None, shape[::-1]):
                with self.assertRaisesRegex(ValueError, "output shape"):
                    dml.evaluate_graph(self.blob, feeds, 0, self.folder, output_shape=other)
        for bad in ([2, 1], (0, 1), (2,), (True, 1), (1, 2, 3)):
            with self.assertRaisesRegex(ValueError, "output_shape"):
                dml.evaluate_graph(self.blob, self.feeds, 0, self.folder, output_shape=bad)

    def test_control_requires_specific_parser_error(self):
        msg = "[ERROR] [DirectML] The value for the key 'disable_metacommands' should be 'True' or 'False'."
        self.InferenceSession.side_effect = RuntimeError(msg)
        control = dml.metacommand_control(self.blob, 0)
        self.assertTrue(control["recognized"])
        opts = self.InferenceSession.call_args.kwargs
        self.assertIs(opts["enable_fallback"], False)
        self.assertEqual(opts["providers"][0][1]["disable_metacommands"], control["invalid_value"])
        self.InferenceSession.side_effect = RuntimeError("unrelated device failure")
        with self.assertRaisesRegex(RuntimeError, "unrelated"):
            dml.metacommand_control(self.blob, 0)
        self.InferenceSession.side_effect = None
        with self.assertRaisesRegex(RuntimeError, "accepted"):
            dml.metacommand_control(self.blob, 0)

    def test_reject_silent_fallback_or_incomplete_profile(self):
        self.s.get_providers.return_value = ["CPUExecutionProvider"]
        with self.assertRaisesRegex(RuntimeError, "not selected"):
            dml.evaluate_graph(self.blob, self.feeds, 0, self.folder)
        self.s.get_providers.return_value = [dml.gpu.PROVIDER]
        for ep in ("CPUExecutionProvider", None):
            self.profile("MatMul", [dml.gpu.PROVIDER, ep])
            with self.assertRaisesRegex(RuntimeError, "GPU"):
                dml.evaluate_graph(self.blob, self.feeds, 0, self.folder)
        self.profile("DmlFusedNode_0_0", [dml.gpu.PROVIDER] * 2)
        with self.assertRaisesRegex(RuntimeError, "DmlFusedNode"):
            dml.evaluate_graph(self.blob, self.feeds, 0, self.folder, disable_graph_fusion=True)

    def test_invalid_switch_and_results(self):
        with self.assertRaisesRegex(ValueError, "booleans"):
            dml.evaluate_graph(self.blob, self.feeds, 0, self.folder, disable_metacommands="false")
        self.InferenceSession.assert_not_called()
        self.profile("MatMul", [])
        with self.assertRaisesRegex(ValueError, "input"):
            dml.evaluate_graph(self.blob, [], 0, self.folder)
        self.s.run.side_effect = lambda *_: [np.array([[np.inf]], "f4")]
        with self.assertRaisesRegex(ValueError, "finite"):
            dml.evaluate_graph(self.blob, self.feeds, 0, self.folder)
        self.assertEqual(self.s.end_profiling.call_count, 2)
