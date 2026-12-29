"""Synthetic DirectML allocation and graph-replay checks. No model or GPU."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import onnx
from onnx import helper, TensorProto as T

from tools.qwen4 import smol_layer as layer
from tools.qwen4 import smol_layer_capture as capture


class _Buffer:
    def __init__(self, value, device, index):
        if (device, index) != ("dml", 0):
            raise AssertionError("Expected adapter 0")
        self.data = value.copy()
        self.updates = 0

    def update_inplace(self, value):
        if value.shape != self.data.shape or value.dtype != self.data.dtype:
            raise AssertionError("Device buffer changed shape or dtype")
        self.data[...] = value
        self.updates += 1

    def numpy(self):
        if self.data.shape != (1, 1, 576):
            raise AssertionError("Unexpected device readback")
        return self.data


class CaptureTests(unittest.TestCase):
    def setUp(self):
        outputs = [helper.make_tensor_value_info(n, T.FLOAT, [1, 1, 576])
                   for n in ("norm", "hidden", *layer._PRESENT)]
        self.model = helper.make_model(helper.make_graph([], "layer", [], outputs))
        self.weights = {name: object() for name in layer._PROJECTIONS}
        self.weights["unused"] = object()
        self.k = np.ones((3, 4, 64), "f4")
        self.v = self.k * 2
        self.x = np.ones(576, "f4")
        self.session = Mock()
        self.session.get_inputs.return_value = [SimpleNamespace(name=n, shape=[1, 3, 4, 64])
                                                for n in layer._PAST]
        self.session.get_inputs.return_value.append(SimpleNamespace(name="attention_mask", shape=[1, 4]))
        self.inputs, self.outputs, self.ids = {}, {}, []
        binding = self.session.io_binding.return_value
        binding.bind_ortvalue_input.side_effect = self.inputs.__setitem__
        binding.bind_ortvalue_output.side_effect = self.outputs.__setitem__
        self.session.run_with_iobinding.side_effect = self._run
        self.create = self.enterContext(patch.object(capture.smol, "_session", return_value=self.session))
        self.upload = self.enterContext(patch.object(capture.ort.OrtValue, "ortvalue_from_numpy",
                                                     side_effect=_Buffer))
        self.folder = Path(self.enterContext(TemporaryDirectory()))

    def _run(self, binding, options):
        self.assertIs(binding, self.session.io_binding.return_value)
        self.ids.append(options.get_run_config_entry("gpu_graph_id"))
        self.outputs["hidden"].data[...] = self.inputs["inputs_embeds"].data + sum(
            self.inputs[n].data[0, 0, 0, 0] for n in layer._PAST)

    def test_device_addresses_survive_resets_and_outputs_are_independent(self):
        block = capture.CapturedDirectML(self.model, self.weights, 3)
        call = self.create.call_args
        self.assertEqual(call.args[1:], (0, None))
        self.assertEqual(call.kwargs, dict(capture=True, fixed_kv=4, fp32=False,
                                          external={n: self.weights[n] for n in layer._PROJECTIONS}))
        reduced = onnx.ModelProto.FromString(call.args[0]).graph
        self.assertEqual([o.name for o in reduced.output], ["hidden", *layer._PRESENT])
        self.assertEqual(len(self.model.graph.output), 4)
        with self.assertRaises(RuntimeError):
            block.run(self.x)
        block.reset(self.k, self.v)
        first = block.control(self.x)
        second = block.run(self.x * 2)
        owners = dict(self.inputs)
        block.reset(self.k * 3, self.v * 2)
        last = block.run(self.x * 3)
        self.assertEqual(self.inputs, owners)
        self.assertEqual(self.ids, ["-1", "0", "0"])
        self.assertEqual(self.upload.call_count, 6)
        self.session.io_binding.assert_called_once_with()
        for past, present in zip(layer._PAST, layer._PRESENT, strict=True):
            self.assertIs(self.inputs[past], self.outputs[present])
            self.assertEqual(self.inputs[past].updates, 1)
        self.assertEqual(self.inputs["inputs_embeds"].updates, 3)
        np.testing.assert_array_equal(self.inputs["position_ids"].data, [[3]])
        np.testing.assert_array_equal(self.inputs["attention_mask"].data, [[1, 1, 1, 1]])
        for actual, expected in ((first, 4), (second, 5), (last, 10)):
            self.assertEqual(actual.shape, (576,))
            np.testing.assert_array_equal(actual, expected)
        self.assertIsNone(block.finish())
        self.session.end_profiling.assert_not_called()
        with self.assertRaises(RuntimeError):
            block.reset(self.k, self.v)
        with self.assertRaises(RuntimeError):
            block.control(self.x)

    def test_rejects_bad_options_and_shape_overrides(self):
        for options in (dict(fp32=True), dict(diagnostic=True)):
            with self.assertRaises(ValueError):
                capture.CapturedDirectML(self.model, self.weights, 3, **options)
        self.create.assert_not_called()
        block = capture.CapturedDirectML(self.model, self.weights, 3)
        self.session.get_inputs.return_value[0].shape[2] = "past_sequence_length"
        with self.assertRaisesRegex(ValueError, "fixed layer KV"):
            block.reset(self.k, self.v)
        self.upload.assert_not_called()

    def test_failed_reset_invalidates_old_prefix(self):
        block = capture.CapturedDirectML(self.model, self.weights, 3)
        block.reset(self.k, self.v)
        with self.assertRaises(ValueError):
            block.run(self.x.astype("f8"))
        self.v[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            block.reset(self.k, self.v)
        with self.assertRaises(RuntimeError):
            block.run(self.x)
        self.session.run_with_iobinding.assert_not_called()

    def _profile(self, pattern):
        block = capture.CapturedDirectML(self.model, self.weights, 3, self.folder)
        block.reset(self.k, self.v)
        events = []
        for i, stage in enumerate(pattern):
            (block.control if stage in "Cc" else block.run)(self.x)
            events.append(dict(cat="Session", name="model_run", ts=i*10, dur=9))
            if stage in "CPX":
                provider = capture.smol.CPU if stage == "X" else capture.smol.gpu.PROVIDER
                events.append(dict(cat="Node", name="mat_kernel_time", ts=i*10+2, dur=3,
                                   args=dict(provider=provider, op_name="MatMul")))
        path = self.folder / "profile.json"
        path.write_text(json.dumps(events), encoding="utf8")
        self.session.end_profiling.return_value = str(path)
        try:
            return block.finish()
        finally:
            self.assertIsNone(block.finish())

    def test_record_replay_and_negative_controls(self):
        result = self._profile("CPRCR")
        self.assertTrue(result["capture_verified"])
        self.assertTrue(result["heavy_on_gpu"])
        self.assertEqual(result["fixed_kv"], 4)
        self.assertEqual(result["controls"], [True, False, False, True, False])
        self.assertEqual(result["node_counts"], [1, 1, 0, 1, 0])
        self.assertEqual(result["runs_without_nodes"], 2)

    def test_missing_controls_or_unreliable_replay_fail_closed(self):
        for pattern in ("PRR", "CPR", "CRRR", "CPRP", "cPRR", "CXRR"):
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                self._profile(pattern)
