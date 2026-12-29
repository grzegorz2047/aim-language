"""Tiny real CPU graphs with simulated placement events. No DirectML or model files."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from onnx import helper, TensorProto as T
import onnxruntime as ort

from tools.qwen4 import smol_mlp as mlp


def _fixture():
    node, port = helper.make_node, helper.make_tensor_value_info
    tokens = ["batch_size", "sequence_length"]
    inputs = [port("inputs_embeds", T.FLOAT, [*tokens, 4]),
              port("attention_mask", T.INT64, ["batch_size", "total"]),
              port("position_ids", T.INT64, tokens)]
    nodes, outputs = [], []
    for key in mlp._KV:
        past, present = "past_key_values." + key, "present." + key
        inputs.append(port(past, T.FLOAT, [1, 3, 1, 64]))
        outputs.append(port(present, T.FLOAT, [1, 3, 1, 64]))
        nodes.append(node("Identity", [past], [present], name=key))
    matrices = {n: np.eye(4, dtype="f4") for n in mlp._ATTN}
    matrices[mlp._ATTN[-1]] *= 2
    gate, up, down = mlp._WEIGHTS
    matrices[gate] = (np.arange(24, dtype="f4").reshape(4, 6) - 13) / 32
    matrices[up] = np.full((4, 6), .25, "f4")
    matrices[up][0, 0] = -0.
    matrices[down] = np.arange(24, dtype="f4").reshape(6, 4) / 64
    init = []
    for name, a in matrices.items():
        t = T(name=name, data_type=T.FLOAT, dims=a.shape, data_location=T.EXTERNAL)
        t.external_data.add(key="location", value="aim-body.bin")
        t.external_data.add(key="length", value=str(a.nbytes))
        init.append(t)
    state = "inputs_embeds"
    for role, name in zip("qkvo", mlp._ATTN, strict=True):
        out = mlp._INPUT if role == "o" else role
        nodes.append(node("MatMul", [state, name], [out], name="attention_" + role))
        state = out
    nodes.extend([
        node("MatMul", [state, gate], ["g"], name="gate"),
        node("MatMul", [state, up], ["u"], name="up"),
        node("Sigmoid", ["g"], ["s"], name="sigmoid"),
        node("Mul", ["g", "s"], ["si"], name="silu"),
        node("Mul", ["si", "u"], ["p"], name="product"),
        node("MatMul", ["p", down], ["d"], name="down"),
        node("Identity", ["d"], ["other"], name="after"),
    ])
    outputs.append(port("other", T.FLOAT, [*tokens, 4]))
    graph = helper.make_graph(nodes, "tiny", inputs, outputs, init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=9)
    return model, {k: ort.OrtValue.ortvalue_from_numpy(a) for k, a in matrices.items()}


def _events(names):
    events = []
    for i in range(16):
        ts = 100 * i
        events.append(dict(cat="Session", name="model_run", ts=ts, dur=90))
        for j, name in enumerate(names):
            events.append(dict(cat="Node", name=name + "_kernel_time", ts=ts+1+j*5, dur=4,
                               args=dict(provider=mlp.smol.gpu.PROVIDER, op_name="MatMul")))
    return events


class FirstMLP(unittest.TestCase):
    def setUp(self):
        patcher = patch.multiple(mlp, WIDTH=4, VOCAB=11, HIDDEN=6)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.model, self.matrices = _fixture()
        self.ids = [(i*3) % 11 for i in range(16)]
        self.source = (np.arange(44, dtype="f4").reshape(4, 11) - 16) / 64
        self.table = (self.source.view("u4") >> 16).astype("u2")
        self.table.flags.writeable = False
        self.cache = []

    def _session(self, blob, device, profile, *, fp32, external):
        self.assertEqual(device, 0)
        self.assertIs(fp32, True)
        prefix = profile.name == "prefix"
        self.assertEqual(tuple(external), mlp._ATTN if prefix else mlp._WEIGHTS)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opt.add_external_initializers(list(external), list(external.values()))
        cpu = ort.InferenceSession(blob, opt, providers=["CPUExecutionProvider"])
        session = Mock()
        session.io_binding.side_effect = Mock

        def bound(binding):
            feed = dict(c.args for c in binding.bind_cpu_input.call_args_list)
            self.assertEqual(feed["position_ids"].tolist(), [[0]])
            self.assertEqual(feed["attention_mask"].tolist(), [[1]])
            binding.bind_output.assert_called_once_with(mlp._INPUT, "cpu")
            present = dict(c.args for c in binding.bind_ortvalue_output.call_args_list)
            for c in binding.bind_ortvalue_input.call_args_list:
                name, value = c.args
                self.assertIs(present[name.replace("past_key_values.", "present.")], value)
                self.assertFalse(any(v is value for v in self.cache))
                self.cache.append(value)
                feed[name] = value.numpy()
                self.assertEqual(feed[name].shape, (1, 3, 1, 64))
                self.assertFalse(feed[name].any())
            hidden, _, _ = cpu.run(None, feed)
            binding.get_outputs.return_value = [Mock(numpy=Mock(return_value=hidden))]

        session.run_with_iobinding.side_effect = bound
        session.run.side_effect = cpu.run
        names = ["q", "k", "v", "o"] if prefix else ["gate", "up", "down"]
        path = profile.with_suffix(".json")
        path.write_text(json.dumps(_events(names)), encoding="utf-8")
        session.end_profiling.return_value = str(path)
        return session

    def test_isolated_prompts_stage_order_original_weights_and_profiles(self):
        factory = ort.OrtValue.ortvalue_from_numpy

        def allocate(a, name, device):
            self.assertEqual((name, device), ("dml", 0))
            return factory(a)

        with (TemporaryDirectory() as tmp, patch.object(mlp.smol, "_session", self._session),
              patch.object(ort.OrtValue, "ortvalue_from_numpy", allocate)):
            x, y, packed, info = mlp.reference(self.model.SerializeToString(), self.matrices,
                                               self.table, self.ids, Path(tmp))
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertEqual(len(self.cache), 32)
        self.assertEqual((x.shape, y.shape), ((16, 4), (16, 34)))
        self.assertTrue(all(a.flags.c_contiguous and a.dtype == np.float32 for a in [x, y]))
        np.testing.assert_array_equal(x, 2 * self.source[:, self.ids].T)
        for key, words in zip(mlp._WEIGHTS, packed, strict=True):
            self.assertTrue(words.flags.c_contiguous and words.dtype == np.uint16)
            self.assertEqual((words.astype("u4") << 16).tobytes(), self.matrices[key].numpy().tobytes())
        gate, up, down = [self.matrices[k].numpy() for k in mlp._WEIGHTS]
        g, u = x @ gate, x @ up
        sigmoid = 1 / (1 + np.exp(-g))
        silu = g * sigmoid
        product = silu * u
        expected = np.concatenate((g, u, sigmoid, silu, product, product @ down), axis=1)
        np.testing.assert_allclose(y, expected, rtol=1e-5, atol=1e-6)
        self.assertEqual(info["mlp"]["matmuls_per_step"], [3] * 16)
        self.assertEqual(info["mlp"]["gpu_ops"], {"MatMul": 48})
        self.assertEqual(info["inputs_sha256"], sha256(x).hexdigest())
        self.assertEqual(info["outputs_sha256"], sha256(y).hexdigest())
        json.dumps(info, allow_nan=False)

    def test_cpu_dispatch_missing_duplicate_or_misplaced_matmul_is_not_proof(self):
        names = ["gate", "up", "down"]
        good = _events(names)
        for case in ("cpu", "missing", "duplicate", "moved"):
            trace = deepcopy(good)
            if case == "cpu":
                trace[3]["args"]["provider"] = mlp.smol.CPU
            elif case == "missing":
                del trace[3]
            elif case == "duplicate":
                trace[3]["name"] = trace[2]["name"]
            else:
                trace[3]["ts"] += 100
            with self.subTest(case=case), self.assertRaises(RuntimeError):
                mlp._profile(trace, names)

    def test_invalid_inputs_weights_and_graph_rejected_before_provider_creation(self):
        with patch.object(mlp.smol, "_session") as session:
            for ids in (self.ids[:-1], [True] * 16, [-1] * 16, [11] * 16):
                with self.assertRaises(ValueError):
                    mlp.reference(self.model.SerializeToString(), self.matrices, self.table, ids, Path("."))
            for bad in (np.nan, np.float32(1 + 2**-23)):
                weights = dict(self.matrices)
                weights[mlp._WEIGHTS[0]] = ort.OrtValue.ortvalue_from_numpy(np.full((4, 6), bad, "f4"))
                with self.assertRaisesRegex(ValueError, "BF16"):
                    mlp.reference(self.model.SerializeToString(), weights, self.table, self.ids, Path("."))
            self.model.graph.node[-3].input[0] = "g"
            with self.assertRaisesRegex(ValueError, "connections"):
                mlp.reference(self.model.SerializeToString(), self.matrices, self.table, self.ids, Path("."))
            session.assert_not_called()
