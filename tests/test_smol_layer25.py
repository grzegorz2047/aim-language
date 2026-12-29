"""Synthetic first-layer protocol and ABI tests. No GPU or model file."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T

from tools.qwen4 import smol_layer as layer


def _fixture():
    node, port = helper.make_node, helper.make_tensor_value_info
    inputs = [port("inputs_embeds", T.FLOAT, [1, 1, 576]), port("position_ids", T.INT64, [1, 1]),
              port("attention_mask", T.INT64, [1, 4])]
    inputs.extend(port(n, T.FLOAT, [1, 3, 4, 64]) for n in layer._PAST)
    outputs = [port(n, T.FLOAT, [1, 3, 4, 64]) for n in layer._PRESENT]
    q, k, v, o, gate, up, down = layer._PROJECTIONS
    norm, post, next_norm, cos, sin = layer._CONSTANTS
    ms = "com.microsoft"
    nodes = [
        node("Shape", ["attention_mask"], ["shape"]),
        node("ReduceSum", ["attention_mask", "axes"], ["len"]),
        node("Gather", ["shape", "scalar"], ["size"], axis=0),
        node("SimplifiedLayerNormalization", ["inputs_embeds", norm], ["norm"], epsilon=1e-5, axis=-1),
        node("Sub", ["len", "axes"], ["past"]),
        node("Cast", ["size"], ["capacity"], to=T.INT32),
        node("MatMul", ["norm", q], ["q"]),
        node("MatMul", ["norm", k], ["k"]),
        node("MatMul", ["norm", v], ["v"]),
        node("Cast", ["past"], ["count"], to=T.INT32),
        node("RotaryEmbedding", ["q", "position_ids", cos, sin], ["q_rot"], domain=ms),
        node("RotaryEmbedding", ["k", "position_ids", cos, sin], ["k_rot"], domain=ms),
        node("GroupQueryAttention", ["q_rot", "k_rot", "v", *layer._PAST, "count", "capacity", "", ""],
             ["gqa", *layer._PRESENT], domain=ms, num_heads=9, kv_num_heads=3, scale=.125,
             local_window_size=-1, softcap=0., do_rotary=0, rotary_interleaved=0),
        node("MatMul", ["gqa", o], ["o"]),
        node("SkipSimplifiedLayerNormalization", ["inputs_embeds", "o", post],
             ["post_norm", "", "", "residual"], epsilon=1e-5, domain=ms),
        node("MatMul", ["post_norm", gate], ["gate"]),
        node("MatMul", ["post_norm", up], ["up"]),
        node("Sigmoid", ["gate"], ["sigmoid"]),
        node("Mul", ["gate", "sigmoid"], ["silu"]),
        node("Mul", ["silu", "up"], ["product"]),
        node("MatMul", ["product", down], ["down"]),
        node("SkipSimplifiedLayerNormalization", ["residual", "down", next_norm],
             ["next_norm", "", "", "hidden"], epsilon=1e-5, domain=ms),
        node("Identity", ["hidden"], ["unused"]),
    ]
    tensors = [numpy_helper.from_array(np.array([1], "i8"), "axes"),
               numpy_helper.from_array(np.array(1, "i8"), "scalar")]
    for i, key in enumerate(layer._CONSTANTS):
        shape = (576,) if i < 3 else (4, 32)
        tensors.append(numpy_helper.from_array(np.full(shape, i+1, "f4"), key))
    for name, shape in zip(layer._PROJECTIONS, layer._SHAPES, strict=True):
        t = T(name=name, dims=shape, data_type=T.FLOAT, data_location=T.EXTERNAL)
        t.external_data.add(key="location", value="aim-body.bin")
        t.external_data.add(key="length", value=str(4 * shape[0] * shape[1]))
        tensors.append(t)
    graph = helper.make_graph(nodes, "tiny", inputs, outputs, tensors)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14), helper.make_opsetid(ms, 1)],
                             ir_version=9)


def _events():
    events = [dict(cat="Session", name="model_run", ts=0, dur=100)]
    for i, op in enumerate(["MatMul"] * 7 + ["GroupQueryAttention"]):
        events.append(dict(cat="Node", name=f"op{i}_kernel_time", ts=5*i, dur=1,
                           args=dict(provider=layer.smol.gpu.PROVIDER, op_name=op)))
    return events


class FirstLayer(unittest.TestCase):
    def setUp(self):
        tiny = patch.multiple(layer, MAX_CAPACITY=4, VOCAB=11)
        tiny.start()
        self.addCleanup(tiny.stop)
        self.model = _fixture()
        self.matrices = {name: Mock() for name in layer._PROJECTIONS}

    def prepared(self):
        with patch.object(layer.mlp, "_high_words", return_value=np.array([0], "u2")):
            return layer.prepare(self.model.SerializeToString(), self.matrices)[0]

    def test_graph_boundary_stage_order_and_weight_words(self):
        for i, (name, shape) in enumerate(zip(layer._PROJECTIONS, layer._SHAPES, strict=True)):
            self.matrices[name].numpy.side_effect = lambda shape=shape, i=i: np.full(shape, i+1, "f4")
        model, weights = layer.prepare(self.model.SerializeToString(), self.matrices)
        self.assertEqual(len(model.graph.node), 22)
        self.assertEqual([v.name for v in model.graph.output], [*layer.STAGES, *layer._PRESENT])
        self.assertEqual(layer.OUT, 14016)
        self.assertEqual(len(weights), 12)
        for i, (w, shape) in enumerate(zip(weights[:7], layer._SHAPES, strict=True)):
            self.assertEqual((w.dtype, w.shape), (np.uint16, shape))
            self.assertTrue(w.flags.c_contiguous)
            self.assertTrue(np.all(w == (np.array(i+1, "f4").view("u4").item() >> 16)))
        for i, w in enumerate(weights[7:]):
            self.assertEqual((w.dtype, w.shape), (np.float32, (576,) if i < 3 else (4, 32)))
            self.assertTrue(np.all(w == i+1))

    def test_wrong_connections_or_gqa_parameters_rejected(self):
        self.model.graph.node[19].input[1] = "gate"
        with self.assertRaisesRegex(ValueError, "connections"):
            self.prepared()
        self.model = _fixture()
        next(a for a in self.model.graph.node[12].attribute if a.name == "kv_num_heads").i = 9
        with self.assertRaisesRegex(ValueError, "GQA"):
            self.prepared()

    def test_seeded_history_preserves_prefix_and_has_empty_current_slot(self):
        table = np.zeros((576, 11), "u2")
        table[0, 3] = 0x8000
        table[1, 3] = 0x3f80
        x, key, value = layer.sample(table, 3, 3)
        self.assertEqual(x.view("u4")[:2].tolist(), [0x80000000, 0x3f800000])
        for context in (0, 2, 3):
            _, k, v = layer.sample(table, 3, context)
            for original, a in zip((key, value), (k, v)):
                self.assertEqual(a.shape, (3, context+1, 64))
                self.assertFalse(a[:, -1].any())
                np.testing.assert_array_equal(a[:, :context], original[:, :context])
        self.assertFalse(np.array_equal(key, value))
        for token, context in ((-1, 1), (11, 0), (1, -1), (1, True), (2, 4)):
            with self.assertRaises(ValueError):
                layer.sample(table, token, context)

    def test_empty_real_history_uses_no_device_and_independent_zero_slots(self):
        with patch.object(layer.smol, "_session") as create:
            k, v, info = layer.real_prefix(None, None, None, 0, None)
            create.assert_not_called()
        self.assertEqual(k.shape, (3, 1, 64))
        self.assertEqual(k.shape, v.shape)
        self.assertFalse(k.any() or v.any() or np.shares_memory(k, v))
        self.assertIsNone(info["placement"])
        self.assertEqual(info["ids_sha256"], sha256(b"").hexdigest())

    def prefill(self, *, bad=None):
        model = self.prepared()
        table = np.zeros((576, 11), "u2")
        table[:, 3], table[:, 2] = 0x3f80, 0xbf80
        hidden = np.ones((1, 3, 576), "f4")
        src_k = np.full((1, 3, 4, 64), 1.5, "f4")
        src_v = np.full_like(src_k, -2.)
        src_k[:, :, -1] = src_v[:, :, -1] = 99
        events = _events()
        if bad == "hole":
            src_k[:, 1, 2] = 0
        elif bad == "nan":
            src_v[0, 0, 0, 0] = np.nan
        elif bad == "cpu":
            events[-1]["args"]["provider"] = layer.smol.CPU
        elif bad == "hidden":
            hidden[0, 1] = 0
        with (TemporaryDirectory() as tmp, patch.object(layer.probe_smol_context, "IDS", (3, 2)),
              patch.object(layer.smol, "_session") as create,
              patch.object(layer.ort.OrtValue, "ortvalue_from_numpy", side_effect=[object(), object()]) as upload):
            trace = Path(tmp) / "trace.json"
            trace.write_text(json.dumps(events), encoding="utf-8")
            session = create.return_value
            session.end_profiling.return_value = str(trace)
            binding = session.io_binding.return_value
            binding.copy_outputs_to_cpu.return_value = [hidden, src_k, src_v]
            result = layer.real_prefix(model, self.matrices, table, 3, Path(tmp))
        self.assertTrue(create.call_args.kwargs["fp32"])
        self.assertEqual(set(create.call_args.kwargs["external"]), set(layer._PROJECTIONS))
        session.run_with_iobinding.assert_called_once_with(binding)
        session.end_profiling.assert_called_once_with()
        binding.bind_output.assert_called_once_with("hidden", "cpu")
        feed = dict(c.args for c in binding.bind_cpu_input.call_args_list)
        self.assertEqual(feed["position_ids"].tolist(), [[0, 1, 2]])
        self.assertEqual(feed["attention_mask"].tolist(), [[1, 1, 1, 0]])
        self.assertEqual(feed["inputs_embeds"].shape, (1, 3, 576))
        self.assertEqual(feed["inputs_embeds"][0, :, 0].tolist(), [1., -1., 1.])
        self.assertEqual(upload.call_count, 2)
        for i in range(2):
            array, device, index = upload.call_args_list[i].args
            self.assertEqual((array.shape, device, index), ((1, 3, 4, 64), "dml", 0))
            self.assertIs(binding.bind_ortvalue_input.call_args_list[i].args[1],
                          binding.bind_ortvalue_output.call_args_list[i].args[1])
        src_k.fill(0)
        src_v.fill(0)
        return result

    def test_real_history_uses_one_prefill_preserves_all_heads_and_clears_last_slot(self):
        k, v, info = self.prefill()
        self.assertFalse(np.shares_memory(k, v))
        for a, expected, key in ((k, 1.5, "key_sha256"), (v, -2., "value_sha256")):
            self.assertEqual(a.shape, (3, 4, 64))
            self.assertTrue(a.flags.c_contiguous and a.dtype == np.float32)
            self.assertTrue(np.all(a[:, :3] == expected))
            self.assertFalse(a[:, -1].view("u4").any())
            self.assertEqual(info[key], sha256(a).hexdigest())
        self.assertEqual(info["ids_sha256"], sha256(np.array([3, 2, 3], "<i8")).hexdigest())
        self.assertTrue(info["placement"]["heavy_on_gpu"])
        json.dumps(info, allow_nan=False)

    def test_real_history_rejects_nonfinite_missing_or_cpu_outputs(self):
        for bad in ("nan", "hole", "hidden", "cpu"):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError if bad == "cpu" else ValueError):
                self.prefill(bad=bad)

    def test_normal_path_never_reads_back_kv_and_reuses_bindings(self):
        model = self.prepared()
        with patch.object(layer.smol, "_session") as create:
            impl = layer.DirectML(model, self.matrices, 3, None)
        graph = onnx.ModelProto.FromString(create.call_args.args[0]).graph
        self.assertEqual([p.name for p in graph.output], ["hidden", *layer._PRESENT])
        self.assertEqual(len(model.graph.output), 20)
        self.assertIsNone(create.call_args.args[2])
        binding = create.return_value.io_binding.return_value
        final = np.arange(576, dtype="f4").reshape(1, 1, 576)
        binding.get_outputs.return_value = [Mock(numpy=Mock(return_value=final)), Mock(), Mock()]
        x = final.reshape(-1)
        kv = np.zeros((3, 4, 64), "f4")
        with self.assertRaises(RuntimeError):
            impl.run(x)
        with patch.object(layer.ort.OrtValue, "ortvalue_from_numpy", side_effect=[object(), object()]) as upload:
            impl.reset(kv, kv.copy())
            for _ in range(2):
                np.testing.assert_array_equal(impl.run(x), x)
            self.assertEqual(upload.call_count, 2)
        binding.copy_outputs_to_cpu.assert_not_called()
        binding.bind_output.assert_called_once_with("hidden", "cpu")
        feed = dict(call.args for call in binding.bind_cpu_input.call_args_list)
        self.assertEqual(feed["position_ids"].tolist(), [[3]])
        self.assertEqual(feed["attention_mask"].tolist(), [[1, 1, 1, 1]])
        for i in range(2):
            self.assertIs(binding.bind_ortvalue_input.call_args_list[i].args[1],
                          binding.bind_ortvalue_output.call_args_list[i].args[1])
        self.assertIsNone(impl.finish())
        create.return_value.end_profiling.assert_not_called()
        with self.assertRaises(RuntimeError):
            impl.run(x)

    def test_diagnostics_and_profile_and_signed_zero_in_kv(self):
        model = self.prepared()
        stages = [np.full((1, 1, w), i, "f4") for i, w in enumerate(layer.WIDTHS)]
        kv = np.zeros((3, 4, 64), "f4")
        with (TemporaryDirectory() as tmp, patch.object(layer.smol, "_session") as create,
              patch.object(layer.ort.OrtValue, "ortvalue_from_numpy", side_effect=[object(), object()])):
            trace = Path(tmp) / "trace.json"
            trace.write_text(json.dumps(_events()), encoding="utf-8")
            create.return_value.end_profiling.return_value = str(trace)
            binding = create.return_value.io_binding.return_value
            binding.copy_outputs_to_cpu.return_value = [*stages, kv[None], kv[None]]
            impl = layer.DirectML(model, self.matrices, 3, tmp, diagnostic=True)
            impl.reset(kv, kv.copy())
            ref = impl.run(np.zeros(576, "f4"))
            self.assertTrue(impl.finish()["heavy_on_gpu"])
        np.testing.assert_array_equal(ref[0], np.repeat(np.arange(18), layer.WIDTHS))
        actual = tuple(a.copy() for a in ref)
        self.assertTrue(layer.compare(ref, actual)["same_bits"])
        actual[1][0, 0, 0] = -0.
        diff = layer.compare(ref, actual)
        self.assertFalse(diff["same_bits"])
        self.assertEqual(diff["first_drift"], "key")
        self.assertEqual(diff["kv"]["key"]["max_abs"], 0.)
        actual[0][576] += 1
        self.assertEqual(layer.compare(ref, actual)["first_drift"], "q")
        actual[0][-1] = np.nan
        with self.assertRaises(ValueError):
            layer.compare(ref, actual)

    def test_cpu_compute_and_incomplete_directml_profile_rejected(self):
        cases = [_events(), _events()[:-1], _events()[0:1] + _events()[2:]]
        cases[0][1]["args"]["provider"] = layer.smol.CPU
        for trace in cases:
            with self.assertRaises(RuntimeError):
                layer._profile(trace, 1, True)
