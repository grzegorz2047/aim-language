"""Kontrola eksperymentalnych rozwinięć na krótkich sekwencjach."""

import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper
import onnxruntime as ort

from aim_lang.net.ops import lower_model


def model(op, inputs, outputs, dtype=T.FLOAT, version=18, **attrs):
    def ports(items):
        return [helper.make_tensor_value_info(name, dtype, shape)
                for name, shape in items.items() if name]

    node = helper.make_node(op, list(inputs), list(outputs), domain="com.microsoft", **attrs)
    graph = helper.make_graph([node], "test", ports(inputs), ports(outputs))
    imports = [helper.make_opsetid("", version), helper.make_opsetid("com.microsoft", 1)]
    return helper.make_model(graph, opset_imports=imports, ir_version=9)


def run(m, values, *, optimize=False):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimize
                                     else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(m.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    return session.run(None, values)


def float_io(m):
    # Interfejs NumPy ORT nie przekazuje bezpośrednio tensorów BF16.
    graph = m.graph
    for arg in graph.input:
        graph.value_info.extend([arg])
        graph.node.insert(0, helper.make_node("Cast", [arg.name + "_fp"], [arg.name],
                                              to=arg.type.tensor_type.elem_type))
        arg.name += "_fp"
        arg.type.tensor_type.elem_type = T.FLOAT
    for arg in graph.output:
        graph.value_info.extend([arg])
        graph.node.append(helper.make_node("Cast", [arg.name], [arg.name + "_fp"], to=T.FLOAT))
        arg.name += "_fp"
        arg.type.tensor_type.elem_type = T.FLOAT
    return m


def lowered(m):
    before = m.SerializeToString()
    result = lower_model(m)
    if m.SerializeToString() != before or any(n.domain for n in result.graph.node):
        raise AssertionError("Zmieniono wzorzec lub nie rozwinięto operatora.")
    onnx.checker.check_model(result, full_check=True)
    return result


def native(op):
    # Wymagania projektu dopuszczają także ORT sprzed tych operatorów.
    try:
        from onnxruntime.capi._pybind_state import get_all_opkernel_def, get_all_operator_schema
    except ImportError:
        return False
    return (any(s.name == op and s.domain == "com.microsoft" and s.since_version == 1
                and (op != "GatedRMSNorm" or "activation" in s.attributes)
                and (op != "CausalConvWithState" or "channels_last" in s.attributes)
                for s in get_all_operator_schema())
            and any(k.op_name == op and k.provider == "CPUExecutionProvider"
                    for k in get_all_opkernel_def()))


def conv(last, dilation, bias, activation="silu"):
    shape = ("b", "s", 4) if last else ("b", 4, "s")
    past = ("b", 3 * dilation, 4) if last else ("b", 4, 3 * dilation)
    args = {"x": shape, "w": (4, 1, 4), "bias" if bias else "": (4,), "past": past}
    return model("CausalConvWithState", args, {"y": shape, "present": past},
                 activation=activation, channels_last=int(last), dilation=dilation)


class Lowering(unittest.TestCase):
    def test_empty_dynamic_axes_preserve_rank_and_shape(self):
        shape = ("batch", "seq", 6)
        gated = model("GatedRMSNorm", {"x": shape, "w": (3,), "z": shape}, {"y": shape})
        branch = model("BranchwiseRMSNorm", {"x": shape, "w": (3,)}, {"y": shape},
                       num_branches=2)
        for source in (gated, branch):
            op = source.graph.node[0].op_type
            candidate = lowered(source)
            for dims in ((2, 0, 6), (0, 3, 6), (0, 0, 6)):
                with self.subTest(op=op, dims=dims):
                    feed = dict(x=np.empty(dims, np.float32), w=np.ones(3, np.float32))
                    if op == "GatedRMSNorm":
                        feed["z"] = feed["x"]
                    for optimize in (False, True):
                        y, = run(candidate, feed, optimize=optimize)
                        self.assertEqual(y.shape, dims)
                        self.assertEqual(y.dtype, np.float32)
                    if native(op):
                        self.assertEqual(run(source, feed)[0].shape, dims)

    def test_gates_cannot_broadcast_across_independent_dynamic_rows(self):
        rows = ("batch", 8)
        for gate_batch in ("other", 1, None):
            add = model("GatedAdd", {"x": rows, "y": rows, "z": (gate_batch, 1)}, {"out": rows})
            mul = model("GatedRMSNorm", {"x": rows, "w": (4,), "z": (gate_batch, 8)}, {"out": rows})
            for m in (add, mul):
                with self.subTest(op=m.graph.node[0].op_type, gate_batch=gate_batch):
                    self.assertEqual(lower_model(m), m)
        bad = model("GatedAdd", {"x": rows, "y": ("other", 8), "gate": ("batch", 1)}, {"z": rows})
        self.assertEqual(lower_model(bad), bad)
        good = model("GatedAdd", {"x": rows, "y": rows, "gate": ("batch", 1)}, {"z": rows})
        x = np.arange(24, dtype=np.float32).reshape(3, 8)
        out, = run(lowered(good), dict(x=x, y=x, gate=np.ones((3, 1), np.float32)))
        np.testing.assert_array_equal(out, x * 2)

    def test_missing_intermediate_gate_shape_prevents_lowering(self):
        shape = ("batch", "seq", 8)
        m = model("GatedRMSNorm", {"x": shape, "w": (4,), "z": shape}, {"out": shape})
        m.graph.node[0].input[2] = "gate"
        m.graph.node.insert(0, helper.make_node("Identity", ["z"], ["gate"]))
        self.assertEqual(lower_model(m), m)
        m.graph.value_info.append(helper.make_tensor_value_info("gate", T.FLOAT, shape))
        lowered(m)

    def test_gated_rms_by_group_not_entire_width(self):
        shape = (2, "s", 6)
        x = np.arange(24, dtype=np.float32).reshape(2, 2, 6) - 5
        x[0, 0, :3] = 0
        w = np.array([3, -1, 0.25], np.float32)
        z = np.linspace(-2, 3, 24, dtype=np.float32).reshape(x.shape)
        groups = x.reshape(-1, 3).astype(np.float64)
        norm = groups / np.sqrt(np.mean(groups ** 2, axis=-1, keepdims=True) + 1e-6)
        base = (norm * w).reshape(x.shape) / (1 + np.exp(-z.astype(np.float64)))
        for activation in ("sigmoid", "silu", "swish"):
            m = model("GatedRMSNorm", {"x": shape, "w": (3,), "z": shape}, {"y": shape},
                      activation=activation, epsilon=1e-6, version=13)
            y, = run(lowered(m), dict(x=x, w=w, z=z))
            expected = base if activation == "sigmoid" else base * z
            np.testing.assert_allclose(y, expected, rtol=2e-6, atol=1e-6)

    @unittest.skipUnless(native("GatedRMSNorm"), "Brak natywnego GatedRMSNorm w tym ORT")
    def test_native_rms_packed_groups_and_rounding(self):
        rng = np.random.default_rng(128)
        shape = (2, 4, 4096)
        args = {"x": shape, "w": (128,), "gate": shape}
        for dtype in (T.FLOAT, T.FLOAT16, T.BFLOAT16):
            with self.subTest(dtype=dtype):
                m = model("GatedRMSNorm", args, {"y": shape}, dtype,
                          epsilon=1e-6, activation="sigmoid")
                if dtype == T.BFLOAT16:
                    m = float_io(m)
                values = {a.name: rng.normal(size=dim).astype(
                    helper.tensor_dtype_to_np_dtype(a.type.tensor_type.elem_type))
                    for a, dim in zip(m.graph.input, args.values())}
                source, = run(m, values)
                candidate = lowered(m)
                for optimize in (False, True):
                    actual, = run(candidate, values, optimize=optimize)
                    self.assertEqual(source.tobytes(), actual.tobytes())

    @unittest.skipUnless(native("CausalConvWithState"), "Brak natywnego CausalConvWithState")
    def test_native_conv_prefill_and_decode(self):
        rng = np.random.default_rng(4)
        for last, d, bias in ((False, 1, True), (True, 3, False)):
            for activation in ("none", "silu"):
                with self.subTest(channels_last=last, activation=activation):
                    source = conv(last, d, bias, activation)
                    candidate = lowered(source)
                    args = {"w": rng.normal(size=(4, 1, 4)).astype(np.float32),
                            "past": rng.normal(size=(2, 4, 3 * d)).astype(np.float32)}
                    if bias:
                        args["bias"] = rng.normal(size=4).astype(np.float32)
                    if last:
                        args["past"] = args["past"].transpose(0, 2, 1)
                    for size in (13, 1):
                        x = rng.normal(size=(2, 4, size)).astype(np.float32)
                        args["x"] = x.transpose(0, 2, 1) if last else x
                        expected, state = run(source, args)
                        actual, new_state = run(candidate, args)
                        self.assertEqual(state.tobytes(), new_state.tobytes())
                        # Exp FP32 dostawcy może zaokrąglać inaczej niż std::exp.
                        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
                        args["past"] = new_state

    def test_conv_extended_history_channel_slice_and_capture(self):
        # Wariant CUDA z nadmiarową historią. Wzorzec liczony niezależnie.
        inputs = {"x": (2, "s", 5), "w": (3, 1, 4), "": None, "past": (2, 3, 4)}
        outputs = {"y": (2, "s", 3), "present": (2, 3, 4), "capture": (2, 7, 3)}
        m = model("CausalConvWithState", inputs, outputs, channels_last=1, state_channels_last=0,
                  input_channel_offset=1, input_channels=3, state_length=4, state_update_capacity=7)
        candidate = lowered(m)
        w = np.arange(12, dtype=np.float32).reshape(3, 1, 4)
        past = np.arange(-24, 0, dtype=np.float32).reshape(2, 3, 4)
        for size in (1, 7, 11):
            x = np.arange(10 * size, dtype=np.float32).reshape(2, size, 5)
            actual, present, capture = run(candidate, dict(x=x, w=w, past=past))
            data = np.concatenate((past, x[:, :, 1:4].transpose(0, 2, 1)), axis=2)
            out = np.empty((2, size, 3), np.float32)
            for b, t, c in np.ndindex(out.shape):
                out[b, t, c] = np.dot(w[c, 0], data[b, c, t+1:t+5])
            rows = np.zeros((2, 7, 3), np.float32)
            rows[:, :size] = x[:, :7, 1:4]
            np.testing.assert_array_equal(actual, out)
            np.testing.assert_array_equal(capture, rows)
            np.testing.assert_array_equal(present, data[:, :, -4:])
            past = present

    def test_short_chunks_and_reversed_taps(self):
        x = np.arange(2 * 4 * 13, dtype=np.float32).reshape(2, 4, 13)
        w = np.tile(np.array([1, 3, 5, 7], np.float32), (4, 1, 1))
        for last, d in ((True, 3), (False, 1)):
            m = lowered(conv(last, d, False, "none"))
            length = 3 * d
            history = np.arange(-8 * length, 0, dtype=np.float32).reshape(2, 4, length)

            def layout(a):
                return a.transpose(0, 2, 1) if last else a

            initial = layout(history)
            full, final = run(m, dict(x=layout(x), w=w, past=initial))
            state = initial
            chunks = []
            for start, end in ((0, 1), (1, 3), (3, 12), (12, 13)):
                y, state = run(m, dict(x=layout(x[:, :, start:end]), w=w, past=state))
                expected = np.concatenate((history, x[:, :, :end]), axis=2)[:, :, -length:]
                np.testing.assert_array_equal(state, layout(expected))
                chunks.append(y)
            np.testing.assert_array_equal(full, np.concatenate(chunks, axis=1 if last else 2))
            np.testing.assert_array_equal(state, final)
            flipped, other = run(m, dict(x=layout(x), w=w[:, :, ::-1], past=initial))
            self.assertFalse(np.array_equal(full, flipped))
            np.testing.assert_array_equal(final, other)
            taps = np.concatenate((history[0, 0, ::d], x[0, 0, :1]))
            self.assertEqual(full[0, 0, 0], np.dot(taps, w[0, 0]))
            self.assertEqual(flipped[0, 0, 0], np.dot(taps, w[0, 0, ::-1]))

    def test_branch_norm_packed_or_explicit_and_mixed_scale(self):
        x = np.arange(48, dtype=np.float32).reshape(2, 3, 8) - 13
        scale = np.linspace(-1, 1, 8, dtype=np.float32)
        rows = x.reshape(2, 3, 2, 4)
        baseline = rows / np.sqrt(np.mean(rows ** 2, axis=-1, keepdims=True) + 1e-6)
        for packed, dims in ((True, (8,)), (False, (2, 4)), (True, (4,))):
            shape = x.shape if packed else rows.shape
            m = model("BranchwiseRMSNorm", {"x": shape, "w": dims}, {"y": shape},
                      T.FLOAT16, num_branches=2 if packed else 0, epsilon=1e-6)
            m.graph.input[1].type.tensor_type.elem_type = T.FLOAT
            w = scale[:np.prod(dims)].reshape(dims)
            feed = {"x": x.reshape(shape).astype(np.float16), "w": w}
            actual, = run(lowered(m), feed)
            expected = (baseline * w.reshape(-1, 4)).reshape(shape)
            np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-6)
            if native("BranchwiseRMSNorm"):
                self.assertEqual(actual.tobytes(), run(m, feed)[0].tobytes())

    def test_plain_gate_is_not_sigmoid_and_product_rounds_before_add(self):
        x = np.array([[0, -0.75], [1, -3]], dtype=np.float16)
        y = np.array([[0.7, 0.1], [1.01, 1.03]], dtype=np.float16)
        gate = np.array([[0], [2.91]], dtype=np.float16)
        m = model("GatedAdd", {"x": x.shape, "y": y.shape, "gate": gate.shape},
                  {"out": x.shape}, T.FLOAT16)
        feed = dict(x=x, y=y, gate=gate)
        actual, = run(lowered(m), feed)
        expected = x + (gate * y)
        self.assertFalse(np.array_equal(expected, (x + (gate.astype(np.float32) * y)).astype(np.float16)))
        self.assertEqual(actual.tobytes(), expected.tobytes())
        if native("GatedAdd"):
            self.assertEqual(actual.tobytes(), run(m, feed)[0].tobytes())

    def test_projected_gate_has_four_bfloat_rounding_points(self):
        def bf16(a):
            # Zaokrąglanie FP32 do najbliższego BF16, remisy do parzystej.
            bits = a.astype(np.float32).view(np.uint32)
            result = (bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
            return result.view(np.float32)

        rng = np.random.default_rng(42)
        dims = {"x": (2, 4, 5), "y": (2, 4, 5), "gate": (2, 4, 3), "w": (3, 1)}
        feed = {name + "_fp": rng.normal(size=shape).astype(np.float32) for name, shape in dims.items()}
        m = model("GatedAdd", dims, {"out": dims["x"]}, T.BFLOAT16)
        actual, = run(lowered(float_io(m)), feed)
        x, y, gate, w = map(bf16, feed.values())
        p = bf16(gate @ w)
        s = bf16(1 / (1 + np.exp(-p)))
        expected = bf16(x + bf16(y * s))
        np.testing.assert_array_equal(actual, expected)
        bad = model("GatedAdd", dims, {"out": dims["x"]}, T.FLOAT16)
        self.assertEqual(lower_model(bad), bad)

    def test_scaled_silu_attribute_or_input_and_rounding(self):
        x = np.linspace(-8, 8, 63, dtype=np.float16)
        for override in (True, False):
            feed = {"x": x}
            if override:
                feed["scale"] = np.asarray(-0.175, np.float16)
            inputs = {k: v.shape for k, v in feed.items()}
            m = model("ScaledSiLU", inputs, {"y": x.shape}, T.FLOAT16, alpha=0.25)
            actual, = run(lowered(m), feed)
            z = (x.astype(np.float32) * feed.get("scale", 0.25)).astype(np.float16)
            expected = z * (1 / (1 + np.exp(-z.astype(np.float32)))).astype(np.float16)
            np.testing.assert_array_equal(actual, expected)
            if native("ScaledSiLU"):
                self.assertEqual(actual.tobytes(), run(m, feed)[0].tobytes())

    def test_limit_applies_during_expansion(self):
        m = conv(False, 1, True)
        before = m.SerializeToString()
        with patch("aim_lang.net.ops.MAX_NODES", 10), self.assertRaises(ValueError):
            lower_model(m)
        self.assertEqual(m.SerializeToString(), before)

    def test_unknown_contracts_are_preserved(self):
        m = conv(False, 1, True)
        before = m.SerializeToString()
        self.assertEqual(lower_model(m, operators=["GatedRMSNorm"]).SerializeToString(), before)
        for attr, value in (("future", 1), ("state_window", 2), ("activation", "relu"),
                            ("state_update_capacity", 7), ("state_length", 2), ("ndim", 2)):
            bad = conv(False, 1, True)
            bad.graph.node[0].attribute.append(helper.make_attribute(attr, value))
            self.assertEqual(lower_model(bad).SerializeToString(), bad.SerializeToString())
        m.graph.input[-1].type.tensor_type.shape.dim[-1].dim_value = 1
        self.assertEqual(lower_model(m).SerializeToString(), m.SerializeToString())
        for w in ((3,), ("dynamic",), (2, 2)):
            bad = model("GatedRMSNorm", {"x": (2, 8), "w": w, "z": (2, 8)}, {"y": (2, 8)})
            self.assertEqual(lower_model(bad).SerializeToString(), bad.SerializeToString())

    def test_domain_type_and_slot_mismatches(self):
        for error in ("domain", "version", "dtype", "broadcast", "overload", "attribute"):
            m = model("GatedAdd", {"x": (2, 4), "y": (2, 4), "gate": (2, 1)}, {"z": (2, 4)})
            n = m.graph.node[0]
            if error == "domain":
                n.domain = "other"
            elif error == "version":
                m.opset_import[1].version = 2
            elif error == "dtype":
                m.graph.input[1].type.tensor_type.elem_type = T.FLOAT16
            elif error == "broadcast":
                m.graph.input[2].type.tensor_type.shape.dim[0].dim_value = 1
            elif error == "overload":
                n.overload = "x"
            else:
                n.attribute.append(helper.make_attribute("mode", "other"))
            with self.subTest(error=error):
                self.assertEqual(lower_model(m), m)

    def test_external_initializer_metadata_only_and_collision(self):
        m = model("GatedRMSNorm", {"aim25_0": (1, 8), "z": (1, 8)}, {"y": (1, 8)})
        m.graph.node[0].input.insert(1, "w")
        t = m.graph.initializer.add(name="w", data_type=T.FLOAT, dims=[4], data_location=T.EXTERNAL)
        t.external_data.add(key="location", value="never-open.bin")
        result = lower_model(m)
        self.assertFalse(any(n.domain for n in result.graph.node))
        self.assertFalse(any("aim25_0" in n.output for n in result.graph.node))
        self.assertEqual(result.graph.initializer[0], t)
        self.assertEqual(lower_model(result), result)
