"""Statyczny bilans danych przed złożeniem powtórzeń w funkcje."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from aim_lang.net.syntax import Port, parse_net
from aim_lang.net.memory import memory_report


class NetMemoryTests(unittest.TestCase):
    def test_exact_duplicates_require_type_shape_and_bits_even_on_digest_collision(self):
        a = np.array([[0, 1], [2, 3]], dtype=np.float32)
        b = a.copy()
        b[0, 0] = -0.0
        arrays = {
            "a": a, "b": b, "flat": a.reshape(-1), "bits": a.view(np.uint32),
            "again": a.T.copy().T, "other": b.copy(), "last": a.copy(),
        }
        net = parse_net("opset 17 ir 8 net test(x: [f32]) -> [f32] { return x }")
        for force_collision in (False, True):
            with self.subTest(collision=force_collision):
                if force_collision:
                    with patch("aim_lang.net.memory.sha256"):
                        report = memory_report(net, arrays, {})
                else:
                    report = memory_report(net, arrays, {})
                self.assertEqual(report["weights_bytes"], 7 * 16)
                self.assertEqual(report["unique_weights_bytes"], 4 * 16)
                self.assertEqual(report["duplicate_weights_bytes"], 3 * 16)
                self.assertEqual(report["duplicate_groups"], [
                    {"members": ["a", "again", "last"], "bytes_each": 16},
                    {"members": ["b", "other"], "bytes_each": 16},
                ])
                self.assertEqual(json.loads(json.dumps(report)), report)

    def test_shared_activation_is_released_once_and_constant_is_already_in_weights(self):
        net = parse_net(f"""
            opset 17 ir 8
            weights "w.safetensors" sha256 "{'0' * 64}"
            weight w: [f32; 4]
            net test(x: [f32; 4]) -> [f64; 4] {{
                let c = constant(w)
                let a = x + c
                let b = x * x
                let z = a + b
                let y = f64(z)
                return y
            }}
        """)
        ports = {name: Port(name, "f32", (4,)) for name in ("w", "x", "c", "a", "b", "z")}
        ports["y"] = net.outputs[0]
        report = memory_report(net, {"w": np.ones(4, np.float32)}, ports)
        self.assertEqual(report, {
            "kind": "static_tensor_bytes", "peak_step_scope": "expanded", "separate_outputs": True,
            "weights_bytes": 16, "unique_weights_bytes": 16,
            "duplicate_weights_bytes": 0, "duplicate_groups": [],
            "activation_bytes": 96, "peak_live_activation_bytes": 48, "peak_step": 3,
            "peak_with_input_bytes": 64, "peak_with_input_step": 4,
        })

    def test_retained_input_outlives_first_step(self):
        net = parse_net(f"""
            opset 17 ir 8
            weights "w.safetensors" sha256 "{'0' * 64}"
            weight w: [f32; 50, 1]
            net test(x: [f32; 40, 262144]) -> [f32; 50, 262144] {{
                let avg = reducemean(x, axes=[0], keepdims=1)
                let y = w @ avg
                return y
            }}
        """)
        ports = {"avg": Port("avg", "f32", (1, 262144)), "y": net.outputs[0]}
        report = memory_report(net, {"w": np.ones((50, 1), np.float32)}, ports)
        mib = 1024 ** 2
        self.assertEqual(report["peak_live_activation_bytes"], 51 * mib)
        self.assertEqual(report["peak_step"], 2)
        self.assertEqual(report["peak_with_input_bytes"], 91 * mib)
        self.assertEqual(report["peak_with_input_step"], 2)

    def test_unused_input_is_releasable_at_step_zero(self):
        net = parse_net(f"""
            opset 17 ir 8
            weights "w.safetensors" sha256 "{'0' * 64}"
            weight w: [f32; 3]
            net test(x: [f32; 4]) -> [f32; 3] {{
                let y = relu(w)
                return y
            }}
        """)
        report = memory_report(net, {"w": np.ones(3, np.float32)}, {"y": net.outputs[0]})
        self.assertEqual(report["peak_live_activation_bytes"], 16)
        self.assertEqual(report["peak_step"], 0)
        self.assertEqual(report["peak_with_input_bytes"], 28)
        self.assertEqual(report["peak_with_input_step"], 1)

    def test_pin_output_and_release_dead_result_immediately_after_production(self):
        net = parse_net("""
            opset 17 ir 8
            net test(x: [f32; 2]) -> [bool; 2] {
                let chosen = bool(x)
                let first = f64(x)
                let second = f64(x)
                return chosen
            }
        """)
        ports = {name: Port(name, "f64", (2,)) for name in ("first", "second")}
        ports["chosen"] = net.outputs[0]
        report = memory_report(net, {}, ports)
        self.assertEqual(report["activation_bytes"], 42)
        self.assertEqual(report["peak_live_activation_bytes"], 26)
        self.assertEqual(report["peak_step"], 2)
        self.assertEqual(report["peak_with_input_bytes"], 26)
        self.assertEqual(report["peak_with_input_step"], 2)

    def test_scalar_input_and_no_activation_after_constant(self):
        net = parse_net(f"""
            opset 17 ir 8
            weights "w.safetensors" sha256 "{'0' * 64}"
            weight w: [f64]
            net test(x: [u8]) -> [f64] {{
                let c = constant(w)
                return c
            }}
        """)
        report = memory_report(net, {"w": np.array(0.5)}, {"c": net.outputs[0]})
        self.assertEqual(report["activation_bytes"], 1)
        self.assertEqual(report["peak_live_activation_bytes"], 1)
        self.assertEqual(report["peak_step"], 0)
        self.assertEqual(report["peak_with_input_bytes"], 1)
        self.assertEqual(report["peak_with_input_step"], 0)
        self.assertEqual(report["weights_bytes"], 8)
