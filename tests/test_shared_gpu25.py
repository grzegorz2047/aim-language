"""Synthetic Q4_K and Q6_K groups. No GPU, DLL or model."""

from contextlib import redirect_stderr, redirect_stdout
import ctypes
from hashlib import sha256
from io import StringIO
from itertools import count
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import onnx

from aim_lang.weights.gguf import Tensor
from tools.qwen4 import probe_shared_gpu as probe


IDS = [94, 13, 30, 7, 6, 201, 49, 56]


def source(blocks=256):
    # d=scale=1 and dmin=0. Every decoded FP32 value equals its 4-bit code.
    header = struct.pack("<ee", 1., 0.) + b"\x01" * 4 + bytes(4) + b"\x01" * 4
    rows = [(header + bytes([i * 17]) * 128) * blocks for i in range(8)]
    route, tensors, digests, data = [None] * 120, {}, {}, {}
    for layer in (0, 8, 15, 39):
        for j, role in enumerate(probe.expert.ROLES):
            typ, values = 12, rows
            if layer == 39 and role == "down":
                # All codes 33, scales +1, d varies by expert.
                base = bytes([0x11]) * 128 + bytes([0xaa]) * 64 + bytes([1]) * 16
                typ, values = 14, [(base + struct.pack("<e", i+1)) * blocks for i in range(8)]
            stride = len(values[0])
            pos = layer * 3 + j
            name = f"blk.{layer}.ffn_{role}_exps.weight"
            route[pos] = name, IDS.copy(), stride
            size = 256 * stride
            shape = (256, 256, 256) if blocks == 256 else (2048, 512, 256)
            tensors[name] = Tensor(name, typ, shape, pos * size, size)
            for i, idx in enumerate(IDS):
                data[pos * size + idx * stride, stride] = values[i]
                digests[name, idx] = sha256(values[i]).hexdigest()
    return SimpleNamespace(tensors=tensors, routes=[route], digests=digests,
                           read_range=Mock(side_effect=lambda o, n: data[o, n]))


def tiny_projection(tensor, index):
    stride = tensor.size // 256
    return tensor.offset + index * stride, stride


def reference(lib, raw, part):
    return np.full(part["shape"], raw[-1] & 15, dtype=np.float32)


class Q6Tests(unittest.TestCase):
    def test_signed_scales_codes_and_negative_zero(self):
        scales = [-128, 0, 127, 3, -16, -1, 2, 1] * 2
        low, high = bytearray(128), bytearray(64)
        codes = [(13 * i + i // 16) % 64 for i in range(256)]
        for i, q in enumerate(codes):
            half, p = divmod(i, 128)
            low[64 * half + p % 64] |= (q & 15) << (4 * (p // 64))
            high[32 * half + p % 32] |= (q >> 4) << (2 * (p // 32))
        ds = (1.25, -0., -2.5, 2**-24)
        raw = b"".join(low + high + struct.pack("<16be", *scales, d) for d in ds)
        expected = np.array([[(d * scales[i // 16]) * (q - 32) for i, q in enumerate(codes)]
                             for d in ds], dtype=np.float32)
        self.assertTrue(np.any((expected == 0) & np.signbit(expected)))

        def decode(data, dest, length):
            self.assertIs(data, raw)
            self.assertEqual(length, expected.size)
            ctypes.memmove(dest, expected.ctypes.data, expected.nbytes)

        lib = SimpleNamespace(dequantize_row_q6_K=Mock(side_effect=decode))
        ref, recovered = probe._q6_pair(lib, raw, bytes(bytearray(raw)),
                                        dict(typ=14, shape=expected.shape, size=len(raw)))
        np.testing.assert_array_equal(expected.view("u4"), ref.view("u4"))
        np.testing.assert_array_equal(expected.view("u4"), recovered.view("u4"))
        self.assertNotIn(14, probe.expert.WIDTH)

    def test_invalid_inputs_never_reach_ctypes(self):
        lib = Mock()
        for shape, data in [((1, 256), bytes(209)), ((4097, 256), bytes(210)),
                            ((2, 128), bytes(210)), ((-1, 256), bytes(210)),
                            ((1, 256), bytes(208) + struct.pack("<e", float("nan")))]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                probe._q6_pair(lib, data, data, dict(typ=14, shape=shape, size=len(data)))
        lib.dequantize_row_q6_K.assert_not_called()


class SharedProbeTests(unittest.TestCase):
    def setUp(self):
        self.trace = source()
        projection = patch.object(probe, "projection", tiny_projection)
        projection.start()
        self.addCleanup(projection.stop)
        ggml = patch.object(probe.expert, "ggml_matrix", side_effect=reference)
        self.ggml = ggml.start()
        self.addCleanup(ggml.stop)

    def test_second_choice_from_correction_with_real_aim_decoder(self):
        with patch.object(probe.expert, "dequantize", wraps=probe.expert.dequantize) as aim:
            original, candidate, selected, proof = probe.weights(self.trace, 8, None, "xor")
        self.assertEqual(selected, IDS)
        self.assertEqual(self.trace.read_range.call_count, 24)
        for pos, role in enumerate(probe.expert.ROLES):
            name = f"blk.8.ffn_{role}_exps.weight"
            expected = [self.trace.digests[name, i] for i in IDS]
            self.assertEqual(proof[role]["row_sha256"], expected)
            self.assertEqual(proof[role]["sha256"], expected[1])
            group = proof[role]["group"]
            self.assertEqual((group["mode"], group["rows"], group["row_bytes"]), ("xor", 8, 256 * 144))
            self.assertEqual(group["raw_bytes"], 8 * group["row_bytes"])
            self.assertEqual(group["total_bytes"], group["header_bytes"] + group["payload_bytes"])
            self.assertIsNot(self.ggml.call_args_list[pos].args[1], aim.call_args_list[pos].args[0])
            self.assertTrue(np.all(original[role] == 1) and np.all(candidate[role] == 1))

    def test_shuffle_roundtrip_full_sized_synthetic_matrix(self):
        trace = source(blocks=4096)
        raw, restored, part = probe._group(trace, *trace.routes[0][0], "shuffle")
        self.assertEqual(raw, restored)
        self.assertEqual(part["group"]["mode"], "shuffle")

    def test_checks_even_unused_rows_before_dequantization(self):
        name = self.trace.routes[0][0][0]
        self.trace.digests[name, IDS[-1]] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source bytes"):
            probe.weights(self.trace, 0, None, "xor")

        decode = probe.shared.decode_group

        def corrupted(blob):
            rows = decode(blob)
            rows[-1] = rows[-1][:-1] + bytes([rows[-1][-1] ^ 1])
            return rows

        with (patch.object(probe.shared, "decode_group", corrupted),
              self.assertRaisesRegex(ValueError, "restored bytes")):
            probe.weights(source(), 0, None, "zstd")
        self.ggml.assert_not_called()

    def test_different_router_order_and_dequantization_error(self):
        self.trace.routes[0][1][1].reverse()
        with self.assertRaisesRegex(ValueError, "router choices"):
            probe.weights(self.trace, 0, None, "xor")
        with (patch.object(probe.expert, "dequantize", return_value=np.zeros((256, 256), "f4")),
              self.assertRaisesRegex(ValueError, "decompression disagree")):
            probe.weights(source(), 0, None, "auto")

    def test_cli_mixed_layer_uses_q6_only_for_down(self):
        def decode(data, dest, length):
            self.assertEqual(length, 256 * 256)
            self.assertEqual(struct.unpack("<e", data[-2:])[0], 2.)
            out = np.full(length, 2., dtype=np.float32)
            ctypes.memmove(dest, out.ctypes.data, out.nbytes)

        lib = SimpleNamespace(dequantize_row_q6_K=Mock(side_effect=decode))
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(probe, "recorded_trace", return_value=self.trace),
              patch.object(probe.ctypes, "CDLL", return_value=lib), patch.object(probe.expert, "build_engine"),
              patch.object(probe.bound, "compare", return_value=dict(status="no_warm_regression", different=0))):
            output = Path(tmp) / "report.json"
            args = [str(Path(tmp) / "source"), "--output", str(output), "--mode", "zstd"]
            self.assertEqual(probe.main(args + ["--layers", "39", "8"]), 0)
            report = json.loads(output.read_text("utf-8"))
        lib.dequantize_row_q6_K.assert_called_once()
        self.assertEqual(self.ggml.call_count, 5)
        self.assertEqual(report["layers"], [39, 8])
        self.assertEqual([r["layer"] for r in report["runs"]], [39, 39, 8, 8])
        self.assertEqual(report["runs"][0]["proof"]["down"]["typ"], 14)

    def test_bad_layer_arguments_fail_before_loading(self):
        with patch.object(probe, "recorded_trace") as trace, redirect_stderr(StringIO()):
            for layers in (["-1"], ["40"], ["2", "2"]):
                with self.subTest(layers=layers), self.assertRaises(SystemExit):
                    probe.main(["source", "--output", "out", "--mode", "xor", "--layers", *layers])
            trace.assert_not_called()

    def test_failed_comparison_preserves_complete_runs(self):
        first = dict(status="inconclusive", different=0)
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(probe, "recorded_trace", return_value=self.trace),
              patch.object(probe, "ctypes"), patch.object(probe.expert, "build_engine"),
              patch.object(probe.sys, "stderr"), patch.object(probe.bound, "compare",
                  side_effect=[first, RuntimeError("interrupted session")])):
            output = Path(tmp) / "report.json"
            rc = probe.main([str(Path(tmp) / "source"), "--output", str(output), "--mode", "xor"])
            report = json.loads(output.read_text("utf-8"))
        self.assertEqual(rc, 2)
        self.assertFalse(report["complete"])
        self.assertEqual(len(report["runs"]), 1)
        self.assertFalse(report["optimization_accepted"])

    def test_six_cases_and_separate_preparation_even_on_inconclusive_timing(self):
        def compare(configs, samples, directory):
            for blob, _, device in configs:
                graph = onnx.ModelProto.FromString(blob).graph
                self.assertEqual(graph.input[0].type.tensor_type.shape.dim[1].dim_value, samples.shape[2])
                self.assertEqual(device, 3)
            self.assertIsNone(configs[0][1])
            self.assertEqual(set(configs[1][1]), set(probe.expert.ROLES))
            return dict(status="inconclusive", different=0)

        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(probe, "recorded_trace", return_value=self.trace),
              patch.object(probe, "ctypes"), patch.object(probe.expert, "build_engine"),
              patch.object(probe, "perf_counter_ns", side_effect=count(0, 100)),
              patch.object(probe.bound, "compare", side_effect=compare)):
            output = Path(tmp) / "report.json"
            rc = probe.main([str(Path(tmp) / "source"), "--output", str(output),
                             "--device", "3", "--mode", "auto"])
            report = json.loads(output.read_text("utf-8"))
        self.assertEqual(rc, 1)
        self.assertFalse(report["optimization_accepted"])
        self.assertEqual(self.trace.read_range.call_count, 72)
        self.assertEqual([(r["layer"], r["expert"], r["batch"]) for r in report["runs"]],
                         [(layer, IDS[1], batch) for layer in (0, 8, 15) for batch in (1, 16)])
        self.assertEqual(report["preparation"], [
            dict(layer=layer, weights_ns=100, graphs_ns=100, total_ns=200) for layer in (0, 8, 15)])
