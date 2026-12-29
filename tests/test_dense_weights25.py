"""Synthetic GGUF FFNs, with optional CPU checks on the pinned local GGML runtime."""

import ctypes
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.qwen4 import dense_weights as dense


def fixture(path, entries):
    head = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(entries), 0))
    data = bytearray()
    for name, kind, shape, raw in entries:
        name = name.encode("ascii")
        data.extend(bytes(-len(data) % 32))
        head.extend(struct.pack("<Q", len(name)) + name)
        head.extend(struct.pack("<I", len(shape)))
        head.extend(struct.pack("<" + "Q" * len(shape), *shape))
        head.extend(struct.pack("<IQ", kind, len(data)))
        data.extend(raw)
    path.write_bytes(head + bytes(-len(head) % 32) + data)


def q4_layer(layer=2):
    # 64 consecutive Q4_0 blocks. Each decodes to 16 times d then 16 times 2*d.
    raw = b"".join(struct.pack("<e", i + 1) + b"\xa9" * 16 for i in range(64))
    return [(f"blk.{layer}.ffn_{role}.weight", 2, shape, raw)
            for role, shape in (("down", (64, 32)), ("gate", (32, 64)), ("up", (32, 64)))]


def k_layer():
    header = struct.pack("<ee", 1, 0) + bytes([1]) * 12
    gate = header + b"\x22" * 128
    up = header + bytes(32) + b"\x33" * 128
    down = b"\x11" * 128 + b"\xaa" * 64 + bytes([2]) * 16 + struct.pack("<e", 2)
    return [(f"blk.10.ffn_{role}.weight", kind, (256, 256), block * 256)
            for role, kind, block in (("gate", 12, gate), ("up", 13, up), ("down", 14, down))]


class DenseWeightsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "synthetic.gguf"

    def test_numeric_layer_order_and_read_one_without_padding(self):
        entries = k_layer() + [("blk.0.ffn_gate_exps.weight", 2, (32, 64, 4), b"other")] + q4_layer()
        name, typ, shape, raw = entries[-1]
        entries[-1] = (name, typ, shape, raw + b"padding")
        fixture(self.path, entries)
        calls = []

        def q4(raw, addr, count):
            calls.append((len(raw), count))
            ctypes.memset(addr, 0, count * 4)

        lib = SimpleNamespace(dequantize_row_q4_0=q4)
        with patch.object(dense, "_library", return_value=lib) as loader:
            model = dense.DenseGGUF(str(self.path))
            self.assertEqual(model.layers, [2, 10])
            for layer in (True, 0, 3, "2", -1):
                with self.assertRaises(ValueError):
                    model.read(layer)
            loader.assert_not_called()
            for _ in range(2):
                matrices = model.read(2)
                self.assertEqual(matrices["gate"].shape, (64, 32))
                self.assertEqual(matrices["up"].shape, (64, 32))
                self.assertEqual(matrices["down"].shape, (32, 64))
                for a in matrices.values():
                    self.assertTrue(a.flags.c_contiguous)
                    self.assertEqual(a.dtype, np.float32)
            loader.assert_called_once_with()
        self.assertEqual(calls, [(64 * 18, 64 * 32)] * 6)

    def test_rejects_bad_layout_before_loading_native_code(self):
        down, gate, up = q4_layer()
        name, _, shape, raw = up
        cases = [
            [down, gate],
            [down, gate, (name, 2, shape, raw[:-1])],
            [down, gate, (name, 99, shape, raw)],
            [down, gate, (name, 2, (32, 64, 1), raw)],
            [down, gate, (name, 2, (31, 64), raw)],
            [down, gate, (name, 2, (32, 63), raw)],
            [down, gate, (name, 2, (32, 1 << 21), raw)],
            [gate, up, (down[0], 2, shape, raw)],
        ]
        with patch.object(dense, "_library") as loader:
            for i, entries in enumerate(cases):
                fixture(self.path, entries)
                with self.subTest(case=i), self.assertRaises(ValueError):
                    dense.DenseGGUF(self.path)
            loader.assert_not_called()

    def test_file_change_and_pin_failure_prevent_decode(self):
        fixture(self.path, q4_layer())
        model = dense.DenseGGUF(self.path)
        with patch.object(dense.build_engine, "verify_runtime", side_effect=ValueError("unverified")), \
                patch.object(dense.ctypes, "CDLL") as loader:
            with self.assertRaisesRegex(ValueError, "unverified"):
                model.read(2)
            loader.assert_not_called()
        self.path.write_bytes(b"truncated")
        with patch.object(dense, "_library") as loader:
            with self.assertRaisesRegex(ValueError, "changed"):
                model.read(2)
            loader.assert_not_called()

    def test_nonfinite_output_rejected(self):
        fixture(self.path, q4_layer())

        def poison(raw, addr, count):
            ctypes.memset(addr, 255, count * 4)

        lib = SimpleNamespace(dequantize_row_q4_0=Mock(side_effect=poison))
        with patch.object(dense, "_library", return_value=lib):
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                dense.DenseGGUF(self.path).read(2)
        lib.dequantize_row_q4_0.assert_called_once()

    @unittest.skipUnless(sys.platform == "win32" and (dense.build_engine.library_dir() / "ggml-base.dll").is_file(),
                         "Requires pinned local GGML library")
    def test_native_ggml_on_known_q4_and_k_blocks(self):
        fixture(self.path, q4_layer() + k_layer())
        model = dense.DenseGGUF(self.path)
        values = np.arange(1, 65, dtype=np.float32)[:, None]
        expected = np.repeat(values * np.array([[1, 2]], dtype=np.float32), 16, axis=1)
        weights = model.read(2)
        np.testing.assert_array_equal(weights["gate"], expected)
        np.testing.assert_array_equal(weights["up"], expected)
        np.testing.assert_array_equal(weights["down"], expected.reshape(32, 64))
        weights = model.read(10)
        for role, expected in (("gate", 2), ("up", 3), ("down", 4)):
            self.assertEqual(weights[role].shape, (256, 256))
            np.testing.assert_array_equal(weights[role], expected)
