"""Validate ctypes ports and lifetime without executing a GPU library."""

import ctypes
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.qwen4 import smol_layer_gpu as gpu


class LayerBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.dll = Mock()
        self.dll.aim_create.return_value = 81
        self.dll.aim_adapter.return_value = b"Arc"
        self.dll.aim_modes.return_value = self.dll.aim_reset.return_value = 0
        self.dll.aim_error.return_value = b"Device removed"
        self.w = [np.zeros(s, "u2" if i < 7 else "f4") for i, s in enumerate(gpu.SHAPES)]
        self.cache = np.zeros((3, 5, 64), "f4")
        self.x = np.ones(576, "f4")

    def layer(self):
        with patch.object(gpu, "_bind", return_value=self.dll):
            layer = gpu.Layer("test.dll", "test", self.w, 5)
        self.addCleanup(layer.close)
        return layer

    def test_driver_writes_one_residual_or_all_stages_followed_by_key_and_value(self):
        obj = self.layer()
        self.assertEqual(list(self.dll.aim_create.call_args.args[0]), [w.ctypes.data for w in self.w])

        def run(handle, x, pos, address, diagnostic):
            self.assertEqual((handle, x, pos), (81, self.x.ctypes.data, 4))
            n = gpu.DIAGNOSTIC + 2*self.cache.size if diagnostic else gpu.WIDTH
            data = np.arange(n, dtype="f4")
            ctypes.memmove(address, data.ctypes.data, data.nbytes)
            return 0

        self.dll.aim_run.side_effect = run
        with self.assertRaises(ValueError):
            obj.run(self.x)
        obj.modes([0, 0, 0, 1, 255])
        obj.reset(self.cache, self.cache, 4)
        np.testing.assert_array_equal(obj.run(self.x), np.arange(gpu.WIDTH))
        full, key, value = obj.run(self.x, diagnostic=True)
        self.assertEqual(full.shape, (14016,))
        self.assertEqual(key.shape, self.cache.shape)
        self.assertEqual((key.flat[0], value.flat[0]), (14016, 14016+self.cache.size))
        obj.close()
        with self.assertRaises(RuntimeError):
            obj.run(self.x)
        self.dll.aim_destroy.assert_called_once_with(81)

    def test_invalid_shapes_nonfinite_data_and_errors_fail_closed(self):
        obj = self.layer()
        with self.assertRaises(ValueError):
            obj.reset(self.cache, self.cache, 5)
        with self.assertRaises(ValueError):
            obj.modes([0, 0, 0, 1, 256])
        obj.reset(self.cache, self.cache, 4)
        with self.assertRaises(ValueError):
            obj.run(self.x[::2])
        self.dll.aim_run.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "Device removed"):
            obj.run(self.x)
        self.w[0][0, 0] = 0x7f80
        with self.assertRaises(ValueError):
            self.layer()
        self.w[0][0, 0] = 0
        self.w[-1][0, 0] = np.inf
        with self.assertRaises(ValueError):
            self.layer()
        self.dll.aim_create.assert_called_once()
