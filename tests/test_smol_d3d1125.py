"""Exercise the D3D11 ABI wrapper without a GPU or a DLL."""

import gc
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.qwen4 import smol_d3d11 as dx


class DirectHeadTests(unittest.TestCase):
    def test_device_only_handle_released_even_when_query_raises(self):
        dll = Mock()
        dll.aim_device_only.return_value = 81
        dll.aim_adapter.return_value = b"Arc"
        with (patch.object(dx, "_load", return_value=dll),
              patch("tools.qwen4.ram_windows.snapshot", side_effect=[{}, {}, OSError("counter")])):
            with self.assertRaisesRegex(OSError, "counter"):
                dx.measure_device("local.dll", "f"*64)
        dll.aim_destroy.assert_called_once_with(81)

    def test_self_test_rejects_an_intermediate_rounding(self):
        def fake(table, device, library, digest):
            def lookup(ids):
                if ids.shape[1] > 256:
                    raise ValueError("Too many rows")
                return (table[:, ids[0]].T.astype("u4") << 16).view("f4")[None, :]

            def project(x):
                self.assertEqual(x.shape, (1, 5, 576))
                # Deliberately round after multiplication, before addition.
                a = x[0, :, :1]
                b = x[0, :, 1:2]
                w = (table[1].astype("u4") << 16).view("f4")
                return (a + b * w)[None, :]
            return Mock(info=dict(device="Arc"), lookup=lookup, project=project)
        with (patch.object(dx, "measure_device", return_value={"device": "Arc"}),
              patch.object(dx, "Head", fake), patch.object(dx, "VOCAB", 256)):
            with self.assertRaisesRegex(ValueError, "multiply-add"):
                dx.self_test("local.dll", "a"*64)

    def test_dll_digest_before_execution(self):
        with TemporaryDirectory() as tmp, patch.object(dx.c, "CDLL") as loader:
            path = Path(tmp) / "wrong.dll"
            path.write_bytes(b"synthetic")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                dx._load(path, "f"*64)
            loader.assert_not_called()

    def test_two_ports_share_a_handle_and_only_successful_calls_count(self):
        dll = Mock()
        dll.aim_create.return_value = 57
        dll.aim_adapter.return_value = b"GPU 0"
        dll.aim_project.return_value = 0
        dll.aim_lookup.side_effect = [0, 1]
        dll.aim_error.return_value = b"Failed lookup"
        with patch.object(dx, "_load", return_value=dll), patch.object(dx, "VOCAB", 4):
            table = np.zeros((576, 4), dtype=np.uint16)
            head = dx.Head(table, 0, "test.dll", "f"*64)
            self.assertEqual(head.info["device"], "GPU 0")
            ids = np.array([[1, 3]], dtype="i8")
            self.assertEqual(head.lookup(ids).shape, (1, 2, 576))
            self.assertEqual(head.project(np.zeros((1, 2, 576), "f4")).shape, (1, 2, 4))
            for fn in (dll.aim_lookup, dll.aim_project):
                self.assertEqual(fn.call_args.args[::2], (57, 2))
            with self.assertRaisesRegex(RuntimeError, "Failed lookup"):
                head.lookup(ids)
            self.assertEqual(head.calls, dict(lookup=1, project=1))
            del head
            gc.collect()
            dll.aim_destroy.assert_called_once_with(57)

    def test_invalid_layout_or_device_cannot_open_driver(self):
        with patch.object(dx, "_load") as loader:
            for device in (0, 1):
                with self.assertRaises(ValueError):
                    dx.Head(np.empty((1, 1), dtype=np.uint16), device, None, None)
            loader.assert_not_called()
