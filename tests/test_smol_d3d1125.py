"""Exercise the D3D11 ABI wrapper without a GPU or a DLL."""

import gc
from hashlib import sha256
import os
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

    def _diagnostic(self, fault=None, prefetch=False, vocab=512):
        def fake(table, device, library, digest):
            # Tiny exact oracle. The diagnostic's products and sums fit in FP64.
            weights = (table.astype("u4") << 16).view("f4")
            self.assertTrue(np.all(weights))
            if fault == "first_tile_only":
                weights[11:] = 0
            stats = dict(combined=0, hits=0, misses=0, mismatches=0)
            pending = None

            def lookup(ids):
                nonlocal pending
                if ids.shape[1] > 256:
                    raise ValueError("Too many rows")
                hit = pending is not None and ids.size == 1 and ids.item() == pending
                stats["hits" if hit else "misses"] += 1
                pending = None
                cols = ids[0] & 1 if fault == "token_parity" else ids[0]
                result = weights[:, cols].T[None, :]
                if fault == "low_ids" and not hit:
                    result[0, cols < 255, 0] = 0
                if hit and fault == "wrong_vector":
                    result.view("u4")[0, 0, -1] ^= 1
                return result

            def project(x):
                nonlocal pending
                n = {"short": 2, "last_missing": len(weights)-1}.get(fault, len(weights))
                out = (x[..., :n].astype("f8") @ weights[:n]).astype("f4")
                if fault in ("round_even", "round_odd"):
                    parity = int(fault == "round_odd")
                    k = 5 if parity else 1
                    # Lose the low bit on just one half of each packed pair.
                    out[0, parity, parity::2] = x[0, parity, 0] + x[0, parity, k] * weights[k, parity::2]
                if prefetch and x.shape[1] == 1:
                    if fault == "wrong_argmax":
                        out[0, 0, 1] = 8
                    if fault == "half_logits":
                        out *= 0.5
                    if fault == "gap":
                        out[0, 0, 20000:20576] = 0
                    pending = int(out.argmax())
                    if fault != "bad_count":
                        stats["combined"] += 1
                return out
            return Mock(info=dict(device="Arc"), lookup=lookup, project=project, stats=stats)

        with (patch.object(dx, "measure_device", return_value={"device": "Arc"}),
              patch.object(dx, "PrefetchHead" if prefetch else "Head", fake),
              patch.object(dx, "WIDTH", 32), patch.object(dx, "VOCAB", vocab)):
            return dx.self_test("local.dll", "a"*64, prefetch=prefetch)

    def test_self_test_full_reduction_rounding_and_prefetch_controls(self):
        for prefetch in (False, True):
            result = self._diagnostic(prefetch=prefetch)
            self.assertEqual(result["residual"], 2**-30)
            self.assertEqual(result["odd_residual"], 2**-30)
            if prefetch:
                self.assertEqual(result["prefetch"], dict(combined=5, hits=5, misses=3, mismatches=0))

    def test_scattered_lookup_checks_low_and_high_ids(self):
        result = self._diagnostic(vocab=dx.VOCAB)
        self.assertEqual(result["lookup_ids"], [0, 1, 255, 256, 511, 4096, 24576, 32768])
        with self.assertRaisesRegex(ValueError, "scattered"):
            self._diagnostic("low_ids")

    def test_unchanged_argmax_cannot_hide_corrupt_combined_logits(self):
        for fault in ("half_logits", "gap"):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "prefetched logit bits"):
                self._diagnostic(fault, prefetch=True, vocab=dx.VOCAB)

    def test_diagnostic_rejects_bad_winner(self):
        with self.assertRaisesRegex(ValueError, "tie or high token"):
            self._diagnostic("wrong_argmax", prefetch=True)

    def test_diagnostic_rejects_one_bit_of_bad_embedding(self):
        with self.assertRaisesRegex(ValueError, "prefetched embedding"):
            self._diagnostic("wrong_vector", prefetch=True)

    def test_diagnostic_rejects_incorrect_counters_even_for_exact_outputs(self):
        with self.assertRaisesRegex(ValueError, "lookup count"):
            self._diagnostic("bad_count", prefetch=True)

    def test_self_test_rejects_partial_upload_and_token_aliasing(self):
        for fault in ("first_tile_only", "token_parity"):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "Lookup bits"):
                self._diagnostic(fault)

    def test_self_test_rejects_an_intermediate_rounding_or_short_reduction(self):
        for fault in ("round_even", "round_odd", "short", "last_missing"):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "multiply-add"):
                self._diagnostic(fault)

    def test_dll_digest_before_execution(self):
        with TemporaryDirectory() as tmp, patch.object(dx.c, "CDLL") as loader:
            path = Path(tmp) / "wrong.dll"
            path.write_bytes(b"synthetic")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                dx._load(path, "f"*64)
            loader.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "Windows sharing mode")
    def test_pinned_dll_blocks_writers_until_load_finishes(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pinned.dll"
            path.write_bytes(b"synthetic")
            digest = sha256(path.read_bytes()).hexdigest()

            def simulated_load(name, *, winmode):
                self.assertEqual(Path(name), path.resolve())
                with self.assertRaises(PermissionError), path.open("r+b"):
                    pass
                return 42

            with patch.object(dx.c, "CDLL", side_effect=simulated_load):
                self.assertEqual(dx.load_pinned_dll(path, digest), 42)
            with path.open("r+b"):
                pass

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
