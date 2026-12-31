"""Arithmetic only. Even the Windows counters are simulated here."""
from collections import Counter
import contextlib
from dataclasses import replace
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.qwen4 import qwen32_budget as q


class ProfileTests(unittest.TestCase):
    def test_inventory_and_gguf_axis_order(self):
        items = list(q.tensors())
        named = {t.name: t for t in items}
        self.assertEqual(len(items), 771)
        self.assertEqual(len(named), 771)
        self.assertEqual(Counter(t.kind for t in items),
                         dict(F32=321, IQ1_M=312, IQ2_XXS=64, Q4_K=64, Q2_K=9, Q5_K=1))
        self.assertEqual(sum(t.size for t in items), 7_926_181_888)
        self.assertEqual(named["token_embd.weight"].size, 255_467_520)
        self.assertEqual(named["output.weight"].size, 535_265_280)
        self.assertEqual(named["blk.7.ffn_down.weight"].kind, "Q2_K")
        self.assertEqual(named["blk.8.ffn_down.weight"].kind, "IQ1_M")
        self.assertEqual(named["blk.8.ffn_down.weight"].shape, (27648, 5120))
        self.assertEqual(named["blk.0.ffn_gate.weight"].shape, (5120, 27648))
        self.assertEqual(named["blk.0.attn_v.weight"].shape, (5120, 1024))
        with self.assertRaises(ValueError):
            _ = q.Tensor("misaligned", "IQ1_M", (128, 2)).size

    def test_shared_memory_counted_once(self):
        for layers, device in [(32, 4_074_622_976), (48, 5_844_291_584),
                               (56, 6_729_125_888), (64, 7_737_823_232)]:
            p = q.placement(layers)
            self.assertEqual(p["gpu_bytes"], device)
            self.assertEqual(p["cpu_bytes"] + p["gpu_bytes"], 7_999_270_304)
            self.assertEqual(p["combined_bytes"], q.GGUF + (64 << 20))
            self.assertEqual(p["kv_per_layer"], 1 << 20)
            self.assertEqual(p["gpu_kv"], layers << 20)
            self.assertEqual(p["cpu_kv"], (64 - layers) << 20)
        self.assertEqual(q.placement(64, 4096)["combined_bytes"], q.GGUF + (1 << 30))

    def test_suffix_and_output_are_independent(self):
        p = q.placement(56, head="cpu", details=True)
        owner = {t["name"]: t["owner"] for t in p["tensors"]}
        offset = 5_979_552
        self.assertEqual(p["tensors"][0]["name"], "output.weight")
        for tensor in p["tensors"]:
            self.assertEqual(tensor["offset"], offset)
            self.assertEqual(offset % 32, 0)
            offset += tensor["bytes"]
        self.assertEqual(offset, q.GGUF)
        self.assertEqual((p["cpu_range"], p["gpu_range"]), ("0..7", "8..63"))
        self.assertIsNone(q.placement(0)["gpu_range"])
        self.assertIsNone(q.placement(64)["cpu_range"])
        self.assertEqual(owner["blk.7.attn_q.bias"], "cpu")
        self.assertEqual(owner["blk.8.attn_q.bias"], "gpu")
        for key in ("output_norm.weight", "output.weight", "token_embd.weight"):
            self.assertEqual(owner[key], "cpu")
        self.assertEqual(p["largest_gpu_weight"], 30_965_760)
        self.assertEqual(q.placement(0)["gpu_bytes"], 535_265_280 + 5120 * 4)
        self.assertEqual(q.placement(0, head="cpu")["gpu_bytes"], 0)

    def test_bad_inputs(self):
        for n in (-1, 65, True, 2.5):
            with self.assertRaises(ValueError):
                q.placement(n)
        for args in ((32, 0), (32, -1), (32, 32769), (32, 256, "auto")):
            with self.assertRaises(ValueError):
                q.placement(*args)
        for ubatch in (0, 257, False):
            with self.assertRaises(ValueError):
                q.placement(64, ubatch=ubatch)
        for value in (False, 1.5, -1):
            with self.assertRaises(ValueError):
                q.Limits(ram_available=value)


class ConstraintsTests(unittest.TestCase):
    # Every active constraint is exactly at its limit for 32 layers.
    exact = q.Limits(ram_available=10 << 30, commit_available=9 << 30,
                     commit_required=9 << 30, host_extra=128 << 20, staging=16 << 20, gpu_extra=256 << 20,
                     wddm_budget=4_074_622_976 + (512 << 20), wddm_usage=256 << 20,
                     max_allocation=1 << 30, largest_allocation=1 << 30)

    def check(self, **changes):
        return q.placement(32, limits=replace(self.exact, **changes), ubatch=16)

    def test_each_counter_is_required(self):
        self.assertEqual(self.check()["decision"], "fits_estimate")
        self.assertEqual(q.placement(32, limits=self.exact)["missing"], ["ubatch"])
        for key in vars(self.exact):
            p = self.check(**{key: None})
            self.assertEqual(p["decision"], "unknown", key)
            self.assertIn(key, p["missing"])
        self.assertEqual(q.placement(64)["decision"], "unknown")

    def test_boundaries_and_grouped_allocations(self):
        for key, reason in (("ram_available", "physical_ram"), ("commit_available", "commit"),
                            ("wddm_budget", "wddm"), ("max_allocation", "single_allocation")):
            p = self.check(**{key: getattr(self.exact, key) - 1})
            self.assertEqual(p["decision"], "insufficient")
            self.assertEqual(p["failures"], [reason])
        self.assertEqual(self.check(wddm_usage=5 << 30)["failures"], ["wddm"])
        self.assertEqual(self.check(host_extra=1 << 30)["failures"], ["physical_ram"])
        # Even the lower bound is too large for this device.
        p = q.placement(0, limits=q.Limits(max_allocation=535_265_279))
        self.assertIn("single_allocation", p["failures"])
        self.assertEqual(p["decision"], "insufficient")
        with self.assertRaises(ValueError):
            self.check(largest_allocation=1)
        # KV cache and upload buffers are always private memory.
        for changes in (dict(commit_required=1), dict(commit_required=(64 << 20) - 1),
                        dict(commit_required=(80 << 20) - 1, staging=80 << 20)):
            with self.subTest(changes), self.assertRaisesRegex(ValueError, "commit_required"):
                self.check(**changes)
        self.assertEqual(self.check(commit_required=64 << 20)["decision"], "fits_estimate")
        with self.assertRaises(ValueError):
            self.check(largest_allocation=8 << 30)

    def test_physical_reserve_and_cpu_only(self):
        minimum = q.GGUF + (1 << 30) + q.RESERVE + (384 << 20)
        limits = q.Limits(host_extra=320 << 20, staging=64 << 20, ram_available=minimum,
                          commit_available=9 << 30, commit_required=8 << 30)
        cpu = q.placement(0, 4096, "cpu", limits, ubatch=32)
        self.assertEqual(cpu["decision"], "fits_estimate")
        self.assertEqual(cpu["min_ram_available"], minimum)
        low = replace(limits, ram_available=minimum - 1)
        self.assertEqual(q.placement(0, 4096, "cpu", low)["failures"], ["physical_ram"])


class CommandTests(unittest.TestCase):
    def test_windows_page_counters(self):
        def read(pointer, size):
            info = pointer._obj
            self.assertEqual(size, info.cb)
            info.PhysicalTotal, info.PhysicalAvailable, info.PageSize = 100, 25, 4096
            info.CommitLimit, info.CommitTotal = 140, 108
            return 1

        lib = SimpleNamespace(K32GetPerformanceInfo=read)
        with patch.object(q.sys, "platform", "win32"), patch.object(q.c, "WinDLL", create=True,
                                                                    return_value=lib) as load:
            out = StringIO()
            with contextlib.redirect_stdout(out):
                q.main(["--windows", "--gpu-layers", "32", "56"])
            load.assert_called_once_with("kernel32", use_last_error=True)
        report = json.loads(out.getvalue())
        self.assertEqual(report["inputs_bytes"]["ram_available"], 25 * 4096)
        self.assertEqual(report["inputs_bytes"]["commit_available"], 32 * 4096)
        self.assertEqual(len(report["placements"]), 2)
        self.assertEqual(report["placements"][0]["failures"], ["physical_ram"])

    def test_offline_default_and_cli_errors(self):
        with patch.object(q, "windows_snapshot", side_effect=AssertionError):
            out = StringIO()
            with contextlib.redirect_stdout(out):
                q.main([])
            report = json.loads(out.getvalue())
            self.assertIsNone(report["windows"])
            self.assertTrue(all(p["decision"] == "unknown" for p in report["placements"]))
            with contextlib.redirect_stderr(StringIO()), self.assertRaises(SystemExit) as ex:
                q.main(["--windows", "--commit-available", "0"])
            self.assertEqual(ex.exception.code, 2)
