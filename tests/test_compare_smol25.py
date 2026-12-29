from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.qwen4.compare_smol import compare, main, MODEL, TOKENIZER, gpu


def reports():
    block = []
    for i, restored in enumerate([False, True, True, False]):
        run = dict(tokens=[1, 2], logits_sha256=["a"*64, "b"*64], step_ns=[100, 200])
        block.append(dict(run_id=f"00000000000040008000{i:012x}", started_ns=10000+i,
                          restored=restored, model_sha256=MODEL, tokenizer_sha256=TOKENIZER,
                          provider=gpu.PROVIDER, complete=True, shared_kv=True, full_prefix=False,
                          placement=dict(heavy_on_gpu=True, gpu_ops={"MatMul": 12}, cpu_shape={"Shape": 2}),
                          ort="mock", device=0, settings={},
                          same_tokens=True, same_logits=True, steps=2, input_id=123,
                          prompt_ids_sha256="c"*64, tokens=[1, 2], load_verified_ns=1000+i,
                          cpu_check=dict(cpu_same_tokens=True, cpu_cached_tokens=[1, 2]),
                          profiled=run, warmup=deepcopy(run), runs=[deepcopy(run), deepcopy(run)],
                          packing=dict(exact=True, restored_sha256=MODEL, archive_sha256="d"*64)))
    return block


class ComparisonTests(unittest.TestCase):
    def test_cli_rejects_malformed_placement_and_unrepresentable_timings(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"report{i}.json" for i in range(4)]
            output = Path(tmp) / "comparison.json"
            for case in ("placement", "overflow"):
                block = reports()
                if case == "placement":
                    block[1]["placement"] = None
                else:
                    block[1]["runs"][0]["step_ns"][0] = 10**400
                for path, report in zip(paths, block, strict=True):
                    path.write_text(json.dumps(report), encoding="utf-8")
                with self.subTest(case=case), redirect_stderr(StringIO()) as errors:
                    self.assertEqual(main([*map(str, paths), "--output", str(output)]), 2)
                    self.assertIn("Invalid comparison", errors.getvalue())
                    self.assertFalse(output.exists())

    def test_requires_distinct_ids_and_strictly_increasing_wall_clock_times(self):
        for key, value in (("run_id", reports()[1]["run_id"]), ("run_id", "not-an-id"),
                           ("started_ns", 10001), ("started_ns", 9999), ("started_ns", 10002.0)):
            block = reports()
            block[2][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                compare(block)
        for key in ("run_id", "started_ns"):
            block = reports()
            del block[1][key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                compare(block)

    def test_requires_same_gpu_and_cpu_shape_operators_and_counts(self):
        for key, counts in (("gpu_ops", {"MatMul": 13}), ("gpu_ops", {"Gemm": 12}),
                            ("cpu_shape", {"Shape": 3}), ("cpu_shape", {"Size": 2}),
                            ("cpu_shape", {})):
            block = reports()
            block[2]["placement"][key] = counts
            with self.subTest(key=key, counts=counts), self.assertRaisesRegex(ValueError, key):
                compare(block)
        for key in ("gpu_ops", "cpu_shape"):
            block = reports()
            for report in block:
                del report["placement"][key]
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, key):
                compare(block)

    def test_warm_runs_only_and_separate_preparation(self):
        block = reports()
        block[0]["warmup"]["step_ns"] = [900, 900]
        block[1]["runs"][0]["step_ns"] = [1000, 1000]
        result = compare(block)
        self.assertEqual(result["checked_runs"], 16)
        self.assertEqual(result["restored"]["tokens_s"], 2e9 / 300)
        self.assertEqual(result["original"]["decode_tokens_s"], 1e9 / 200)
        self.assertFalse(result["optimization_accepted"])

    def test_reject_incomparable_or_unstable_runs(self):
        block = reports()
        with self.assertRaises(ValueError):
            compare(block[1:] + block[:1])
        block[2]["warmup"]["logits_sha256"][0] = "e"*64
        with self.assertRaises(ValueError):
            compare(block)
        for key, value in [("device", 1), ("ort", "other"), ("same_logits", False),
                           ("placement", {"heavy_on_gpu": False}), ("settings", {"extra": True})]:
            block = reports()
            block[3][key] = value
            with self.assertRaises(ValueError):
                compare(block)
