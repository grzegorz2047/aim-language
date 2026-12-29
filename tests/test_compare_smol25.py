from copy import deepcopy
import unittest

from tools.qwen4.compare_smol import compare, MODEL, TOKENIZER, gpu


def reports():
    block = []
    for i, restored in enumerate([False, True, True, False]):
        run = dict(tokens=[1, 2], logits_sha256=["a"*64, "b"*64], step_ns=[100, 200])
        block.append(dict(restored=restored, model_sha256=MODEL, tokenizer_sha256=TOKENIZER,
                          provider=gpu.PROVIDER, complete=True, shared_kv=True, full_prefix=False,
                          placement=dict(heavy_on_gpu=True), ort="mock", device=0, settings={},
                          same_tokens=True, same_logits=True, steps=2, input_id=123,
                          prompt_ids_sha256="c"*64, tokens=[1, 2], load_verified_ns=1000+i,
                          cpu_check=dict(cpu_same_tokens=True, cpu_cached_tokens=[1, 2]),
                          profiled=run, warmup=deepcopy(run), runs=[deepcopy(run), deepcopy(run)],
                          packing=dict(exact=True, restored_sha256=MODEL, archive_sha256="d"*64)))
    return block


class ComparisonTests(unittest.TestCase):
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
