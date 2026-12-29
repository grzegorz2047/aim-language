"""Text inference and optional verification without tokenizer, GPU or model files."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.qwen4 import aimonnx as runner


class RunnerTests(unittest.TestCase):
    def test_prompt_then_greedy_preserves_predictions_for_all_positions(self):
        seen = []

        def step(session, feed, cache, **kwargs):
            pos = len(seen)
            seen.append(int(feed["input_ids"][0, 0]))
            self.assertEqual(feed["position_ids"].item(), pos)
            self.assertEqual(feed["attention_mask"].sum(), pos+1)
            scores = np.zeros((1, 1, runner.smol.VOCAB), "f4")
            scores[0, 0, pos+8] = 1
            return scores

        with (patch.object(runner.smol, "_shared_step", step),
              patch.object(runner.smol.ort.OrtValue, "ortvalue_from_numpy")):
            result = runner.smol._generate(Mock(), 5, 5, shared_device=0, weights={}, prompt_tail=[6, 7])
        self.assertEqual(seen, [5, 6, 7, 10, 11])
        self.assertEqual(result["tokens"], [8, 9, 10, 11, 12])
        self.assertEqual(len(result["logits_sha256"]), 5)

    def invoke(self, *, verify, drift=False):
        args = SimpleNamespace(prompt="sample", steps=4, dll="head.dll", sha256="d"*64,
                               verify_onnx=Path("control.onnx") if verify else None)
        tokenizer = Mock()
        tokenizer.encode.return_value.ids = [5, 6]
        tokenizer.decode.return_value = "hello"
        data = dict(predictions=[33, 7, 8, 2, 9], logits_sha256=["a"*64]*5, placement={})
        ref = dict(data, logits_sha256=["b"*64, *data["logits_sha256"][1:]]) if drift else data
        with (patch.object(runner, "body", return_value=(b"graph", {}, object(), {"source": {}})),
              patch.object(runner, "PrefetchHead"), patch.object(runner, "pin") as pin,
              patch.object(runner, "generate", side_effect=[data, ref]) as generate):
            result = runner.completion(args, tokenizer)
        self.assertEqual(generate.call_count, 1 + int(verify))
        self.assertEqual(pin.called, verify)
        self.assertEqual(result["verified_against_onnx"], verify)
        self.assertFalse(result["optimization_accepted"])
        tokenizer.decode.assert_called_once_with([7, 8], skip_special_tokens=True)
        return result

    def test_no_onnx_required_and_eos_excluded(self):
        self.assertEqual(self.invoke(verify=False)["tokens"], [7, 8])

    def test_prompt_logit_drift_blocks_equal_token_output(self):
        self.assertEqual(self.invoke(verify=True)["text"], "hello")
        with self.assertRaisesRegex(ValueError, "verification failed"):
            self.invoke(verify=True, drift=True)

    def test_reject_bad_prompt_before_opening_model(self):
        args = SimpleNamespace(prompt="", steps=64)
        tokenizer = Mock()
        with patch.object(runner, "body") as load:
            for ids in ([], [49152], [-1], [True], [5]*194):
                tokenizer.encode.return_value.ids = ids
                with self.assertRaises(ValueError):
                    runner.completion(args, tokenizer)
            load.assert_not_called()
