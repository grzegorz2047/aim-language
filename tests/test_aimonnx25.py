"""Text inference and optional verification without tokenizer, GPU or model files."""

from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO, TextIOWrapper
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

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
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        control = Path(tmp.name) / "control.onnx"
        control.write_bytes(b"tiny")
        args = SimpleNamespace(prompt="sample", steps=4, dll="head.dll", sha256="d"*64,
                               verify_onnx=control if verify else None)
        tokenizer = Mock()
        tokenizer.encode.return_value.ids = [50, 60]
        tokenizer.decode.side_effect = ["sample", "hello"]
        data = dict(predictions=[33, 70, 80, 2, 90], logits_sha256=["a"*64]*5, placement={})
        ref = dict(data, logits_sha256=["b"*64, *data["logits_sha256"][1:]]) if drift else data
        with (patch.object(runner, "_ONNX_BYTES", 4),
              patch.object(runner, "body", return_value=(b"graph", {}, object(), {"source": {}})),
              patch.object(runner, "PrefetchHead"), patch.object(runner, "pin") as pin,
              patch.object(runner, "generate", side_effect=[data, ref]) as generate):
            result = runner.completion(args, tokenizer)
        self.assertEqual(generate.call_count, 1 + int(verify))
        self.assertEqual(pin.call_count, 2 if verify else 0)
        self.assertEqual(result["verified_against_onnx"], verify)
        self.assertFalse(result["optimization_accepted"])
        self.assertEqual(tokenizer.decode.call_args_list, [call([50, 60], skip_special_tokens=False),
                                                          call([70, 80], skip_special_tokens=True)])
        return result

    def test_no_onnx_required_and_eos_excluded(self):
        self.assertEqual(self.invoke(verify=False)["tokens"], [70, 80])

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

    def test_control_model_exists_and_has_expected_size_before_body(self):
        tokenizer = Mock()
        tokenizer.encode.return_value.ids = [45]
        with TemporaryDirectory() as tmp, patch.object(runner, "body") as load:
            path = Path(tmp) / "control.onnx"
            args = SimpleNamespace(prompt="test", steps=1, verify_onnx=path)
            for existing in (False, True):
                if existing:
                    path.write_bytes(b"short")
                with self.assertRaisesRegex(ValueError, "--verify-onnx"):
                    runner.completion(args, tokenizer)
            load.assert_not_called()

    def test_control_characters_and_special_tokens_warn_without_changing_ids(self):
        args = SimpleNamespace(prompt="<filename>\x04\x06\x13\x14\x16\x1dX", steps=5,
                               verify_onnx=None, dll="test", sha256="a"*64)
        tokenizer = Mock()
        tokenizer.encode.return_value.ids = [6, 51]
        tokenizer.decode.side_effect = ["<filename>X", "Y"]
        data = dict(predictions=[51, 0, 52, 1, 2, 16], placement={})
        with (patch.object(runner, "body", return_value=(b"graph", {}, object(), {"source": {}})),
              patch.object(runner, "PrefetchHead"), patch.object(runner, "generate", return_value=data) as gen,
              redirect_stderr(StringIO()) as errors):
            result = runner.completion(args, tokenizer)
        self.assertFalse(result["prompt_roundtrip"])
        self.assertEqual(gen.call_args.args[3], [6, 51])
        self.assertEqual(result["prompt_special_ids"], [6])
        self.assertEqual(result["tokens"], [0, 52, 1])
        self.assertEqual(result["skipped_special_ids"], [0, 1])
        self.assertEqual(result["text"], "Y")
        tokenizer.encode.assert_called_once_with(args.prompt, add_special_tokens=False)
        tokenizer.decode.assert_called_with([0, 52, 1], skip_special_tokens=True)
        for notice in ("control characters", "[6]", "[0, 1]"):
            self.assertIn(notice, errors.getvalue())

    def test_initialization_failure_or_interrupt_preserves_error_and_cleans_profile(self):
        args = SimpleNamespace(prompt="X", steps=1, verify_onnx=None, dll="test", sha256="a"*64)
        tokenizer = Mock()
        tokenizer.encode.return_value.ids = [50]
        tokenizer.decode.return_value = "X"
        for failure in (RuntimeError("initialize_session"), KeyboardInterrupt("cancelled")):
            with (patch.object(runner, "body", return_value=(b"graph", {}, object(), {"source": {}})),
                  patch.object(runner, "PrefetchHead"),
                  patch.object(runner.smol, "_session", side_effect=failure) as start,
                  patch.object(runner.smol.gpu, "_profile_directory",
                               wraps=runner.smol.gpu._profile_directory) as profiles):
                with self.assertRaises(type(failure)) as caught:
                    runner.completion(args, tokenizer)
                self.assertIs(caught.exception, failure)
                self.assertFalse(start.call_args.args[2].parent.exists())
                profiles.assert_called_once_with()

    def _cli(self, text, *extra):
        args = ["--archive", "a.aimon", "--tokenizer", "tokenizer.json", "--dll", "head.dll",
                "--sha256", "d"*64, "--prompt", "test", *extra]
        with (patch.dict(sys.modules, {"tokenizers": Mock()}),
              patch.object(runner.smol, "_read", return_value=b"{}"),
              patch.object(runner, "completion", return_value={"text": text})):
            return runner.main(args)

    def test_redirected_cp1250_stream_receives_utf8(self):
        text = "Zażółć → ≈ � 🚲"
        raw = BytesIO()
        with TextIOWrapper(raw, encoding="cp1250", newline="") as stream, redirect_stdout(stream):
            self.assertEqual(self._cli(text), 0)
            self.assertEqual(raw.getvalue(), (text + "\n").encode("utf-8"))

    def test_stdout_failure_is_not_reported_as_inference_failure(self):
        stream = Mock()
        stream.write.side_effect = BrokenPipeError("closed")
        with TemporaryDirectory() as tmp, redirect_stdout(stream), redirect_stderr(StringIO()) as errors:
            output = Path(tmp) / "out.json"
            self.assertEqual(self._cli("test", "--output", str(output)), 2)
            self.assertEqual(json.loads(output.read_text("utf8"))["text"], "test")
            self.assertIn("cannot write stdout", errors.getvalue())
            self.assertNotIn("runner failed", errors.getvalue())
