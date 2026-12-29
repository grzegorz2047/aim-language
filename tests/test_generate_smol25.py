"""Opt-in layout selection. No device, tokenizer files or GPU calls."""
from contextlib import nullcontext, redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from tools.qwen4 import generate_smol as cli


class TextModeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.model = self.root/"original.onnx"
        self.model.write_bytes(b"untouched")
        self.report = self.root/"report.json"
        self.base = ["--model", str(self.model), "--tokenizer", "fake", "--steps", "4",
                     "--prompt", "first", "--prompt", "second", "--report", str(self.report)]
        self.saving = ["--memory-saving", str(self.root)]
        self.out, self.err = StringIO(), StringIO()
        self.enterContext(redirect_stdout(self.out))
        self.enterContext(redirect_stderr(self.err))
        tokenizer = Mock()
        tokenizer.encode.return_value.ids = [123]
        tokenizer.decode.return_value = "ok"
        module = SimpleNamespace(Tokenizer=Mock())
        module.Tokenizer.from_str.return_value = tokenizer
        self.enterContext(patch.dict(sys.modules, tokenizers=module))
        self.enterContext(patch.object(cli.pilot, "_prompt", return_value=(b"{}", "check", [4]*32)))
        self.enterContext(patch.object(cli.pilot, "_controller",
                                       return_value=dict(Name=cli.DEVICE, DriverVersion=cli.DRIVER)))
        self.enterContext(patch.object(cli.ref.smol.ort, "__version__", cli.ORT))
        self.pin = self.enterContext(patch.object(cli.ref, "pin"))
        self.open = self.enterContext(patch.object(cli, "_open", side_effect=str))
        self.predict = self.enterContext(patch.object(cli, "_predict", side_effect=self.prediction))

    @staticmethod
    def prediction(io, tokenizer, text, length, steps):
        return dict(tokens=[1, 2]+[3]*(steps-2), prompt_ids=[4]*length, logits_sha256=["a"*64]*steps)

    def layout(self):
        return self.enterContext(patch.object(cli.external, "verified", return_value=nullcontext(
            ("staged", dict(sha256=cli.pilot.CANDIDATE)))))

    def failed(self):
        self.assertEqual(cli.main(self.base+self.saving), 2)
        self.assertEqual(self.out.getvalue(), "")
        self.assertFalse(self.report.exists())
        self.assertIn("bez --memory-saving", self.err.getvalue())
        self.assertEqual(self.model.read_bytes(), b"untouched")

    def test_default_native_only_reuses_one_session(self):
        verify = self.layout()
        with patch.object(cli, "_device", side_effect=AssertionError):
            self.assertEqual(cli.main(self.base), 0)
        verify.assert_not_called()
        self.open.assert_called_once_with(self.model)
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["mode"], "original")
        self.assertIsNone(report["preflight"])
        self.assertEqual(len(report["completions"]), 2)
        self.assertEqual(self.predict.call_count, 2)

    def test_opt_in_matches_full_check_then_serves_prompts_from_staged_session(self):
        verify = self.layout()
        self.assertEqual(cli.main(self.base+self.saving), 0)
        verify.assert_called_once_with(self.root, cli.pilot.CANDIDATE)
        report = json.loads(self.report.read_bytes())
        self.assertTrue(report["preflight"]["same_bits"])
        self.assertEqual(report["mode"], "memory-saving")
        self.assertEqual([x.args[0] for x in self.predict.call_args_list],
                         [str(self.model), "staged", "staged", "staged"])
        self.assertEqual(self.open.call_count, 2)
        self.assertEqual(report["layout_sha256"], cli.pilot.CANDIDATE)

    def test_logit_drift_even_with_same_tokens_suppresses_output(self):
        self.layout()
        expected = self.prediction(None, None, "t", 32, 3)
        self.predict.side_effect = [expected, dict(expected, logits_sha256=["b"*64]*3)]
        self.failed()
        self.assertEqual(self.predict.call_count, 2)

    def test_wrong_native_model_refused(self):
        self.pin.side_effect = ValueError("wrong digest")
        self.failed()
        self.open.assert_not_called()

    def test_missing_and_corrupt_packages_refused_without_fallback(self):
        self.failed()
        for name in (cli.external._GRAPH, cli.external._DATA):
            (self.root/name).write_bytes(b"bad")
        self.failed()
        self.open.assert_not_called()

    def test_other_driver_or_ort_refused_before_loading(self):
        with patch.object(cli.ref.smol.ort, "__version__", "unknown"):
            self.failed()
        with patch.object(cli.pilot, "_controller", return_value=dict(Name=cli.DEVICE, DriverVersion="old")):
            self.failed()
        self.open.assert_not_called()

    def test_no_space_leaves_original_intact(self):
        self.layout()
        with patch.object(cli, "write_report", side_effect=OSError("disk full")):
            self.failed()
