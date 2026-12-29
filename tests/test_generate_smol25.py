"""Opt-in layout selection. No device, tokenizer files or GPU calls."""
from contextlib import nullcontext, redirect_stdout, redirect_stderr
from io import BytesIO, StringIO, TextIOWrapper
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
        self.prompt = self.enterContext(patch.object(cli.pilot, "_prompt",
                                        return_value=(b"{}", "check", list(cli.REFERENCE["prompt_ids"]))))
        self.enterContext(patch.object(cli.pilot, "_controller",
                                       return_value=dict(Name=cli.DEVICE, DriverVersion=cli.DRIVER)))
        self.enterContext(patch.object(cli.ref.smol.ort, "__version__", cli.ORT))
        self.pin = self.enterContext(patch.object(cli.ref, "pin"))
        self.open = self.enterContext(patch.object(cli, "_open", side_effect=str))
        self.predict = self.enterContext(patch.object(cli, "_predict", side_effect=self.prediction))

    @staticmethod
    def prediction(io, tokenizer, text, length, steps):
        if text == "check":
            return {k: list(v) for k, v in cli.REFERENCE.items()}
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

    def test_opt_in_uses_one_session_even_with_explicit_native_path(self):
        verify = self.layout()
        self.assertEqual(cli.main(self.base+self.saving), 0)
        verify.assert_called_once_with(self.root, cli.pilot.CANDIDATE)
        report = json.loads(self.report.read_bytes())
        self.assertTrue(report["preflight"]["same_bits"])
        self.assertEqual(report["mode"], "memory-saving")
        self.assertEqual([x.args[0] for x in self.predict.call_args_list], ["staged"]*3)
        self.open.assert_called_once_with("staged")
        self.assertIn("Pomiń --model", self.err.getvalue())
        self.pin.assert_called_once_with(self.model)
        self.assertTrue(report["original_file_checked"])
        self.assertFalse(report["verified_against_original"])
        self.assertEqual(report["layout_sha256"], cli.pilot.CANDIDATE)

    def test_bundle_alone_needs_no_original(self):
        self.layout()
        self.model.unlink()
        self.assertEqual(cli.main(self.base[2:]+self.saving), 0)
        self.assertNotIn("Pomiń --model", self.err.getvalue())
        self.pin.assert_not_called()
        self.open.assert_called_once_with("staged")
        report = json.loads(self.report.read_bytes())
        self.assertFalse(report["original_file_checked"] or report["verified_against_original"])
        self.assertEqual(report["preflight"]["profile_sha256"], cli.PROFILE_SHA256)

    def test_full_check_compares_every_completion_and_only_by_request(self):
        self.layout()
        self.assertEqual(cli.main(self.base+self.saving+["--check-original"]), 0)
        self.assertNotIn("Pomiń --model", self.err.getvalue())
        self.assertEqual([x.args[0] for x in self.predict.call_args_list], ["staged"]*3+[str(self.model)]*3)
        self.assertTrue(json.loads(self.report.read_bytes())["verified_against_original"])

    def test_late_difference_withholds_all_answers(self):
        self.layout()
        def changed(io, tokenizer, text, length, steps):
            data = self.prediction(io, tokenizer, text, length, steps)
            if io == str(self.model) and text == "second":
                data["logits_sha256"][-1] = "f"*64
            return data
        self.predict.side_effect = changed
        self.saving.append("--check-original")
        self.failed()
        self.assertEqual(self.predict.call_count, 6)

    def test_incomplete_selection_is_an_error(self):
        for args in (self.base[2:], self.base+["--check-original"], self.base[2:]+self.saving+["--check-original"]):
            self.assertEqual(cli.main(args), 2)
        self.open.assert_not_called()

    def test_wrong_probe_ids_stop_before_loading(self):
        self.prompt.return_value = (b"{}", "check", [4]*32)
        self.failed()
        self.open.assert_not_called()

    def test_utf8_redirect_can_represent_all_answers(self):
        stdout, stderr = TextIOWrapper(BytesIO(), encoding="cp1250"), TextIOWrapper(BytesIO(), encoding="cp1250")
        with (redirect_stdout(stdout), redirect_stderr(stderr), patch.object(sys, "argv", ["prog"]+self.base),
              patch.object(cli, "generate", return_value=dict(mode="original", provider="DML",
                 completions=[dict(text="ok"), dict(text="→🌍")]))):
            self.assertEqual(cli.main(), 0)
            stdout.flush()
            self.assertEqual(stdout.buffer.getvalue().decode("utf-8").splitlines(), ["ok", "→🌍"])
            self.assertEqual(stderr.encoding, "utf-8")
        stdout.close()
        stderr.close()

    def test_logit_drift_even_with_same_tokens_suppresses_output(self):
        self.layout()
        self.predict.side_effect = [dict(cli.REFERENCE, logits_sha256=["b"*64]*3)]
        self.failed()
        self.assertEqual(self.predict.call_count, 1)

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
