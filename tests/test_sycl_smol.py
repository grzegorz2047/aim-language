"""CLI contract without GPU, ORT, model files or a real tokenizer."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.qwen4 import sycl_original, sycl_prepare, sycl_smol as cli


class Tokenizer:
    @staticmethod
    def from_str(_):
        return Tokenizer()

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=[5] * len(text))

    def decode(self, tokens, *, skip_special_tokens):
        assert skip_special_tokens
        return ",".join(map(str, tokens))


class Driver:
    device = "test GPU"
    dll_sha256 = "f" * 64

    def __init__(self, dll, runtime_dir, weights, *, unverified):
        self.verified = not unverified
        self.calls = []
        self.bad_probe = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def run(self, ids, steps):
        self.calls.append((len(ids), steps))
        for width, ref in cli.PROBES.items():
            if ids == ref["ids"]:
                if self.bad_probe == width:
                    return dict(tokens=ref["tokens"], logits=["0" * 64] * 3)
                return dict(tokens=ref["tokens"], logits=ref["logits"])
        return dict(tokens=([99, 2, 77] + [10] * steps)[:steps], logits=["f" * 64] * steps)


class CliTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "żółć test"
        self.directory.mkdir()
        self.report = self.directory / "raport.json"
        self.engine = Driver(None, None, None, unverified=False)
        self.sycl = SimpleNamespace(Engine=lambda *a, **k: self.engine, batch=lambda n: 8 if n <= 32 else 16)
        self.enter_patch(patch.dict(sys.modules, {"tokenizers": SimpleNamespace(Tokenizer=Tokenizer)}))
        self.enter_patch(patch("tools.qwen4.sycl_engine", self.sycl, create=True))
        self.enter_patch(patch.object(sycl_prepare, "read_tokenizer", return_value=b"{}"))
        self.args = ["generate", "--dll", "smol.dll", "--runtime-dir", "bin",
                     "--weights", str(self.directory), "--report", str(self.report)]

    def enter_patch(self, ctx):
        value = ctx.start()
        self.addCleanup(ctx.stop)
        return value

    def invoke(self, *args):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli.main([*self.args, *args])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_two_widths_once_before_any_completion_and_eos(self):
        status, out, err = self.invoke("--prompt", "a" * 33, "--prompt", "b", "--prompt", "c")
        self.assertEqual((status, out), (0, "99\n99\n99\n"))
        self.assertIn("SYCL", err)
        self.assertEqual(self.engine.calls, [(32, 3), (200, 3), (33, 32), (1, 32), (1, 32)])
        data = self.report.read_text(encoding="utf8")
        self.assertNotIn("żółć", data)
        self.assertNotIn(str(self.directory), data)
        self.assertEqual(json.loads(data)["completions"][0]["tokens"][:3], [99, 2, 77])
        self.assertFalse(json.loads(data)["verified_against_original"])
        self.assertEqual(self.invoke("--prompt", "a")[0], 2)
        self.assertEqual(self.report.read_text(encoding="utf8"), data)

    def test_each_failed_probe_blocks_every_answer(self):
        for width in (8, 16):
            self.engine.calls.clear()
            self.engine.bad_probe = width
            code, out, err = self.invoke("--prompt", "a", "--prompt", "a" * 33)
            self.assertEqual((code, out, self.report.exists()), (2, "", False))
            self.assertTrue(all(steps == 3 for _, steps in self.engine.calls))
            self.assertIn("ONNX", err)

    def test_one_token_at_capacity_and_unverified_annotation(self):
        self.engine.verified = False
        code, out, err = self.invoke("--prompt", "a"*256, "--steps", "1", "--unverified-build")
        self.assertEqual((code, out), (0, "99\n"))
        self.assertEqual(self.engine.calls, [(200, 3), (256, 1)])
        self.assertIn("unverified-build", err)
        report = json.loads(self.report.read_bytes())
        self.assertFalse(report["build_verified"])
        self.assertEqual(report["build_status"], "unverified-build")

    def test_only_explicit_flag_forwards_unverified_true(self):
        with patch.object(self.sycl, "Engine", return_value=self.engine) as create:
            for args, expected in (([], False), (["--unverified-build"], True)):
                self.assertEqual(self.invoke("--prompt", "x", *args)[0], 0)
                create.assert_called_once_with(Path("smol.dll"), Path("bin"), self.directory,
                                               unverified=expected)
                self.assertIs(create.call_args.kwargs["unverified"], expected)
                self.report.unlink()
                create.reset_mock()
            with self.assertRaises(SystemExit):
                self.invoke("--prompt", "x", "--unverified")
            create.assert_not_called()

    def test_no_model_open_for_invalid_inputs(self):
        with patch.object(self.sycl, "Engine") as create:
            for n, steps in [(1, 0), (1, 65), (0, 1), (257, 1), (256, 2), (194, 64)]:
                self.assertEqual(self.invoke("--prompt", "x", "--prompt", "x"*n, "--steps", str(steps))[:2], (2, ""))
            self.assertEqual(self.invoke("--prompt", "  ")[:2], (2, ""))
            self.assertEqual(self.invoke("--prompt", "x", "--check-original")[:2], (2, ""))
            self.assertEqual(self.invoke("--prompt", "x", "--model", "model.onnx")[:2], (2, ""))
            create.assert_not_called()
        self.assertEqual(len(cli.inputs(Tokenizer(), ["a"*193], 64)[0]), 193)

    def test_device_refusal_provides_onnx_command(self):
        with patch.object(self.sycl, "Engine", side_effect=ValueError("driver")):
            code, out, err = self.invoke("--prompt", "hello")
        self.assertEqual((code, out, self.report.exists()), (2, "", False))
        self.assertIn("generate_smol.py --model", err)

    def test_external_comparison_requires_exact_ids_tokens_and_logits(self):
        expected = dict(prompt_ids=[5], tokens=[99], logits_sha256=["f"*64])
        args = ["--prompt", "x", "--steps", "1", "--check-original", "--model", "model.onnx"]
        with patch.object(subprocess, "run") as worker:
            for key in expected:
                worker.return_value = SimpleNamespace(returncode=0, stdout=json.dumps([{**expected, key: []}]))
                self.assertEqual(self.invoke(*args)[:2], (2, ""))
                self.assertFalse(self.report.exists())
            def success(cmd, *, stdin, **kwargs):
                self.assertEqual(json.load(stdin), {"prompts": ["x"], "steps": 1})
                return SimpleNamespace(returncode=0, stdout=json.dumps([expected]))

            worker.side_effect = success
            self.assertEqual(self.invoke(*args)[:2], (0, "99\n"))
            self.assertTrue(json.loads(self.report.read_bytes())["verified_against_original"])
            self.assertIn("sycl_original.py", str(worker.call_args.args[0]))

    def test_worker_failure_and_timeout_suppress_all_answers(self):
        args = ["--prompt", "x", "--prompt", "y", "--check-original", "--model", "model.onnx"]
        with patch.object(subprocess, "run") as worker:
            worker.return_value = SimpleNamespace(returncode=7, stdout=b"[]", stderr=b"worker error")
            code, out, err = self.invoke(*args)
            self.assertEqual((code, out, self.report.exists()), (2, "", False))
            self.assertIn("worker error", err)
            worker.side_effect = subprocess.TimeoutExpired("sycl_original.py", 120)
            code, out, err = self.invoke(*args)
            self.assertEqual((code, out, self.report.exists()), (2, "", False))
            self.assertIn("120 s", err)
            self.assertEqual(worker.call_count, 2)
            for call in worker.call_args_list:
                self.assertEqual(call.kwargs["timeout"], 120)
                self.assertTrue(call.kwargs["stdin"].closed)

    def test_windows_venv_bypasses_redirector(self):
        with (patch.object(sys, "platform", "win32"),
              patch.object(sys, "executable", "venv/python.exe"),
              patch.object(sys, "_base_executable", "base/python.exe", create=True)):
            exe, env = cli._worker_python()
            self.assertEqual(exe, "base/python.exe")
            self.assertEqual(env["__PYVENV_LAUNCHER__"], "venv/python.exe")

    def test_reference_hashes_last_prefill_row_only(self):
        import numpy as np
        from hashlib import sha256
        from unittest.mock import Mock
        io = Mock()
        x = np.zeros((1, 2, 49152), "<f4")
        x[0, 1, 77] = 3
        io.step.return_value = x
        row = sycl_original.original(io, [1, 2], 1)
        self.assertEqual(row["logits_sha256"], [sha256(x[0, 1]).hexdigest()])
        self.assertNotEqual(row["logits_sha256"], [sha256(x).hexdigest()])
        self.assertEqual(row["tokens"], [77])

    def test_program_imports_without_ort(self):
        code = ("import sys; sys.modules['onnxruntime'] = None; "
                "from tools.qwen4 import sycl_smol, sycl_engine, sycl_prepare, sycl_build; "
                "assert sycl_smol.parser().parse_args(['prepare', '--model', 'a', '--tokenizer', "
                "'b', '--weights','c']).command == 'prepare'")
        subprocess.run([sys.executable, "-B", "-c", code], check=True, cwd=Path(__file__).resolve().parents[1])
