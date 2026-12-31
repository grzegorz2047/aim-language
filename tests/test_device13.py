"""Device selection and verified ONNX graph placement without requiring a GPU on CI."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import aim
from aim_lang.core import device

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "examples/use13/odjazd.onnx"
DATA = ["--bytes", "154", "5", "168", "5", "196", "5", "1"]
CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
DML = "DmlExecutionProvider"


def _nodes(provider, count):
    return SimpleNamespace(ep_name=provider, get_nodes=lambda: list(range(count)))


class DeviceTests(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT / "aim.py"), *args],
                              capture_output=True, timeout=60, encoding="utf-8")

    def test_cli_real_cpu_both_formats_and_listing(self):
        listed = self.invoke("devices")
        self.assertEqual(listed.returncode, 0, listed.stderr)
        self.assertIn("cpu", listed.stdout)
        self.assertIn("SafeTensors", listed.stdout)
        for suffix in (".safetensors", ".onnx"):
            result = self.invoke("run", MODEL.with_suffix(suffix), "--device", "cpu", *DATA)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "14")
            self.assertNotIn("GPU", result.stderr)

    def test_cli_no_safe_tensor_gpu_fallback(self):
        result = self.invoke("run", "--device", "gpu", MODEL.with_suffix(".safetensors"), *DATA)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("--device cpu", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_selection_rejects_missing_provider_and_wrong_extension(self):
        with patch("onnxruntime.get_available_providers", return_value=[CPU, "AzureExecutionProvider"]):
            self.assertEqual(device.available(), ["cpu"])
            for name in ("gpu", "cuda", "directml"):
                with self.assertRaisesRegex(ValueError, "Brak wykonawcy"):
                    device.select(name, MODEL)
        with patch("onnxruntime.get_available_providers", return_value=[DML, CPU, CUDA]):
            self.assertEqual(device.select("gpu", MODEL), "cuda")
            self.assertEqual(device.select("directml", MODEL.with_suffix(".ONNX")), "directml")
            self.assertEqual(device.select("cpu", MODEL.with_suffix(".safetensors")), "cpu")
            for ext in (".safetensors", ".aim", ".json"):
                for name in ("gpu", "cuda", "directml"):
                    with self.assertRaisesRegex(ValueError, r"\.onnx"):
                        device.select(name, MODEL.with_suffix(ext))
        with patch("onnxruntime.get_available_providers", return_value=[DML]):
            self.assertEqual(device.select("gpu", MODEL), "directml")
            with self.assertRaisesRegex(ValueError, "cuda"):
                device.select("cuda", MODEL)

    def bind(self, name):
        token = device.DEVICE.set(name)
        self.addCleanup(device.DEVICE.reset, token)

    def test_no_requested_gpu_runs_cpu_only_without_ep_introspection(self):
        self.bind("cpu")
        rt, options = Mock(), Mock()
        rt.InferenceSession.return_value = object()
        device.session(rt, b"example", options, disabled_optimizers=["DivMulFusion"])
        rt.InferenceSession.assert_called_once_with(b"example", options, providers=[CPU],
                                                    disabled_optimizers=["DivMulFusion"])
        options.add_session_config_entry.assert_not_called()

    def test_mixed_assignment_totals_and_backend_specific_options(self):
        for name, ep in (("cuda", CUDA), ("directml", DML)):
            with self.subTest(name=name):
                self.bind(name)
                rt, options = Mock(), Mock(enable_mem_pattern=True, execution_mode="initial")
                sess = rt.InferenceSession.return_value
                sess.get_providers.return_value = [ep, CPU]
                sess.get_provider_graph_assignment_info.return_value = [
                    _nodes(ep, 7), _nodes(CPU, 2), _nodes(ep, 4)]
                with redirect_stderr(StringIO()) as out:
                    self.assertIs(device.session(rt, b"test", options), sess)
                self.assertIn(ep, out.getvalue())
                self.assertIn("GPU 11, CPU 2", out.getvalue())
                rt.InferenceSession.assert_called_once_with(b"test", options, providers=[ep, CPU])
                options.add_session_config_entry.assert_called_with(
                    "session.record_ep_graph_assignment_info", "1")
                sess.disable_fallback.assert_called_once()
                self.assertIs(options.enable_mem_pattern, name != "directml")
                expected = rt.ExecutionMode.ORT_SEQUENTIAL if name == "directml" else "initial"
                self.assertEqual(options.execution_mode, expected)

    def test_unavailable_assignment_no_gpu_nodes_wrong_ep_and_init_failure(self):
        self.bind("cuda")
        for failure in ("config", "init", "lost", "missing-api", "empty", "wrong", "zero", "report-error"):
            with self.subTest(failure=failure):
                rt = Mock()
                sess = rt.InferenceSession.return_value
                sess.get_providers.return_value = [CPU] if failure == "lost" else [CUDA, CPU]
                opts = Mock()
                if failure == "config":
                    opts.add_session_config_entry.side_effect = RuntimeError("Unknown configuration option")
                elif failure == "init":
                    rt.InferenceSession.side_effect = RuntimeError("Driver failed")
                elif failure == "missing-api":
                    del sess.get_provider_graph_assignment_info
                elif failure == "report-error":
                    sess.get_provider_graph_assignment_info.side_effect = RuntimeError("Provider failed")
                else:
                    reports = {"empty": [], "wrong": [_nodes(DML, 1), _nodes(CPU, 2)],
                               "zero": [_nodes(CUDA, 0), _nodes(CPU, 2)]}
                    sess.get_provider_graph_assignment_info.return_value = reports.get(failure, [_nodes(CUDA, 1)])
                with redirect_stderr(StringIO()) as out:
                    with self.assertRaisesRegex(ValueError, "--device cpu"):
                        device.session(rt, b"test", opts)
                self.assertNotIn("przydzielone", out.getvalue())
                self.assertEqual(rt.InferenceSession.call_count, int(failure != "config"))

    def test_run_restores_outer_device_on_success_and_failure(self):
        self.bind("directml")
        for fail in (False, True):
            seen = []

            def execute(args):
                seen.append(device.DEVICE.get())
                if fail:
                    raise ValueError("Test failure")

            argv = ["aim", "run", str(MODEL), "--device", "gpu", *DATA]
            with (patch.object(sys, "argv", argv), patch.object(sys, "stdout", Mock()),
                  patch.object(sys, "stderr", Mock()), patch("aim.run", side_effect=execute),
                  patch("aim_lang.core.device.available", return_value=["cpu", "cuda"])):
                if fail:
                    with self.assertRaises(SystemExit) as exc:
                        aim.main()
                    self.assertEqual(exc.exception.code, 1)
                else:
                    aim.main()
            self.assertEqual(seen, ["cuda"])
            self.assertEqual(device.DEVICE.get(), "directml")
