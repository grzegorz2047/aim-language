"""CLI boundaries for the optional D3D11 session image and prefetch."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.qwen4 import probe_smol_context as context, probe_smol_ram as ram


class DirectOptionsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "probe.json"
        self.common = ["--output", str(self.output)]
        self.gpu = ["d3d11-head", "--dll", "local.dll", "--sha256", "d" * 64]
        self.image = ["--mapped", "pinned.aimmap", "--mapped-sha256", "a" * 64]

    def test_incomplete_or_conflicting_options_do_not_start_a_probe(self):
        with patch.object(ram, "probe") as run, redirect_stderr(StringIO()):
            for flags in (["native", "--prefetch"], ["native", *self.image],
                          [*self.gpu, *self.image[:2]], [*self.gpu, *self.image[2:]],
                          [*self.gpu, *self.image, "--archive", "old.aimon"]):
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    ram.main([*flags, "--model", "ref.onnx", *self.common])
            with self.assertRaises(SystemExit):
                ram.main([*self.gpu, *self.common])
            with self.assertRaises(SystemExit):
                context.main(["--model", "ref.onnx", "--bf16-head", "--prefetch", *self.common])
            run.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_optional_reference_is_verified_before_loading_a_mapped_image(self):
        with (patch.object(ram, "pin", side_effect=ValueError("Bad reference")) as pin,
              patch.object(ram.smol_direct, "body") as load, redirect_stderr(StringIO())):
            self.assertEqual(ram.main([*self.gpu, *self.image, "--model", "bad.onnx", *self.common]), 2)
            pin.assert_called_once_with(Path("bad.onnx"))
            load.assert_not_called()
        self.assertFalse(json.loads(self.output.read_text("utf8"))["complete"])

    def test_standalone_image_checks_the_digest_without_opening_a_model(self):
        with (patch.object(ram, "pin") as pin, patch.object(ram, "snapshot", return_value={}),
              patch("tools.qwen4.smol_mapped.load", side_effect=ValueError("Bad image")) as load,
              redirect_stderr(StringIO())):
            self.assertEqual(ram.main([*self.gpu, *self.image, "--prefetch", *self.common]), 2)
            pin.assert_not_called()
            load.assert_called_once_with(Path("pinned.aimmap"), "a" * 64)
        data = json.loads(self.output.read_text("utf8"))
        self.assertFalse(data["reference_file_checked"])
        self.assertFalse(data["complete"])

    def test_missing_shader_calls_cannot_be_marked_complete(self):
        def probe(args, report):
            report.update(d3d11_calls=dict(lookup=1, project=1))
        with patch.object(ram, "probe", probe), redirect_stderr(StringIO()):
            self.assertEqual(ram.main([*self.gpu, *self.image, *self.common]), 2)
        data = json.loads(self.output.read_text("utf8"))
        self.assertIn("Incomplete", data["error"]["message"])
        self.assertFalse(data["complete"])
