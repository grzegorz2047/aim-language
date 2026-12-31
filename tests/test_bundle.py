import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aim_lang.core.bundle import create, inspect_bundle
from aim_lang.records.extensions import Artifact

ROOT = Path(__file__).resolve().parents[1] / "examples"


class Bundles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "Program"

    def test_77_frame_bundle(self):
        info = create(ROOT / "frames/press.aim", self.dest)
        self.assertEqual(info["kind"], "frames")
        self.assertEqual(inspect_bundle(self.dest), info)

    def test_77_batch_without_source(self):
        info = create(ROOT / "batch/palette.aim", self.dest)
        self.assertEqual(info["ports"]["inputs"][1], dict(name="shared", dtype="uint8", shape=[24]))
        copy = self.dest.with_name("Moved")
        self.dest.rename(copy)
        self.assertEqual(inspect_bundle(copy), info)
        for name in info["files"]:
            p = Artifact.open(copy / name)
            ports = p.run(np.zeros((1,6),np.uint8), np.ones(24,np.uint8))
            self.assertEqual(ports[3][0], 1)
        with self.assertRaises(ValueError):
            create(ROOT / "hello.aim", copy)

    def test_77_no_session_and_no_source(self):
        info = create(ROOT / "hello.aim", self.dest)
        self.assertEqual(info["kind"], "program")
        with patch("onnxruntime.InferenceSession", side_effect=AssertionError):
            self.assertEqual(inspect_bundle(self.dest), info)
        path = self.dest / "model.onnx"
        path.write_bytes(path.read_bytes() + b"x")
        with self.assertRaises(ValueError):
            inspect_bundle(self.dest)
        path.unlink()
        with self.assertRaises(ValueError):
            inspect_bundle(self.dest)

    def test_77_ports_and_schema(self):
        create(ROOT / "pipeline/ticket.aim", self.dest)
        path = self.dest / "manifest.json"
        original = path.read_bytes()
        for key,bad in [("dtype","uint16"), ("shape",[1,2]), ("name","bad"), ("schema","aim.bundle/2")]:
            config = json.loads(original)
            if key == "schema":
                config[key] = bad
            else:
                config["ports"]["inputs"][0][key] = bad
            path.write_text(json.dumps(config),"utf8")
            with self.assertRaises(ValueError):
                inspect_bundle(self.dest)
        config = json.loads(original)
        del config["source_sha256"]
        path.write_text(json.dumps(config),"utf8")
        with self.assertRaises(ValueError):
            inspect_bundle(self.dest)

    def test_bool_is_not_a_dimension(self):
        info = create(ROOT / "pipeline/variable.aim", self.dest)
        info["ports"]["inputs"][0]["shape"] = [True]
        (self.dest / "manifest.json").write_text(json.dumps(info),"utf8")
        with self.assertRaises(ValueError):
            inspect_bundle(self.dest)
