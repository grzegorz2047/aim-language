"""Portable records. Check every byte, including padding and failures."""

from pathlib import Path
import json
import unittest

import numpy as np

from frame_compiler import compile_frames
from frame_io import FrameProgram

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "examples/frames"


class Conformance40(unittest.TestCase):
    def test_records(self):
        cases = json.loads((ROOT / "conformance/cases-4.0.json").read_text("utf8"))
        self.assertEqual(len({case["name"] for case in cases}), 6)
        for name in {case["source"] for case in cases}:
            src = (FRAMES / (name + ".aim")).read_text("utf8")
            for ext, raw in zip((".safetensors", ".onnx"), compile_frames(src, FRAMES), strict=True):
                program = FrameProgram(raw, ext)
                for case in cases:
                    if case["source"] == name:
                        with self.subTest(case=case["name"], ext=ext):
                            x = np.array(case["input"], np.uint8).reshape(-1, program.width)
                            outputs = program.run(x)
                            for result, key in zip(outputs, ("output", "length", "status"), strict=True):
                                self.assertEqual(result.tolist(), case[key])

    def test_installable_modules_match_zip(self):
        from tools.package_aim import MODULES
        text = (ROOT / "pyproject.toml").read_text("utf8")
        names = json.loads(text.split("py-modules = ")[1])
        self.assertCountEqual([name + ".py" for name in names], set(MODULES) - {"LICENSE"})
        self.assertIn('aim = "aim:main"', text)
