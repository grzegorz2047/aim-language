"""Portable records. Check every byte, including padding and failures."""

from pathlib import Path
import json
import re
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
        # Folder pominięty w packages trafiłby do aim.pyz, ale nie do instalacji.
        packages = json.loads(re.search(r"(?m)^packages = (.+)$", text)[1])
        folders = {path.parent.relative_to(ROOT).as_posix().replace("/", ".")
                   for path in (ROOT / "aim_lang").rglob("*.py")}
        self.assertCountEqual([name for name in packages if name.split(".")[0] == "aim_lang"], folders)

    def test_net_modules_stay_in_their_folder(self):
        # Scalenie starszej gałęzi może bez konfliktu przywrócić pliki lub importy sprzed przeniesienia.
        old = r"(?:aim_net\w*|aim_matrix25|aim_outer25)"
        self.assertEqual([path.name for path in ROOT.glob("*.py") if re.fullmatch(old, path.stem)], [])
        files = [*ROOT.glob("*.py"), *(path for folder in ("aim_lang", "demos", "examples", "research",
                                                       "site/python", "tests", "tools")
                                       for path in (ROOT / folder).rglob("*.py"))]
        found = [path.relative_to(ROOT).as_posix() for path in files
                 if re.search(rf"(?m)^\s*(?:from|import)\s+{old}\b", path.read_text("utf8"))]
        self.assertEqual(found, [])
