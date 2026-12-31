"""Portable records. Check every byte, including padding and failures."""

from importlib import import_module
from pathlib import Path
import json
import re
import subprocess
import sys
import unittest

import numpy as np

from aim_lang.frames.compiler import compile_frames
from aim_lang.frames.program import FrameProgram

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
        names = json.loads(re.search(r"(?m)^py-modules = (.+)$", text)[1])
        self.assertEqual(names, ["aim"])
        self.assertCountEqual(MODULES, ("LICENSE", "aim.py"))
        self.assertIn('aim = "aim:main"', text)
        # Folder pominięty w packages trafiłby do aim.pyz, ale nie do instalacji.
        packages = json.loads(re.search(r"(?m)^packages = (.+)$", text)[1])
        folders = {path.parent.relative_to(ROOT).as_posix().replace("/", ".")
                   for path in (ROOT / "aim_lang").rglob("*.py")}
        self.assertCountEqual([name for name in packages if name.split(".")[0] == "aim_lang"], folders)

    def test_documents_do_not_run_package_files(self):
        # Moduły w aim_lang mają importy względne, więc uruchomienie pliku kończy się błędem.
        found = [path.relative_to(ROOT).as_posix() for path in [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")]
                 if re.search(r"python[\d.]*(?: -\S+)* (?:\./)?aim_lang/", path.read_text("utf8"))]
        self.assertEqual(found, [])

    def test_modules_stay_in_folders(self):
        # Scalenie starszej gałęzi może bez konfliktu przywrócić pliki lub importy sprzed przeniesienia.
        self.assertEqual([path.name for path in ROOT.glob("*.py")], ["aim.py"])
        table = (ROOT / "docs/nazwy-modulow.md").read_text("utf8")
        names = dict(re.findall(r"(?m)^\| `(\w+)` \| `([\w.]+)` \|$", table))
        self.assertEqual(len(names), 143)
        for new in names.values():
            self.assertTrue((ROOT / (new.replace(".", "/") + ".py")).is_file(), new)
        alt = "|".join(names)
        old = re.compile(rf"(?m)(?:^\s*|; ?)(?:from\s+|import\s+(?:[^#\n]*,\s*)?)(?:{alt})\b"
                         rf"|(?:find_spec|import_module|run_module|patch)\(\s*[\"'](?:{alt})[.\"']")
        files = [ROOT / "aim.py", *(path for folder in ("aim_lang", "demos", "examples", "research",
                                                        "site/python", "tests", "tools")
                                    for path in (ROOT / folder).rglob("*.py"))]
        found = [path.relative_to(ROOT).as_posix() for path in files if old.search(path.read_text("utf8"))]
        # Ten pomiar otwiera też starsze wersje AIM, w których moduł ma dawną nazwę.
        self.assertEqual(found, ["examples/decisions/axes_bench.py"])
