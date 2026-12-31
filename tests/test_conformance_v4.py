"""Portable records. Check every byte, including padding and failures."""

from importlib import import_module
from pathlib import Path
import json
import re
import subprocess
import sys
import unittest

import numpy as np

from frame_compiler import compile_frames
from frame_io import FrameProgram

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "examples/frames"
# Nazwy, które podawała dokumentacja. Przekierowują do przeniesionych modułów.
RENAMED = {
    "aim_text": "aim_lang.text.editor", "aim_text_profile": "aim_lang.text.profile",
    "aim_chat": "aim_lang.chat.session", "aim_memory_candidate": "aim_lang.chat.candidate",
    "aim_facts21": "aim_lang.assistant.facts", "aim_sources19": "aim_lang.assistant.sources",
    "aim_semantic20": "aim_lang.assistant.semantic",
    "aim_wasm": "aim_lang.tools.wasm", "aim_http16": "aim_lang.tools.transport",
    "aim_cost": "aim_lang.tools.cost",
    "aim_generations_model": "aim_lang.learn.generations_model", "aim_learn17": "aim_lang.learn.project",
    "aim_generations_chat": "aim_lang.learn.generations_chat", "aim_diff13": "aim_lang.learn.diff",
}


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

    def test_documented_old_names_are_the_same_modules(self):
        for old, new in RENAMED.items():
            with self.subTest(name=old):
                self.assertIs(import_module(old), import_module(new))
        for name, command in (("aim_text", "text"), ("aim_cost", "cost")):
            with self.subTest(command=command):
                old, new = [subprocess.run([sys.executable, "-X", "utf8", *args, "--help"], cwd=ROOT,
                                           capture_output=True, timeout=60)
                            for args in (("-m", name), ("aim.py", command))]
                self.assertEqual((old.returncode, old.stderr, new.returncode), (0, b"", 0))
                self.assertTrue(old.stdout)
                self.assertEqual(old.stdout, new.stdout)

    def test_documents_do_not_run_package_files(self):
        # Moduły w aim_lang mają importy względne, więc uruchomienie pliku kończy się błędem.
        found = [path.relative_to(ROOT).as_posix() for path in [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")]
                 if re.search(r"python[\d.]*(?: -\S+)* (?:\./)?aim_lang/", path.read_text("utf8"))]
        self.assertEqual(found, [])

    def test_moved_modules_stay_in_their_folders(self):
        # Scalenie starszej gałęzi może bez konfliktu przywrócić pliki lub importy sprzed przeniesienia.
        old = (r"(?:aim_net\w*|aim_(?:matrix25|outer25"
               r"|gguf24|rules24|quant24|archive24|filters24|gguf_cli|experts25|moe25|shared25|rowdelta25|align25|subspace25"
               r"|text\w*|assets|studio|chat\w*|memory\w*|study"
               r"|assistant\w*|semantic20|refresh20|sources\w*|facts21|replace221|project\w*|dialog21\w*|binding\w*"
               r"|pack\w*|discovery"
               r"|serve16|tool16|history16|http16|actions14|csv14|table14|table_ui|wasm|cost\w*"
               r"|learn17|route17|evolve\w*|generations\w*|diff13))")
        self.assertCountEqual([path.stem for path in ROOT.glob("*.py") if re.fullmatch(old, path.stem)], RENAMED)
        files = [*ROOT.glob("*.py"), *(path for folder in ("aim_lang", "demos", "examples", "research",
                                                       "site/python", "tests", "tools")
                                       for path in (ROOT / folder).rglob("*.py"))]
        found = [path.relative_to(ROOT).as_posix() for path in files
                 if re.search(rf"(?m)^\s*(?:from\s+|import\s+(?:[^#\n]*,\s*)?){old}\b", path.read_text("utf8"))]
        # Zamrożone próby mają zapisane skróty kodu, więc zachowują dawny import.
        self.assertCountEqual(found, ["aim_reader17.py", "demos/lab17/build_windows.py",
                                      "demos/naglowki18/naglowki.py", "demos/role20/role.py",
                                      "demos/semantyka20/odbior_proba.py", "demos/uczenie17/reader.py"])
