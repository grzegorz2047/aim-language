"""Osobny eksperyment kosztu wielokrotnych zapytań do jednej serii."""
import json
from pathlib import Path
import runpy
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
builder = runpy.run_path(str(HERE / "build_windows.py"))
from aim_lang.frames.program import FrameProgram


class Windows(unittest.TestCase):
    def test_graphs(self):
        rng = np.random.default_rng(170317)
        x = rng.integers(0, 256, (512, 98), dtype=np.uint8)
        x[:, -2:] %= 96
        x[:3] = 0
        x[0, -1] = 92
        x[1, 0] = 255
        x[2, -2:] = [92, 255]
        profile, direct = bytearray(), bytearray()
        for row in x.tolist():
            choices = []
            for i in range(93):
                group = row[i:i+4]
                score = sum(group) + 1024*group.count(255)
                profile.extend(score.to_bytes(2, "little"))
                if 255 not in group and row[-2] <= i <= row[-1]:
                    choices.append((sum(group), i))
            cost, start = min(choices) if choices else (0, 0xffffffff)
            direct.extend((128*cost+start).to_bytes(4, "little"))
        for name, width, answer in (("profile", 96, profile), ("direct", 98, direct)):
            files = builder["build"](name == "profile")
            for ext, raw in files.items():
                saved = (HERE / f"{name}.{ext}").read_bytes()
                if ext in ("aim", "json"):
                    saved = saved.replace(b"\r\n", b"\n")
                self.assertEqual(raw, saved)
            for ext in ("safetensors", "onnx"):
                engine = FrameProgram(files[ext], "."+ext)
                out, length, status = engine.run(np.ascontiguousarray(x[:, :width]))
                self.assertTrue(np.all(status == 0))
                self.assertTrue(np.all(length == len(answer)//len(x)))
                self.assertEqual(out.tobytes(), answer)

    def test_report(self):
        report = json.loads((HERE / "results.json").read_text("utf8"))
        self.assertEqual(report["edge"], 262144)
        self.assertEqual([x["q"] for x in report["cases"]], [1, 4, 16, 64, 256, 1024])
        for case in report["cases"]:
            self.assertEqual(len(case["stats"]), 9)
            for key, stat in case["stats"].items():
                values = sorted(case["samples"][key])
                self.assertEqual(len(values), 15)
                self.assertEqual(stat["median"], values[7])
                self.assertEqual(stat["p95"], values[-1])
