"""Sprawdzenie przejść detektora i indeksowania pliku bez przeglądarki."""
from pathlib import Path
import random
import runpy
import shutil
import struct
import subprocess
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
build = runpy.run_path(str(HERE / "build.py"))
from aim_lang.frames.program import FrameProgram


def cases():
    rng = random.Random(1707)
    for mode in (0, 1):
        for peak, rms in ((67, 67), (69, 67), (68, 68), (100, 100), (0, 0)):
            for minimum in (1, 5, 256, 3000):
                for active in (0, minimum - 1, minimum):
                    for gap in (0, 1, 10, 250):
                        for end in (0, 1):
                            yield peak, rms, mode, 68, minimum, 10, active, gap, end
    for _ in range(4096):
        minimum = rng.randint(1, 3000)
        yield (rng.randint(0, 100), rng.randint(0, 100), rng.randrange(2), rng.randint(4, 99),
               minimum, rng.randrange(251), rng.randrange(minimum + 1), rng.randrange(251), rng.randrange(2))


def expected(peak, rms, mode, threshold, minimum, bridge, active, gap, end):
    if not end and (rms if mode else peak) >= threshold:
        return struct.pack("<BHB", 2 if active else 1, min(minimum, active + 1), 0)
    if not active:
        return bytes(4)
    if not end and gap < bridge:
        return struct.pack("<BHB", 0, active, gap+1)
    return bytes([3 if active >= minimum else 4, 0, 0, 0])


class AudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.safe, cls.onnx, cls.wasm, cls.meta = build["models"]()
        cls.stream = b"".join(struct.pack("<BBBBHBHBB", *x) for x in cases())
        cls.answer = b"".join(expected(*x) for x in cases())

    def test_artifacts(self):
        for ext, raw in (("onnx", self.onnx), ("safetensors", self.safe), ("wasm", self.wasm)):
            self.assertEqual(raw, (HERE / ("zdarzenie." + ext)).read_bytes())
        html = build["render"](self.wasm, self.meta)
        self.assertIn(b"connect-src 'none'", html)
        self.assertIn(b"media-src blob:", html)
        if (HERE / "Nagrania.html").exists():
            self.assertEqual(html, (HERE / "Nagrania.html").read_bytes().replace(b"\r\n", b"\n"))

    def test_models(self):
        x = np.frombuffer(self.stream, np.uint8).reshape(-1, 11)
        self.assertEqual(len(x), 5056)
        for raw, ext in ((self.onnx, ".onnx"), (self.safe, ".safetensors")):
            result, length, status = FrameProgram(raw, ext).run(x)
            self.assertTrue(np.all(length == 4))
            self.assertTrue(np.all(status == 0))
            self.assertEqual(result.tobytes(), self.answer)

    @unittest.skipUnless(shutil.which("node"), "Testy Wasm wymagają Node.js")
    def test_wasm(self):
        result = subprocess.run(["node", "test_wave.mjs", str(self.meta["at"])], input=self.stream, cwd=HERE,
                                capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf8", "replace"))
        self.assertEqual(result.stdout, self.answer)
