"""Pracownia mozaiki. Testy bez fotografii użytkownika i bez otwierania okna."""
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import load

from aim_lang.records.source import compile_record
from examples.lab5 import art, bench, build, images
from examples.lab5.mosaic import (ALL, HERE, PROJECT_BYTES, RGB, SWATCHES, SYMBOLS, Matcher, Project,
                                  counts, preview, records, resize, sheet)
from examples.lab5.specialize import compact
from aim_lang.frames.program import FrameProgram
from aim_lang.frames.compiler import compile_frames


class MosaicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Matcher()
        cls.legacy = Matcher(compile_frames((HERE / "ascii.aim").read_text("utf-8"), HERE)[1])
        cls.photo = art.toucan()
        cls.safe = FrameProgram.open(HERE / "mosaic.safetensors")

    def test_artifacts_match_source_and_weight_builder(self):
        saved = load((HERE / "swatch.safetensors").read_bytes())
        fresh = load(build.classifier())
        self.assertEqual(saved.keys(), fresh.keys())
        for key in saved:
            np.testing.assert_array_equal(saved[key], fresh[key])
        safe, graph = compile_record((HERE / "mosaic.aim").read_text("utf-8"), HERE)
        data = records(RGB[None])
        for obj in (self.safe, FrameProgram(safe, ".safetensors"), FrameProgram(graph, ".onnx")):
            out, size, status = obj.run(data)
            np.testing.assert_array_equal(out[:, 0], np.arange(24))
            np.testing.assert_array_equal(size, 1)
            np.testing.assert_array_equal(status, 0)
        self.assertEqual(len(set(SYMBOLS)), len(SWATCHES))

    def test_all_bayer_positions_and_changing_masks(self):
        rng = np.random.default_rng(42)
        data = records(rng.integers(0, 256, (64, 64, 3), np.uint8))
        data[:, 5] = rng.integers(0, 3, len(data))
        data[:, 6:] = rng.integers(0, 2, (len(data), 24))
        data[np.arange(len(data)), 6 + np.arange(len(data)) % 24] = 1
        expected = bench.oracle(data)
        for actual in [self.model.infer(data), self.legacy.infer(data), self.safe.run(data)[0][:, 0]]:
            np.testing.assert_array_equal(actual, expected)

    def test_tie_and_single_available_color(self):
        mask = [i in (0, 8) for i in range(24)]
        mid = ((RGB[0].astype(int)+RGB[8])//2).astype(np.uint8)
        self.assertEqual(self.model.match(mid.reshape(1, 1, 3), 0, mask).item(), 0)
        only = [i == 23 for i in range(24)]
        np.testing.assert_array_equal(self.model.match(RGB[None], 2, only), 23)

    def test_bad_rows_sentinel_in_both_formats(self):
        rows = records(RGB[:3][None])
        rows[0, 6:] = 0
        rows[1, 29] = 2
        rows[2, 5] = 3
        for program in (self.safe, FrameProgram.open(HERE / "mosaic.onnx")):
            output, length, status = program.run(rows)
            np.testing.assert_array_equal(output, 255)
            np.testing.assert_array_equal(length, 1)
            np.testing.assert_array_equal(status, 0)
        for model in (self.model, self.legacy):
            with self.assertRaises(ValueError):
                model.infer(rows)

    def test_compact_network_for_fixed_palette(self):
        import onnxruntime as ort

        rgb = resize(self.photo, 40)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        for mask in (ALL, [k % 3 == 0 for k in range(24)]):
            graph = compact(*rgb.shape[:2], mask)
            session = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
            for level in range(3):
                data = records(rgb, level, mask)
                out = session.run(["output"], {"input": data})[0]
                np.testing.assert_array_equal(out.ravel(), self.model.infer(data))

    def test_colour_reduction_and_undo_after_corrections(self):
        p = Project(self.model, self.photo)
        before = p.ids.copy()
        p.correct((0, 0), 3)
        p.correct((0, 1), 4)
        p.correct((0, 1))
        self.assertEqual(p.edits, {(0, 0): 3})
        p.configure(allowed=[i != 3 for i in range(24)])
        self.assertEqual(p.edits, {})
        self.assertFalse(np.any(p.ids == 3))
        p.undo()
        self.assertEqual(p.edits, {(0, 0): 3})
        p.configure(edge=24)
        self.assertFalse(p.edits)
        p.undo()
        p.correct((0, 0))
        np.testing.assert_array_equal(p.ids, before)
        p.reduce()
        self.assertLessEqual(np.count_nonzero(counts(p.ids)), 8)
        self.assertEqual(counts(p.ids).sum(), 56*42)
        with self.assertRaises(ValueError):
            p.configure(allowed=[False]*24)
        with self.assertRaises(ValueError):
            p.correct((-1, 0), 0)

    def test_portrait_and_small_photos(self):
        for size in [(1, 1), (12, 72), (480, 640), (640, 480)]:
            pixels = np.full((*size, 3), 153, np.uint8)
            reduced = resize(pixels, 56)
            self.assertEqual(max(reduced.shape), 56)
            np.testing.assert_array_equal(reduced, 153)
        with self.assertRaises(ValueError):
            images.validate_size(9000, 9000)

    def test_project_restores_without_original(self):
        source = self.photo.transpose(1, 0, 2)
        p = Project(self.model, source, 56, 1)
        p.configure(allowed=[i != 8 for i in range(24)])
        p.correct((0, 0), 3)
        p.correct((55, 41), 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "projekt.mozaika"
            p.save(path)
            data = json.loads(path.read_text("utf-8"))
            self.assertEqual(set(data), {"format", "width", "height", "level", "rgb", "palette",
                                         "allowed", "edits"})
            self.assertEqual(len(data["rgb"]), 56 * 42 * 4)
            self.assertEqual(len(data["edits"]), 2)
            loaded = Project.load(self.model, path)
            np.testing.assert_array_equal(loaded.image, resize(source, 56))
            np.testing.assert_array_equal(loaded.ids, p.ids)
            np.testing.assert_array_equal(loaded.original, p.original)
            self.assertEqual(loaded.state(), p.state())
            self.assertEqual(loaded.history, [])
            loaded.correct((0, 0))
            self.assertEqual(loaded.ids[0, 0], loaded.original[0, 0])
            loaded.undo()
            np.testing.assert_array_equal(loaded.ids, p.ids)
            loaded.configure(level=2)
            loaded.save(path)
            self.assertEqual(Project.load(self.model, path).state(), loaded.state())
            dest = Path(tmp) / "wydruk"
            subprocess.run([sys.executable, "-X", "utf8", str(HERE / "studio.py"), str(path),
                            "--export", str(dest)], check=True, timeout=60, capture_output=True)
            self.assertEqual((dest / "mozaika.png").read_bytes(), preview(loaded.ids))

    def test_corrupt_or_oversized_project_rejected_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.mozaika"
            p = Project(self.model, self.photo, 24)
            with self.assertRaises(ValueError):
                p.save(path.with_suffix(".png"))
            p.save(path)
            doc = json.loads(path.read_text("utf-8"))
            for changes in (dict(width=161), dict(height=-1), dict(width=24.0), dict(level=True),
                            dict(format="aim.mozaika/2"), dict(path="photo.png"), dict(palette=[]),
                            dict(allowed=[0]*24), dict(allowed=[2]*24), dict(rgb=""),
                            dict(rgb="@"*len(doc["rgb"])), dict(edits=[[18, 0, 2]]),
                            dict(edits=[[0, 0, 2], [0, 0, 3]]), dict(edits=[[0, 0, -1]]),
                            dict(edits=[[0, False, 2]]), dict(edits=[[0, 0, 2]], allowed=[1]+[0]*23)):
                with self.subTest(fields=changes.keys()):
                    path.write_text(json.dumps({**doc, **changes}), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        Project.load(None, path)
            for raw in (b"", b'{"a":1,"a":2}', b'\xff', b" "* (PROJECT_BYTES+1)):
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    Project.load(None, path)

    @unittest.skipUnless(sys.platform == "win32" or importlib.util.find_spec("PIL"),
                         "Odczyt PNG bez ekranu wymaga Windows lub Pillow.")
    def test_local_photo_reader(self):
        np.testing.assert_array_equal(images.load_photo(HERE / "toucan.png"), self.photo)

    def test_printable_template(self):
        ids = self.model.match(resize(self.photo, 56))
        text = sheet(ids, "Wzór <test> & obraz")
        self.assertIn("Wzór &lt;test&gt; &amp; obraz", text)
        self.assertEqual(text.count("<table>"), 6)
        self.assertEqual(text.count("<td "), ids.size)
        self.assertIn("Kolumny 49–56 · Wiersze 25–42", text)
        self.assertEqual(sum(map(int, re.findall(r"<b>(\d+) szt\.</b>", text))), ids.size)
        self.assertNotIn("https://", text)
        self.assertNotIn("file://", text)
        self.assertEqual(preview(ids)[:8], b"\x89PNG\r\n\x1a\n")

    def test_headless_export_and_existing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "wzor"
            args = [sys.executable, "-X", "utf8", str(HERE / "studio.py"), "--export", str(dest)]
            subprocess.run(args, check=True, timeout=60, capture_output=True)
            ids = self.model.match(resize(self.photo, 56))
            self.assertEqual((dest / "mozaika.png").read_bytes(), preview(ids))
            html = (dest / "arkusze.html").read_text("utf-8")
            self.assertEqual(html.count("<td "), 2352)
            self.assertIn("Kolory 21", html)
            (dest / "arkusze.html").write_text("własna wersja", encoding="utf-8")
            attempt = subprocess.run(args, timeout=60, capture_output=True)
            self.assertNotEqual(attempt.returncode, 0)
            self.assertEqual((dest / "arkusze.html").read_text("utf-8"), "własna wersja")

    @unittest.skipUnless(shutil.which("gcc"), "Do porównania z C potrzeba GCC.")
    def test_native_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "bench"
            subprocess.run([sys.executable, "-X", "utf8", str(HERE / "bench.py"), "--short",
                            "--rounds", "3", "--output", str(dest)], check=True,
                           timeout=120, stdout=subprocess.PIPE)
            report = json.loads((dest / "results.json").read_text("utf-8"))
            row = report["results"][0]["trials"][0]
            self.assertEqual(row["checked_cells_per_method"], 24*18*12*3)
            self.assertEqual(set(row["methods"]), {"aim", "compact", "direct", "channels", "lookup"})


if __name__ == "__main__":
    unittest.main()
