"""Północ 6.6 i 6.9. Odtwarzacz oraz dane pomiaru bez kompilatora C i okna."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from aim_lang.records.raster import compile_raster
from examples.lab4 import bench, north as lab
from examples.raster import north


class Player66(unittest.TestCase):
    def test_self_contained_models_palette_and_axis_order(self):
        old = lab.North(lab.HERE / "raster.onnx")
        with tempfile.TemporaryDirectory() as tmp:
            for path in north.MODELS.values():
                copy = Path(tmp) / path.name
                copy.write_bytes(path.read_bytes())
                player = north.North(copy)
                for seed, phase, style in ((0, 255, "polar"), (41, 128, "ember"), (255, 0, "lagoon")):
                    player.colors = lab.palette(style)
                    old.colors = lab.palette(style)
                    rgb = player.render(seed, phase)
                    self.assertEqual((rgb.shape, rgb.dtype), ((108, 192, 3), np.uint8))
                    np.testing.assert_array_equal(rgb, old.render(seed, phase))
                for seed, phase in ((256, 1), (False, 1), (0, -1), (1, 0.0)):
                    with self.assertRaises(ValueError):
                        player.render(seed, phase)

    def test_wrong_size_and_invalid_palette_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short.safetensors"
            path.write_bytes(compile_raster("raster p: [u8; 4] size 4 3 { emit 10 }")[0])
            with self.assertRaisesRegex(ValueError, "192"):
                north.North(path)
        with self.assertRaisesRegex(ValueError, "palet"):
            north.colorize(lab.palette("polar"), np.array([[100]], np.uint8))

    def test_png_rgb_scale_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            target = Path(tmp) / "frame.png"
            args = ["--backend", "safetensors", "--seed", "5", "--phase", "141",
                    "--scale", "2", "--palette", "ember", "--png", str(target)]
            north.main(args)
            data = target.read_bytes()
            self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(struct.unpack_from(">II", data, 16), (384, 216))
            self.assertEqual(data[37:41], b"IDAT")
            length = struct.unpack_from(">I", data, 33)[0]
            rows = np.frombuffer(zlib.decompress(data[41:41+length]), np.uint8).reshape(216, -1)
            self.assertFalse(rows[:, 0].any())
            rgb = rows[:, 1:].reshape(216, 384, 3)
            reference = north.North(style="ember").render(5, 141)
            np.testing.assert_array_equal(rgb, np.repeat(np.repeat(reference, 2, axis=0), 2, axis=1))
            with self.assertRaises(SystemExit):
                north.main(args)
            self.assertEqual(data, target.read_bytes())

    def test_apng_cycles_256_phases_and_starts_at_selected_frame(self):
        player = north.North()
        seen = []
        frame = player.render(9, 254)

        def render(seed, phase):
            seen.append((seed, phase))
            return frame
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            target = Path(tmp) / "animation.apng"
            with patch.object(north.North, "render", side_effect=render):
                north.main(["--seed", "9", "--phase", "254", "--scale", "1", "--loop", str(target)])
            self.assertEqual(seen, [(9, (i+254) % 256) for i in range(256)])
            self.assertEqual(target.read_bytes().count(b"fcTL"), 256)

    def test_cli_parameter_validation_and_interactive_defaults(self):
        with redirect_stderr(io.StringIO()):
            for args in (["--phase", "333"], ["--scale", "0"], ["--seed", "-1"],
                         ["--measure", "0"], ["--window"], ["--png", "x.jpg"]):
                with self.assertRaises(SystemExit):
                    north.main(args)
        with patch.object(lab, "play") as play:
            north.main([])
            player, *settings = play.call_args.args
            self.assertIsInstance(player, north.North)
            self.assertEqual(settings, [41, 0, "polar", 4])


class Report69(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((north.HERE / "north-results.json").read_text("utf-8"))

    def test_independent_lab4_cycle_and_model_hashes(self):
        report = self.report
        old = json.loads((lab.HERE / "results.json").read_text("utf-8"))
        self.assertEqual(report["indices_sha256"], old["full_image"]["indices_sha256"])
        self.assertEqual(report["seeds_checked"], [41, 0, 255])
        self.assertEqual(report["pixels_checked_per_method"], 3*256*108*192)
        for path in north.MODELS.values():
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), report["sha256"][path.name])

    def test_percentiles_and_deadline_counts_from_raw_measurements(self):
        report = self.report
        self.assertEqual((report["seed"], report["phase"], report["palette"]), (41, 0, "polar"))
        rows = []
        for section in ("indices", "rgb"):
            self.assertEqual(set(report[section]), {"onnx", "safetensors", "c_indexed", "c_layered"})
            rows.extend(report[section].values())
        rows.extend(report["window_onnx"][key] for key in ("draw", "total"))
        for row in rows:
            self.assertEqual(row["samples"], 256)
            self.assertEqual(bench.summarize(row["times_ns"]), {k: v for k, v in row.items() if k != "times_ns"})
