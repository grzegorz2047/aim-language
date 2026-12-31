"""AIM Lab 04. Prawdziwe grafy i obrazy, bez okna, sieci ani wymaganej szybkości."""
from hashlib import sha256
from io import BytesIO
import struct
import unittest
import zlib

import numpy as np
from safetensors.numpy import load

from examples.lab4 import north
from aim_lang.frames.compiler import compile_frames
from aim_lang.frames.program import FrameProgram


HERE = north.HERE


def chunks(data):
    """Odczytaj nagłówki niezależnie od funkcji zapisujących w north.py."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Brak nagłówka PNG.")
    offset = 8
    while offset < len(data):
        size, tag = struct.unpack_from(">I4s", data, offset)
        start = offset + 8
        payload = data[start:start+size]
        (checksum,) = struct.unpack_from(">I", data, start+size)
        if zlib.crc32(tag+payload) != checksum:
            raise ValueError(f"Błędna suma kontrolna {tag!r}")
        yield tag, payload
        offset = start + size + 4


def unpack(data, scale):
    scan = np.frombuffer(zlib.decompress(data), dtype=np.uint8).reshape(108*scale, 1+192*scale*3)
    np.testing.assert_array_equal(scan[:, 0], 0)
    return scan[:, 1:].reshape(108*scale, 192*scale, 3)


class NorthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.north = north.North()
        cls.raster = north.North(HERE / "raster.onnx")

    def test_build_and_complete_frame_in_both_formats(self):
        safe, graph = compile_frames((HERE / "north.aim").read_text("utf-8"), HERE)
        original = (HERE / "north.safetensors").read_bytes()
        saved, fresh = load(original), load(safe)
        self.assertEqual(saved.keys(), fresh.keys())
        for key in saved:
            np.testing.assert_array_equal(saved[key], fresh[key])
        rows = north.raster(41, 0)
        self.assertEqual(rows.shape, (20736, 4))
        self.assertEqual(rows[192].tolist(), [0, 1, 0, 41])
        self.assertEqual(rows[-1].tolist(), [191, 107, 0, 41])
        output, length, status = FrameProgram(original, ".safetensors").run(rows)
        np.testing.assert_array_equal(length, 2)
        np.testing.assert_array_equal(status, 0)
        self.assertTrue(np.all((output >= 48) & (output <= 57)))
        rebuilt = FrameProgram(graph, ".onnx").run(rows)
        for left, right in zip(rebuilt, (output, length, status)):
            np.testing.assert_array_equal(left, right)
        self.north.render(41, 0)
        np.testing.assert_array_equal(self.north.codes, output)

    def test_coordinates_and_animation(self):
        image = self.north.render(41, 0)
        indices = self.north.codes.reshape(108, 192, 2)
        self.assertEqual(indices[18, 157].tobytes(), b"80")  # środek księżyca
        self.assertEqual(indices[70, 30].tobytes(), b"89")   # oświetlone okno
        next_frame = self.north.render(41, 95)
        self.assertTrue(np.any(image[:40] != next_frame[:40]))
        self.assertTrue(np.any(image[85:] != next_frame[85:]))
        self.assertFalse(np.array_equal(image, self.north.render(77, 0)))
        np.testing.assert_array_equal(image, self.north.render(41, 0))

    def test_alternate_graph_and_parameter_bounds(self):
        for seed, phase in [(0, 0), (41, 0), (77, 95), (41, 255), (255, 255)]:
            np.testing.assert_array_equal(self.north.render(seed, phase), self.raster.render(seed, phase))
        for seed, phase in [(-1, 0), (0, 256), (1.5, 0), (False, 1)]:
            with self.assertRaises(ValueError):
                self.north.render(seed, phase)
        for scale in [0, 13, 1.5]:
            with self.assertRaises(ValueError):
                north.png(np.zeros((108, 192, 3), np.uint8), scale)

    def test_shipped_postcards_and_nearest_pixel_scale(self):
        for name, seed, phase in [("polar", 41, 0), ("ember", 73, 116), ("lagoon", 166, 84)]:
            obj = north.North(style=name)
            rgb = obj.render(seed, phase)
            self.assertTrue(rgb.any(axis=2).all())
            self.assertGreater(len(np.unique(rgb.reshape(-1, 3), axis=0)), 40)
            expected = np.repeat(np.repeat(rgb, 4, axis=0), 4, axis=1)
            for blob in ((HERE / (name+".png")).read_bytes(), north.png(rgb, 4)):
                parts = dict(chunks(blob))
                self.assertEqual(struct.unpack_from(">II", parts[b"IHDR"]), (768, 432))
                np.testing.assert_array_equal(unpack(parts[b"IDAT"], 4), expected)

    def test_desktop_wallpaper(self):
        parts = dict(chunks((HERE / "desktop.png").read_bytes()))
        self.assertEqual(struct.unpack_from(">II", parts[b"IHDR"]), (1920, 1080))
        expected = self.north.render(41, 0)
        np.testing.assert_array_equal(unpack(parts[b"IDAT"], 10)[::10, ::10], expected)

    def test_animated_sample(self):
        sequence, frame = 0, -1
        unique = set()
        for tag, payload in chunks((HERE / "night.png").read_bytes()):
            if tag == b"acTL":
                self.assertEqual(struct.unpack(">II", payload), (256, 0))
            if tag in (b"fcTL", b"fdAT"):
                self.assertEqual(struct.unpack_from(">I", payload)[0], sequence)
                sequence += 1
            if tag == b"fcTL":
                frame += 1
                self.assertEqual(struct.unpack_from(">HH", payload, 20), (1, 30))
            if tag in (b"IDAT", b"fdAT"):
                pixels = unpack(payload if frame == 0 else payload[4:], 3)
                rgb = self.raster.render(41, frame)
                self.assertTrue(np.array_equal(pixels, rgb.repeat(3, 0).repeat(3, 1)), frame)
                unique.add(sha256(rgb.tobytes()).digest())
        self.assertEqual((sequence, frame), (511, 255))
        self.assertEqual(len(unique), 256)

    def test_export_cycle_starts_at_selected_phase(self):
        class Recorder:
            def __init__(self):
                self.calls = []

            def render(self, seed, phase):
                self.calls.append((seed, phase))
                return np.full((108, 192, 3), phase, np.uint8)

        fake = Recorder()
        destination = BytesIO()
        north.animation(destination, fake, 98, 254, 1)
        self.assertEqual(fake.calls, [(98, (254+i) % 256) for i in range(256)])
        self.assertEqual(sum(tag == b"fcTL" for tag, _ in chunks(destination.getvalue())), 256)


if __name__ == "__main__":
    unittest.main()
