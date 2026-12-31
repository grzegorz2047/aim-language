"""Integracja karty poza repozytorium i kontrola prawdziwych indeksów obrazu."""

from base64 import b64decode
from dataclasses import replace
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

import numpy as np
import onnxruntime as ort

from examples.pipeline import demo
from aim_lang.planning.planner import encode_jobs


ORDER = demo.Order("003124", (3, 3, 2, 2, 2), 8, 9)


def pixels(page):
    match = re.search(r'data:image/png;base64,([^"]+)', page)
    raw = b64decode(match[1], validate=True)
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Brak sygnatury PNG.")
    pos = 8
    while pos < len(raw):
        n = struct.unpack_from(">I", raw, pos)[0]
        chunk = raw[pos+4:pos+8+n]
        if zlib.crc32(chunk) != struct.unpack_from(">I", raw, pos+8+n)[0]:
            raise ValueError("Uszkodzony PNG.")
        if chunk[:4] == b"IDAT":
            scan = np.frombuffer(zlib.decompress(chunk[4:]), np.uint8).reshape((108, 193))
            if scan[:, 0].any():
                raise ValueError("Nieoczekiwany filtr PNG.")
            return scan[:, 1:]
        pos += 12 + n
    raise ValueError("Brak indeksów obrazu.")


def example():
    msg = b"Zlecenie 003124. Czas pracy 6 min."
    out = np.zeros(128, np.uint8)
    out[:len(msg)] = list(msg)
    image = np.zeros((108, 192), np.uint8)
    image[14:85, 16:177:32] = 2
    image[14:85, [15, 177]] = 1
    image[[14, 84], 15:178] = 1
    image[16:83, 176] = 6
    image[92:102, 16:176] = 8
    image[24:44, 16:137] = 3
    image[54:74, 16:137] = 4
    return [out, np.int64(len(msg)), np.int64(0), np.int64(1),
            np.array([1, 3, 6, 6, 6], np.int64), image, np.int64(0)]


class TicketDemoTests(unittest.TestCase):
    def test_wire_and_validation(self):
        for jobs, end in [((1,), 0), ((255,) * 24, 65534), ((1,), None), (ORDER.jobs, 8)]:
            prepared = replace(ORDER, jobs=jobs, deadline=end).record()
            self.assertEqual(prepared.shape, (34,))
            self.assertEqual(prepared.dtype, np.uint8)
            self.assertEqual(bytes(prepared), b"003124\x09" + encode_jobs(jobs, end))
        for kw in [dict(jobs=()), dict(jobs=(1,) * 25), dict(jobs=(0,)), dict(jobs=(256,)), dict(jobs=(True,)),
                   dict(deadline=-1), dict(deadline=65535), dict(number="12345"),
                   dict(number="٢٣٤٥٦٧"), dict(number="003.24"), dict(seed=-1), dict(seed=256)]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                replace(ORDER, **kw).record()

    def test_standalone_png_copies_every_pixel_and_html_escapes_text(self):
        ports = example()
        msg = b"<b>003124</b> 6 min."
        ports[0].fill(0)
        ports[0][:len(msg)] = list(msg)
        ports[1] = np.int64(len(msg))
        _, page = demo.present(ORDER, ports, "abc")
        self.assertIn("&lt;b&gt;", page)
        self.assertIn("Drukarka A", page)
        self.assertIn("Zapas", page)
        self.assertNotIn("<script", page)
        self.assertNotIn("https://", page)
        np.testing.assert_array_equal(pixels(page), ports[5])
        ports[3] = np.int64(2)
        self.assertIn("Szablon", demo.present(ORDER, ports, "abc")[1])
        no_limit = replace(ORDER, deadline=None)
        ports[5][24:44, 16:176] = 3
        ports[5][54:74, 16:176] = 4
        self.assertIn("Skala od 0 do 6 min", demo.present(no_limit, ports, "abc")[1])

    def test_failure_does_not_publish_stale_confirmation_or_image(self):
        for verdict, label in ((0, "Plan nierozstrzygnięty"), (1, "Brak potwierdzenia"),
                               (2, "Termin poza zasięgiem")):
            ports = example()
            ports[2], ports[6], ports[4][0] = np.int64(4), np.int64(2), verdict
            message, page = demo.present(ORDER, ports, "abc")
            self.assertEqual(message, label)
            self.assertIn("Krok 2", page)
            self.assertNotIn("Czas pracy 6", page)
            self.assertNotIn("<img", page)
            self.assertNotIn("Plan potwierdzony", page)

    def test_inconsistent_chart_missing_data_or_different_verdict(self):
        for color in (0, 5, 7, 9):
            ports = example()
            if color == 0:
                ports[5].fill(0)
            elif color == 5:
                ports[5][24, 38] = 5
            else:
                ports[5][92:102, 16:176] = color
            with self.assertRaisesRegex(ValueError, "Obraz"):
                demo.present(ORDER, ports, "abc")
        ports = example()
        ports[5][24:44, 136] = 0
        with self.assertRaisesRegex(ValueError, "Obraz"):
            demo.present(ORDER, ports, "abc")
        with self.assertRaisesRegex(ValueError, "onnx"):
            demo.run(ORDER, "ticket.safetensors")

    def test_inconsistent_outputs_raise(self):
        for i, bad in [(0, np.zeros(128, np.uint8)), (1, np.int64(129)), (2, np.array([0])),
                       (3, np.int64(0)), (4, np.array([1, 0, 6, 6, 6], np.int64)),
                       (5, np.full((108, 192), 10, np.uint8)), (6, np.int64(4))]:
            ports = example()
            ports[i] = bad
            with self.subTest(slot=i), self.assertRaises(ValueError):
                demo.present(ORDER, ports, "abc")

    def test_real_runtime_image_and_refusal(self):
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        session = ort.InferenceSession(str(demo.MODEL), opts, providers=["CPUExecutionProvider"])
        ports = session.run(None, {"input": ORDER.record()})
        text, page = demo.run(ORDER)
        self.assertEqual(text.encode(), bytes(ports[0][:ports[1]]))
        self.assertIn("003124", text)
        self.assertIn(" 6 min.", text)
        np.testing.assert_array_equal(pixels(page), ports[5])
        decision, denied = demo.run(replace(ORDER, deadline=5))
        self.assertEqual(decision, "Termin poza zasięgiem")
        self.assertNotIn("<img", denied)
        self.assertNotIn("Plan potwierdzony", denied)

    def test_two_files_without_aim_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for path in (demo.MODEL, Path(demo.__file__)):
                shutil.copyfile(path, root / path.name)
            args = [sys.executable, "-X", "utf8", "-I", "demo.py", "--number", "003124",
                    "--jobs", "3", "3", "2", "2", "2", "--deadline", "8", "--seed", "9",
                    "--html", "karta.html"]
            run = subprocess.run(args, cwd=root, capture_output=True, encoding="utf-8")
            self.assertEqual(run.returncode, 0, run.stderr)
            data = (root / "karta.html").read_bytes()
            self.assertIn("Plan potwierdzony", data.decode())
            again = subprocess.run(args, cwd=root, capture_output=True, encoding="utf-8")
            self.assertNotEqual(again.returncode, 0)
            self.assertEqual(data, (root / "karta.html").read_bytes())


if __name__ == "__main__":
    unittest.main()
