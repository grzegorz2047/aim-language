"""Pauza • testy bez prywatnych nagrań i bez odtwarzania dźwięku."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import wave

import numpy as np

from aim_lang.records.source import compile_record
from examples.lab9 import pauza as p
from examples.lab9.bench import records
from examples.lab9.native import Native


def wav(frames, rate=8000):
    data = BytesIO()
    with wave.open(data, "wb") as w:
        w.setparams((frames.shape[1], 2, rate, len(frames), "NONE", "not compressed"))
        w.writeframes(frames.astype("<i2").tobytes())
    return data.getvalue()


def read(data):
    with wave.open(BytesIO(data), "rb") as w:
        n = w.getnframes()
        return np.frombuffer(w.readframes(n), "<i2").reshape(n, w.getnchannels())


def export_memory(data, plan, skip=()):
    target = BytesIO()
    p.render(BytesIO(data), target, plan, skip)
    return target.getvalue()


class PauseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.aim = p.Engine()
        cls.safe = p.Engine(".safetensors")

    def test_build(self):
        src = p.HERE/"gap.aim"
        safe, onnx = compile_record(src.read_text("utf8"), p.HERE)
        self.assertEqual(onnx, src.with_suffix(".onnx").read_bytes())
        self.assertEqual(safe, src.with_suffix(".safetensors").read_bytes())

    def test_quiet_hint_does_not_rescan_or_change_threshold(self):
        x = np.random.default_rng(42).integers(-200, 201, (24002, 1), dtype=np.int16)
        x[0] = x[-1] = 10000
        data = wav(x)
        opts = p.Options()
        plan = p.analyze(BytesIO(data), opts, self.aim)
        self.assertFalse(plan.cuts)
        self.assertIn("-42 dBFS", p.threshold_tip(plan, opts))
        for other in (p.Options(scope="edges"), p.Options(scope="start"),
                      p.Options(scope="end"), p.Options(db=-20), p.Options(minimum=4000)):
            self.assertFalse(p.threshold_tip(plan, other))
        silent = p.analyze(BytesIO(wav(np.zeros_like(x))), opts, self.aim)
        self.assertFalse(p.threshold_tip(silent, opts))
        trial = p.analyze(BytesIO(data), p.Options(db=-42), self.aim)
        self.assertEqual(len(trial.cuts), 1)
        self.assertFalse(p.threshold_tip(trial, p.Options(db=-42)))
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)/"noise.wav"
            src.write_bytes(data)
            output = StringIO()
            with patch.object(p, "analyze", wraps=p.analyze) as scan, redirect_stdout(output):
                self.assertEqual(p.main([str(src)]), 0)
            scan.assert_called_once()
            self.assertEqual(scan.call_args.args[1].db, -48)
            self.assertIn("ciche głoski", output.getvalue())
            self.assertEqual(src.read_bytes(), data)

    def test_scope_and_rounding(self):
        rows = np.asarray([[1200, 1000, 501, 44100, part + 256*mask]
                           for mask in range(8) for part in (0, 1, 2, 4)], dtype="<u2").view(np.uint8)
        for engine in self.aim, self.safe:
            out, size, state = engine.evaluate(rows)
            self.assertFalse(state.any())
            for row, y, n in zip(rows, out, size):
                part, mask = row[8:]
                if part & mask:
                    self.assertEqual(n, 7)
                    self.assertEqual(y[0], part)
                    self.assertEqual(tuple(int.from_bytes(t, "little") for t in (y[1:4], y[4:])),
                                     {1: (11047, 11048), 2: (0, 22095), 4: (22095, 0)}[part])
                else:
                    self.assertEqual((n, y[0]), (1, 0))

    def test_silence_and_stereo(self):
        samples = np.zeros((40000, 2), dtype="<i2")
        data = wav(samples)
        opts = p.Options(scope="all")
        self.assertEqual(p.analyze(BytesIO(data), opts, self.aim).cuts, ())
        samples[8000, 0] = -32768
        samples[16000, 1] = 10000
        samples[24001, 1] = 131  # 130 is quiet at -48 dBFS
        samples[16001:24001, :] = -130
        data = wav(samples)
        plan = p.analyze(BytesIO(data), opts, self.aim)
        self.assertEqual([(c.start, c.stop) for c in plan.cuts],
                         [(0, 8000), (16001, 24001), (24002, 40000)])
        edited = read(export_memory(data, plan))
        np.testing.assert_array_equal(edited, np.concatenate(
            [samples[4000:18001], samples[22001:28002]]))
        np.testing.assert_array_equal(read(export_memory(data, plan, [1, 2, 3])), samples)

    def test_chunk_boundaries_and_partial_frames(self):
        rng = np.random.default_rng(42)
        samples = np.repeat(rng.choice([0, 0, 1200], size=(100, 1)), 801, axis=0)
        data = wav(samples)
        opts = p.Options(100, 50, scope="all")
        plan = p.analyze(BytesIO(data), opts, self.aim)
        expected = export_memory(data, plan)
        for block in (159, 160, 801, 802, 2001):
            with patch.object(p, "BLOCK", block):
                other = p.analyze(BytesIO(data), opts, self.safe)
                self.assertEqual(plan, other)
                self.assertEqual(expected, export_memory(data, other))

    def test_no_overwrite_and_changed_source(self):
        data = p.demo()
        plan = p.analyze(BytesIO(data), p.Options(), self.aim)
        self.assertEqual(len(plan.cuts), 2)
        with tempfile.TemporaryDirectory() as d:
            output = Path(d)/"edit.wav"
            with self.assertRaises(ValueError):
                p.export(BytesIO(p.demo(seed=15)), output, plan)
            self.assertFalse(output.exists())
            p.export(BytesIO(data), output, plan, [2])
            with self.assertRaises(FileExistsError):
                p.export(BytesIO(data), output, plan)
            self.assertEqual(output.read_bytes(), export_memory(data, plan, [2]))
        with self.assertRaises(ValueError):
            plan.chosen([0])
        with self.assertRaises(ValueError):
            p.analyze(BytesIO(data[:-2]), p.Options(), self.aim)
        with self.assertRaises(ValueError):
            p.Options(500, 500)
        with self.assertRaises(ValueError):
            p.analyze(BytesIO(wav(np.zeros((500, 3)))), p.Options(), self.aim)

    def test_record_contracts_and_limits(self):
        x = np.asarray([[1000, 20, 2, 7999, 257], [1000, 20, 20, 8000, 257],
                        [1000, 20, 0, 8000, 257], [1000, 20, 2, 8000, 3],
                        [1200, 1000, 900, 44100, 2049]], dtype="<u2").view(np.uint8)
        for e in self.safe, self.aim:
            y, length, status = e.evaluate(x)
            self.assertTrue(np.all(y[:, 0] == 255))
            self.assertTrue(np.all(length == 1))
            self.assertFalse(status.any())
        spans = np.array([[10, 4_500_000]], dtype=np.int64)
        self.assertEqual(list(p.decide(spans, 65535, 4_500_001, p.Options(65535, 8000),
                                       self.aim))[0].left, 262140)

    def test_labels_use_original_timeline(self):
        plan = p.analyze(BytesIO(p.demo()), p.Options(keep=501), self.aim)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"labels.txt"
            with self.assertRaises(ValueError):
                p.labels(path, plan, [1, 2])
            p.labels(path, plan, [1])
            a, b, name = path.read_text("utf8").strip().split("\t")
            cut = plan.cuts[1]
            self.assertEqual(name, "Pauza 2")
            self.assertEqual(round(float(a)*plan.rate), cut.start+cut.left)
            self.assertEqual(round(float(b)*plan.rate), cut.stop-cut.right)
            with self.assertRaises(FileExistsError):
                p.labels(path, plan)

    @unittest.skipUnless(shutil.which("gcc") and sys.byteorder == "little", "wymaga GCC i little endian")
    def test_native_full(self):
        rng = np.random.default_rng(42)
        with Native() as c:
            for n in (1, 64, 4096, 65536):
                for batch in (records(n, n), rng.integers(0, 256, (n, 10), dtype=np.uint8)):
                    ref = c.evaluate(batch)
                    for e in self.safe, self.aim:
                        for a, b in zip(ref, e.evaluate(batch)):
                            np.testing.assert_array_equal(a, b)
            for channels in (1, 2):
                block = rng.integers(-80, 81, (80015, channels), dtype=np.int16)
                block[12, 0] = -32768
                for threshold in (0, 50, 79, 80):
                    for floor in (1, 160):
                        np.testing.assert_array_equal(c.runs(block, threshold, floor),
                                                      p.numpy_runs(block, threshold, floor))
                data = p.demo(20, 11025, channels)
                opts = p.Options(300, 103, -50, "all")
                plan = p.analyze(BytesIO(data), opts, c)
                for e in self.safe, self.aim:
                    self.assertEqual(plan, p.analyze(BytesIO(data), opts, e))

    def test_evidence(self):
        result = json.loads((p.HERE/"results.json").read_bytes())
        self.assertEqual(len(result["series"]), 2)
        for trial in result["series"]:
            data = p.demo(30, 48000, 2, trial["seed"])
            plan = p.analyze(BytesIO(data), p.Options(**result["environment"]["options"]), self.aim)
            digest = hashlib.sha256(export_memory(data, plan)).hexdigest()
            self.assertEqual(digest, trial["output_sha256"])
            self.assertEqual(len(plan.cuts), trial["cuts"])
            self.assertEqual(len(trial["wav"]["order"]), result["environment"]["rounds"])

    def test_window_and_listening_sample(self):
        try:
            import tkinter as tk
            from examples.lab9.studio import Desk, excerpt
        except ImportError:
            self.skipTest("Brak Tk")
        sample = p.demo()
        plan = p.analyze(BytesIO(sample), p.Options(), self.aim)
        cut = plan.cuts[0]
        before, after = [read(excerpt(BytesIO(sample), plan, cut, edited)) for edited in (False, True)]
        self.assertEqual(len(before)-len(after), cut.removed)
        try:
            app = tk.Tk()
        except tk.TclError:
            self.skipTest("Brak wyświetlacza")
        app.withdraw()
        self.addCleanup(app.destroy)
        desk = Desk(app)
        deadline = time.monotonic() + 8
        while desk.busy and time.monotonic() < deadline:
            app.update()
            time.sleep(.01)
        self.assertEqual(len(desk.plan.cuts), 2)
        desk.toggle()
        self.assertEqual(desk.skip, {1})
        desk.toggle()
        desk.show(p.Plan(8000, 1, 24000, b"", ()))
        self.assertIn("ciche głoski", desk.info.cget("text"))
        self.assertEqual(desk.fields[2].get(), "-48")
        desk.fields[0].insert("end", "0")
        with self.assertRaises(ValueError):
            desk.check()
