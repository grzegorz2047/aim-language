"""Testy detektora zmiany barwy wskaźnika RGB (SafeTensors, ONNX i streaming)."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnxruntime as ort

from aim_lang.core.compiler import compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer
from aim_lang.core.streaming import Stream


ROOT = Path(__file__).resolve().parents[1]
INDICATOR = ROOT / "examples" / "indicator" / "indicator.aim"
CLI = ROOT / "aim.py"

BLACK = bytes([10, 12, 15])
WHITE = bytes([245, 242, 240])
RED = bytes([230, 32, 55])
GREEN = bytes([30, 210, 50])
BLUE = bytes([42, 71, 238])
YELLOW = bytes([240, 211, 45])
GRAY = bytes([128, 128, 128])


class IndicatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = INDICATOR.read_text(encoding="utf-8")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        cls.variants = []
        for optimize in (False, True):
            weights = compile_source(source, base_dir=INDICATOR.parent, optimize=optimize)
            session = ort.InferenceSession(
                export_onnx(weights), options, providers=["CPUExecutionProvider"]
            )
            cls.variants.append((optimize, weights, session))

    def check(self, data, expected_text):
        expected = expected_text.encode("utf-8")
        for optimize, weights, session in self.variants:
            with self.subTest(optimize=optimize, length=len(data)):
                self.assertEqual(infer(weights, data), expected)
                result, *status = session.run(None, {"input": np.frombuffer(data, np.uint8)})
                self.assertEqual(status, [])
                self.assertEqual(result.dtype, np.uint8)
                self.assertEqual(result.tobytes(), expected)

    def test_empty_and_initial_confirmation_needs_three_frames(self):
        self.check(b"", "")
        self.check(GREEN, "")
        self.check(GREEN * 2, "")
        self.check(GREEN * 3, "stan: zielony\n")
        self.check(GREEN * 6, "stan: zielony\n")

    def test_noise_and_alternating_glitches_do_not_switch(self):
        data = GREEN * 3 + RED + GREEN + RED * 2 + GREEN + RED + BLUE + RED + BLUE + RED * 3
        self.check(data, "stan: zielony\nstan: czerwony\n")

    def test_weak_signal_breaks_streak_and_deduplicates_until_confident(self):
        data = GREEN * 3 + RED * 2 + GRAY * 4 + RED * 2 + RED + BLUE + GRAY + GRAY
        self.check(
            data,
            "stan: zielony\nsłaby sygnał\nstan: czerwony\nsłaby sygnał\n",
        )

    def test_all_six_colors_in_sequence(self):
        data = BLACK * 3 + WHITE * 3 + RED * 3 + GREEN * 3 + BLUE * 3 + YELLOW * 3
        self.check(
            data,
            "stan: czarny\n"
            "stan: biały\n"
            "stan: czerwony\n"
            "stan: zielony\n"
            "stan: niebieski\n"
            "stan: żółty\n",
        )

    def test_truncated_frames_report_incomplete_tail(self):
        self.check(b"\xe6", "urwana ramka\n")
        self.check(b"\xe6\x20", "urwana ramka\n")
        self.check(GREEN * 3 + b"\x1e", "stan: zielony\nurwana ramka\n")
        self.check(GREEN * 3 + b"\x1e\xd2", "stan: zielony\nurwana ramka\n")

    def test_standalone_optimized_artifacts_run_without_source_or_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            models = work / "models"
            app_dir = work / "indicator"
            models.mkdir()
            app_dir.mkdir()
            for name in ("color.onnx", "color_alt.safetensors"):
                (models / name).write_bytes((ROOT / "examples" / "models" / name).read_bytes())
            source = app_dir / "indicator.aim"
            source.write_text(INDICATOR.read_text(encoding="utf-8"), encoding="utf-8")
            subprocess.check_output(
                [sys.executable, "-B", CLI, "build", "-O", str(source)],
                cwd=work, timeout=60,
            )
            source.unlink()
            for path in models.iterdir():
                path.unlink()
            models.rmdir()
            data = GREEN * 3 + GRAY + RED * 3 + b"\xe6\x20"
            expected = "stan: zielony\nsłaby sygnał\nstan: czerwony\nurwana ramka\n".encode("utf-8")
            for suffix in (".opt.safetensors", ".opt.onnx"):
                artifact = source.with_suffix(suffix)
                args = [sys.executable, "-B", CLI, "run", str(artifact), "--bytes", *map(str, data)]
                self.assertEqual(subprocess.check_output(args, cwd=work, timeout=60), expected)

    def test_streaming_mid_frame_splits_match_batch_and_reset(self):
        data = GREEN * 3 + RED * 2 + GRAY * 2 + RED * 3 + BLUE + GREEN + b"\xe6\x20"
        expected = "stan: zielony\nsłaby sygnał\nstan: czerwony\nurwana ramka\n".encode("utf-8")
        chunk_plans = (
            ("1-byte", [data[i:i + 1] for i in range(len(data))]),
            ("2-byte", [data[i:i + 2] for i in range(0, len(data), 2)]),
            ("4-byte", [data[i:i + 4] for i in range(0, len(data), 4)]),
            ("empty-mid-frame", [data[:2], b"", data[2:5], b"", data[5:13], b"", data[13:]]),
            ("split-truncated-tail", [data[:7], data[7:19], data[19:34], data[34:]]),
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        _, weights, _ = self.variants[1]
        session = ort.InferenceSession(
            export_onnx(weights, stream=True), options, providers=["CPUExecutionProvider"]
        )
        for backend, stream in (("safetensors", Stream(weights)), ("stream.onnx", Stream(session))):
            for label, chunks in chunk_plans:
                with self.subTest(backend=backend, plan=label):
                    stream.reset()
                    out = bytearray()
                    for chunk in chunks:
                        out.extend(stream.feed(chunk, final=False))
                    out.extend(stream.feed(b"", final=True))
                    self.assertTrue(stream.halted)
                    self.assertEqual(stream.feed(RED, final=True), b"")
                    self.assertEqual(bytes(out), expected)


if __name__ == "__main__":
    unittest.main()
