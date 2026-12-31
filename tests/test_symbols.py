"""AIM 1.9 — portability, training, replacement and state over split frames."""
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import aim
from aim_lang.core.compiler import compile_source
from aim_lang.core.evaluation import evaluate
from examples.symbols.prepare import make
from aim_lang.core.replacement import replace
from aim_lang.core.runtime import infer, infer_onnx
from aim_lang.core.streaming import Stream
from aim_lang.core.onnx_export import export_onnx


HERE = Path(__file__).resolve().parents[1] / "examples" / "symbols"


class SymbolTests(unittest.TestCase):
    def test_splits_are_disjoint_and_repeatable(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            make(folder)
            seen = set()
            for name, count in (("train", 288), ("test", 90), ("centered", 36), ("validation", 60)):
                with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as file:
                    header, *rows = csv.reader(file)
                self.assertEqual(len(header), 65)
                self.assertEqual(len(rows), count)
                self.assertEqual({row[-1] for row in rows}, {"0", "1", "2"})
                for row in rows:
                    self.assertNotIn(tuple(row[:-1]), seen)
                    seen.add(tuple(row[:-1]))
            data = (folder / "sample.bin").read_bytes()
            make(folder)
            self.assertEqual(data, (folder / "sample.bin").read_bytes())

    def test_independent_execution_without_training_or_sources(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            make(root / "data")
            for path in HERE.glob("*.aim"):
                shutil.copyfile(path, root / path.name)
            source = root / "reader.aim"
            data = (root / "data" / "sample.bin").read_bytes()
            with redirect_stdout(io.StringIO()):
                aim.build(source, optimize=True, layout="sparse", stream=True)
                aim.build(root / "improve.aim", train_only=True)
            test = root / "data" / "test.csv"
            candidate = root / "improve.symbol.onnx"
            new = evaluate(candidate, test, threshold=90)
            self.assertGreaterEqual(new["correct"], 85)
            self.assertGreaterEqual(new["accepted"], 80)
            for path in root.glob("*.aim"):
                path.unlink()
            result = "+\n−\n×\n?\nNiepełny obraz\n".encode()
            for ext in ("safetensors", "onnx"):
                before = root / ("reader.opt.stream." + ext)
                baseline = evaluate(before, test, threshold=90)
                after = replace(before, "symbol", candidate)
                score = evaluate(after, test, threshold=90)
                self.assertGreater(score["correct"], baseline["correct"])
                self.assertEqual(score["confusion_matrix"], new["confusion_matrix"])
                reader = Stream.open(after)
                parts = (data[:9], data[9:65], b"", data[65:100], data[100:])
                self.assertEqual(b"".join(reader.feed(c) for c in parts) +
                                 reader.feed(final=True), result)
            app = root / "standalone"
            app.mkdir()
            shutil.copyfile(after, app / "model.onnx")
            (app / "frames.bin").write_bytes(data)
            out = subprocess.check_output(
                [sys.executable, "-I", HERE / "demo.py", "model.onnx", "frames.bin"],
                cwd=app, timeout=60)
            self.assertEqual(out, result)

    def test_standard_build_matches_optimized_on_shifted_noisy_frames(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            make(root / "data")
            shutil.copyfile(HERE / "decision.aim", root / "decision.aim")
            source = (HERE / "reader.aim").read_text("utf-8").replace("centered.csv", "train.csv")
            with (root / "data" / "test.csv").open(encoding="utf-8") as file:
                _, *rows = csv.reader(file)
            data = bytes(int(x) for r in rows[:3] for x in r[:-1])
            expected = None
            for opt in (True, False):
                weights = compile_source(source, base_dir=root, optimize=opt, layout="sparse")
                output = infer(weights, data)
                if expected is None:
                    expected = output
                self.assertEqual(output, expected)
                self.assertEqual(infer_onnx(export_onnx(weights), data), expected)
                self.assertEqual(len(output.splitlines()), 3)
