"""Numeryczna zgodność obu zakresów pomiaru, bez wymogu konkretnej szybkości CPU."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from examples.lab4 import bench


class LabFourBenchmarkTests(unittest.TestCase):
    def test_summary_nearest_rank_and_30_fps(self):
        times = list(range(1_000_000, 41_000_000, 1_000_000))
        self.assertEqual(bench.summarize(times[::-1]),
                         dict(median_us=20500, p95_us=38000, within_30fps=33, samples=40))

    def test_requires_written_status_length_and_each_ascii_pair(self):
        b = bench.Buffers(bench.PIXELS)
        b.prepare(189, 71)
        self.assertEqual(b.rows[0].tolist(), [0, 0, 189, 71])
        self.assertEqual(b.rows[-1].tolist(), [191, 107, 189, 71])
        b.clear()
        with self.assertRaises(ValueError):
            b.validate()
        b.length.fill(2)
        b.status.fill(0)
        b.output[:] = (49, 48)
        b.validate()
        valid = b.output.copy()
        for invalid in [(0, 0), (48, 57), (49, 58), (49, 49)]:
            b.output[-1] = invalid
            with self.assertRaises(ValueError):
                b.validate(valid)

    def verify_report(self, report, frames, rounds):
        self.assertEqual(report["frames"], frames)
        self.assertEqual(report["pixels_checked_per_method"], frames * rounds * 192 * 108)
        self.assertEqual((report["seed"], report["order_seed"], report["threads"]), (41, 404, 1))
        for group, filename, methods in [
            (report, "north.onnx", {"onnx_1", "onnx_4", "onnx_12", "direct", "raster"}),
            (report["full_image"], "raster.onnx", {"raster_onnx", "indexed", "layered"}),
        ]:
            digest = sha256((bench.HERE / filename).read_bytes()).hexdigest()
            self.assertEqual(group["onnx_sha256"], digest)
            self.assertEqual(set(group["measurements"]), methods)
            for item in group["measurements"].values():
                self.assertEqual(item["samples"], frames * rounds)
                for key, value in bench.summarize(item["times_ns"]).items():
                    self.assertEqual(item[key], value)
            for item in group["native_loops"].values():
                self.assertEqual(len(item["rounds_us_per_frame"]), rounds)
        source = (bench.HERE / "reference.c").read_text("utf-8").encode("utf-8")
        self.assertEqual(report["c_sha256"], sha256(source).hexdigest())

    def test_published_run_matches_binaries(self):
        report = json.loads((bench.HERE / "results.json").read_text("utf-8"))
        self.verify_report(report, 256, 3)

    @unittest.skipUnless(shutil.which("gcc"), "Do wykonania wersji C potrzebny jest GCC.")
    def test_short_run_compiles_and_checks_both_interfaces(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "short"
            command = [sys.executable, "-X", "utf8", "-I", str(bench.HERE / "bench.py"),
                       "--frames", "3", "--rounds", "1", "--warmup", "5", "--output", str(path)]
            run = subprocess.run(command, capture_output=True, encoding="utf-8")
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads((path / "results.json").read_text("utf-8"))
            self.verify_report(report, 3, 1)


if __name__ == "__main__":
    unittest.main()
