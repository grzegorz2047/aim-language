"""Short end-to-end checks for the indicator latency benchmark."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from aim_lang.core.compiler import compile_source
from aim_lang.core.onnx_export import export_onnx


HERE = Path(__file__).resolve().parents[1] / "examples" / "indicator"
BENCH = HERE / "bench.py"


class IndicatorBenchmarkTests(unittest.TestCase):
    def invoke(self, graph, *args, fail=False):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "detector.onnx"
            path.write_bytes(graph)
            result = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", BENCH, "--model", path, *args], cwd=work,
                capture_output=True, timeout=60, encoding="utf-8"
            )
        self.assertNotIn("Traceback", result.stderr)
        if fail:
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, "")
            return result.stderr
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_partial_cycle_excludes_warmup_and_checks_events(self):
        source = (HERE / "indicator.aim").read_text("utf8")
        weights = compile_source(source, base_dir=HERE, optimize=True, layout="sparse")
        graph = export_onnx(weights, stream=True)
        report = self.invoke(graph, "--frames", "26", "--warmup", "2")
        self.assertEqual((report["frames"], report["warmup"], report["events"]), (26, 2, 6))
        self.assertEqual(report["provider"], "CPUExecutionProvider")
        self.assertEqual(report["model_bytes"], len(graph))
        self.assertGreater(report["peak_process_bytes"], 0)
        self.assertGreater(report["p50_ms"], 0)
        self.assertGreaterEqual(report["p99_ms"], report["p50_ms"])

    def test_rejects_bad_sample_count_and_unexpected_outputs(self):
        graph = export_onnx(compile_source("for b in input { print b }"), stream=True)
        self.assertIn("ramki", self.invoke(graph, "--frames", "0", fail=True))
        self.assertIn("ramce 1", self.invoke(graph, "--frames", "1", "--warmup", "0", fail=True))
