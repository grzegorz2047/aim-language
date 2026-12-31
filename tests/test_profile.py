from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save

from aim_lang.core.profiling import inspect_file

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


class ProfileTests(unittest.TestCase):
    def test_published_models(self):
        for suffix in ("onnx", "safetensors"):
            report = inspect_file(EXAMPLES / ("hello." + suffix))
            self.assertEqual(report["kind"], "program")
            self.assertEqual((report["state"], report["neurons"]), (12, 12))
            self.assertEqual((report["nonzero"], report["connections"]), (80, 528))
            self.assertEqual(report["steps_per_token"], 12)
            self.assertEqual(inspect_file(EXAMPLES / ("hybrid." + suffix))["learned_parameters"],
                             126 + 24)
            self.assertEqual(inspect_file(EXAMPLES / "models" / ("color." + suffix))["layers"],
                             [3, 12, 6])

    def test_inspect_partial_or_malformed_program(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "bad.safetensors"
            for data in (b"not a model", save({"h0": np.ones(3, np.float32)})):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    inspect_file(path)

    def test_profile_separate_workers_no_files_written(self):
        with tempfile.TemporaryDirectory() as work:
            src = Path(work) / "test.aim"
            src.write_text("for b in input { print b }", encoding="utf-8")
            output = subprocess.check_output(
                [sys.executable, ROOT / "aim.py", "profile", src, EXAMPLES / "hello.aim",
                 "--repeat", "2", "-O", "--json", "--bytes", "0", "255"], cwd=work, timeout=60)
            self.assertEqual(list(Path(work).iterdir()), [src])
        reports = json.loads(output)
        self.assertEqual([x["output_bytes"] for x in reports], [2, 11])
        for item in reports:
            self.assertEqual(item["input_hex"], "00ff")
            self.assertGreater(item["peak_process_bytes"], 0)
            for ext in ("safetensors", "onnx"):
                self.assertEqual(len(item[ext]["samples_ms"]), 2)
                self.assertGreater(item[ext]["file_bytes"], 0)

    def test_sparse_profile_counts_and_onnx_inspection(self):
        from aim_lang.core.compiler import compile_source
        from aim_lang.core.onnx_export import export_onnx
        from aim_lang.core.profiling import describe
        weights = compile_source((EXAMPLES / "hybrid.aim").read_text("utf-8"),
                                 base_dir=EXAMPLES, layout="sparse")
        graph = export_onnx(weights)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "hybrid.onnx"
            path.write_bytes(graph)
            result = inspect_file(path)
            self.assertEqual(result["layout"], "sparse")
            self.assertEqual(result["connections"], 458014)
            self.assertEqual(result.pop("format_version"), "2")
            self.assertEqual(result, describe(weights, len(graph)))

    def test_bad_repeat(self):
        p = subprocess.run([sys.executable, ROOT / "aim.py", "profile", "x.aim", "--repeat", "0"],
                           capture_output=True, timeout=15)
        self.assertEqual(p.returncode, 1)
        self.assertIn(b"1000", p.stderr)
