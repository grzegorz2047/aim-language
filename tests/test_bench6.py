"""Testy benchmarku skrzyni AIM 6 (etap 5.9): zgodność AIM, NumPy, Python i C."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import shutil

import numpy as np

from aim_lang.records import source
from examples.decisions import bench
from aim_lang.frames import program


@unittest.skipUnless(shutil.which("gcc") or shutil.which("clang"), "Potrzebny gcc lub clang")
class Bench6Tests(unittest.TestCase):
    def test_reference_c_and_aim_agree_on_edges_and_absent_items(self):
        rows = bench.generate_dataset(32, seed=202606)
        src = bench.CRATE_AIM.read_text(encoding="utf-8")
        safe_bytes, onnx_bytes = source.compile_record(src, bench.HERE)
        aim_safe_fn, max_batch = bench.make_aim_safe_runner(safe_bytes)
        self.assertEqual(max_batch, 256)
        onnx_sess = program.ort_session(onnx_bytes)
        with tempfile.TemporaryDirectory() as tmp:
            c_lib, c_info = bench.compile_c_library(Path(tmp))
            try:
                self.assertGreater(c_info["binary_bytes"], 0)
                result = bench.verify_all(
                    rows,
                    aim_safe_fn=aim_safe_fn,
                    onnx_sess=onnx_sess,
                    c_lib=c_lib,
                )
            finally:
                bench.unload_c_library(c_lib)
            self.assertEqual(result["verified_records"], 32)
            self.assertEqual(result["mismatches"], 0)
            # Jawne sprawdzenie pierwszych 8 rekordów brzegowych.
            out, st = bench.python_exact_batch(rows[:8])
            self.assertTrue(np.all(st == 0))
            self.assertEqual(out[0].tolist(), [2, 0, 0])     # pusta, min=0
            self.assertEqual(out[1].tolist(), [3, 0, 0])     # pusta, min=1
            self.assertEqual(out[2].tolist(), [2, 6, 20])    # mass=0 nieobecny mimo 255 pkt
            self.assertEqual(out[3].tolist(), [2, 1, 42])    # remis -> mniejsza maska
            self.assertEqual(out[4].tolist(), [2, 255, 2040])
            self.assertEqual(out[5].tolist(), [3, 0, 0])     # min=2041 niewykonalne
            self.assertEqual(out[6].tolist(), [2, 6, 8])     # przykład z planu 6.0
            self.assertEqual(out[7].tolist(), [2, 0, 0])     # kg=0, litres=0, mass=0 nieobecny

    def test_reference_c_matches_random_sample(self):
        rows = bench.generate_dataset(128, seed=999)
        src = bench.CRATE_AIM.read_text(encoding="utf-8")
        safe_bytes, onnx_bytes = source.compile_record(src, bench.HERE)
        aim_safe_fn, _ = bench.make_aim_safe_runner(safe_bytes)
        onnx_sess = program.ort_session(onnx_bytes)
        with tempfile.TemporaryDirectory() as tmp:
            c_lib, _ = bench.compile_c_library(Path(tmp))
            try:
                result = bench.verify_all(
                    rows,
                    aim_safe_fn=aim_safe_fn,
                    onnx_sess=onnx_sess,
                    c_lib=c_lib,
                )
            finally:
                bench.unload_c_library(c_lib)
            self.assertEqual(result["verified_records"], 128)
            self.assertEqual(result["mismatches"], 0)
            self.assertGreater(result["verdicts"]["OPTIMAL"], 0)
            self.assertGreater(result["verdicts"]["INFEASIBLE"], 0)

    def test_bench_quick_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "results.json"
            report = bench.run_benchmark(
                records=64,
                batches=[1, 32],
                series=3,
                calls=4,
                warmup=2,
                seed=77,
                output_path=out_json,
            )
            self.assertTrue(out_json.is_file())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["correctness"]["mismatches"], 0)
            self.assertEqual(loaded["environment"]["threads"], 1)
            self.assertGreater(loaded["peak_process_bytes"], 0)
            self.assertIn("-O3", loaded["compiler_c"]["flags"])
            self.assertIn("-march=native", loaded["compiler_c"]["flags"])
            self.assertEqual(len(loaded["batches"]), 2)
            for row in loaded["batches"]:
                self.assertEqual(len(row["method_order"]), 3)
                self.assertEqual(
                    set(row["methods"]),
                    {"aim_onnx", "aim_safetensors", "numpy_exact", "python_exact", "c_ctypes", "c_native_internal"},
                )
                self.assertIn("paired_ctypes_minus_native_us", row)
                self.assertEqual(len(row["paired_ctypes_minus_native_us"]["by_series"]), 3)
                for m_name, stats in row["methods"].items():
                    self.assertGreater(stats["p50_us"], 0.0)
                    self.assertGreater(stats["p50_all_samples_us"], 0.0)
                    self.assertGreaterEqual(stats["p95_us"], stats["p50_all_samples_us"])
                    self.assertGreater(stats["records_per_sec"], 0.0)
                    self.assertGreater(stats["sample_count"], 0)
                    if m_name == "c_native_internal":
                        self.assertEqual(stats["zero_samples"], 0)
            self.assertEqual(loaded["sizes_bytes"]["safe_max_batch"], 256)
            self.assertEqual(report["correctness"], loaded["correctness"])


if __name__ == "__main__":
    unittest.main()
