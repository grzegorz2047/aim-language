"""Offline'owe testy poprawności i schematu dla pomiaru bazowego AIM 3.0."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from aim_lang.core.compiler import compile_source
from examples.benchmarks import baseline, cases
from aim_lang.core.models import export_classifier
from aim_lang.core.profiling import inspect_file
from aim_lang.core.runtime import infer, infer_onnx
from aim_lang.core.sparse import output_pair


ROOT = Path(__file__).resolve().parents[1]


class BaselineTests(unittest.TestCase):
    def test_press_correctness_all_pairs_and_edges(self):
        case = cases.prepare_press(quick=True)
        self.assertTrue(case.lookup_table_feasible)
        self.assertEqual(case.correctness["program_full_domain_pairs"], 65536)
        self.assertGreaterEqual(case.correctness["boundary_exact_checked"], 64)
        self.assertEqual(case.correctness["classifier"]["correct"], 4080)
        self.assertGreater(case.correctness["classifier"]["min_logit_margin"], 0.0)
        for stats in case.correctness["classifier"]["methods"].values():
            self.assertEqual(stats["disagreements"], 0)
        # Dodatkowa kontrola parzystości i niepełnej końcówki.
        payload = bytes([96, 7, 97, 7, 0, 15, 0, 16, 100, 5, 100, 0, 7])
        expected = b"4\n0\n-\n?\n4\n2\n!\n"
        for name, fn in case.program_methods.items():
            with self.subTest(method=name):
                self.assertEqual(fn(payload), expected)
                self.assertEqual(fn(b""), b"")

    def test_signal_correctness_all_256_bytes_and_test_csv(self):
        case = cases.prepare_signal(quick=True)
        self.assertTrue(case.lookup_table_feasible)
        self.assertEqual(case.dataset_info["tuned_shape"], [1, 4, 2])
        self.assertEqual(case.dataset_info["validation_correct"], 8)
        self.assertEqual(case.correctness["classifier_test_csv"]["correct"], 8)
        self.assertEqual(case.correctness["program_full_domain_bytes"], 256)
        for stats in case.correctness["classifier_domain_256"]["methods"].values():
            self.assertEqual(stats["disagreements"], 0)
        domain = bytes(range(256))
        expected = case.program_reference(domain)
        for name, fn in case.program_methods.items():
            with self.subTest(method=name):
                self.assertEqual(fn(domain), expected)
                self.assertEqual(fn(domain[::-1]), expected[::-1])

    def test_digits_synthetic_correctness_and_edge_branches(self):
        case = cases.prepare_digits(digits_source="synthetic", quick=True)
        self.assertFalse(case.lookup_table_feasible)
        self.assertEqual(case.dataset_info["kind"], "synthetic")
        self.assertEqual(case.dataset_info["train_rows"], 120)
        self.assertEqual(case.dataset_info["test_rows"], 100)
        clf = case.correctness["classifier"]
        self.assertEqual(clf["confidence_threshold"], 90)
        self.assertEqual(clf["near_threshold_disagreements"], 0)
        self.assertEqual(clf["accepted_count"] + clf["rejected_count"], 100)
        for stats in clf["methods"].values():
            self.assertEqual(stats["disagreements"], 0)

        # Kontrolowane zerowe wagi gwarantują ocenę 10% (< 90%) -> '?\n' niezależnie od sprzętu.
        zeros = ((np.zeros((10, 64), np.float32), np.zeros(10, np.float32)),)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "zero.onnx").write_bytes(export_classifier(zeros)[1])
            source = (cases.DIGITS_DIR / "reader.aim").read_text(encoding="utf-8")
            body = source[source.index("let pixels:"):]
            weights = compile_source('model digit from "zero.onnx"\n' + body, base_dir=root, layout="sparse")
            safe_bytes, onnx_bytes = output_pair(weights, "sparse")
        sample = bytes([16] + [0] * 63) + bytes(63) + b"\x11" + bytes(64) + bytes([16] + [0] * 63) + b"\x05"
        expected = b"?\nINVALID\nBLANK\n?\nINCOMPLETE\n"
        self.assertEqual(infer(weights, sample), expected)
        self.assertEqual(infer_onnx(onnx_bytes, sample), expected)
        self.assertEqual(cases._digits_python_loop(zeros, sample), expected)
        self.assertEqual(cases._digits_numpy_vectorized(cases.make_mlp_eval_bytes(zeros), sample), expected)
        self.assertGreater(len(safe_bytes), 0)

    def test_verification_gate_rejects_mismatched_output(self):
        payloads = [b"\x01\x02", b"\x03\x04"]
        expected = [b"1\n", b"2\n"]
        bad_methods = {
            "ok": lambda data: b"1\n" if data == b"\x01\x02" else b"2\n",
            "bad": lambda data: b"1\n" if data == b"\x01\x02" else b"3\n",
        }
        with self.assertRaisesRegex(ValueError, "bad"):
            baseline.verify_outputs(bad_methods, payloads, expected)
        with self.assertRaisesRegex(ValueError, "bad"):
            baseline.run_series_timing(
                bad_methods, payloads, expected,
                batch=1, series=2, warmup=1, default_calls=2,
                target_series_s=0.1, seed=42,
            )

    def test_quick_benchmark_schema_and_artifacts_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            report_path = work / "report.json"
            artifacts_dir = work / "artifacts"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "examples" / "benchmarks" / "baseline.py"),
                    "--quick",
                    "--digits-source", "synthetic",
                    "--output", str(report_path),
                    "--save-artifacts", str(artifacts_dir),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(proc.stdout, "Raport CLI musi być czytelny jako UTF-8.")
            self.assertTrue(report_path.is_file())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["environment"]["threads"], 1)
            self.assertEqual(report["environment"]["seed"], 42)
            self.assertEqual(report["environment"]["series"], 3)
            self.assertGreater(report["peak_process_bytes"], 0)
            self.assertEqual(set(report["cases"]), {"press", "signal", "digits"})

            for case_name, cdata in report["cases"].items():
                self.assertIn("setup_ms", cdata)
                self.assertIn("sizes_bytes", cdata)
                self.assertIn("correctness", cdata)
                self.assertEqual(set(cdata["scopes"]), {"program", "classifier"})
                for scope_name, sdata in cdata["scopes"].items():
                    for row in sdata["batches"]:
                        self.assertEqual(len(row["method_order"]), 3)
                        self.assertEqual(len(row["series_seeds"]), 3)
                        for m_name, stats in row["methods"].items():
                            with self.subTest(case=case_name, scope=scope_name, batch=row["batch"], method=m_name):
                                if stats["status"] == "ok":
                                    self.assertGreater(stats["p50_us"], 0.0)
                                    self.assertGreaterEqual(stats["p95_us"], stats["p50_us"])
                                    self.assertGreater(stats["records_per_sec"], 0.0)
                                    self.assertEqual(len(stats["series_medians_us"]), 3)
                                    self.assertGreaterEqual(stats["verified_payloads"], 1)
                                else:
                                    self.assertEqual(stats["status"], "skipped_budget")

            manifest = json.loads((artifacts_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["files"]), 12)
            for filename, meta in manifest["files"].items():
                path = artifacts_dir / filename
                raw = path.read_bytes()
                self.assertEqual(len(raw), meta["bytes"])
                self.assertEqual(hashlib.sha256(raw).hexdigest(), meta["sha256"])
                info = inspect_file(path)
                self.assertIn(info["kind"], ("program", "classifier"))

    def test_budget_skip_reports_honestly_without_extrapolation(self):
        args = baseline.build_parser().parse_args([
            "--quick",
            "--cases", "press",
            "--scopes", "program",
            "--batches", "1", "4",
            "--max-aim3-single-call-s", "0.000001",
        ])
        report = baseline.run_benchmark(args)
        b4 = report["cases"]["press"]["scopes"]["program"]["batches"][1]
        for aim_name in ("aim3_onnx", "aim3_safetensors"):
            entry = b4["methods"][aim_name]
            self.assertEqual(entry["status"], "skipped_budget")
            self.assertGreater(entry["estimated_single_call_s"], 0.0)
            self.assertNotIn("p50_us", entry)
            self.assertNotIn("records_per_sec", entry)
        self.assertEqual(b4["methods"]["python_table"]["status"], "ok")
        self.assertEqual(b4["methods"]["numpy_table"]["status"], "ok")
        self.assertGreaterEqual(b4["methods"]["python_table"]["verified_payloads"], 1)

    def test_cli_validation_errors(self):
        cases_args = [
            ["--series", "3"],
            ["--quick", "--batches", "0"],
            ["--quick", "--max-aim3-single-call-s", "-1"],
            ["--quick", "--target-series-s", "0"],
        ]
        for argv in cases_args:
            with self.subTest(argv=argv):
                args = baseline.build_parser().parse_args(argv)
                with self.assertRaises(ValueError):
                    baseline.run_benchmark(args)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                cases.resolve_digits_dataset("auto", Path(tmp), Path(tmp))


if __name__ == "__main__":
    unittest.main()
