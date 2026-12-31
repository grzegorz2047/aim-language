"""Sprawdź obserwowalne zachowanie programów z conformance/cases.json."""

import json
from pathlib import Path
import unittest

import numpy as np
import onnxruntime as ort

from aim_lang.core.compiler import CompileError, compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer


ROOT = Path(__file__).resolve().parents[1]
SUITE = json.loads((ROOT / "conformance" / "cases.json").read_text(encoding="utf-8"))


class ConformanceTests(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(SUITE["schema_version"], 1)
        self.assertEqual(SUITE["aim_version"], "1.0")
        cases = SUITE["cases"]
        self.assertTrue(cases)
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        for case in cases:
            with self.subTest(case=case["id"]):
                self.assertRegex(case["id"], r"^[a-z0-9-]+$")
                self.assertRegex(case["since"], r"^[0-9]+\.[0-9]+$")
                self.assertIsInstance(case["source"], str)
                for name in case.get("files", []):
                    self.assertFalse(Path(name).is_absolute())
                    self.assertTrue((ROOT / name).resolve().is_relative_to(ROOT))
                    self.assertTrue((ROOT / name).is_file(), name)
                if "compile_error" in case:
                    self.assertIs(case["compile_error"], True)
                    self.assertNotIn("runs", case)
                    continue
                self.assertTrue(case["runs"])
                for run in case["runs"]:
                    self.assertIs(type(run["status"]), int)
                    self.assertIn(run["status"], (0, 1, 2))
                    for field in ("input_hex", "output_hex"):
                        self.assertRegex(run[field], r"\A(?:[a-f0-9]{2})*\Z")
                    if run["status"]:
                        self.assertEqual(run["output_hex"], "")

    def check_run(self, weights, session, run):
        data = bytes.fromhex(run["input_hex"])
        expected = bytes.fromhex(run["output_hex"])
        if run["status"]:
            # Interfejs NumPy zgłasza wyjątek. ONNX udostępnia liczbowy status.
            with self.assertRaises(ValueError):
                infer(weights, data)
        else:
            self.assertEqual(infer(weights, data), expected)

        names = [port.name for port in session.get_outputs()]
        self.assertIn(names, (["output"], ["output", "status"]))
        result, *status = session.run(names, {"input": np.frombuffer(data, np.uint8)})
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, (len(expected),))
        self.assertEqual(result.tobytes(), expected)
        if status:
            self.assertEqual(status[0].dtype, np.int64)
            self.assertEqual(status[0].shape, ())
        self.assertEqual(status[0].item() if status else 0, run["status"])

    def test_programs(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        for case in SUITE["cases"]:
            for optimize in (False, True):
                with self.subTest(case=case["id"], optimize=optimize):
                    if case.get("compile_error"):
                        with self.assertRaises(CompileError):
                            compile_source(case["source"], base_dir=ROOT, optimize=optimize)
                        continue
                    weights = compile_source(case["source"], base_dir=ROOT, optimize=optimize)
                    session = ort.InferenceSession(
                        export_onnx(weights), options, providers=["CPUExecutionProvider"]
                    )
                    for index, run in enumerate(case["runs"]):
                        with self.subTest(run=index):
                            self.check_run(weights, session, run)


if __name__ == "__main__":
    unittest.main()
