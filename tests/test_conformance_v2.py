"""Independent byte, status and named-model checks across AIM 2.0 layouts."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnxruntime as ort
from safetensors.numpy import load, save

from aim_lang.core.compiler import CompileError, compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer


ROOT = Path(__file__).resolve().parents[1]
SUITE = json.loads((ROOT / "conformance/cases-2.0.json").read_text("utf8"))
LEGACY = json.loads((ROOT / "conformance/cases.json").read_text("utf8"))
ERRORS = {1: "indeks", 2: "while", 3: "przez zero"}


class ConformanceV2Tests(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(SUITE["schema_version"], 2)
        self.assertEqual(SUITE["aim_version"], "2.0")
        seen = {case["id"] for case in LEGACY["cases"]}
        self.assertTrue(SUITE["cases"])
        for case in SUITE["cases"]:
            with self.subTest(case=case["id"]):
                self.assertRegex(case["id"], r"\A[a-z0-9-]+\Z")
                self.assertNotIn(case["id"], seen)
                seen.add(case["id"])
                self.assertRegex(case["since"], r"\A[0-9]+\.[0-9]+\Z")
                self.assertTrue(case["source"].strip())
                self.assertTrue(set(case) <= {
                    "id", "since", "source", "files", "compile_error", "runs", "contract"
                })
                for name in case.get("files", []):
                    self.assertFalse(Path(name).is_absolute())
                    self.assertTrue((ROOT / name).resolve().is_relative_to(ROOT))
                    self.assertTrue((ROOT / name).is_file(), name)
                if "compile_error" in case:
                    self.assertIs(case["compile_error"], True)
                    self.assertNotIn("runs", case)
                    self.assertNotIn("contract", case)
                    continue
                self.assertTrue(case["runs"])
                for run in case["runs"]:
                    self.assertEqual(set(run), {"input_hex", "output_hex", "status"})
                    self.assertIs(type(run["status"]), int)
                    self.assertIn(run["status"], (0, *ERRORS))
                    for key in ("input_hex", "output_hex"):
                        self.assertRegex(run[key], r"\A(?:[a-f0-9]{2})*\Z")
                    if run["status"]:
                        self.assertEqual(run["output_hex"], "")

    def check_run(self, run, weights, graph):
        data = bytes.fromhex(run["input_hex"])
        expected = bytes.fromhex(run["output_hex"])
        status = run["status"]
        if status:
            with self.assertRaisesRegex(ValueError, ERRORS[status]):
                infer(weights, data)
        else:
            self.assertEqual(infer(weights, data), expected)
        names = [port.name for port in graph.get_outputs()]
        self.assertIn(names, (["output"], ["output", "status"]))
        result, *code = graph.run(None, {"input": np.frombuffer(data, np.uint8)})
        self.assertEqual((result.dtype, result.shape), (np.uint8, (len(expected),)))
        self.assertEqual(result.tobytes(), expected)
        if code:
            self.assertEqual((code[0].dtype, code[0].shape), (np.int64, ()))
        self.assertEqual(code[0].item() if code else 0, status)

    def check_case(self, case, layout, optimize):
        # Copy only the listed dependencies. Missing fixtures are setup failures.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in case.get("files", []):
                target = (root / name).resolve()
                self.assertTrue(target.is_relative_to(root.resolve()))
                self.assertTrue((ROOT / name).resolve().is_relative_to(ROOT))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT / name).read_bytes())
            kwargs = {"base_dir": root, "optimize": optimize, "layout": layout}
            if case.get("compile_error"):
                with self.assertRaises(CompileError):
                    compile_source(case["source"], **kwargs)
                return
            weights = compile_source(case["source"], **kwargs)
            safe, graph = save(weights), export_onnx(weights)

        # Neither runtime has access to the working directory used to compile.
        loaded = load(safe)
        self.assertIn("W.row" if layout == "sparse" else "W", loaded)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
        if "contract" in case:
            raw = loaded["aim.contract"]
            self.assertEqual((raw.ndim, raw.dtype), (1, np.uint8))
            self.assertEqual(json.loads(raw.tobytes().decode("utf8")), case["contract"])
            metadata = session.get_modelmeta().custom_metadata_map
            self.assertEqual(json.loads(metadata["aim.contract"]), case["contract"])
        for i, run in enumerate(case["runs"]):
            with self.subTest(run=i):
                self.check_run(run, loaded, session)

    def test_legacy_programs_sparse(self):
        # The unchanged test_conformance.py covers the original dense variants.
        for case in LEGACY["cases"]:
            for optimized in (False, True):
                with self.subTest(case=case["id"], layout="sparse", optimize=optimized):
                    self.check_case(case, "sparse", optimized)

    def test_new_programs(self):
        for case in SUITE["cases"]:
            for layout in ("dense", "sparse"):
                for optimized in (False, True):
                    with self.subTest(case=case["id"], layout=layout, optimize=optimized):
                        self.check_case(case, layout, optimized)


if __name__ == "__main__":
    unittest.main()
