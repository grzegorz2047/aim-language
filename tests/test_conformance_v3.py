"""Independent expected bytes per chunk for AIM 3.0, including suspended sessions."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnxruntime as ort

from aim_lang.core.compiler import CompileError, compile_source
from aim_lang.core.sparse import output_pair
from aim_lang.core.streaming import Stream


ROOT = Path(__file__).resolve().parents[1]
SUITE = json.loads((ROOT / "conformance/cases-3.0.json").read_text("utf-8"))
ERRORS = {1: "indeks", 2: "while", 3: "przez zero", 4: "Etykieta"}


class ConformanceV3Tests(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(SUITE["schema_version"], 3)
        self.assertEqual(SUITE["aim_version"], "3.0")
        seen = set()
        for filename in ("cases.json", "cases-2.0.json"):
            prior = json.loads((ROOT / "conformance" / filename).read_text("utf-8"))
            seen.update(case["id"] for case in prior["cases"])
        self.assertTrue(SUITE["cases"])
        for name, body in SUITE["files"].items():
            self.assertRegex(name, r"\A[a-z0-9-]+\.(csv|aim)\Z")
            self.assertTrue(body.strip())
        for case in SUITE["cases"]:
            with self.subTest(case=case["id"]):
                self.assertRegex(case["id"], r"\A[a-z0-9-]+\Z")
                self.assertNotIn(case["id"], seen)
                seen.add(case["id"])
                self.assertRegex(case["since"], r"\A[0-9]+\.[0-9]+\Z")
                self.assertTrue(case["source"].strip())
                self.assertTrue(set(case) <= {"id", "since", "source", "runs", "compile_error"})
                if "compile_error" in case:
                    self.assertIs(case["compile_error"], True)
                    self.assertNotIn("runs", case)
                    continue
                self.assertTrue(case["runs"])
                for chunks in case["runs"]:
                    self.assertTrue(chunks)
                    for i, part in enumerate(chunks):
                        self.assertTrue(set(part) <= {"input_hex", "output_hex", "status", "save"})
                        self.assertIs(type(part["status"]), int)
                        self.assertIn(part["status"], (0, *ERRORS))
                        for key in ("input_hex", "output_hex"):
                            self.assertRegex(part[key], r"\A(?:[a-f0-9]{2})*\Z")
                        if part["status"]:
                            self.assertEqual(i, len(chunks) - 1)
                            self.assertEqual(part["output_hex"], "")
                        if "save" in part:
                            self.assertIs(part["save"], True)
                            self.assertLess(i, len(chunks) - 1)

    def check_run(self, chunks, safe, graph):
        # Both sessions are reused for the next run. Reset even after an error.
        safe.reset()
        state = np.empty(0, np.float32)
        for i, part in enumerate(chunks):
            final = i == len(chunks) - 1
            data = bytes.fromhex(part["input_hex"])
            expected = bytes.fromhex(part["output_hex"])
            status = part["status"]
            previous = state.copy() if status else None
            result, code, state, done = graph.run(["output", "status", "state_out", "halted"], {
                "input": np.frombuffer(data, np.uint8), "state": state, "final": np.array(final),
            })
            self.assertEqual((result.dtype, result.shape), (np.uint8, (len(expected),)))
            self.assertEqual((code.dtype, code.shape), (np.int64, ()))
            self.assertEqual((state.dtype, state.ndim), (np.float32, 1))
            self.assertTrue(np.isfinite(state).all())
            self.assertEqual((done.dtype, done.shape), (np.bool_, ()))
            self.assertEqual((result.tobytes(), code.item(), done.item()), (expected, status, final))
            if status:
                if previous.size and status == 4:
                    np.testing.assert_array_equal(state, previous)
                with self.assertRaisesRegex(ValueError, ERRORS[status]):
                    safe.feed(data, final=final)
                self.assertTrue(safe.failed)
            else:
                self.assertEqual(safe.feed(data, final=final), expected)
                self.assertEqual(safe.halted, final)

    def check_checkpoint(self, chunks, model, state_file):
        stream = Stream.open(model)
        for i, part in enumerate(chunks):
            data = bytes.fromhex(part["input_hex"])
            final = i == len(chunks) - 1
            if part["status"]:
                with self.assertRaisesRegex(ValueError, ERRORS[part["status"]]):
                    stream.feed(data, final=final)
                return
            self.assertEqual(stream.feed(data, final=final), bytes.fromhex(part["output_hex"]))
            if part.get("save"):
                stream.save_state(state_file)
                stream = Stream.open(model)
                stream.load_state(state_file)
                self.assertFalse(stream.halted)

    def check_case(self, case, layout, optimize):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name, body in SUITE["files"].items():
                self.assertRegex(name, r"\A[a-z0-9-]+\.(csv|aim)\Z")
                (directory / name).write_text(body, encoding="utf-8")
            kwargs = {"layout": layout, "base_dir": directory, "optimize": optimize}
            if case.get("compile_error"):
                with self.assertRaises(CompileError):
                    compile_source(case["source"], **kwargs)
                return
            weights = compile_source(case["source"], **kwargs)
            safe, graph = output_pair(weights, layout, stream=True)

        # The source and all fixtures are gone at this point.
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            programs = (path / "program.safetensors", path / "program.onnx")
            programs[0].write_bytes(safe)
            programs[1].write_bytes(graph)
            stream = Stream.open(programs[0])
            for i, chunks in enumerate(case["runs"]):
                with self.subTest(run=i):
                    self.check_run(chunks, stream, session)
                    if any(c.get("save") for c in chunks):
                        for program in programs:
                            with self.subTest(reopen=program.suffix):
                                self.check_checkpoint(chunks, program, path / "state.safetensors")

    def test_streams(self):
        for case in SUITE["cases"]:
            for layout in ("dense", "sparse"):
                for optimize in (False, True):
                    with self.subTest(case=case["id"], layout=layout, optimize=optimize):
                        self.check_case(case, layout, optimize)


if __name__ == "__main__":
    unittest.main()
