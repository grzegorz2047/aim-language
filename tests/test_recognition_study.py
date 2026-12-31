"""AIM 5.9 i 6.0. Odtwarzanie demonstracji i kontrola odporności bez archiwum UCI."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnxruntime as ort

from examples.recognition.study import GROUPS, PER_GROUP, compare_clean, forms, segment_fonts
from aim_lang.recognition.program import Reader, compile_recognition
from aim_lang.recognition.report import dataset
from aim_lang.recognition.runtime import CORRECTED, MATCH, PORTS, decide
from tests.test_recognition import HERE, source


class Study59(unittest.TestCase):
    def test_controlled_pairs_and_explicit_rejection_of_wrong_print(self):
        spec = Reader.open(HERE / "review.safetensors").spec
        rng = np.random.default_rng(42)
        correct, broken = forms(spec, rng, 1024)
        self.assertTrue(((correct != broken).sum(1) == 1).all())
        for numbers, expected in ((correct, True), (broken, False)):
            # Osobne wyliczenie sumy. W teście nie korzystamy z tabel kompilatora.
            check = numbers.copy()
            check[:, ::2] *= 2
            check[check > 9] -= 9
            self.assertTrue(((check.sum(1) % 10 == 0) == expected).all())
            q = np.zeros((len(numbers), 6, 10), np.int64)
            np.put_along_axis(q, numbers[:, :, None], 40 * spec.scale, axis=2)
            result = decide(spec, q, np.zeros(len(q), bool), np.zeros(len(q), bool))
            if expected:
                self.assertTrue((result[2] == MATCH).all())
                np.testing.assert_array_equal(result[0], numbers + 48)
            else:
                self.assertFalse(np.isin(result[2], [MATCH, CORRECTED]).any())

    def test_segments_and_paired_bootstrap(self):
        font = segment_fonts(np.random.default_rng(42), 8)
        self.assertEqual(font.shape, (8, 10, 64))
        self.assertTrue((font.max(2) <= 16).all() and (font.max(2) > 0).all())
        good = np.zeros((32, 2))
        good[:, 0] = 1
        left = {"number": np.zeros_like(good), "review": good}
        right = {"number": np.zeros_like(good), "review": 1-good}
        outcome = compare_clean(left, right, 8)
        np.testing.assert_allclose(outcome["correct_match"]["interval_pp"], [98, 98])
        np.testing.assert_allclose(outcome["wrong_match"]["interval_pp"], [2, 2])

    def test_foreign_pixels_are_not_detected_reliably(self):
        # To test ograniczenia wydanych wag. Zgodność z regułą nie dowodzi obecności cyfr.
        noise = np.random.default_rng(42).integers(0, 17, (256, 384), dtype=np.uint8)
        flat = np.repeat(np.arange(1, 17, dtype=np.uint8)[:, None], 384, axis=1)
        for name, count in (("number", 21), ("review", 23)):
            safe = Reader.open(HERE / f"{name}.safetensors")
            graph = Reader.open(HERE / f"{name}.onnx")
            whole = np.concatenate((noise, flat))
            result = safe.run(whole)
            for x, y in zip(result, graph.run(whole), strict=True):
                np.testing.assert_array_equal(x, y)
            self.assertEqual((result[2][:256] == MATCH).sum(), count)
            self.assertFalse((result[2][256:] == MATCH).any())
            self.assertFalse(result[0][result[2] != MATCH].any())

    def test_frozen_report_rejects_automatic_use(self):
        report = json.loads((HERE / "results.json").read_text("utf-8"))
        self.assertEqual(report["matched_ports_rows"], GROUPS * PER_GROUP * 12 * 2)
        self.assertFalse(report["passed"])
        self.assertGreater(report["max_foreign_match_rate"], report["noise_limit"])
        self.assertEqual(len(report["random_controls"]), 20)
        self.assertEqual(len(report["unscaled"]), 20)
        for name in ("new", "known"):
            split = report["methods"][name]
            self.assertEqual(split["ideal"]["correct_match"], GROUPS * PER_GROUP)
            wrong = report["methods"][name + "_bad_print"]
            self.assertEqual(wrong["ideal"]["status"]["MATCH"], 0)
            for method in ("number", "review"):
                self.assertEqual(sum(split[method]["status"].values()), GROUPS * PER_GROUP)
                self.assertEqual(wrong[method]["correct_match"], 0)


class Release60(unittest.TestCase):
    def test_semantic_equivalence_of_distributed_programs(self):
        for name in ("number", "review"):
            safe, graph = compile_recognition(source(name), HERE)
            programs = (Reader.from_bytes(safe, ".safetensors"), Reader.from_bytes(graph, ".onnx"),
                        Reader.open(HERE / f"{name}.safetensors"), Reader.open(HERE / f"{name}.onnx"))
            rows = dataset(HERE / "demo.csv", programs[0].spec).rows
            expected = programs[0].run(rows)
            for program in programs[1:]:
                self.assertEqual(program.spec, programs[0].spec)
                for a, b in zip(program.layers, programs[0].layers, strict=True):
                    for left, right in zip(a, b, strict=True):
                        np.testing.assert_array_equal(left, right)
                for key, left, right in zip(PORTS, program.run(rows), expected, strict=True):
                    np.testing.assert_array_equal(left, right, key)

    def test_standalone_files_without_source_or_reader_model(self):
        path = HERE / "review"
        rows = dataset(HERE / "demo.csv", Reader.open(path.with_suffix(".safetensors")).spec).rows
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            onnx_path = dest / "forms.onnx"
            safe_path = dest / "forms.safetensors"
            onnx_path.write_bytes(path.with_suffix(".onnx").read_bytes())
            safe_path.write_bytes(path.with_suffix(".safetensors").read_bytes())
            opts = ort.SessionOptions()
            opts.inter_op_num_threads = opts.intra_op_num_threads = 1
            backend = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
            actual = backend.run(None, {"input": rows})
            self.assertEqual(tuple(o.name for o in backend.get_outputs()), PORTS)
            for left, right in zip(Reader.open(safe_path).run(rows), actual, strict=True):
                np.testing.assert_array_equal(left, right)


if __name__ == "__main__":
    unittest.main()
