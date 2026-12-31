"""Acceptance checks for versioned programs and original 1.0 artifacts."""
from pathlib import Path
import tempfile
import unittest

from aim_lang.core.compiler import compile_source
from aim_lang.core.profiling import inspect_file
from aim_lang.core.runtime import infer, infer_onnx
from aim_lang.core.sparse import output_pair
from aim_lang.core.streaming import Stream
from safetensors.numpy import load

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class CompatibilityTests(unittest.TestCase):
    def test_artifacts_from_1_0(self):
        for name, data, expected in (
            ("hello", b"", b"hello world"),
            ("sort.opt", bytes([3, 0, 3, 255]), b"0 3 3 255\n"),
            ("hybrid", bytes([230, 32, 55]), b"czerwony 98%\n"),
            ("train", bytes([42, 71, 238]), b"4\n")
        ):
            with self.subTest(name=name):
                safe = EXAMPLES / (name + ".safetensors")
                onnx = EXAMPLES / (name + ".onnx")
                self.assertEqual(infer(load(safe.read_bytes()), data), expected)
                self.assertEqual(infer_onnx(onnx, data), expected)
                stream = Stream.open(safe)
                self.assertEqual(stream.feed(data[:1]) + stream.feed(data[1:], final=True), expected)

    def test_versioned_export(self):
        with tempfile.TemporaryDirectory() as work:
            for layout in ("dense", "sparse", "auto"):
                weights = compile_source('for b in input { print b }')
                blobs = output_pair(weights, layout, stream=True)
                for data, ext in zip(blobs, ("safetensors", "onnx"), strict=True):
                    path = Path(work) / ("program." + ext)
                    path.write_bytes(data)
                    self.assertEqual(inspect_file(path)["format_version"], "2")
                    self.assertEqual(Stream.open(path).feed(b"X", final=True), b"X")
