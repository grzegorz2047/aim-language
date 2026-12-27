"""Exercise the published artifacts without importing the compiler or runner."""

import itertools
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnxruntime as ort
from safetensors.numpy import load, save


CLI = Path(__file__).resolve().parents[1] / "aim.py"


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.onnx = self.directory / "program.onnx"
        self.weights = self.directory / "program.safetensors"

    def cli(self, *args):
        return subprocess.check_output(
            [sys.executable, CLI, *args], cwd=self.directory, timeout=30
        )

    def build(self, source):
        path = self.directory / "program.aim"
        path.write_text(source, encoding="utf-8")
        self.cli("build", path.name)
        path.unlink()

    def session(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        return ort.InferenceSession(
            self.onnx.read_bytes(), options, providers=["CPUExecutionProvider"]
        )

    def infer(self, session, data):
        result, = session.run(["output"], {"input": np.frombuffer(data, np.uint8)})
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.ndim, 1)
        return result.tobytes()

    def test_build_requires_aim_extension(self):
        source = self.directory / "program.txt"
        source.write_text('print "hello"', encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, CLI, "build", source], cwd=self.directory,
            capture_output=True, timeout=30
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(b".aim", proc.stderr)
        self.assertFalse(self.weights.exists())
        self.assertFalse(self.onnx.exists())

    def test_hello_each_artifact_runs_alone(self):
        self.build('print "hello world"')
        model = self.onnx.read_bytes()
        self.onnx.unlink()
        self.assertEqual(self.cli("run", self.weights), b"hello world")
        self.weights.unlink()
        self.onnx.write_bytes(model)
        self.assertEqual(self.cli("run", self.onnx), b"hello world")

    def test_parity_in_onnx_runtime(self):
        self.build("""
            let odd = false
            for b in input { if b == "1" { odd = !odd } }
            if odd { print "odd" } else { print "even" }
        """)
        session = self.session()
        for size in range(9):
            for bits in itertools.product(b"01", repeat=size):
                data = bytes(bits)
                expected = b"odd" if data.count(b"1") % 2 else b"even"
                self.assertEqual(self.infer(session, data), expected, data)
        self.assertEqual(self.infer(session, b"10" * 2049), b"odd")

    def test_copy_unicode_and_arbitrary_bytes(self):
        self.build('print "Cześć, " for b in input { print b } print "!"')
        prefix = "Cześć, ".encode()
        name = "Łucja 🌍"
        self.assertEqual(self.cli("run", self.weights, name), prefix + name.encode() + b"!")
        session = self.session()
        for data in (b"", name.encode(), bytes(range(256))):
            self.assertEqual(self.infer(session, data), prefix + data + b"!")

    def test_editing_output_weights_changes_the_emitted_byte(self):
        self.build('print "A"')
        self.onnx.unlink()
        self.assertEqual(self.cli("run", self.weights), b"A")
        tensors = load(self.weights.read_bytes())
        self.assertEqual(set(tensors), {"h0", "W", "b", "V"})
        # Clear the least significant output bit. ASCII 65 becomes 64.
        tensors["V"][:, tensors["h0"].size] = 0
        self.weights.write_bytes(save(tensors))
        self.assertEqual(self.cli("run", self.weights), b"@")

    def test_binary_stdin_and_trace_are_separate(self):
        self.build("for b in input { print b }")
        data = bytes(range(256))
        process = subprocess.run(
            [sys.executable, CLI, "run", self.weights, "--stdin", "--trace"],
            cwd=self.directory, input=data, capture_output=True, check=True, timeout=30
        )
        self.assertEqual(process.stdout, data)
        self.assertIn(b"STOP", process.stderr)
        self.assertEqual(process.stderr.count(b"OUT "), len(data))

    def test_numeric_input_and_version(self):
        self.assertIn(b"AIM Language 0.3", self.cli("--version"))
        calc = CLI.parent / "examples" / "calc.aim"
        self.build(calc.read_text(encoding="utf-8"))
        for artifact in (self.onnx, self.weights):
            output = self.cli("run", artifact, "--bytes", "250", "10", "0", "255")
            self.assertEqual(output, b"260 240\n255 -255\n")
        self.assertEqual(self.cli("run", self.onnx, "--bytes", "7"),
                         b"Brakuje drugiego bajtu\n")

    def test_bad_byte_input_fails_before_inference(self):
        for args in (["--bytes"], ["--bytes", "256"], ["--bytes", "-1"],
                     ["--bytes", "3.5"], ["--bytes", "1", "--stdin"],
                     ["text", "--bytes", "5"]):
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, CLI, "run", self.onnx, *args], cwd=self.directory,
                    capture_output=True, timeout=30
                )
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)
                self.assertIn(b"--bytes", result.stderr)

    def test_function_example_without_source(self):
        source = CLI.parent / "examples" / "functions.aim"
        self.build(source.read_text(encoding="utf-8"))
        model = self.session()
        self.assertEqual(self.infer(model, b""), b"Brak danych\n")
        for data in (bytes([7]), bytes([12, 4, 25, 9]), bytes([255, 255, 0]),
                     bytes(range(256)), bytes(reversed(range(256)))):
            lo, hi = min(data), max(data)
            expected = f"min = {lo}, max = {hi}, rozstęp = {hi-lo}\n".encode()
            self.assertEqual(self.infer(model, data), expected)
        self.onnx.unlink()
        self.assertEqual(self.cli("run", self.weights, "--bytes", "12", "4", "25", "9"),
                         "min = 4, max = 25, rozstęp = 21\n".encode())


if __name__ == "__main__":
    unittest.main()
