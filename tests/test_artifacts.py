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
        self.assertEqual(self.cli("--version").strip(), b"AIM Language 25.0.0.dev1")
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

    def test_histogram_reloads_with_empty_memory(self):
        source = CLI.parent / "examples" / "histogram.aim"
        self.build(source.read_text(encoding="utf-8"))
        stored = load(self.weights.read_bytes())
        self.assertEqual(stored["steps_per_token"].dtype, np.int64)
        self.assertEqual(stored["steps_per_token"].shape, ())
        model = self.session()
        for data, expected in (([2, 0, 2, 3], b"1 0 2 1\n"), ([], b"0 0 0 0\n"),
                               ([2], b"0 0 1 0\n")):
            result, status = model.run(None, {"input": np.array(data, np.uint8)})
            self.assertEqual(status.item(), 0)
            self.assertEqual(result.tobytes(), expected)
        self.onnx.unlink()
        self.assertEqual(self.cli("run", self.weights, "--bytes", "2", "0", "2", "3"),
                         b"1 0 2 1\n")

    def test_sort_mixed_values_and_capacity(self):
        source = CLI.parent / "examples" / "sort.aim"
        self.build(source.read_text(encoding="utf-8"))
        data = ["7", "0", "2", "255", "3", "80", "7", "1"]
        for artifact in (self.weights, self.onnx):
            self.assertEqual(self.cli("run", artifact, "--bytes", *data), b"0 1 2 3 7 7 80 255\n")
        model = self.session()
        out, status = model.run(None, {"input": np.arange(9, dtype=np.uint8)})
        self.assertEqual((out.tobytes(), status.item()), (b"", 1))

    def test_checked_errors_do_not_print_partial_results(self):
        self.build("""
            let a: [u8; 1] = [42]
            print "partial"
            for b in input {
                if b == 0 { while true limit 2 { print "!" } }
                print a[b]
            }
        """)
        for artifact in (self.weights, self.onnx):
            for value, error in (("0", b"while"), ("1", b"indeks")):
                with self.subTest(artifact=artifact.suffix, value=value):
                    result = subprocess.run(
                        [sys.executable, CLI, "run", artifact, "--bytes", value],
                        cwd=self.directory, capture_output=True, timeout=30
                    )
                    self.assertEqual(result.returncode, 1)
                    self.assertIn(error, result.stderr)
                    self.assertEqual(result.stdout, b"")
        # Also discard prefixes when a standalone caller only requests the byte vector.
        self.assertEqual(self.infer(self.session(), bytes([0])), b"")

    def test_hybrid_program_without_imports_and_threshold_boundary(self):
        examples = CLI.parent / "examples"
        local = self.directory / "models"
        local.mkdir()
        for name in ("color.onnx", "color_alt.safetensors"):
            (local / name).write_bytes((examples / "models" / name).read_bytes())
        self.build((examples / "hybrid.aim").read_text(encoding="utf-8"))
        for name in ("color.onnx", "color_alt.safetensors"):
            (local / name).unlink()
        cases = [
            ([], ""),
            ([230, 32, 55, 128, 128, 128, 42, 71, 238], "czerwony 98%\nnie wiem 33%\nniebieski 99%\n"),
            ([78, 109, 12, 25, 30, 105, 240, 211, 45, 99],
             "nie wiem 79%\nczarny 80%\nżółty 97%\nBrakuje składowych RGB\n"),
        ]
        model = self.session()
        self.onnx.unlink()
        for rgb, expected in cases:
            with self.subTest(data=rgb):
                result, status = model.run(None, {"input": np.array(rgb, dtype=np.uint8)})
                self.assertEqual((result.tobytes(), status.item()), (expected.encode(), 0))
                args = ["--bytes", *map(str, rgb)] if rgb else []
                self.assertEqual(self.cli("run", self.weights, *args), expected.encode())


if __name__ == "__main__":
    unittest.main()
