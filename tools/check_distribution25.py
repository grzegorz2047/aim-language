"""Sprawdź zainstalowany pakiet AIM i plik .pyz bez importów z drzewa źródeł."""

from importlib.metadata import distribution
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "dist/aim.pyz"
REFERENCE = ROOT / "examples/lab2/fields.batch4.onnx"
DELIVERY = ROOT / "examples/decisions/delivery-index.aim"


class DistributionTests(unittest.TestCase):
    def test_same_runtime_modules(self):
        installed = {f.as_posix() for f in distribution("aim-language").files if f.suffix == ".py"}
        # Setuptools pakuje również test należący do demonstracji biblioteki.
        installed.discard("aim_library/test_biblioteka.py")
        with ZipFile(ARCHIVE) as package:
            archived = {f for f in package.namelist() if f.endswith(".py") and f != "__main__.py"}
        self.assertSetEqual(installed, archived)

    def check_cli(self, command, folder):
        def run(*args, expected=0):
            result = subprocess.run([sys.executable, "-I", *command, *args], cwd=folder,
                                    capture_output=True, timeout=60)
            self.assertEqual(result.returncode, expected, (args, result.stderr, result.stdout))
            return result.stdout.decode("utf-8")

        self.assertEqual(run("--version").strip(), "AIM Language " + distribution("aim-language").version)
        report = json.loads(run("convert", REFERENCE, "--strict", "-o", "pola.aim", "--json"))
        self.assertTrue(report["ok"])
        self.assertEqual(report["discovery"]["functions"][0]["calls"], 4)
        self.assertGreater(report["weight_encoding"]["saved_bytes"], 0)
        run("build", "pola.aim")
        proof = json.loads(run("verify", "pola.safetensors", "--against", REFERENCE, "--json"))
        self.assertTrue(proof["ok"] and proof["verification"]["exact"])

        source = folder / "pola.aim"
        source.write_text(source.read_text("utf-8").replace("relu(v1)", "identity(v1)"), "utf-8")
        changed = json.loads(run("verify", source, "--against", REFERENCE, "--json", expected=1))
        self.assertFalse(changed["structure"]["exact"])
        self.assertIsNotNone(changed["verification"]["first_mismatch"])

        graph = json.loads(run("convert", REFERENCE, "--multi", "-o", "graf.aim", "--json"))
        self.assertTrue(graph["original_graph_exact"])
        self.assertFalse(graph["inference_verified"] or graph["optimization_enabled"])
        run("build", "graf.aim")
        self.assertEqual((folder / "graf.onnx").read_bytes(), REFERENCE.read_bytes())

        page = json.loads(run("pack", DELIVERY, "--examples", DELIVERY.with_suffix(".test.csv"),
                              "-o", "oferty.html", "--json"))
        self.assertEqual(page["kind"], "decide")
        self.assertEqual((folder / "oferty.html").stat().st_size, page["bytes"])

    def test_distributions(self):
        for command in (("-m", "aim"), (ARCHIVE,)):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as directory:
                self.check_cli(command, Path(directory))


if __name__ == "__main__":
    unittest.main()
