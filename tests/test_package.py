"""Run the packaged CLI outside the source tree, with Python isolated mode."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "tools" / "package_aim.py"


class PackageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.python("-I", "-S", BUILDER)
        self.archive = self.directory / "dist" / "aim.pyz"

    def python(self, *args):
        return subprocess.check_output(
            [sys.executable, *args], cwd=self.directory, timeout=30
        )

    def test_240_gguf_and_standalone_filter_in_isolation(self):
        from tools.gguf_demo24 import demo_bytes

        model = self.directory / "demo.gguf"
        model.write_bytes(demo_bytes())
        self.python("-I", self.archive, "gguf", "pack", model, "-o", "demo.aimgg")
        self.python("-I", self.archive, "gguf", "extract", model, "--channel", "0",
                    "--tensor", "blk.0.ssm_conv1d.weight", "-o", "filter.aim")
        model.unlink()
        report = self.python("-I", self.archive, "run", "filter.aim", "--tensor",
                             "[[4,2,6,12]]", "--json")
        self.assertEqual(json.loads(report)["output"], [3.03125])
        self.python("-I", self.archive, "gguf", "unpack", "demo.aimgg", "-o", model)
        self.assertEqual(model.read_bytes(), demo_bytes())

    def test_60_copied_models_and_csv_in_isolation(self):
        decisions = ROOT / "examples/decisions"
        for ext in (".safetensors", ".onnx"):
            name = "crate" + ext
            shutil.copyfile(decisions / name, self.directory / name)
            rows = self.python("-I", self.archive, "run", name, "--rows", decisions / "crate.csv", "--json")
            self.assertEqual([json.loads(r)["verdict"] for r in rows.splitlines()], ["OPTIMAL", "INFEASIBLE"])
        invalid = self.directory / "bad rows.csv"
        invalid.write_text('1,"2', encoding="utf-8")
        failed = subprocess.run([sys.executable, "-I", self.archive, "verify", decisions / "crate.aim",
                                 "--rows", invalid, "--json"], cwd=self.directory, capture_output=True)
        self.assertEqual(failed.returncode, 1)
        self.assertIn("1", json.loads(failed.stdout)["error"])
        self.assertNotIn(b"Traceback", failed.stderr)
        self.assertEqual(self.python("-I", self.archive, "verify", decisions / "order.aim",
                                     "--bytes", *"48 48 49 50 51 52 45 1".split()), b"001234  5 h 1 min\n")
        read = ROOT / "examples/recognition"
        self.python("-I", self.archive, "test", read / "review.aim", read / "review.test.csv")

    def test_70_portable_card_raster_and_writer(self):
        ticket = ROOT / "examples/pipeline/ticket.aim"
        self.python("-I", self.archive, "test", ticket, ticket.with_suffix(".test.csv"))
        tokens = [48, 48, 51, 49, 50, 52, 9, 5, 3, 3, 2, 2, 2] + [0]*19 + [8, 0]
        for ext in (".safetensors", ".onnx"):
            name = "portable" + ext
            shutil.copyfile(ticket.with_suffix(ext), self.directory / name)
            item = json.loads(self.python("-I", self.archive, "run", name, "--bytes", *map(str, tokens), "--json"))
            self.assertEqual(item["report"][-1], 6)
            self.assertIn("003124", item["text"])
            self.assertEqual(item["image"][26][176], 6)
        raw = self.python("-I", self.archive, "verify", ROOT / "examples/raster/load_chart.aim",
                          "--bytes", "12", "30", "52", "1")
        self.assertEqual(len(raw), 192 * 108)
        trace = self.python("-I", self.archive, "writer", "trace", ROOT / "examples/generation/notice.aim",
                            "--row", "48", "48", "51", "49", "50", "52", "240", "0", "9")
        self.assertIn("240 min.", json.loads(trace)["text"])

    def test_deterministic_archive_contains_only_cli_sources(self):
        other = self.directory / "different name" / "aim-release.pyz"
        self.python("-I", "-S", BUILDER, "--output", other)
        self.assertEqual(self.archive.read_bytes(), other.read_bytes())
        modules = ["LICENSE", "aim.py", *(path.relative_to(ROOT).as_posix()
                                          for path in (ROOT / "aim_lang").rglob("*.py"))]
        with ZipFile(other) as package:
            assets = ("__init__.py", "manifest.json", "lexicon.json", "features.json", "language.onnx",
                      "language.safetensors", "marks.onnx", "marks.safetensors", "notes.onnx")
            library = ("__init__.py", "biblioteka.py", "uczen.py", "mentor.py",
                       "zrodla.py", "qwen_local.py", "uczen.aim")
            for name in library:
                self.assertEqual(package.read("aim_library/" + name),
                                 (ROOT/"demos/biblioteka18"/name).read_text("utf8").encode())
            self.assertCountEqual(package.namelist(), ("__main__.py", *modules,
                                                      *("aim_library/" + n for n in library),
                                                      *("aim_demo/" + n for n in assets)))
            for name in assets:
                self.assertEqual(package.read("aim_demo/" + name), (ROOT/"examples/text9/model"/name).read_bytes())
            for filename in modules:
                expected = (ROOT / filename).read_text("utf-8").encode()
                self.assertEqual(package.read(filename), expected)

    def test_chat_from_isolated_archive(self):
        for backend in ("dictionary", "onnx", "safetensors"):
            answer = self.python("-I", self.archive, "chat", "--engine", backend,
                                 "--ask", "Czy jest nocleg w Toruniu?").decode("utf-8")
            self.assertIn("Hostel Nad Wisłą", answer)
            self.assertIn("wiersz 3", answer)

    def test_why_from_isolated_archive(self):
        source = ROOT / "examples/decisions/crate.aim"
        report = json.loads(self.python("-I", self.archive, "why", source,
                                        "--rows", source.with_suffix(".csv"), "--json"))
        self.assertEqual(report[1]["conditions"][3]["missing"], 1)

    def test_text_without_source_tree(self):
        src = self.directory / "sample.txt"
        src.write_text("W tej sprawie orzekl sad okregowy.", "utf8")
        rows = json.loads(self.python("-I", self.archive, "text", "scan", src, "--json"))
        self.assertIn("sąd", [r["suggestion"] for r in rows])

    def test_packaged_version_matches_source(self):
        expected = self.python("-B", ROOT / "aim.py", "--version")
        self.assertTrue(expected.startswith(b"AIM Language "))
        self.assertEqual(self.python("-I", self.archive, "--version"), expected)

    def test_promote_from_packaged_cli_after_removing_sources(self):
        project = ROOT / "examples" / "adaptive"
        for item in ("calibrate.aim", "factory.csv", "validation.csv"):
            shutil.copyfile(project / item, self.directory / item)

        def cli(*args):
            return self.python("-I", self.archive, *args)

        cli("build", "-O", "--stream", "calibrate.aim")
        for path in self.directory.glob("calibrate.sensor.*"):
            path.unlink()
        (self.directory / "calibrate.aim").unlink()
        (self.directory / "factory.csv").unlink()
        for ext in (".onnx", ".safetensors"):
            original = "calibrate.opt.stream" + ext
            state = original + ".state"
            args = ("promote", original, state, "--model", "sensor", "--validate",
                    "validation.csv", "--threshold", "80", "--json")
            cli("run", original, "--save-state", state, "--bytes", "100", "1")
            result = subprocess.run([sys.executable, "-I", self.archive, *args, "--per-class"],
                                    cwd=self.directory, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 1)
            self.assertFalse(json.loads(result.stdout)["ok"])
            self.assertFalse((self.directory / ("calibrate.opt.stream.learned" + ext)).exists())
            report = json.loads(cli(*args))
            self.assertEqual(report["audit"]["changed_values"], 4)
            (self.directory / state).unlink()
            self.assertEqual(cli("run", report["output"], "--bytes", "100", "255"), b"1\n")
            self.assertEqual(cli("run", original, "--bytes", "100", "255"), b"0\n")

    def test_isolated_training_optimized_build_and_inference(self):
        data = self.directory / "train.csv"
        data.write_text("x,label\n0,0\n16,0\n239,1\n255,1\n", encoding="utf-8")
        source = self.directory / "próba.aim"
        source.write_text("""
            model gate { input 1 output 2 }
            train gate from "train.csv" { epochs 250 learning_rate 0.5 }
            print "Cześć! "
            for b in input { print gate(b) }
        """, encoding="utf-8")
        log = self.python("-I", self.archive, "build", "-O", source.name)
        self.assertIn("próba.opt.safetensors".encode(), log)
        self.python("-I", self.archive, "inspect", "próba.gate.onnx")
        source.unlink()
        data.unlink()
        for ext in ("safetensors", "onnx"):
            source.with_suffix(".gate." + ext).unlink()
        for ext in ("safetensors", "onnx"):
            with self.subTest(ext=ext):
                result = self.python("-I", self.archive, "run", "próba.opt." + ext,
                                     "--bytes", "255", "0", "16", "239")
                self.assertEqual(result, "Cześć! 1001".encode())
