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
        modules = (
            "aim_lang/__init__.py", "aim_lang/net/__init__.py", "aim_lang/net/build.py", "aim_lang/net/cli.py",
            "aim_lang/net/convert.py", "aim_lang/net/discover.py", "aim_lang/net/external.py",
            "aim_lang/net/matrix.py", "aim_lang/net/memory.py", "aim_lang/net/modules.py",
            "aim_lang/net/multi.py", "aim_lang/net/ops.py", "aim_lang/net/outer.py",
            "aim_lang/net/syntax.py", "aim_lang/net/verify.py",
            "aim_lang/learn/__init__.py", "aim_lang/learn/diff.py", "aim_lang/learn/evolve.py",
            "aim_lang/learn/evolve_model.py", "aim_lang/learn/generations.py",
            "aim_lang/learn/generations_chat.py", "aim_lang/learn/generations_model.py",
            "aim_lang/learn/project.py", "aim_lang/learn/route.py",
            "aim_lang/tools/__init__.py", "aim_lang/tools/actions.py", "aim_lang/tools/cost.py",
            "aim_lang/tools/cost_eval.py", "aim_lang/tools/cost_int.py", "aim_lang/tools/csv_lookup.py",
            "aim_lang/tools/history.py", "aim_lang/tools/page.py", "aim_lang/tools/page_decide.py",
            "aim_lang/tools/page_sequence.py", "aim_lang/tools/serve.py", "aim_lang/tools/table.py",
            "aim_lang/tools/table_page.py", "aim_lang/tools/tool.py", "aim_lang/tools/transport.py",
            "aim_lang/tools/wasm.py",
            "aim_lang/assistant/__init__.py", "aim_lang/assistant/binding.py",
            "aim_lang/assistant/binding_pack.py", "aim_lang/assistant/binding_tests.py",
            "aim_lang/assistant/cli.py", "aim_lang/assistant/core.py", "aim_lang/assistant/dialog.py",
            "aim_lang/assistant/dialog_js.py", "aim_lang/assistant/discovery.py",
            "aim_lang/assistant/facts.py", "aim_lang/assistant/pack.py", "aim_lang/assistant/project.py",
            "aim_lang/assistant/project_cli.py", "aim_lang/assistant/refresh.py",
            "aim_lang/assistant/replace.py", "aim_lang/assistant/semantic.py",
            "aim_lang/assistant/sources.py", "aim_lang/assistant/sources_cli.py",
            "aim_lang/assistant/sources_model.py",
            "aim_lang/chat/__init__.py", "aim_lang/chat/bundle.py", "aim_lang/chat/candidate.py",
            "aim_lang/chat/memory.py", "aim_lang/chat/model.py", "aim_lang/chat/reader.py",
            "aim_lang/chat/session.py", "aim_lang/chat/study.py", "aim_lang/text/__init__.py",
            "aim_lang/text/assets.py", "aim_lang/text/cli.py", "aim_lang/text/editor.py",
            "aim_lang/text/model.py", "aim_lang/text/profile.py", "aim_lang/text/queue.py",
            "aim_lang/text/studio.py", "aim_lang/text/train.py", "aim_lang/text/tune.py",
            "aim_lang/weights/__init__.py", "aim_lang/weights/archive.py", "aim_lang/weights/cli.py",
            "aim_lang/weights/filters.py", "aim_lang/weights/gguf.py", "aim_lang/weights/quant.py",
            "aim_lang/weights/rules.py",
            "aim_reader17.py",
            "aim_guard17.py",
            "aim_notes15.py",
            "aim_text.py", "aim_text_profile.py", "aim_chat.py", "aim_memory_candidate.py",
            "aim_facts21.py", "aim_sources19.py", "aim_semantic20.py",
            "aim_wasm.py", "aim_http16.py",
            "aim_generations_model.py", "aim_learn17.py", "aim_generations_chat.py", "aim_diff13.py",
            "aim_cost.py",
            "aim_schema.py", "aim_values.py", "aim_measures.py",
            "aim_agreement.py",
            "aim_probe.py",
            "aim_device.py",
            "aim_evidence.py", "aim_resolve.py", "aim_offers.py",
            "aim_bundle.py",
            "aim_batch.py", "aim_pipeline.py", "aim_raster.py", "generation.py", "generation_model.py",
            "generation_onnx.py", "generation_lab.py", "aim_extensions.py", "aim_records.py",
            "decisions.py", "axes.py", "axes_onnx.py", "aim_why.py", "onnx_safety.py", "recognition.py", "recognition_graph.py", "recognition_runtime.py",
            "recognition_report.py", "program_tests.py", "planner.py", "planner_graph.py",
            "planner_graph_onnx.py", "planner_training.py", "LICENSE", "frame_io.py",
            "frame_ir.py", "frame_compiler.py", "frame_onnx.py", "aim.py",
            "compiler.py", "integers.py", "memory.py", "model_onnx.py",
            "models.py", "network.py", "onnx_export.py", "optimizer.py",
            "runtime.py", "syntax.py", "training.py", "sparse.py",
            "streaming.py", "contracts.py", "evaluation.py", "replacement.py",
            "audit.py", "onnx_learning.py", "tuning.py", "promotion.py",
            "profiling.py",
        )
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
