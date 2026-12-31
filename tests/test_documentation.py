"""Compile and run the AIM examples readers can copy from Markdown."""

import json
from pathlib import Path
import re
import unittest

import numpy as np
import onnxruntime as ort

from aim_lang.records.extensions import compile_pair
from aim_lang.core.compiler import compile_source
from aim_lang.core.onnx_export import export_onnx
from aim_lang.core.runtime import infer


ROOT = Path(__file__).resolve().parents[1]
OPEN = re.compile(r"^ {0,3}```aim[ \t]*$", re.MULTILINE)
CLOSE = re.compile(r"^ {0,3}```[ \t]*$", re.MULTILINE)


class DocumentationTests(unittest.TestCase):
    def comment(self, text, label, default=None):
        prefix = re.match(rf"\s*<!--\s*{label}:\s*", text)
        if prefix is None:
            if default is None:
                self.fail(f'Missing <!-- {label}: "..." --> after AIM example')
            return default, text
        value, end = json.JSONDecoder().raw_decode(text, prefix.end())
        self.assertIsInstance(value, str)
        rest = text[end:].lstrip()
        self.assertTrue(rest.startswith("-->"), f"Invalid {label} comment")
        return value.encode("utf-8"), rest[3:]

    def check_examples(self, path):
        text = path.read_text(encoding="utf-8")
        openings = list(OPEN.finditer(text))
        for start in openings:
            with self.subTest(file=path.name, line=text.count("\n", 0, start.start()) + 1):
                end = CLOSE.search(text, start.end())
                self.assertIsNotNone(end, "Unclosed AIM code block")
                source = text[start.end() + 1:end.start()]
                expected, rest = self.comment(text[end.end():], "output")
                data, _ = self.comment(rest, "input", default=b"")
                weights = compile_source(source, base_dir=ROOT)
                self.assertEqual(infer(weights, data), expected)

                options = ort.SessionOptions()
                options.intra_op_num_threads = options.inter_op_num_threads = 1
                session = ort.InferenceSession(
                    export_onnx(weights), options, providers=["CPUExecutionProvider"]
                )
                result, *status = session.run(None, {"input": np.frombuffer(data, np.uint8)})
                if status:
                    self.assertEqual(status[0].item(), 0)
                self.assertEqual(result.tobytes(), expected)
        return len(openings)

    def test_numbers_guide(self):
        self.assertGreater(self.check_examples(ROOT / "docs" / "liczby.md"), 0)

    def test_functions_guide(self):
        self.assertGreater(self.check_examples(ROOT / "docs" / "funkcje.md"), 0)

    def test_memory_guide(self):
        self.assertGreater(self.check_examples(ROOT / "docs" / "pamiec.md"), 0)

    def test_models_guide(self):
        self.assertGreater(self.check_examples(ROOT / "docs" / "modele.md"), 0)

    def test_hybrid_guide(self):
        self.assertGreater(self.check_examples(ROOT / "docs" / "hybrydy.md"), 0)

    def test_training_guide(self):
        self.assertGreater(self.check_examples(ROOT / "docs" / "trening.md"), 0)

    def test_language_specification(self):
        self.assertGreater(self.check_examples(ROOT / "docs" / "specyfikacja.md"), 0)

    def test_readme(self):
        self.assertGreater(self.check_examples(ROOT / "README.pl.md"), 0)
        self.assertGreater(self.check_examples(ROOT / "README.md"), 0)

    def test_translated_examples(self):
        for page in sorted((ROOT / "docs/en").glob("*.md")):
            with self.subTest(page=page.name):
                self.check_examples(page)

    def test_first_example_is_the_readme_program(self):
        guide = (ROOT / "README.pl.md").read_text("utf8")
        code = re.search(r"```aim-record\n(.*?)```", guide, re.S)[1]
        cases = re.search(r"```csv\n(.*?)```", guide, re.S)[1]
        published = (ROOT / "examples/dostawa.aim").read_text("utf8")
        self.assertEqual("".join(line for line in published.splitlines(True) if not line.startswith("#")).strip(), code.strip())
        for raw, ext in zip(compile_pair(published, ROOT / "examples"), (".safetensors", ".onnx")):
            self.assertEqual(raw, (ROOT / "examples" / ("dostawa" + ext)).read_bytes(), ext)
        self.assertEqual((ROOT / "examples/dostawa.test.csv").read_text("utf8").strip(), cases.strip())

    def test_examples_from_the_old_readme(self):
        self.assertGreater(self.check_examples(ROOT / "docs/jezyk-w-przykladach.md"), 0)

    def test_readme_delivery_from_rule_to_offline_form(self):
        import subprocess
        import sys
        from tempfile import TemporaryDirectory

        guide = (ROOT / "README.pl.md").read_text("utf8")
        source, = re.findall(r"```aim-record\n(.*?)\n```", guide, re.S)
        csv, = re.findall(r"```csv\n(.*?)\n```", guide, re.S)
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "dostawa.aim").write_text(source, "utf8")
            (path / "dostawa.test.csv").write_text(csv, "utf8")
            for command in ("test dostawa.aim dostawa.test.csv",
                            "pack dostawa.aim --examples dostawa.test.csv -o dostawa.html", "build dostawa.aim"):
                self.assertRegex(guide, rf"aim {re.escape(command)}[\n`]")
                out = subprocess.check_output([sys.executable, ROOT / "aim.py", *command.split()],
                                              cwd=path, encoding="utf8", timeout=60)
                if command.startswith("test "):
                    self.assertEqual(out.strip(), "3/3 zgodne")
            self.assertTrue((path / "dostawa.onnx").is_file())
            form = (path / "dostawa.html").read_text("utf8")
            self.assertIn('"examples":[[243,1],[244,1],[245,1]]', form)

    def test_skipped_guide_matches_cli(self):
        import subprocess
        import sys

        guide = (ROOT / "docs/aim-222.md").read_text("utf8")
        skipped, = re.findall(r"```json\n(.*?)\n```", guide, re.S)
        args = ["test", "demos/tekst172", "-k", "numery", "--json"]
        report = json.loads(subprocess.check_output([sys.executable, ROOT / "aim.py", *args],
                                                     cwd=ROOT, timeout=60))
        self.assertEqual(report["total"], 10)
        self.assertEqual(report["skipped"], [json.loads(skipped)])
        self.assertIn(" ".join(report["skipped"][0]["args"]), guide)

    def test_unit_test_guide(self):
        from tempfile import TemporaryDirectory
        from aim_lang.core.program_tests import test_units

        text = (ROOT / "docs/test-programu.md").read_text(encoding="utf-8")
        module, = re.findall(r"```aim\n(.*?)\n```", text, re.S)
        suites = re.findall(r"```aim-test\n(.*?)\n```", text, re.S)
        self.assertEqual(len(suites), 3)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "przyklad.test.aim"
            path.with_name("paczka.aim").write_text(module, encoding="utf-8")
            for suite, expected in zip(suites, (2, 3, 6), strict=True):
                path.write_text(suite, encoding="utf-8")
                self.assertEqual(test_units(path), expected)

    def test_playground_project(self):
        from tempfile import TemporaryDirectory
        guide = (ROOT / "docs/playground.md").read_text(encoding="utf-8")
        library, main = re.findall(r"```aim-project\n(.*?)\n```", guide, re.S)
        with TemporaryDirectory() as directory:
            (Path(directory) / "lib.aim").write_text(library, encoding="utf-8")
            self.assertEqual(infer(compile_source(main, base_dir=Path(directory)), b""), b"14")

    def test_optional_fields_guide(self):
        from aim_lang.records.resolve import resolve
        guide = (ROOT / "docs/braki.md").read_text(encoding="utf-8")
        meal, shift = re.findall(r"```aim-decide\n(.*?)\n```", guide, re.S)
        self.assertEqual(resolve(meal, {"minutes": 50})["choice"], 2)
        self.assertEqual(resolve(meal, {"oven": 0})["status"], "SPLIT")
        values = dict(start=1320, finish=1800, pause_start=1425, end_clock=15)
        self.assertEqual(resolve(shift, dict(values, taken=1))["cost_min"], 450)
        self.assertEqual(resolve(shift, values)["status"], "SPLIT")

    def test_record_guides(self):
        from aim_lang.records.extensions import compile_pair
        from aim_lang.frames.program import FrameProgram

        # Record examples use rows of bytes and three output ports in both formats.
        cases = {
            "kolumny.md": ([[8, 0, 0, 3, 0, 0], [1, 0, 0, 0, 1, 0], [0]*6], [1, 2, 0]),
            "schemat.md": ([[244, 1, 0], [0, 0, 0]], [1, 2]),
        }
        for guide, (rows, expected) in cases.items():
            with self.subTest(guide=guide):
                text = (ROOT / "docs" / guide).read_text(encoding="utf-8")
                source, = re.findall(r"```aim-record\n(.*?)\n```", text, re.S)
                for raw, suffix in zip(compile_pair(source), (".safetensors", ".onnx"), strict=True):
                    output, length, status = FrameProgram(raw, suffix).run(np.array(rows, np.uint8))
                    self.assertEqual(status.tolist(), [0]*len(rows))
                    self.assertEqual(length.tolist(), [1]*len(rows))
                    self.assertEqual(output.tolist(), [[n] for n in expected])

    def test_assistant_guides(self):
        from aim_lang.assistant.facts import parse, validate
        from aim_lang.assistant.project import step, trace
        guide = (ROOT / "docs/fakty-21.md").read_text(encoding="utf-8")
        blocks = re.findall(r"```aim-assistant\n(.*?)\n```", guide, re.S)
        cases = [
            ("dojazd", "Na którym przystanku wysiąść dla grupy B?", ["B7", "SB7"]),
            ("zwroty", "Gdzie oddać grę po zamknięciu w filii Rynek?", ["R4", "I2"]),
        ]
        for block, (name, question, expected) in zip(blocks, cases, strict=True):
            with self.subTest(program=name):
                path = ROOT / "demos" / (name + "21") / (name + ".aim")
                example = path.read_text("utf8")
                self.assertIn(block.strip(), example)
                self.assertEqual(parse(example[:example.index(block.strip())] + block), validate(path)["plan"])
                result = step(path, {}, question, "2027-01-12", personal=False)
                self.assertEqual(trace(result)["claims"], expected)

    def test_binding_tutorial(self):
        import tempfile
        from aim_lang.assistant.binding_tests import run
        guide = (ROOT / "docs/testy-wiazan-221.md").read_text("utf8")
        demo = ROOT / "demos/dojazd221"
        sample, = re.findall(r"```json\n(.*?)\n```", guide, re.S)
        fragment, = re.findall(r"```text\n(.*?)\n```", guide, re.S)
        self.assertIn(fragment, (demo / "dojazd.aim").read_text("utf8"))
        with tempfile.TemporaryDirectory() as folder:
            suite = Path(folder) / "moja-proba.json"
            suite.write_text(sample, "utf8")
            self.assertTrue(run(demo / "binding.json", suite)["ok"])

    def test_other_guides(self):
        for path in (ROOT / "docs").glob("*.md"):
            if path.name not in ("liczby.md", "funkcje.md", "pamiec.md", "modele.md",
                                 "hybrydy.md", "trening.md", "specyfikacja.md"):
                self.check_examples(path)
