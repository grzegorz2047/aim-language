"""AIM 3.1, 3.3, 3.6–4.0. Pliki, pomiary, adapter, audyt oraz testy poza repozytorium."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save

from aim_lang.core.audit import audit
from aim_lang.core.compiler import Program, compile_program
from examples.performance import bench
from aim_lang.frames.compiler import compile_frames
from aim_lang.frames.program import FrameProgram, FrameStream
from aim_lang.core.models import export_classifier
from aim_lang.core.profiling import inspect_file
from aim_lang.core.replacement import replace


ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "examples/frames"
ADAPT = ROOT / "examples/adaptive"


def make(name):
    return compile_frames((FRAMES / (name + ".aim")).read_text("utf8"), FRAMES)


class Workflow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, data=b"", rc=0, cli=ROOT / "aim.py"):
        result = subprocess.run([sys.executable, "-I" if cli.suffix == ".pyz" else "-B",
                                 cli, *args], input=data, capture_output=True,
                                cwd=self.root, timeout=60)
        self.assertNotIn(b"Traceback", result.stderr)
        self.assertEqual(result.returncode, rc, result.stderr)
        return result.stdout

    def files(self, name):
        for suffix, raw in zip((".safetensors", ".onnx"), make(name), strict=True):
            path = self.root / (name + suffix)
            path.write_bytes(raw)
            yield path

    def test_comparison_includes_whole_program(self):
        for case in ("press", "signal", "digits"):
            stats = bench.compare(case, [1], 1, "both")
            self.assertEqual(set(stats["rows"][0]["results"]), {"python", "numpy", "onnx", "sequential"})
        with self.assertRaises(ValueError):
            bench.measure(lambda _: b"bad", [b"x"], [b"y"])
        with self.assertRaises(ValueError):
            bench.inputs("press", 0, 0)
        self.assertEqual(bench.inputs("signal", 32, 7), bench.inputs("signal", 32, 7))

    def test_every_cut_and_fresh_fork(self):
        data = bytes([0, 16, 0, 0, 100, 5, 96, 7, 97, 7])
        answer = [(s + b"\n", 0) for s in (b"?", b"-", b"4", b"4", b"0")]
        for path in self.files("press"):
            state = self.root / (path.name + ".state")
            start = FrameStream.open(path)
            for i in range(len(data) + 1):
                working = start.fork()
                first = working.feed(data[:i])
                working.save_state(state)
                resumed = start.fork()
                resumed.load_state(state)
                self.assertEqual(resumed.rows, i // 2)
                self.assertEqual(len(resumed.tail), i % 2)
                self.assertEqual(resumed.feed(), [])
                self.assertEqual(first + resumed.feed(data[i:], final=True), answer)
                with self.assertRaises(ValueError):
                    resumed.feed(final=True)
                self.assertFalse(start.halted)
                self.assertEqual(start.rows, 0)
            start.feed(b"x")
            with self.assertRaisesRegex(ValueError, "Niepełna"):
                start.feed(final=True)
            self.assertEqual(start.tail, b"x")
            with self.assertRaises(ValueError):
                start.save_state(path)
            state.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                start.load_state(state)
            self.assertEqual(start.tail, b"x")

    def test_rows_are_independent_and_cli_preserves_atomicity(self):
        data = bytes([0, 0, 24, 4, 10, 0, 24, 4, 255, 1])
        for path in self.files("ratio"):
            session = FrameProgram.open(path)
            batch = np.frombuffer(data, np.uint8).reshape(-1, 2)
            result = session.run(batch)
            for a, b in zip(result, session.run(batch[::-1].copy()), strict=True):
                np.testing.assert_array_equal(a, b[::-1])
            self.assertEqual(result[2].tolist(), [0, 0, 3, 0, 0])
            self.assertEqual(result[1].tolist(), [0, 2, 0, 2, 4])
            self.assertEqual(self.cli("run", path, "--stdin", "--chunk-size", "2", data=data, rc=1), b"")
            raw = self.cli("run", path, "--stdin", "--rows-json", "--chunk-size", "1", data=data, rc=1)
            rows = list(map(json.loads, raw.splitlines()))
            self.assertEqual([r["row"] for r in rows], list(range(5)))
            self.assertEqual(rows[2], dict(row=2, status=3, bytes=[]))
            self.assertEqual(rows[3]["bytes"], list(b"6\n"))
            with self.assertRaises(ValueError):
                session.run(np.empty((1, 3), np.uint8))

    def test_state_is_saved_after_failed_row(self):
        for path in self.files("ratio"):
            for flags in ((), ("--live",)):
                with self.subTest(path=path.suffix, flags=flags):
                    state = self.root / f"{path.name}{len(flags)}.state"
                    raw = self.cli("run", path, "--rows-json", *flags, "--save-state", state,
                                   "--bytes", "8", "2", "8", "0", "10", "3", "4", rc=1)
                    self.assertEqual([json.loads(x)["status"] for x in raw.splitlines()], [0, 3, 0])
                    raw = self.cli("run", path, "--rows-json", "--resume", state, "--bytes", "2")
                    self.assertEqual(json.loads(raw), dict(row=3, status=0, bytes=list(b"2\n")))
            # Tryb tekstowy nie publikuje odpowiedzi, dlatego nie przesuwa też pozycji.
            state = self.root / (path.name + ".text")
            self.assertEqual(self.cli("run", path, "--save-state", state,
                                      "--bytes", "8", "2", "8", "0", "4", rc=1), b"")
            self.assertFalse(state.exists())

    def test_cli_build_batch_resume_and_archive(self):
        archive = self.root / "aim.pyz"
        subprocess.run([sys.executable, "-I", "-S", ROOT / "tools/package_aim.py",
                        "--output", archive], check=True)
        src = self.root / "pairs.aim"
        shutil.copyfile(FRAMES / "ratio.aim", src)
        self.cli("check", src, cli=archive)
        self.cli("build", "--target", "frames", src, cli=archive)
        self.assertEqual(self.cli("verify", src, "--bytes", "12", "4", cli=archive), b"3\n")
        src.unlink()
        for ext in (".onnx", ".safetensors"):
            path = src.with_suffix(ext)
            state = self.root / (path.name + ".state")
            self.assertEqual(json.loads(self.cli("inspect", path, "--json", cli=archive))["width"], 2)
            self.assertEqual(self.cli("run", path, "--bytes", "42", "--save-state", state, cli=archive), b"")
            self.assertEqual(self.cli("run", path, "--resume", state, "--bytes", "2", cli=archive), b"21\n")
            self.assertEqual(self.cli("run", path, "--bytes", "42", cli=archive, rc=1), b"")
        for name in ("calibrate.aim", "factory.csv"):
            shutil.copyfile(ADAPT / name, self.root / name)
        f = self.root / "site.aim"
        f.write_text((FRAMES / "signal.aim").read_text("utf8").replace("../adaptive/", ""), "utf8")
        self.cli("train", f, cli=archive)
        self.assertTrue((self.root / "site.sensor.onnx").is_file())
        self.cli("train", f, "--batch", "4", cli=archive)
        self.assertEqual(inspect_file(self.root / "site.sensor.batch4.onnx")["batch"], "4")
        self.cli("train", "calibrate.aim", "--batch", "4", cli=archive)
        session = bench.ort_session((self.root / "calibrate.sensor.batch4.onnx").read_bytes())
        self.assertEqual(session.get_inputs()[0].shape, [4, 1])
        for ext in (".safetensors", ".onnx"):
            self.assertEqual(inspect_file(self.root / ("calibrate.sensor.batch4" + ext))["batch"], "4")

    def test_replace_audit_and_state_binding(self):
        src = (FRAMES / "signal.aim").read_text("utf8").replace("factory.csv", "site.csv")
        alternative = Program(src.split("frame sample")[0] + "print sensor(0)", FRAMES)
        compile_program(alternative)
        model = alternative.trained["sensor"]
        fresh = self.root / "new.safetensors"
        fresh.write_bytes(export_classifier(model.layers, model.contract)[0])
        for path in self.files("signal"):
            info = inspect_file(path)
            self.assertEqual(info["format_version"], "4")
            self.assertEqual(info["models"]["sensor"]["policy"], "replaceable")
            state = self.root / (path.name + ".state")
            FrameStream.open(path).save_state(state)
            updated = replace(path, "sensor", fresh)
            self.assertTrue(audit(path, updated, name="sensor", require_change=True)["ok"])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                FrameStream.open(updated).load_state(state)
            self.assertNotEqual(FrameStream.open(path).feed(bytes(range(256))),
                                FrameStream.open(updated).feed(bytes(range(256))))
        for path in self.files("press"):
            with self.assertRaisesRegex(ValueError, "immutable"):
                replace(path, "presses", fresh)

    def test_csv_rows_are_numbered_and_reject_bad_bytes_atomically(self):
        csv = self.root / "fields.csv"
        for path in self.files("ratio"):
            csv.write_text("0,0\n9,3\n4,0\n", "utf-8-sig")
            data = self.cli("run", path, "--rows", csv, rc=1)
            self.assertEqual(list(map(json.loads, data.splitlines())),
                             [dict(row=0, line=1, status=0, bytes=[]), dict(row=1, line=2, status=0, bytes=[51, 10]),
                              dict(row=2, line=3, status=3, bytes=[])])
            for row in ("1,256", "1", "3,3,1", "1,2.1"):
                csv.write_text("1,1\n" + row, "utf8")
                proc = subprocess.run([sys.executable, ROOT / "aim.py", "run", path, "--rows", csv],
                                      capture_output=True, timeout=30)
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(proc.stdout, b"")
                self.assertIn(b"Wiersz 2", proc.stderr)

    def test_incomplete_json_preserves_completed_rows(self):
        for path in self.files("ratio"):
            for options in ((), ("--live",)):
                data = self.cli("run", path, "--rows-json", *options, "--bytes",
                                "8", "2", "10", "3", "4", rc=1)
                self.assertEqual([json.loads(r)["row"] for r in data.splitlines()], [0, 1])
            self.assertEqual(self.cli("run", path, "--bytes", "8", "2", "4", rc=1), b"")
        data = self.cli("verify", FRAMES / "ratio.aim", "--rows-json", "--bytes", "8", "2", "4", rc=1)
        self.assertEqual(json.loads(data)["bytes"], [52, 10])
        proc = subprocess.run([sys.executable, ROOT / "aim.py", "run", self.root / "no.onnx",
                               "--rows", "input.csv"], capture_output=True, timeout=30)
        self.assertIn(b"Nie znaleziono modelu", proc.stderr)

    def test_user_cases_in_packaged_compiler(self):
        archive = self.root / "aim.pyz"
        from tools.package_aim import build
        build(archive)
        cases = FRAMES / "ratio.test.csv"
        self.assertEqual(self.cli("test", FRAMES / "ratio.aim", cases, cli=archive).strip(), b"5/5 zgodne")
        invalid = self.root / "bad.csv"
        invalid.write_text('8 2,"9\\n"\n', encoding="utf8")
        proc = subprocess.run([sys.executable, "-I", archive, "test", FRAMES / "ratio.aim", invalid],
                              capture_output=True, cwd=self.root, timeout=30)
        self.assertEqual(proc.returncode, 1)
        self.assertIn(b"wiersz 1", proc.stderr)
        self.assertIn(b"SafeTensors", proc.stderr)
        self.assertIn(b"ONNX", proc.stderr)

    def test_reject_altered_constants(self):
        for path in self.files("signal"):
            changed = self.root / ("other" + path.suffix)
            if path.suffix == ".onnx":
                import onnx
                m = onnx.load(path)
                m.graph.name += "-changed"
                changed.write_bytes(m.SerializeToString())
            else:
                from aim_lang.core.replacement import load_safe_program
                t, meta = load_safe_program(path)
                changed.write_bytes(save(t, metadata={**meta, "extra": "changed"}))
            self.assertFalse(audit(path, changed, name="sensor")["ok"])
