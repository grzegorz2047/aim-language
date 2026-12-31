"""Interruptions and exclusive reports for the CPU comparator, without a model."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.qwen4 import qwen2_compare32 as bench


class InterruptedComparison(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "results"
        self.args = ["--threads", "1", "--steps", "1", "--pairs", "2", "--out", str(self.out)]
        for field in ("ref", "aim", "gguf", "plan", "prompt"):
            file = self.root / field
            file.touch()
            self.args.extend(["--" + field, str(file)])

    def fail_run(self, *args):
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            self.assertEqual(bench.main([*self.args, *args]), 2)
        self.assertEqual(out.getvalue(), "")
        self.assertTrue(err.getvalue())
        return err.getvalue()

    def failure(self, kind, file="report.json"):
        report = json.loads((self.out / file).read_bytes())
        self.assertEqual(report["decision"], "error")
        self.assertFalse(report["accepted"])
        self.assertEqual(report["error_kind"], kind)
        self.assertTrue(report["error"])
        self.assertNotIn("prefill", report)
        self.assertNotIn("decode", report)
        return report

    def test_timeout_kills_and_waits_for_one_process_in_warmup(self):
        real_popen = subprocess.Popen
        children = []

        def sleeping_child(command, **kwargs):
            proc = real_popen([sys.executable, "-B", "-c", "import time; time.sleep(10)"], **kwargs)
            children.append(proc)
            return proc

        with patch.object(bench.subprocess, "Popen", side_effect=sleeping_child):
            self.fail_run("--timeout", "0.15")
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].returncode)
        self.assertNotEqual(children[0].returncode, 0)
        report = self.failure("timeout")
        self.assertEqual(report["timeout_s"], .15)
        self.assertEqual(len(report["runs"]), 1)
        run = report["runs"][0]
        self.assertTrue(run["warmup"])
        self.assertEqual(run["arm"], "ref")
        self.assertGreater(run["elapsed_s"], 0)

    def test_interrupt_retains_completed_arm_and_partial_stderr(self):
        def child(cmd, **kwargs):
            self.assertEqual(kwargs["timeout"], 900)
            if Path(cmd[0]).name == "aim":
                kwargs["stderr"].write(b"partial")
                raise KeyboardInterrupt
            Path(cmd[-1]).write_bytes(struct.pack("=ff", 1., 1.))
            metrics = dict(steps=1, ids=[0, 0], n_prompt=1, vocab=1,
                           load_s=0, prefill_s=1., decode_s=1., peak_kib=1)
            kwargs["stdout"].write(json.dumps(metrics).encode())
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(bench.subprocess, "run", side_effect=child) as run:
            self.fail_run("--warmup", "0")
        self.assertEqual(run.call_count, 2)
        report = self.failure("interrupted")
        self.assertIn("Ctrl+C", report["error"])
        self.assertEqual(len(report["runs"]), 2)
        first, second = report["runs"]
        self.assertTrue(first["same_logits"])
        self.assertEqual((self.out / second["stderr"]).read_bytes(), b"partial")
        self.assertNotIn("returncode", second)

    def test_late_interrupt_cannot_leave_a_pass(self):
        def interrupted(args, report):
            report.update(decision="pass", prefill={"decision": "pass"})
            raise KeyboardInterrupt

        with patch.object(bench, "_benchmark", side_effect=interrupted):
            self.fail_run()
        self.failure("interrupted")

    def test_foreign_report_is_left_intact(self):
        def interrupted(args, report):
            (self.out / "report.json").write_bytes(b"other process")
            raise KeyboardInterrupt

        with patch.object(bench, "_benchmark", side_effect=interrupted):
            self.assertIn("measurement-error.json", self.fail_run())
        self.assertEqual((self.out / "report.json").read_bytes(), b"other process")
        self.failure("interrupted", "measurement-error.json")

    def test_existing_directory_never_receives_error_files(self):
        self.out.mkdir()
        self.fail_run()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_invalid_timeouts_refused_before_any_run(self):
        with patch.object(bench.subprocess, "run") as child:
            for value in ("0", "-1", "inf", "nan"):
                with self.subTest(value=value):
                    self.fail_run("--timeout", value)
            child.assert_not_called()
        self.assertFalse(self.out.exists())
