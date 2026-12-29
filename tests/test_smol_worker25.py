"""Job lifetime checks using only this test's short-lived Python children."""

from contextlib import ExitStack
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from tools.qwen4 import smol_worker as worker


_ROOT = Path(__file__).resolve().parents[1]
_READY = """
import os, sys
sys.path.insert(0, sys.argv[1])
from tools.qwen4.smol_worker import process_created
print(os.getpid(), os.getppid(), process_created(os.getpid()), flush=True)
print(input(), flush=True)
"""


class Parameters(unittest.TestCase):
    def test_invalid_input_never_starts_a_process(self):
        for pid in (0, -1, 2**32, True, 1.0, "1"):
            with self.assertRaises(ValueError):
                worker.process_created(pid)
        with patch.object(subprocess, "Popen") as start:
            for timeout in (0, -1, False, float("inf"), float("nan")):
                with self.assertRaises(ValueError), worker.supervised([], None, timeout):
                    self.fail("invalid deadline accepted")
            start.assert_not_called()

    @unittest.skipIf(os.name == "nt", "Windows supports jobs")
    def test_no_unprotected_non_windows_fallback(self):
        with self.assertRaises(OSError), worker.supervised([], None):
            self.fail("unsupported supervisor")


@unittest.skipUnless(os.name == "nt", "Windows Job Objects")
class WindowsSupervisor(unittest.TestCase):
    def test_launcher_and_interpreter_filetime_parent_and_membership(self):
        for executable in dict.fromkeys((sys.executable, sys._base_executable)):
            cmd = [executable, "-B", "-S", "-c", _READY, str(_ROOT)]
            with self.subTest(executable=executable), worker.supervised(cmd, subprocess.DEVNULL, 10) as proc:
                self.assertIsInstance(proc, subprocess.Popen)
                self.assertEqual(worker.process_created(proc.pid), proc.launcher_created)
                pid, ppid, born = map(int, proc.stdout.readline().split())
                self.assertEqual(worker.process_created(pid), born)
                self.assertEqual(worker.verify_worker(proc, pid, ppid, born), born)
                with self.assertRaises(ValueError):
                    worker.verify_worker(proc, pid, pid, born)
                with self.assertRaises(ValueError):
                    worker.verify_worker(proc, pid, ppid, born + 1)
                with self.assertRaises(ValueError):
                    worker.verify_worker(proc, pid, ppid, float(born))
                # Claiming the launcher as parent cannot put our supervisor in its job.
                with self.assertRaisesRegex(ValueError, "outside"):
                    worker.verify_worker(proc, os.getpid(), proc.pid, worker.process_created(os.getpid()))
                proc.stdin.write("finish\n")
                proc.stdin.flush()
                self.assertEqual(proc.stdout.readline().strip(), "finish")
                self.assertEqual(proc.wait(timeout=5), 0)
            self.assertTrue(proc.stdin.closed and proc.stdout.closed)

    def test_suspend_setup_failure_aborts_before_entering_context(self):
        cmd = [sys._base_executable, "-B", "-S", "-c", "pass"]
        with patch.object(worker, "_resume", side_effect=OSError("resume failed")):
            with self.assertRaisesRegex(OSError, "resume failed"), worker.supervised(cmd, subprocess.DEVNULL):
                self.fail("uncontrolled process reached the caller")

    def test_deadline_kills_descendant_holding_stdout_after_launcher_exits(self):
        # A finite sleep also bounds this test if descendant cleanup regresses.
        grandchild = "import os,time; print(os.getpid(), flush=True); time.sleep(8)"
        launcher = """
import subprocess, sys
subprocess.Popen([sys.executable, "-B", "-S", "-c", sys.argv[1]],
                 stdin=subprocess.DEVNULL, stdout=sys.stdout, stderr=sys.stderr)
input()
"""
        cmd = [sys._base_executable, "-B", "-S", "-c", launcher, grandchild]
        k = worker._kernel()
        with ExitStack() as stack:
            with self.assertRaises(TimeoutError), worker.supervised(cmd, subprocess.DEVNULL, 3) as proc:
                pid = int(proc.stdout.readline())
                handle = stack.enter_context(worker._owned(k.OpenProcess(worker._QUERY, False, pid)))
                worker.verify_worker(proc, pid, proc.pid, worker.process_created(pid))
                proc.stdin.write("exit\n")
                proc.stdin.flush()
                self.assertEqual(proc.wait(timeout=2), 0)
                self.assertEqual(k.WaitForSingleObject(handle, 0), 258)  # Still alive, holding stdout.
                self.assertEqual(proc.stdout.readline(), "")
            self.assertEqual(k.WaitForSingleObject(handle, 2000), 0)
            code = ctypes.c_uint32()
            self.assertTrue(k.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)))
            self.assertEqual(code.value, 1)  # TerminateJobObject, not the end of the sleep.
