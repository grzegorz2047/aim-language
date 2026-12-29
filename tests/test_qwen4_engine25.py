"""Kontrola cyklu życia CPU z atrapą DLL bez modelu i bibliotek llama.cpp."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np
from tools.qwen4 import build_engine


def fake_engine(dll):
    # Osobny moduł i blokada dla każdego testu, także na platformach bez Win32.
    path = Path(build_engine.__file__).with_name("engine.py")
    spec = spec_from_file_location("tools.qwen4._test_engine", path)
    module = module_from_spec(spec)
    with (patch.object(build_engine, "library_dir", return_value=path.parent),
          patch.object(build_engine, "verify_runtime"),
          patch.object(os, "add_dll_directory", create=True),
          patch.object(ctypes, "CDLL", return_value=dll)):
        spec.loader.exec_module(module)
    return module


class EngineLifetime(unittest.TestCase):
    def setUp(self):
        self.dll = Mock()
        self.dll.start.return_value = 8
        self.dll.run.return_value = 0
        self.engine = fake_engine(self.dll)
        self.cpu = self.engine.CPU(__file__, n_ctx=4)

    def assert_busy_during(self, function, operation):
        entered, resume = Event(), Event()

        def stalled(*args):
            entered.set()
            self.assertTrue(resume.wait(5))
            if function is self.dll.encode:
                ctypes.c_int32.from_address(args[2]).value = 1  # bufor NumPy wywołującego
                return 1
            return function.return_value

        with patch.object(function, "side_effect", stalled), ThreadPoolExecutor(1) as pool:
            result = pool.submit(operation)
            try:
                self.assertTrue(entered.wait(5))
                for other in (lambda: self.cpu.infer([1]), lambda: self.cpu.tokens("x"),
                              lambda: self.cpu.piece(1), lambda: self.cpu.is_eog(1),
                              self.cpu.close):
                    with self.assertRaisesRegex(RuntimeError, "busy"):
                        other()
            finally:
                resume.set()
            result.result(timeout=5)

    def test_inference_owns_context_before_tokenization_and_through_decode(self):
        with self.cpu as c:
            self.assert_busy_during(self.dll.encode, lambda: c.infer("x"))
            self.assertEqual(c.used, 1)
            self.assert_busy_during(self.dll.run, lambda: c.infer(np.array([3, 4]), reset=False))
            self.assertEqual(c.used, 3)
            self.assertEqual(self.dll.run.call_count, 2)
            self.dll.stop.assert_not_called()
        self.dll.stop.assert_called_once()

    def test_exit_during_decode_closes_after_last_native_call(self):
        entered, resume = Event(), Event()

        def stalled(*args):
            entered.set()
            self.assertTrue(resume.wait(5))
            return 0

        self.dll.run.side_effect = stalled
        with ThreadPoolExecutor(1) as pool:
            try:
                with self.cpu as c:
                    result = pool.submit(c.infer, [1])
                    self.assertTrue(entered.wait(5))
                self.dll.stop.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, "busy"):
                    self.cpu.close()
            finally:
                resume.set()
            result.result(timeout=5)
        self.dll.stop.assert_called_once()
        self.assertEqual(self.cpu.v, 0)
        with self.engine.CPU(__file__) as other:
            self.assertEqual(other.v, 8)

    def test_interrupt_in_observer_takes_priority_over_decode_error(self):
        def observe(ids, n, callback, logits, reset):
            self.assertEqual(callback(ctypes.pointer(self.engine._Event())), 0)
            return -5

        self.dll.run.side_effect = observe
        with patch.object(self.engine, "_inspect", side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt), self.cpu as c:
                c.infer([1])
        self.dll.stop.assert_called_once()
        self.assertFalse(self.engine._open)

    def test_signal_at_ctypes_entry_in_isolated_process(self):
        # Both interrupt_main and callback dispatch happen in C before the
        # interpreter gets another chance to check for pending signals.
        code = """
import ctypes
from functools import partial
from operator import call
from _thread import interrupt_main
from unittest.mock import Mock
from tests.test_qwen4_engine25 import fake_engine
from pathlib import Path
dll = Mock()
dll.start.return_value = 8
engine = fake_engine(dll)
def run(ids, n, cb, logits, reset):
    event = ctypes.pointer(engine._Event())
    _, ok = list(map(call, [interrupt_main, partial(cb, event)]))
    return 0 if ok == 1 else -5
dll.run.side_effect = run
try:
    with engine.CPU(Path('tools/qwen4/engine.py')) as cpu:
        cpu.infer([1])
except KeyboardInterrupt:
    assert dll.stop.call_count == 1 and not engine._open
else:
    raise AssertionError('lost Ctrl+C')
"""
        child = subprocess.run([sys.executable, "-B", "-c", code], timeout=15,
                               cwd=Path(__file__).resolve().parents[1], capture_output=True)
        self.assertEqual(child.returncode, 0, child.stderr)

    def test_interruption_after_claim_does_not_leave_busy_context(self):
        class Interrupted(dict):
            def setdefault(self, key, value):
                super().setdefault(key, value)
                raise KeyboardInterrupt

        with patch.object(self.engine, "_open", Interrupted()):
            with self.assertRaises(KeyboardInterrupt):
                self.cpu.__enter__()
            self.assertFalse(self.engine._open)
        with self.cpu:
            with patch.object(self.cpu, "_owner", Interrupted()):
                with self.assertRaises(KeyboardInterrupt):
                    self.cpu.infer([1])
                self.assertFalse(self.cpu._owner)
        self.assertFalse(self.engine._open)

    def test_minus_five_without_main_thread_callback_is_a_runtime_failure(self):
        self.dll.run.return_value = -5
        with self.engine.CPU(__file__, enable=False) as c:
            with self.assertRaisesRegex(RuntimeError, "rc=-5"):
                c.infer([1])
        with self.cpu, ThreadPoolExecutor(1) as pool:
            task = pool.submit(self.cpu.infer, [1])
            with self.assertRaisesRegex(RuntimeError, "rc=-5"):
                task.result(timeout=5)

    def test_standalone_tokenizer_and_close_are_exclusive(self):
        self.assert_busy_during(self.dll.start, self.cpu.__enter__)
        self.assert_busy_during(self.dll.encode, lambda: self.cpu.tokens("x"))
        self.assert_busy_during(self.dll.stop, self.cpu.close)
        self.dll.stop.assert_called_once()
        with self.engine.CPU(__file__) as other:
            self.assertEqual(other.v, 8)

    def test_interrupt_after_native_start_cleans_up_before_reopening(self):
        self.dll.start.side_effect = [KeyboardInterrupt(), 8]
        with self.assertRaises(KeyboardInterrupt):
            self.cpu.__enter__()
        self.dll.stop.assert_called_once()
        with self.cpu as reopened:
            self.assertEqual(reopened.used, 0)
        self.assertEqual(self.dll.stop.call_count, 2)

    def test_interrupt_after_advancing_kv_disallows_retry(self):
        class InterruptAfterReturn:
            def __bool__(self):
                raise KeyboardInterrupt

        for interruption in (KeyboardInterrupt(), InterruptAfterReturn()):
            with self.subTest(interruption=interruption), self.cpu as c:
                self.dll.run.side_effect = [0, interruption]
                c.infer([1])
                with self.assertRaises(KeyboardInterrupt):
                    c.infer([2], reset=False)
                self.assertEqual((c.used, c.v), (0, 0))
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    c.infer([2], reset=False)
                self.assertEqual(self.dll.run.call_count, 2)
                self.dll.run.reset_mock()
        self.assertEqual(self.dll.stop.call_count, 2)

    def test_invalid_input_is_recoverable_but_decode_failure_discards_context(self):
        with self.cpu as c:
            with self.assertRaises(ValueError):
                c.infer([9])
            self.dll.stop.assert_not_called()
            self.dll.run.return_value = -4
            with self.assertRaisesRegex(RuntimeError, "rc=-4"):
                c.infer([1])
            self.assertEqual(c.v, 0)
        self.dll.stop.assert_called_once()

    def test_native_busy_does_not_close_another_owner(self):
        self.dll.start.side_effect = [-1, 8]
        with self.assertRaisesRegex(RuntimeError, "initialization failed"):
            self.cpu.__enter__()
        self.dll.stop.assert_not_called()
        with self.cpu as c:
            with self.assertRaisesRegex(RuntimeError, "already open"):
                self.engine.CPU(__file__).__enter__()
            self.assertEqual(c.v, 8)


if __name__ == "__main__":
    unittest.main()
