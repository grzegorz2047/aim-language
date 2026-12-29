"""Synthetic PSAPI and PDH samples. These tests never require graphics hardware."""

import ctypes as c
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools.qwen4 import ram_windows as ram


def item(pid, number, *, adapter=0, status=0):
    name = f"pid_{pid}_luid_0x00000000_0x00000abc_phys_{adapter}"
    return ram._Item(name, ram._Value(status, number))


class MemoryTests(unittest.TestCase):
    def test_native_layout_and_process_fields_are_separate(self):
        self.assertEqual(c.sizeof(ram._Memory), 8 + 9 * c.sizeof(c.c_size_t))

        def read(handle, pointer, size):
            self.assertEqual(handle, 42)
            fields = c.cast(pointer, c.POINTER(ram._Memory)).contents
            self.assertEqual(size, fields.cb)
            self.assertEqual(size, c.sizeof(ram._Memory))
            fields.PagefileUsage = 10
            fields.PrivateUsage = 11
            fields.PeakPagefileUsage = 15
            fields.WorkingSetSize = 12
            fields.PeakWorkingSetSize = 16
            return 1

        with patch.object(ram, "_kernel", return_value=(lambda: 42, read)):
            self.assertEqual(ram._process(), dict(private_bytes=11, peak_pagefile_bytes=15,
                                                 working_set_bytes=12, peak_working_set_bytes=16))

    def test_counter_filter_uses_whole_pid_and_distinguishes_zero_from_missing(self):
        sample = [item(123, 10), item(1234, 1 << 35), item(12, 0), item(123, 5, adapter=1, status=1)]
        self.assertEqual(ram._own(sample, 123), 15)
        self.assertEqual(ram._own(sample, 1234), 1 << 35)
        self.assertEqual(ram._own(sample, 12), 0)
        self.assertIsNone(ram._own(sample, 1))
        for bad in (item(123, -1), item(123, 3, status=0x800007D1), item(123, 2)):
            with self.assertRaises(OSError):
                ram._own([sample[0], bad], 123)

    def test_array_retries_when_instance_list_grows_and_bounds_native_sizes(self):
        entries = (ram._Item * 2)(item(12, 15), item(123, 17))
        attempts = []

        def fetch(counter, fmt, size, count, buffer):
            self.assertEqual(fmt, 0x1400)
            size = c.cast(size, c.POINTER(ram._DWORD))
            count = c.cast(count, c.POINTER(ram._DWORD))
            if buffer is None:
                self.assertEqual(size[0], 0)
                size[0] = c.sizeof(entries)
                return ram._MORE_DATA
            attempts.append(counter)
            if len(attempts) == 1:
                return ram._MORE_DATA
            count[0] = 2
            c.memmove(buffer, entries, c.sizeof(entries))
            return 0

        self.assertEqual(ram._gauge(fetch, "shared", 12), 15)
        self.assertEqual(attempts, ["shared", "shared"])

        def malformed(counter, fmt, size, count, buffer):
            c.cast(size, c.POINTER(ram._DWORD))[0] = c.sizeof(ram._Item)
            c.cast(count, c.POINTER(ram._DWORD))[0] = 10
            return 0 if buffer is not None else ram._MORE_DATA

        with self.assertRaisesRegex(OSError, "count"):
            ram._gauge(malformed, None, 12)

    def test_uma_gauges_remain_independent_with_partial_support(self):
        query = object.__new__(ram._Query)
        query.collect = Mock(return_value=0)
        query.handle = 123
        query.array = Mock()
        query.errors = []
        query.counters = dict(gpu_dedicated_bytes=0, gpu_shared_bytes=120,
                              gpu_committed_bytes=150, gpu_local_bytes=120, gpu_nonlocal_bytes=0)

        def read(array, value, pid):
            self.assertEqual(pid, os.getpid())
            if value == 150:
                raise OSError("unavailable")
            return value

        process = dict(private_bytes=100, peak_pagefile_bytes=110, working_set_bytes=90,
                       peak_working_set_bytes=105)
        with patch.object(ram, "sys", SimpleNamespace(platform="win32")), \
                patch.object(ram, "_query", return_value=(query, None)), \
                patch.object(ram, "_gauge", read), patch.object(ram, "_process", return_value=process):
            result = ram.snapshot()
        query.collect.assert_called_once_with(123)
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual(result["pid"], os.getpid())
        self.assertEqual(result["gpu_shared_bytes"], 120)
        self.assertEqual(result["gpu_local_bytes"], 120)
        self.assertEqual(result["gpu_dedicated_bytes"], 0)
        self.assertIsNone(result["gpu_committed_bytes"])
        self.assertIn("unavailable", result["gpu_note"])
        self.assertEqual(result["private_bytes"], 100)
        self.assertNotIn("gpu_total_bytes", result)

    def test_absent_pdh_or_non_windows_returns_null_gauges_with_reason(self):
        for platform in ("win32", "linux"):
            with patch.object(ram, "sys", SimpleNamespace(platform=platform)), \
                    patch.object(ram, "_query", return_value=(None, "no PDH")), \
                    patch.object(ram, "_process", return_value=dict.fromkeys(ram._PROCESS, 5)):
                result = ram.snapshot()
            self.assertTrue(result["gpu_note"])
            self.assertTrue(all(result[name] is None for name in ram._GAUGES))
            self.assertEqual(result["working_set_bytes"], 5 if platform == "win32" else None)
