"""Synthetic, offline CLI controls for AIMON publication and restoration."""

from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_inline_pack25 import fp32, serialize
from tools.qwen4 import pack_inline_onnx as cli


class PublishTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.path = self.root / "source.onnx"
        self.archive = self.root / "new.aimon"
        self.output = self.root / "report.json"
        self.args = [str(self.path), "--archive", str(self.archive), "--output", str(self.output)]
        words = np.array([0, 0x80000000, 0x7f800123, 1, 0x3f800000] * 1234, "<u4")
        self.raw = serialize(fp32("tensor", words))
        self.path.write_bytes(self.raw)

    def test_cli_reopens_closed_archive_then_publishes_all_bytes_and_stats(self):
        measure, restore = cli.measure, cli.restore
        handles = []

        def encode(path, *, archive, level):
            handles.append(archive)
            self.assertEqual(Path(archive.name).parent, self.archive.parent)
            return measure(path, archive=archive, level=level)

        def decode(stream, sink, *, expected_sha256, max_bytes):
            self.assertTrue(handles[0].closed)
            self.assertEqual(Path(stream.name), Path(handles[0].name))
            self.assertEqual(stream.tell(), 0)
            self.assertFalse(stream.writable() or self.archive.exists() or self.output.exists())
            self.assertEqual(expected_sha256, sha256(self.raw).hexdigest())
            self.assertEqual(max_bytes, len(self.raw))
            return restore(stream, sink, expected_sha256=expected_sha256, max_bytes=max_bytes)

        with (patch.object(cli, "measure", encode), patch.object(cli, "restore", decode),
              patch.object(cli, "perf_counter", side_effect=[1., 4., 5., 5.5])):
            self.assertEqual(cli.main(self.args), 0)
        self.assertEqual(set(self.root.iterdir()), {self.path, self.archive, self.output})
        report = json.loads(self.output.read_text("utf8"))
        for key, value in measure(self.path).items():
            self.assertEqual(report[key], value)
        self.assertEqual(self.path.read_bytes(), self.raw)
        self.assertEqual(report["archive_sha256"], sha256(self.archive.read_bytes()).hexdigest())
        self.assertEqual(report["archive_bytes"], self.archive.stat().st_size)
        self.assertEqual(report["verified_bytes"], len(self.raw))
        self.assertEqual(report["verified_sha256"], sha256(self.raw).hexdigest())
        self.assertEqual((report["pack_seconds"], report["restore_seconds"], report["pack_verify_seconds"]),
                         (3., 1., 4.5))

    def test_bad_archive_and_failed_writer_leave_no_result(self):
        measure = cli.measure

        def corrupt(path, *, archive, level):
            report = measure(path, archive=archive, level=level)
            archive.seek(0)
            archive.write(b"bad")
            return report

        for damage in (corrupt, OSError("disk full")):
            with (patch.object(cli, "measure", side_effect=damage),
                  redirect_stderr(StringIO()), self.subTest(damage=damage)):
                self.assertEqual(cli.main(self.args), 2)
            self.assertEqual(list(self.root.iterdir()), [self.path])
            self.assertEqual(self.path.read_bytes(), self.raw)

    def test_sink_does_not_trust_a_success_report_with_different_output(self):
        proof = cli.measure(self.path)
        for raw in (self.raw[:-1], self.raw + b"!", b"!" + self.raw[1:]):
            def fake(stream, sink, **options):
                stream.read()
                sink.write(raw)
                return proof

            with patch.object(cli, "restore", fake), self.assertRaises(ValueError):
                cli.pack(self.path, self.archive, self.output)
            self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_disagreeing_digest_or_changed_source_prevents_publication(self):
        restore = cli.restore

        def mismatch(*args, **kwargs):
            return dict(restore(*args, **kwargs), archive_sha256="0" * 64)

        def change(*args, **kwargs):
            report = restore(*args, **kwargs)
            self.path.write_bytes(b"other source")
            return report

        for effect in (mismatch, change):
            with patch.object(cli, "restore", effect), self.assertRaises(ValueError):
                cli.pack(self.path, self.archive, self.output)
            self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_distinct_new_paths_required_before_packing(self):
        with patch.object(cli, "measure") as measure:
            for archive, output in ((self.path, self.output), (self.archive, self.path),
                                    (self.archive, self.archive), (self.archive, self.root / "no" / "report")):
                with self.assertRaises(ValueError):
                    cli.pack(self.path, archive, output)
            measure.assert_not_called()
        self.assertEqual(self.path.read_bytes(), self.raw)

    def test_concurrent_destinations_are_never_overwritten(self):
        restore = cli.restore
        for other in (self.archive, self.output):
            def race(*args, **kwargs):
                report = restore(*args, **kwargs)
                other.write_bytes(b"concurrent")
                return report

            with patch.object(cli, "restore", race), self.assertRaises((ValueError, FileExistsError)):
                cli.pack(self.path, self.archive, self.output)
            self.assertEqual(set(self.root.iterdir()), {self.path, other})
            self.assertEqual(other.read_bytes(), b"concurrent")
            other.unlink()
