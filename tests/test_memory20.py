"""Regression tests for interrupted writes and invalid local assistant archives."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import zlib

from aim_lang.assistant import core as memory
from aim_lang.assistant.cli import main


class MemoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "projekt"
        memory.initialize(self.root)
        self.archive = self.root / memory.MEMORY

    def change(self, mode, **kwargs):
        code = memory.Project(self.root).update(mode, **kwargs)["confirm"]
        return memory.Project(self.root).update(mode, **kwargs, confirm=code)

    def rejected_history(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(main(["history", str(self.root)]), 2)
        self.assertEqual(out.getvalue(), "")
        self.assertNotIn("Traceback", err.getvalue())
        self.assertNotIn("\x1b", err.getvalue())

    def archive_with(self, mutate):
        with ZipFile(self.archive) as source:
            entries = {name: source.read(name) for name in source.namelist()}
        mutate(entries)
        with ZipFile(self.archive, "w") as archive:
            for name, blob in entries.items():
                archive.writestr(name, blob)

    def test_interrupted_process_and_forget(self):
        text = "Jak dotrzeć do tajnego pokoju?"
        args = dict(scope="B", texts=[text], intent="sala")
        token = memory.Project(self.root).update("learn", **args)["confirm"]
        script = """import os, sys
from aim_lang.assistant import core as memory
memory.os.replace = lambda *_: os._exit(9)
memory.Project(sys.argv[1]).update('learn', scope='B', texts=[sys.argv[2]],
                                    intent='sala', confirm=sys.argv[3])
"""
        proc = subprocess.run([sys.executable, "-B", "-c", script, str(self.root), text, token],
                              cwd=Path(memory.__file__).parents[2], timeout=30)
        self.assertEqual(proc.returncode, 9)
        abandoned, = self.root.glob(".aim-tmp-*.part")
        self.assertIn(text.encode(), abandoned.read_bytes())
        untouched = self.root / ".aim-tmp-my-document.part"
        untouched.write_bytes(b"unrelated")
        memory.Project(self.root).update("learn", **args, confirm=token)
        self.assertFalse(abandoned.exists())
        self.change("forget", scope="B", texts=[text])
        self.assertEqual(untouched.read_bytes(), b"unrelated")
        for path in self.root.iterdir():
            if path.is_file():
                self.assertNotIn(text.encode(), path.read_bytes())

    def test_interrupted_cli_transaction_can_be_retried(self):
        text = "Który to budynek?"
        code = memory.Project(self.root).update(
            "learn", scope="B", texts=[text], intent="sala")["confirm"]
        script = """import os, sys
from aim_lang.assistant import core as memory
from aim_lang.assistant.cli import main
memory.os.replace = lambda *_: os._exit(9)
sys.exit(main(sys.argv[1:]))
"""
        args = ["learn", str(self.root), text, "--scope", "B", "--intent", "sala", "--confirm", code]
        proc = subprocess.run([sys.executable, "-B", "-c", script, *args],
                              cwd=Path(memory.__file__).parents[2], timeout=30)
        self.assertEqual(proc.returncode, 9)
        self.assertFalse((self.root / ".aim-write-lock").exists())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(args), 0)
        self.assertEqual(memory.Project(self.root).ask(text, "B")["value"], "Sala 7")
        self.assertFalse(list(self.root.glob(".aim-tmp-*.part")))
        with memory.locked(self.root), self.assertRaises(ValueError), memory.locked(self.root):
            self.fail("Druga transakcja nie może wejść pod blokadę.")

    def test_truncated_or_encrypted_history(self):
        raw = bytearray(self.archive.read_bytes())
        raw[raw.index(b"PK\x01\x02") + 8] |= 1
        self.archive.write_bytes(raw)
        self.rejected_history()

    def test_reader_errors_for_metadata_and_model(self):
        for exc in (RuntimeError, zlib.error, EOFError):
            for entry in ("lessons.json", "B/intencje.onnx"):
                def read(archive, info, *args, **kwargs):
                    if getattr(info, "filename", info) == entry:
                        raise exc("bad payload")
                    return original(archive, info, *args, **kwargs)
                original = ZipFile.read
                with self.subTest(exc=exc, entry=entry), patch.object(ZipFile, "read", read):
                    self.rejected_history()

    def test_history_checks_every_scope(self):
        self.archive_with(lambda entries: entries.update({"B/intencje.onnx": b"changed"}))
        self.rejected_history()

    def test_control_characters_outside_model_input(self):
        self.change("learn", scope="A", texts=["W jakim pomieszczeniu?"], intent="sala")
        def alter(entries):
            lessons = json.loads(entries["lessons.json"])
            lessons["batches"][0]["condition"] = "\x1b[2J"
            entries["lessons.json"] = memory.encode(lessons)
        self.archive_with(alter)
        self.rejected_history()
