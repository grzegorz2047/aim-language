"""AIM 11.0. Przenoszenie wersji, wycofanie lekcji, brak prywatnych danych w eksporcie."""
import argparse
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from aim_lang.chat.session import Chat, add_chat_parser, run_chat
from aim_lang.chat.model import SOURCE, WIDTH, cases, predict
from aim_lang.chat.bundle import MAX_ARCHIVE, MEMBERS, open_bundle, preview, write_preview
from aim_lang.frames.program import FrameProgram

CLI = Path(__file__).resolve().parents[1] / "aim.py"


class Bundles(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.directory = Path(work.name)
        self.zip = self.directory / "Pytanie.zip"
        self.path = self.directory / "p.json"
        self.chat = self.open()

    def open(self):
        return Chat(profile=self.path, project="tajny-projekt")

    def lesson(self, word="kima", field="nocleg"):
        self.chat.send(f"Czy {word} w Gdańsku?")
        self.chat.send("/ucz " + field)
        self.assertIn("Zmieniono wagi", self.chat.send("/przyjmij"))

    def invoke(self, *args, stdin=""):
        parser = argparse.ArgumentParser()
        add_chat_parser(parser.add_subparsers())
        parsed = parser.parse_args(["chat", *map(str, args)])
        out = StringIO()
        with patch("sys.stdin", StringIO(stdin)), redirect_stdout(out):
            self.assertEqual(run_chat(parsed), 0)
        return out.getvalue()

    def test_exact_restore_of_personalized_n_after_two_steps(self):
        self.lesson()
        n = self.chat.model
        original = preview(n, include_words=True)
        for word, label in [("zawijamy", "powrot"), ("meta", "miejsce")]:
            parent = self.chat.model.key
            self.lesson(word, label)
            self.assertEqual(parent, self.chat.model.parent_key)
        self.chat = self.open()
        self.chat.send("/cofnij")
        self.chat.send("/cofnij")
        restored = self.open().model
        self.assertEqual((restored.raw, *restored.pair), (n.raw, *n.pair))
        self.assertEqual((restored.names, restored.columns), (n.names, n.columns))
        self.assertEqual(preview(restored, include_words=True).data, original.data)

    def test_default_export_byte_identical_no_dictionary_or_source_leak(self):
        public = preview(Chat().model)
        self.lesson("kanarekwag")
        for cmd in ["/domyslny Gdańsk", "/przyjmij", "Kanarekzgody w Toruniu?", "/przyklad powrot",
                    "/zgoda", "/kandydat"]:
            self.chat.send(cmd)
        self.assertIsNotNone(self.chat.candidate)
        with self.assertRaisesRegex(ValueError, "eksportu kandydata"):
            preview(self.chat.candidate, include_words=True)
        safe = preview(self.chat.model)
        self.assertEqual(public.data, safe.data)
        self.assertNotIn(b"kanarekwag", safe.data)
        private = preview(self.chat.model, include_words=True)
        self.assertIn(b"kanarekwag", private.data)
        self.assertNotEqual(safe.token, private.token)
        for raw in [safe.data, private.data]:
            for secret in [b"kanarekzgody", b"Fala", b"17:20", b"tajny-projekt",
                           b"gdansk", b"Toruniu", self.path.name.encode()]:
                self.assertNotIn(secret, raw)
        self.chat.send("/zapomnij kanarekwag")
        self.assertEqual(preview(self.chat.model, include_words=True).data, public.data)

    def test_packaged_graphs_work_offline_including_a_gap(self):
        self.lesson("zawijamy", "powrot")
        self.lesson()
        self.chat.send("/zapomnij zawijamy")
        model = self.chat.model
        view = preview(model, include_words=True)
        write_preview(self.zip, view, view.token)
        with patch("socket.socket.connect", side_effect=AssertionError("sieć")):
            saved = open_bundle(self.zip)
            self.assertEqual(saved.version.pair, model.pair)
            with ZipFile(self.zip) as archive:
                self.assertEqual(set(archive.namelist()), MEMBERS)
                self.assertEqual(archive.read("pytanie.aim").decode("utf8"), SOURCE)
                manifest = json.loads(archive.read("manifest.json"))
                self.assertEqual(manifest["parent"], model.parent_key)
                self.assertEqual(manifest["private_words"], 1)
                self.assertEqual(manifest["revision"], model.key)
                features = json.loads(archive.read("features.json"))
                rows = cases()
                expected = np.zeros(WIDTH+5, np.uint8)
                expected[features["columns"]] = features["labels"]
                for suffix in [".onnx", ".safetensors"]:
                    executable = FrameProgram(archive.read("pytanie" + suffix), suffix)
                    np.testing.assert_array_equal(predict(executable, rows), expected)
                    portable = Chat(bundle=self.zip, engine=suffix[1:])
                    self.assertIn("Fala", portable.ask("Kima w Gdańsku?"))
                    self.assertIn("Nie znam", portable.ask("Toruń zawijamy"))
                    self.assertIn("tylko do odczytu", portable.send("/cofnij"))
            with self.assertRaises(ValueError):
                Chat(bundle=self.zip, profile=self.path, project="tajny-projekt")

    def test_invalid_archive_or_program_not_run(self):
        self.lesson()
        view = preview(self.chat.model, include_words=True)
        for broken in [b"", b"zip", view.data + b"hidden", b"0" * (MAX_ARCHIVE+1),
                       view.data.replace(b"kima", b"mika")]:
            self.zip.write_bytes(broken)
            with self.assertRaises(ValueError):
                open_bundle(self.zip)
        with ZipFile(BytesIO(view.data)) as archive:
            members = {n: archive.read(n) for n in archive.namelist()}
        for name in ["rules.json", "pytanie.onnx", "manifest.json", "features.json", "d/../inny.txt"]:
            with ZipFile(self.zip, "w") as archive:
                for n, data in {**members, name: b"{}"}.items():
                    archive.writestr(n, data)
            with self.assertRaises(ValueError):
                open_bundle(self.zip)
        self.assertFalse((self.directory / "inny.txt").exists())

    def test_no_overwrite_no_export_of_unconfirmed_contents(self):
        self.lesson()
        args = ["--profile", self.path, "--project", "tajny-projekt"]
        plain = self.invoke(*args, "--preview")
        token = plain.split("--confirm-export ")[1].strip()
        private = self.invoke(*args, "--preview", "--include-words")
        self.assertIn("Prywatne słowa", private)
        self.assertIn("kima", private)
        self.assertNotIn("kima", plain)
        for options in [(), ("--confirm-export", "0"), ("--confirm-export", token, "--include-words")]:
            with self.assertRaises(ValueError):
                self.invoke(*args, "--export", self.zip, *options)
        self.assertFalse(self.zip.exists())
        self.invoke(*args, "--export", self.zip, "--confirm-export", token)
        with self.assertRaises(FileExistsError):
            self.invoke(*args, "--export", self.zip, "--confirm-export", token)
        self.assertIn("publiczna baza", self.invoke("--inspect", self.zip))
        self.assertIn("Nie znam", self.invoke("--bundle", self.zip, "--ask", "Gdańsk kima"))
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.invoke(*args, "--export", self.path, "--confirm-export", token)
        self.assertEqual(before, self.path.read_bytes())
        self.lesson("meta", "miejsce")
        stale = private.split("--confirm-export ")[1].strip()
        with self.assertRaisesRegex(ValueError, "potwierdzenia"):
            self.invoke(*args, "--export", self.directory/"nowy.zip", "--include-words",
                        "--confirm-export", stale)

    def test_stdin_direct_and_query_modes(self):
        args = ["--profile", self.path, "--project", "tajny-projekt"]
        questions = ["Kima w Gdańsku?", "/ucz nocleg", "/przyjmij"]
        self.invoke(*args, stdin="\n".join(questions))
        self.invoke(*args, *[arg for q in questions for arg in ("--ask", q)])
        self.assertFalse(self.path.exists())
        self.invoke(*args, *[arg for q in questions for arg in ("--send", q)])
        self.assertIn("Hostel", self.invoke(*args, "--ask", "Kima w Toruniu?"))
        self.assertIn("Hostel", self.invoke(*args, "--engine", "safetensors", "--ask", "Kima w Toruniu?"))


class Integration(unittest.TestCase):
    def test_cli_outside_repository(self):
        with tempfile.TemporaryDirectory() as work:
            result = subprocess.run(
                [sys.executable, "-B", str(CLI), "chat", "--ask", "Czy jest nocleg w Toruniu?",
                 "--ask", "Kiedy wracamy do domu?"],
                capture_output=True, cwd=work, timeout=30, encoding="utf-8")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Hostel Nad Wisłą", result.stdout)
            self.assertIn("18:05", result.stdout)
            self.assertEqual(list(Path(work).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
