"""Chat input boundaries, menu disambiguation and simultaneous changes."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.assistant.core import Project, initialize
from aim_lang.assistant.cli import _choose, main


class ChatTests(unittest.TestCase):
    def setUp(self):
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        self.root = Path(tree.name) / "Projekt"
        initialize(self.root)
        self.q = "Gdzie mamy warsztaty?"

    def say(self, lines, scope="B", expected=0):
        out = io.StringIO()
        entries = iter(lines)
        def ask(prompt):
            value = next(entries, "/koniec")
            return value() if callable(value) else value
        args = ["chat", str(self.root)] + (["--scope", scope] if scope else [])
        with patch("builtins.input", ask), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            self.assertEqual(main(args), expected, out.getvalue())
        return out.getvalue()

    def commit(self, mode, **kwargs):
        code = Project(self.root).update(mode, **kwargs)["confirm"]
        Project(self.root).update(mode, confirm=code, **kwargs)

    def test_reload_after_reading_question_or_group(self):
        for scope in ("B", None):
            self.commit("learn", texts=[self.q], scope="B", intent="sala")
            def undo():
                self.commit("undo")
                return self.q if scope else "B"
            out = self.say(([self.q] if not scope else []) + [undo, ""], scope)
            self.assertIn("Czego dotyczy", out)
            self.assertNotIn("Sala 7", out)

    def test_missing_project_has_one_error_before_prompt(self):
        self.root = self.root / "brak"
        out = self.say([lambda: self.fail("no prompt for missing project")], expected=2)
        self.assertIn("assistant.json", out)
        self.assertEqual(len(out.splitlines()), 1)

    def test_select_names_numbers_and_indices_without_truncation(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), patch("builtins.input", side_effect=["2", "#2", "d", "4"]):
            self.assertEqual(_choose(["2", "3"], "Grupa"), "2")
            self.assertEqual(_choose(["2", "3"], "Grupa"), "3")
            self.assertEqual(_choose(list("ABCD"), "Grupa"), "D")
            self.assertEqual(_choose(list("ABCD"), "Grupa"), "D")
        self.assertIn("#4  D", out.getvalue())

    def test_route_name_cannot_silently_hide_a_label_or_number(self):
        for labels, ambiguous in [({"a": "Sala", "sala": "Termin"}, "sala"),
                                  ({"2": "Sala", "termin": "Termin"}, "2"),
                                  ({"a": "Sala", "b": "Sala"}, "Sala")]:
            out = io.StringIO()
            with contextlib.redirect_stdout(out), patch("builtins.input", side_effect=[ambiguous, "#2"]):
                self.assertEqual(_choose(list(labels), "Cel", labels), list(labels)[1])
            self.assertIn(f"Sala ({next(iter(labels))})", out.getvalue())
            self.assertIn("kilku pozycji", out.getvalue())

    def test_label_retry_and_short_preview(self):
        out = self.say([self.q, "Literówka", "Sala", "t", ""])
        self.assertIn("Sala 7", out)
        self.assertIn("zmiany / ZB", out)
        self.assertIn("confirm = ", out)
        self.assertLess(len(out.splitlines()), 24)
        self.assertFalse(Project(self.root).history()["batches"])

    def test_invalid_confirmation_and_long_question_do_not_end_the_session(self):
        out = self.say([self.q, "Sala", "t", "zły kod", "a" * 513, "Kiedy są zajęcia?"])
        self.assertIn("Nieaktualne potwierdzenie", out)
        self.assertIn("512", out)
        self.assertIn("Odpowiedź (HIT)\nZakres B · na 2027-01-11\n2027-01-11", out)
        self.assertFalse(Project(self.root).history()["batches"])

    def test_project_removed_at_prompt_stops_without_reading_again(self):
        def remove():
            (self.root / "assistant.json").unlink()
            return self.q
        out = self.say([remove, lambda: self.fail("project unavailable")], expected=2)
        self.assertIn("assistant.json", out)

    def test_broken_encoding_fails_once(self):
        def bad():
            return b"\xff".decode("utf8")
        self.say([bad, lambda: self.fail("invalid byte stream")], expected=2)

    def test_pipe_uses_utf8_even_with_legacy_default(self):
        command = [sys.executable, str(Path(__file__).resolve().parents[1] / "aim.py"),
                   "assistant", "chat", str(self.root), "--scope", "B"]
        result = subprocess.run(command, env={**os.environ, "PYTHONIOENCODING":"cp1250"},
                                input="Kiedy są zajęcia?\n/koniec\n".encode("utf-8-sig"),
                                capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("\n2027-01-11\n", result.stdout.decode("utf8").replace("\r", ""))
