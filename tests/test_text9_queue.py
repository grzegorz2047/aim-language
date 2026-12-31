"""8.8–9.0. Praca lokalna, kolejka, zatwierdzenie i CLI."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from aim_lang.text.editor import Editor, main
from aim_lang.text.queue import pending, process

HERE = Path(__file__).resolve().parents[1] / "examples/text9"


class QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "notes.txt"
        self.source.write_bytes("Żółć\n\nSad\nSąd\nSad\n".encode())
        self.work = self.root / "job"

    def command(self, *args, expected=0):
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            rc = main(list(map(str, args)))
        self.assertEqual(rc, expected, out.getvalue())
        return out.getvalue()

    def test_stop_and_resume(self):
        cancel = iter([False, False, True])
        first = process(self.source, self.work, cancelled=lambda: next(cancel))
        self.assertEqual(first["rows"], 2)
        self.assertFalse(first["complete"])
        resumed = process(self.source, self.work)
        self.assertTrue(resumed["complete"])
        self.assertEqual((resumed["rows"], resumed["processed"]), (5, 3))
        self.assertEqual(process(self.source, self.work)["processed"], 0)
        rows = list(pending(self.work))
        self.assertEqual([r["id"] for r in rows], list(range(1, 6)))
        self.assertEqual(rows[1]["text"], "")
        self.assertEqual(rows[2]["changes"], rows[4]["changes"])
        self.assertEqual(rows[2]["changes"], list(pending(self.work, review_only=True))[0]["changes"])
        with self.assertRaises(ValueError):
            process(self.source, self.work, method="network")
        self.source.write_text("zmiana", encoding="utf-8")
        with self.assertRaises(ValueError):
            process(self.source, self.work)

    def test_limit_does_not_consume_invalid_next_row(self):
        path = self.root / "bad-tail.csv"
        path.write_bytes(b"text\nsad\nco,kolwiek\n")
        report = process(path, self.work, limit=1)
        self.assertEqual(report["rows"], 1)
        self.assertFalse(report["complete"])
        with self.assertRaises(ValueError):
            process(path, self.work)
        self.assertEqual([r["text"] for r in pending(self.work)], ["sad"])

    def test_csv_and_public_trial(self):
        csv = self.root / "notes.csv"
        csv.write_bytes(b'text\n"Sad\nDrugi wiersz"\n"A, B"\n')
        self.assertEqual(process(csv, self.work)["rows"], 2)
        self.assertEqual([r["text"] for r in pending(self.work)], ["Sad\nDrugi wiersz", "A, B"])
        csv.write_bytes(b"bad_header\nx\n")
        with self.assertRaises(ValueError):
            process(csv, self.root/"bad")
        report = json.loads((HERE/"queue-results.json").read_bytes())
        for ext in ("txt", "csv"):
            self.assertEqual(report[ext]["verified_in_order"], 10_000)

    def test_accepted_text_only_and_negation(self):
        editor = Editor(HERE / "model")
        text = "🍎 Tak.\r\nZamów wodę do piątku. Nie kup kawy.\nKto odbierze klucze?"
        rows = editor.tasks(text)
        self.assertEqual([r["category"] for r in rows], ["background", "task", "review", "question"])
        self.assertTrue(rows[1]["timed"])
        for row in rows:
            self.assertEqual(text.encode()[row["start"]:row["end"]].decode(), row["text"])
        self.assertEqual(editor.tasks(""), [])
        self.source.write_bytes(text.encode())
        result = self.command("tasks", self.source)
        self.assertIn("[ ] Zamów wodę", result)
        self.assertNotIn("[ ] Nie kup", result)

    def test_cli_build_and_explicit_acceptance(self):
        model = self.root / "model"
        self.command("build", HERE/"context.aim", "--out", model)
        self.assertTrue(json.loads(self.command("audit", model))["version"])
        text = HERE/"notatka.txt"
        rows = json.loads(self.command("scan", text, "--json", "--model", model))
        self.assertEqual(rows, Editor(model).scan(text.read_bytes().decode(), method="ngram"))
        chosen = next(row for row in rows if row["suggestion"] == "sąd")
        selection = self.root / "edits.json"
        selection.write_text(json.dumps([dict(chosen, replacement="sąd")]), encoding="utf-8")
        out = self.root / "accepted.txt"
        self.command("accept", text, selection, "-o", out)
        self.assertEqual(out.read_bytes(), text.read_bytes().replace(b"orzekl sad", "orzekl sąd".encode()))
        self.command("accept", text, selection, "-o", out, expected=2)
        self.command("scan", text, "--backend", "onnx", "--method", "network")
        self.command("queue", self.source, "--work", self.work)
        self.command("pending", self.work, "--review-only", "-o", self.root/"pending.jsonl")
