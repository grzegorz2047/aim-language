from pathlib import Path
import tempfile
import unittest

from aim_lang.text.studio import Editor, DEMO, Review
from aim_lang.text.tune import examples, forget


class Notebook(unittest.TestCase):
    def setUp(self):
        self.editor = Editor()
        self.r = Review(self.editor, DEMO, "ngram")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_independent_generations(self):
        from examples.text9.pokolenia import run
        start, first, second, restored = run()
        self.assertEqual(len({r["version"] for r in (start, first, second)}), 3)
        self.assertEqual(first, restored)
        self.assertEqual(first["words"][0], "sąd")
        self.assertEqual(second["words"][1], "pączki")

    def test_explicit_decisions_and_undo(self):
        self.assertEqual(self.r.accepted(), DEMO)
        i=next(i for i,row in enumerate(self.r.rows) if row["suggestion"]=="sąd")
        self.r.choose(i,"sąd")
        self.assertIn("orzekl sąd",self.r.accepted())
        self.assertIn("rosnie sad",self.r.accepted())
        with self.assertRaises(ValueError):
            self.r.choose(i,"dom")
        self.r.undo()
        self.assertEqual(self.r.accepted(),DEMO)

    def test_export_and_no_overwrite(self):
        path=self.root / "tasks.md"
        self.r.export(path,tasks=True)
        self.assertIn("Nie kup kawy",path.read_text("utf8"))
        self.assertNotIn("- [ ] Nie kup kawy",path.read_text("utf8"))
        with self.assertRaises(FileExistsError):
            self.r.export(path)

    def test_one_consent_one_record(self):
        path=self.root / "journal.jsonl"
        with self.assertRaises(ValueError):
            self.r.learn(path)
        self.assertFalse(path.exists())
        self.assertEqual(self.r.learn(path,consent=True),1)
        self.assertEqual(examples(path)[0]["text"],DEMO)
        forget(path,1)
        self.assertFalse(examples(path))

    def test_gui_wiring_if_tk_available(self):
        try:
            import tkinter as tk
        except ImportError:
            self.skipTest("Brak Tk")
        try:
            root=tk.Tk()
        except tk.TclError:
            self.skipTest("Brak wyświetlacza Tk")
        root.withdraw()
        self.addCleanup(root.destroy)
        from aim_lang.text.studio import Studio
        s=Studio(root)
        root.update()
        self.assertIsNotNone(s.review)
        s.choose()
        s.undo()
        self.assertEqual(s.preview.get("1.0","end-1c"),DEMO)
        s.set_text("W tej sprawie orzekl sad okregowy.")
        self.assertIsNone(s.review)
        s.scan()
        root.update()
        self.assertTrue(s.review.rows)
