"""The chat's Tk bindings run in a withdrawn window with no access to user plans."""
from pathlib import Path
import unittest
from unittest.mock import patch

try:
    import tkinter as tk
except ImportError:
    tk = None
else:
    from examples.roadmap10 import okno


class FakeChat:
    def __init__(self, *, source):
        if source.name == "błąd.tsv":
            raise ValueError("Brak kolumny.")
        self.sent = []
        self.source = source

    def send(self, text):
        self.sent.append(text)
        if text == "/awaria":
            raise ValueError("Brak danych.")
        return f"Odpowiedź na {text}\nŹródło: {self.source.name} · wiersz 2 · powrot"


@unittest.skipIf(tk is None, "Tk unavailable")
class ChatWindowTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.demo = Path("wyjazdy.tsv")
        self.ui = okno.ChatWindow(self.root, FakeChat, self.demo)
        self.root.update_idletasks()
        self.dialog = self.mock("messagebox")
        self.picker = self.mock("filedialog")

    def mock(self, name):
        binding = patch.object(okno, name)
        self.addCleanup(binding.stop)
        return binding.start()

    def history(self):
        return self.ui.history.get("1.0", "end-1c")

    def test_questions_and_single_label(self):
        ui = self.ui
        self.assertEqual(ui.chat.sent, [])
        self.assertEqual(str(ui.choice["state"]), "readonly")
        for button in ui.questions[:3]:
            button.invoke()
        ui.teach.invoke()
        ui.accept.invoke()
        ui.questions[3].invoke()
        ui.status.invoke()
        ui.undo.invoke()
        self.assertEqual(ui.chat.sent, ["Kiedy wyjazd do Gdańska?", "A skąd?", "Kiedy zawijamy?",
                                        "/ucz powrot", "/przyjmij", "Kiedy zawijamy z Torunia?",
                                        "/stan", "/cofnij"])
        self.assertIn("Źródło: wyjazdy.tsv · wiersz 2 · powrot", self.history())
        self.assertEqual(len(ui.history.tag_ranges("source")), 2 * len(ui.chat.sent))
        self.assertEqual(ui.history["state"], "disabled")
        for name, argument in [("Wyjazd", "wyjazd"), ("Powrót", "powrot"),
                               ("Nocleg", "nocleg"), ("Miejsce", "miejsce")]:
            ui.choice.set(name)
            ui.teach.invoke()
            self.assertEqual(ui.chat.sent[-1], "/ucz " + argument)

    def test_entry_source_and_new_topic(self):
        ui = self.ui
        engine = ui.chat
        ui.entry.insert(0, "  ")
        ui.send_button.invoke()
        self.assertEqual(engine.sent, [])
        ui.entry.insert("end", "Kiedy jedziemy? ")
        ui.send_button.invoke()
        self.assertEqual(ui.entry.get(), "")
        ui.entry.insert(0, "Szkic")
        ui.submit("/nowa")
        self.assertIs(ui.chat, engine)
        self.assertEqual(engine.sent, ["Kiedy jedziemy?", "/nowa"])
        self.assertEqual(ui.entry.get(), "Szkic")
        self.assertIn("Nowy temat", self.history())
        self.assertIn("Kiedy jedziemy?", self.history())
        self.assertIn("Źródło:", self.history())

    def test_replacing_the_plan_is_confirmed_and_atomic(self):
        ui = self.ui
        ui.entry.insert(0, "Szkic")
        ui.questions[0].invoke()
        ui.teach.invoke()
        previous, transcript = ui.chat, self.history()
        self.picker.askopenfilename.return_value = ""
        ui.open_file()
        self.dialog.askokcancel.assert_not_called()
        self.picker.askopenfilename.return_value = "błąd.tsv"
        self.dialog.askokcancel.return_value = False
        ui.open_file()
        self.dialog.showerror.assert_not_called()
        self.dialog.askokcancel.return_value = True
        ui.open_file()
        self.dialog.showerror.assert_called_once()
        self.assertIs(ui.chat, previous)
        self.assertEqual(self.history(), transcript)
        self.assertEqual(ui.entry.get(), "Szkic")
        self.picker.askopenfilename.return_value = "mój plan.tsv"
        ui.open_file()
        self.assertIsNot(ui.chat, previous)
        self.assertEqual(ui.source, Path("mój plan.tsv"))
        self.assertEqual(ui.chat.sent, [])
        self.assertEqual(ui.entry.get(), "")
        self.assertNotIn("Źródło:", self.history())
        self.assertNotIn("Kiedy wyjazd do Gdańska?", self.history())
        self.assertFalse(ui.learning)
        ui.demo_button.invoke()
        self.assertEqual(ui.source, self.demo)

    def test_engine_error_and_cancelled_close(self):
        ui = self.ui
        ui.teach.invoke()
        transcript = self.history()
        ui.entry.insert(0, "/awaria")
        ui.send_button.invoke()
        self.dialog.showerror.assert_called_once()
        self.assertEqual(ui.entry.get(), "/awaria")
        self.assertEqual(self.history(), transcript)
        self.dialog.askokcancel.return_value = False
        ui.close()
        self.dialog.askokcancel.assert_called_once()
        self.assertTrue(self.root.winfo_exists())

    def test_real_engine_with_demo_and_buttons(self):
        from examples.roadmap10.czat import Chat, HERE

        self.dialog.askokcancel.return_value = True
        ui = self.ui
        ui.factory = Chat
        ui.replace(HERE / "wyjazdy.tsv")
        for button in ui.questions[:3]:
            button.invoke()
        self.assertIn("Peron 3, przy zegarze", self.history())
        self.assertIn("Nie znam słowa „zawijamy”", self.history())
        ui.teach.invoke()
        ui.accept.invoke()
        ui.submit("/nowa")
        ui.questions[3].invoke()
        self.assertIn("6 lipca o 18:05", self.history())
        self.assertIn("Źródło: wyjazdy.tsv · wiersz 3 · powrot", self.history())
        ui.questions[5].invoke()
        ui.choice.set("Nocleg")
        ui.teach.invoke()
        ui.accept.invoke()
        ui.entry.insert(0, "Kima w Gdańsku?")
        ui.send_button.invoke()
        self.assertIn("Pensjonat Fala", self.history())
        ui.undo.invoke()
        ui.submit("Kima w Gdańsku?")
        self.assertIn("Nie znam słowa „kima”", self.history().split("/cofnij")[-1])
        ui.replace(HERE / "wyjazdy.tsv")
        ui.questions[3].invoke()
        self.assertIn("Nie znam słowa „zawijamy”", self.history())
        self.assertNotIn("Pensjonat Fala", self.history())
        self.dialog.showerror.assert_not_called()


if __name__ == "__main__":
    unittest.main()
