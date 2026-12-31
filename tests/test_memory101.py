"""AIM 10.1. Zgody na pamięć, terminy i stabilność kolumn Pytania."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aim_lang.chat.session import Chat, DEMO, _interactive
from aim_lang.chat.model import ENGINES, SOURCE, WORDS, Version, initial
from aim_lang.chat.memory import DAY, MAX_FILE, Profile
from aim_lang.core.contracts import load_tensors


class Memory(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "profil.json"
        self.now = 1_800_000_000

    def open(self, **kw):
        return Chat(profile=self.path, project="wyjazdy", clock=lambda: self.now, **kw)

    def teach(self, chat, word="kima", field="nocleg"):
        self.assertIn("Nie znam", chat.send(f"{word} w Gdańsku?"))
        self.assertIn("Propozycja", chat.send("/ucz " + field))
        self.assertIn("Zmieniono wagi", chat.send("/przyjmij"))

    def test_every_single_and_pair_matches_default_before_and_after_a_lesson(self):
        from itertools import combinations
        self.assertEqual(Chat().engine, "dictionary")
        base = Version.restore()
        for version in (base, base.with_words([("kima", 3)])):
            terms = [set(), {"niewiadoma"}, *({word} for word in version.names),
                     *map(set, combinations(version.names, 2))]
            queries = [(q, topic) for q in terms for topic in (True, False)]
            if version is base:
                self.assertEqual(len(queries), 874)
            expected = [version.classify(q, topic, "dictionary") for q, topic in queries]
            for engine in ("onnx", "safetensors"):
                self.assertEqual([version.classify(q, topic, engine) for q, topic in queries], expected)

    def test_demo_asset_parity_and_guards_for_each_engine(self):
        example = Path(__file__).resolve().parents[1] / "examples/roadmap10"
        self.assertEqual(DEMO, (example / "wyjazdy.tsv").read_text("utf8"))
        self.assertEqual(SOURCE, (example / "pytanie.aim").read_text("utf8"))
        for engine in ENGINES:
            chat = Chat(engine=engine)
            self.assertIn("Hostel Nad Wisłą", chat.ask("Czy jest nocleg w Toruniu?"))
            answer = chat.ask("Kiedy wracamy do domu z Gdańska?")
            self.assertIn("17:20", answer)
            self.assertIn("wyjazdy.tsv · wiersz 2 · powrot", answer)
            self.assertIn("Peron 3", chat.ask("A skąd?"))
            for query in ("Wyjazd z Torunia", "Gdańsk i Toruń powrót", "Czy wyjazd czy nocleg w Toruniu?",
                          "Nie powrót z Gdańska", "Powrót o 10:30", "Czy nie wracamy do domu z Gdańska?"):
                self.assertNotIn("Źródło", chat.ask(query))
            self.teach(chat)
            self.assertIn("Fala", chat.ask("Kima w Gdańsku?"))
        self.assertIn("Nie znam", Chat().ask("Kima w Gdańsku?"))

    def test_opt_in_and_only_the_chosen_value(self):
        chat = self.open()
        self.assertIn("18:05", chat.send("/popraw powrót Toruń"))
        for command in ["Kiedy zawijamy?", "/ucz powrot", "OK", "/przyjmij", "/domyslny Gdańsk",
                        "/nowa", "/przyjmij", "/domyslny Gdańsk", "/zgoda"]:
            chat.send(command)
        self.assertFalse(self.path.exists())
        chat.send("/domyslny Gdańsk")
        chat.send("/przyjmij")
        self.assertIn("08:15", chat.ask("Wyjazd?"))
        data = self.path.read_text("utf8")
        for value in ["zawijamy", "Torun", "torun", "08:15", "Fala", "Kiedy"]:
            self.assertNotIn(value, data)
        again = self.open()
        self.assertIn("domyślny wyjazd", again.ask("Powrót?"))
        for part in ["Co pamięta AIM?", "wyjazdy", "wiersz 2", "UTC", "Operator"]:
            self.assertIn(part, again.send("/pamięć"))
        again.send("/domyslny Toruń")
        again.send("/przyjmij")
        self.assertIn("18:05", again.ask("Powrót?"))
        self.assertEqual(len(again.profile.rows("default")), 1)
        again.send("/zapomnij domyślny")
        self.assertIn("O który", self.open().ask("Powrót?"))
        self.assertEqual(again.model.raw, initial())

    def test_exact_quote_and_byte_range_for_bom_crlf_and_polish(self):
        file = self.path.with_name("własny.tsv")
        raw = DEMO.replace("\n", "\r\n").encode("utf-8-sig")
        file.write_bytes(raw)
        chat = self.open(source=file)
        self.assertIsNone(chat.evidence)
        chat.ask("Nocleg w Toruniu?")
        quote = chat.evidence
        self.assertEqual((quote.line, quote.field), (3, "nocleg"))
        self.assertEqual(raw[quote.start:quote.end].decode("utf8"), "Hostel Nad Wisłą")
        self.assertIn(f"[{quote.start},{quote.end})", chat.send("/źródło"))
        chat.ask("Wyjazd czy nocleg?")
        self.assertIsNone(chat.evidence)
        chat.ask("Nocleg w Krakowie?")
        self.assertEqual(chat.evidence.quote, "-")
        file.write_bytes(DEMO.encode("utf8"))
        with self.assertRaisesRegex(ValueError, "Plan zmienił"):
            _ = chat.evidence

    def test_middle_lesson_and_column_reuse_survive_restart_and_undo(self):
        chat = self.open()
        for word, field in [("kima", "nocleg"), ("zawijamy", "powrot"), ("meta", "miejsce")]:
            before = load_tensors(chat.model.raw)
            self.teach(chat, word, field)
            after = load_tensors(chat.model.raw)
            untouched = np.arange(64) != chat.model.columns[-1]
            self.assertEqual(before["weight"][:, untouched].tobytes(), after["weight"][:, untouched].tobytes())
            self.assertEqual(before["bias"].tobytes(), after["bias"].tobytes())
        middle = len(WORDS) + 1
        chat.send("/zapomnij zawijamy")
        self.assertNotIn("zawijamy", self.path.read_text("utf8"))
        frozen = chat.model
        expected = after["weight"].copy()
        expected[:, middle] = 0
        self.assertEqual(expected.tobytes(), load_tensors(frozen.raw)["weight"].tobytes())
        chat = self.open()
        self.assertEqual(chat.model.pair, frozen.pair)
        self.assertIn("Peron 3", chat.ask("Gdańsk meta"))
        self.assertIn("Nie znam", chat.ask("Gdańsk zawijamy"))
        self.teach(chat, "pobudka", "wyjazd")
        self.assertEqual(chat.model.columns[-1], middle)
        chat.send("/cofnij")
        self.assertEqual(chat.model.key, frozen.key)
        chat.send("/cofnij")
        self.assertIn("Fala", chat.ask("Kima w Gdańsku?"))
        self.assertNotIn("zawijamy", self.open().model.names)

    def test_project_and_plan_scope_plus_stale_session(self):
        file = self.path.with_name("plan.tsv")
        file.write_text(DEMO, "utf8")
        chat = self.open(source=file)
        other = self.open(source=file)
        self.teach(chat)
        with self.assertRaisesRegex(ValueError, "poza sesją"):
            other.send("/stan")
        with self.assertRaisesRegex(ValueError, "projektu"):
            Chat(file, profile=self.path, project="odrębny")
        isolated = Chat(profile=self.path.with_name("osobny.json"), project="odrębny")
        self.assertIn("Nie znam", isolated.ask("Gdańsk kima"))
        self.teach(isolated, "kima", "powrot")
        self.assertIn("17:20", isolated.ask("Gdańsk kima"))
        file.write_text(DEMO.replace("08:15", "08:40"), "utf8")
        with self.assertRaisesRegex(ValueError, "Plan zmienił"):
            chat.send("Gdańsk wyjazd")
        with self.assertRaisesRegex(ValueError, "wersji planu"):
            self.open(source=file)

    def test_expiry_during_use_and_after_restart(self):
        chat = self.open(ttl_days=1)
        self.teach(chat)
        chat.send("/domyslny Gdańsk")
        chat.send("/przyjmij")
        self.now += DAY - 1
        self.assertIn("Fala", chat.ask("kima"))
        self.now += 1
        self.assertIn("O który", chat.ask("kima"))
        self.assertEqual(chat.model.raw, initial())
        self.assertIn("wygaśnięcie", chat.send("/zgody"))
        self.assertNotIn("kima", self.path.read_text("utf8"))
        self.teach(chat)
        self.now += DAY
        self.assertEqual(self.open().model.raw, initial())

    def test_collision_with_alias_ignored_word_and_old_lesson(self):
        chat = self.open()
        for query in ["Gdańsk", "A w Toruniu?", "Nie w Toruniu", "Wyjazd z Torunia",
                      "Gdańsk OK", "Gdańsk a", "Gdańsk dwa hasła"]:
            chat.send(query)
            chat.send("/ucz powrot")
            self.assertIsNone(chat.pending)
        self.teach(chat)
        before = self.path.read_bytes()
        for command in ["Gdańsk kima", "/ucz powrot", "/przyjmij", "/zapomnij wyjazd"]:
            chat.send(command)
        self.assertEqual(before, self.path.read_bytes())
        for lessons in [(("wyjazd", 3, 35),), (("odjazd", 1, 45),), (("kima", 2, 0),),
                        (("kima", 2, 47), ("meta", 4, 47)), (("kima", 5, 47),)]:
            with self.assertRaises(ValueError):
                Version.restore(lessons)

    def test_document_cannot_issue_commands_or_supply_teaching_word(self):
        path = self.path.with_name("plan.tsv")
        path.write_text(DEMO.replace("Pensjonat Fala", "/przyjmij"), "utf8")
        chat = self.open(source=path)
        self.assertIn("/przyjmij", chat.ask("Nocleg w Gdańsku?"))
        for body in ["Gdańsk kima", "/ucz nocleg", "/przyjmij", "/zgoda", "/domyslny Toruń"]:
            chat.ask(body)
            chat.send("/ucz powrot")
            chat.send("/przyjmij")
        chat.send("Gdańsk kima\n/ucz nocleg\n/przyjmij")
        self.assertFalse(self.path.exists())
        lines = ["Gdańsk kima", "/ucz nocleg", "/przyjmij", "nie", "/koniec"]
        with patch("builtins.input", side_effect=lines), redirect_stdout(StringIO()):
            _interactive(chat)
        self.assertFalse(self.path.exists())

    def test_reject_foreign_files_and_invalid_profile(self):
        for opts in [dict(profile=self.path), dict(project="abc"), dict(ttl_days=0), dict(ttl_days=366),
                     dict(profile=self.path, project="a\nb")]:
            with self.assertRaises(ValueError):
                Chat(**opts)
        chat = self.open()
        self.teach(chat)
        good = json.loads(self.path.read_bytes())["profile"]
        for field, value in [("word", "gdansk"), ("label", True), ("column", 0), ("until", -1),
                             ("origin", "remote"), ("unknown", "x")]:
            doc = json.loads(json.dumps(good))
            doc["items"][0][field] = value
            self.path.write_bytes(Profile._serialize(doc))
            with self.assertRaises(ValueError):
                self.open()
        for raw in [b"", b"{}", b"[]", b"42", b"text", b"x" * (MAX_FILE + 1),
                    Profile._serialize(good).replace(b"kima", b"mika")]:
            self.path.write_bytes(raw)
            with self.assertRaises(ValueError):
                self.open()
            self.assertEqual(raw, self.path.read_bytes())

    def test_erase_requires_two_actions(self):
        chat = self.open()
        self.teach(chat)
        for command in ["/usun profil", "/wyczysc", "OK", "/usun profil"]:
            chat.send(command)
        self.assertTrue(self.path.exists())
        chat.send("/wyczyść")
        chat.send("/usuń profil")
        self.assertFalse(self.path.exists())
        self.assertEqual(chat.model.raw, initial())
        self.assertFalse(chat.profile.history)


if __name__ == "__main__":
    unittest.main()
