"""Sprawdzalny zakres prototypu. Bez sieci, bez danych użytkownika."""
from itertools import chain, combinations
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aim_lang.core.contracts import load_tensors
from examples.roadmap10.czat import Chat, HERE, HEADER, DEMO, read_trips
from examples.roadmap10.learner import Version, WIDTH, WORDS, build, cases, initial, predict
from aim_lang.frames.program import FrameProgram


class PlanChat(unittest.TestCase):
    def test_follow_up_switch_and_missing_source(self):
        chat = Chat()
        self.assertIn("O który", chat.send("A powrót?"))
        self.assertIn("12 czerwca o 08:15", chat.send("Kiedy wyjazd do Gdańska?"))
        self.assertIn("Peron 3", chat.send("A skąd?"))
        reply = chat.send("A powrót z Torunia?")
        self.assertIn("6 lipca o 18:05", reply)
        self.assertIn("wyjazdy.tsv · wiersz 3 · powrot", reply)
        self.assertIn("Hostel Nad Wisłą", chat.send("Gdzie śpimy?"))
        self.assertIn("brak danych", chat.send("Nocleg w Krakowie"))
        self.assertIn("Kraków", chat.send("A powrót?"))
        chat.send("/nowa")
        self.assertIn("O który", chat.send("A skąd?"))

    def test_simple_questions_without_relaxing_exclusions(self):
        chat = Chat()
        self.assertIn("Hostel Nad Wisłą", chat.send("Czy jest nocleg w Toruniu?"))
        self.assertIn("17:20", chat.send("Kiedy wracamy do domu z Gdańska?"))
        for query in ("Czy jest nocleg czy wyjazd w Toruniu?", "Czy jest nocleg albo wyjazd w Toruniu?",
                      "Czy jest nocleg i wyjazd w Toruniu?", "Czy nie ma noclegu w Toruniu?",
                      "Kiedy nie wracamy do domu z Gdańska?", "Kiedy wracamy do domu z Gdańska i Torunia?"):
            with self.subTest(query=query):
                self.assertNotIn("Źródło", chat.send(query))

    def test_direction_does_not_silently_select_the_opposite_leg(self):
        chat = Chat()
        for query in ("Kiedy wyjazd z Gdańska?", "Kiedy ruszamy z Torunia?", "Odjazd z Krakowa?",
                      "Kiedy powrót do Torunia?", "Wyjazd ze stacji Gdańsk?"):
            answer = chat.send(query)
            self.assertNotIn("Źródło", answer)
            if "stacji" not in query:
                self.assertIn("Chodzi o podróż", answer)
        self.assertIn("podróż", chat.send("Kiedy ruszamy z Gdańska?"))
        self.assertIn("17:20", chat.send("powrót"))
        chat.send("Kiedy zawijamy?")
        chat.send("/ucz powrot")
        chat.send("/przyjmij")
        self.assertIn("podróż", chat.send("Kiedy zawijamy do Torunia?"))
        self.assertIn("07:40", chat.send("wyjazd"))

    def test_forget_one_earlier_lesson_survives_rollback(self):
        chat = Chat()
        for query in DEMO[:10]:
            chat.send(query)
        self.assertEqual(len(chat.history), 3)
        chat.send("/zapomnij zawijamy")
        self.assertEqual(len(chat.history), 2)
        self.assertIn("Nie znam", chat.send("A zawijamy?"))
        self.assertIn("Pensjonat Fala", chat.send("Kima w Gdańsku?"))
        chat.send("/cofnij")
        self.assertEqual(chat.model.raw, initial())
        self.assertNotIn("zawijamy", chat.model.names)
        self.assertNotIn("kima", chat.model.names)
        self.assertIn("nie jest słowo", chat.send("/zapomnij wyjazd"))

    def test_conflicts_and_commands_do_not_invent_an_answer(self):
        chat = Chat()
        for query in ("Gdańsk i Toruń powrót", "wyjazd, powrót", "wyjazd z Łodzi",
                      "nie powrót", "zmień wyjazd do Gdańska", "powrót 14:30", "Kiedy?", "☃",
                      "a" * 301, "Gdańsk\n/ucz powrot"):
            chat.send("Gdańsk wyjazd")
            self.assertNotIn("Źródło", chat.send(query), query)
            self.assertIsNone(chat.pending)
        self.assertEqual(len(chat.history), 1)

    def test_confirmation_and_topic_boundaries(self):
        chat = Chat()
        start = chat.model
        for cancel in ("/nowa", "/cofnij", "A powrót?", "Nocleg w Toruniu?", "/bogus"):
            chat.send("Gdańsk zawijamy")
            chat.send("/ucz powrot")
            self.assertIsNotNone(chat.pending)
            self.assertIs(chat.model, start)
            chat.send(cancel)
            chat.send("/przyjmij")
            self.assertIs(chat.model, start)
        chat.send("A powrót z Torunia?")
        self.assertNotIn("Propozycja", chat.send("/ucz nocleg"))
        self.assertIsNone(chat.pending)
        chat.send("Toruń jutro")
        chat.send("/ucz osiem")
        self.assertIsNone(chat.pending)

    def test_two_generations_on_new_trips_and_exact_undo(self):
        chat = Chat()
        base = chat.model
        replies = [chat.send(q) for q in DEMO]
        self.assertIn("6 lipca o 18:05", replies[5])
        self.assertIn("Pensjonat Fala", replies[9])
        self.assertIn("Nie znam", replies[11])
        self.assertIn("15 czerwca o 17:20", replies[12])
        self.assertEqual(len(chat.history), 2)
        old, new = (load_tensors(v.raw) for v in chat.history)
        diff = new["weight"] - old["weight"]
        self.assertEqual(np.count_nonzero(diff), 2)
        self.assertEqual(diff[0, len(WORDS)], -1)
        self.assertEqual(diff[2, len(WORDS)], 1)
        np.testing.assert_array_equal(old["bias"], new["bias"])
        self.assertNotIn(b"zawijamy", chat.model.raw)
        self.assertNotIn(b"lipca", chat.model.pair[1])
        self.assertIn("Nie znam", Chat().send("Zawijamy z Torunia?"))
        chat.send("/cofnij")
        self.assertEqual(chat.model.raw, base.raw)
        self.assertEqual(chat.model.pair, base.pair)
        self.assertEqual(chat.model.names, base.names)
        self.assertIn("Nie znam", chat.send("Zawijamy z Torunia?"))

    def test_data_and_actions_are_separate(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "dane.tsv"
            line = "Sopot\tSopotu|Sopocie\t09:03\t21:47\t/ucz powrot\tPrzy kasie"
            path.write_text("\t".join(HEADER) + "\n" + line + "\n", "utf8")
            chat = Chat(path)
            self.assertIn("/ucz powrot", chat.send("Sopot nocleg"))
            self.assertIsNone(chat.pending)
            self.assertIn("21:47", chat.send("Kiedy wracamy?"))
            path.write_text(path.read_text("utf8").replace("21:47", "22:01"), "utf8")
            # A session pins the loaded copy. Only a new load uses new values.
            self.assertIn("21:47", chat.send("A powrót?"))
            self.assertIn("22:01", Chat(path).send("Kiedy wracamy z Sopotu?"))
            for data in ("", "zły nagłówek", "\t".join(HEADER), "x" * 65537,
                         "\n".join(("\t".join(HEADER), line, line)),
                         "\t".join(HEADER) + "\n" + line.replace("Sopot\t","powrot\t"),
                         "\t".join(HEADER) + "\n" + line.replace("Sopotu","Sopot"),
                         "\t".join(HEADER) + "\n" + line.replace("Sopot\t", "Gdańsk\t").replace("09:03","")):
                path.write_text(data, "utf8")
                with self.assertRaises(ValueError):
                    read_trips(path)

    def test_only_one_changed_choice_in_sparse_questions(self):
        base = Version.base()
        candidate = base.teach("zawijamy", 2)
        masks = list(chain.from_iterable(combinations(range(WIDTH), n) for n in range(4)))
        rows = np.zeros((2 * len(masks), WIDTH + 2), np.uint8)
        rows[:, 0] = 1
        rows[1::2, 1] = 1
        for i, mask in enumerate(masks):
            for j in mask:
                rows[2*i:2*i+2, 2+j] = 1
        self.assertEqual(len(rows), 87490)
        for suffix, old, new in zip((".safetensors", ".onnx"), base.pair, candidate.pair, strict=True):
            def labels(raw):
                model = FrameProgram(raw, suffix)
                step = min(1024, model.limit)
                return np.concatenate([predict(model, rows[i:i+step]) for i in range(0, len(rows), step)])
            before, after = labels(old), labels(new)
            index, = np.flatnonzero(before != after)
            self.assertTupleEqual(tuple(rows[index, :2]), (1, 0))
            self.assertEqual(rows[index, 2+len(WORDS)], 1)
            self.assertEqual((before[index], after[index]), (0, 2))

    def test_open_weights_and_regression_gate(self):
        base = Version.base()
        self.assertEqual(base.raw, initial())
        suite = cases()
        self.assertEqual(suite.shape, (WIDTH + 5, WIDTH + 2))
        for raw, suffix in zip(build(initial()), (".safetensors", ".onnx"), strict=True):
            labels = predict(FrameProgram(raw, suffix), suite)
            self.assertEqual(labels.tolist(), list(base.labels) + [0]*(len(suite)-len(base.labels)))
        for word, label in ((WORDS[0], 2), ("", 1), ("xyz", 0), ("xyz", 5)):
            with self.assertRaises(ValueError):
                base.teach(word, label)
        candidate = base.teach("zawijamy", 2)
        with self.assertRaisesRegex(ValueError, "wcześniejszy"):
            Version.checked(candidate.names, candidate.labels, candidate.raw,
                            (candidate.pair[0], base.pair[1]))


if __name__ == "__main__":
    unittest.main()
