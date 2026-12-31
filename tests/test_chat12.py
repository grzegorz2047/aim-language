"""AIM 11.0.2–12.0. Ten sam plan, rozdzielone odczyty, lekcje i porównania."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.chat.session import Chat, DEMO
from aim_lang.chat.model import ENGINES, LABELS, SLOTS, WORDS, Version
from aim_lang.chat.bundle import open_bundle, preview, write_preview
from aim_lang.chat.candidate import separate_words
from examples.roadmap12.probe import BASIC, REFUSE


class Kinds1102(unittest.TestCase):
    def test_type_before_lookup_with_or_without_trip(self):
        requests = {"Kiedy": (1, 2), "O której": (1, 2), "Gdzie": (3, 4), "Jaki": (3, 4),
                    "Ile": (), "Jaka cena": (), "Gdzie i kiedy": (), "Numer": ()}
        self.assertEqual(len(WORDS), 29)
        for engine in ENGINES:
            chat = Chat(engine=engine)
            for request, accepts in requests.items():
                for word, label in zip(WORDS, LABELS, strict=True):
                    for city in ("Toruń", ""):
                        q = f"{request} {word} {city}?"
                        chat.send("/nowa")
                        chat.ask(q)
                        expected = SLOTS[label-1] if label in accepts and city else None
                        self.assertEqual(chat.evidence.field if chat.evidence else None, expected, (engine, q))

    def test_what_time_how_long_and_price(self):
        c = Chat()
        self.assertIn("07:40", c.ask("Kiedy jedziemy do Torunia?"))
        self.assertIn("przyjazdu", c.ask("Ile jedziemy do Torunia?"))
        self.assertIsNone(c.evidence)
        self.assertIn("aktualna data", c.ask("Za ile wyjazd do Torunia?"))
        self.assertIsNone(c.evidence)
        self.assertIn("ceny", c.ask("Ile kosztuje nocleg w Gdańsku?"))
        self.assertIsNone(c.evidence)
        self.assertIn("Hostel", c.ask("Toruń, jaki hotel?"))
        self.assertIn("stanowisko 4", c.ask("A skąd?"))

    def test_protected_refusals(self):
        for engine in ENGINES:
            c = Chat(engine=engine)
            for line, label, query in BASIC:
                c.send("/nowa")
                c.ask(query)
                self.assertEqual((c.evidence.line, c.evidence.field), (line, SLOTS[label-1]))
            for query in REFUSE:
                c.send("/nowa")
                self.assertNotIn("Źródło", c.ask(query), query)
                self.assertIsNone(c.evidence)
                self.assertIsNone(c.unknown)


class Reader111(unittest.TestCase):
    def test_exact_bytes_of_question_probe_and_plan(self):
        message = "  Toruń, kiedy zwijamy obóz?"
        c = Chat()
        c.send(message)
        reading = c.reading
        self.assertEqual(reading.requested_kind, "czas")
        self.assertEqual(reading.suggestion, 2)
        self.assertEqual(reading.fragment.quote, "zwijamy obóz")
        self.assertIsNone(c.evidence)
        for part in (*reading.roles, reading.fragment, reading.probe.quote):
            self.assertEqual(part.revision, sha256(message.encode()).hexdigest())
            self.assertEqual(message.encode()[part.start:part.end].decode(), part.quote)
        self.assertIn("różnica", c.send("/dlaczego"))
        self.assertIn("18:05", c.send("/tylko powrot"))
        self.assertEqual(c.evidence.field, "powrot")
        plan = DEMO.encode()
        self.assertEqual(plan[c.evidence.start:c.evidence.end].decode(), c.evidence.quote)
        self.assertEqual(c.profile.rows(), ())

    def test_source_change_discards_the_request(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder, "plan.tsv")
            f.write_bytes(DEMO.encode())
            c = Chat(f)
            c.send("Toruń nocleg")
            c.send("Zwijamy obóz?")
            c.send("/ucz powrot")
            f.write_bytes(DEMO.replace("18:05", "18:06").encode())
            with self.assertRaisesRegex(ValueError, "Plan zmienił"):
                _ = c.reading
            self.assertIsNone(c.pending)
            self.assertIsNone(c.unknown)


class Lessons112(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "lato.json")

    def chat(self):
        return Chat(profile=self.path, project="lato")

    def teach(self, c):
        self.assertIn("Czy chodzi o powrót", c.send("Toruń, kiedy zwijamy obóz?"))
        self.assertIn("Brak kolizji", c.send("/ucz powrot"))
        self.assertIn("Zmieniono wagi", c.send("/przyjmij"))

    def test_identical_explanation_in_dictionary_and_both_graphs(self):
        probes = []
        for engine in ENGINES:
            c = Chat(engine=engine)
            c.send("Toruń, kiedy zwijamy obóz?")
            self.assertEqual(c.reading.suggestion, 2)
            probes.append(c.reading.probe)
            self.assertGreater(c.reading.probe.margin, 0)
            c.send("Toruń, gdzie zwijamy obóz?")
            self.assertEqual(c.reading.suggestion, 0)
            c.send("Toruń xyz")
            self.assertIsNone(c.reading.probe)
        self.assertEqual(probes[0], probes[1])
        self.assertEqual(probes[0], probes[2])

    def test_exact_phrase_roundtrip_and_removal(self):
        c = self.chat()
        self.teach(c)
        raw = self.path.read_text("utf8")
        self.assertIn("zwijamy oboz", raw)
        self.assertNotIn("Torun", raw)
        self.assertNotIn("18:05", raw)
        c = self.chat()
        self.assertIn("18:05", c.send("Kiedy zwijamy obóz w Toruniu?"))
        other = "To samo, ale o Gdańsk"
        self.assertIn("17:20", c.send(other))
        self.assertEqual(c.reading.roles[-1].revision, sha256(other.encode()).hexdigest())
        self.assertEqual(c.evidence.line, 2)
        self.assertNotIn(b"zwijamy oboz", preview(c.model).data)
        view = preview(c.model, include_words=True)
        target = self.path.with_suffix(".zip")
        write_preview(target, view, view.token)
        self.assertEqual(open_bundle(target).version.pair, c.model.pair)
        self.assertIn("18:05", Chat(bundle=target).ask("Toruń zwijamy obóz?"))
        c.send("/zapomnij zwijamy obóz")
        self.assertEqual(self.chat().model.pair, Version.restore().pair)
        self.assertNotIn("zwijamy", self.path.read_text("utf8"))

    def test_unsupported_qualifiers_mixed_and_quoted_requests_after_learning(self):
        c = self.chat()
        self.teach(c)
        c.send("Toruń zawijamy")
        c.send("/ucz powrot")
        c.send("/przyjmij")
        before = self.path.read_bytes()
        for question in ("Ile zawijamy?", "Ile zwijamy obóz?", "Gdzie zwijamy obóz?",
                         "Kiedy zwijamy obóz cena?", "Zwijamy obóz telefon", "Zwijamy obóz adres",
                         "Zwijamy obóz jutro", "Nie zwijamy obóz", "Zwijamy i obóz", "Zwijamy, obóz",
                         "Kiedy zwijamy obóz i wyjazd?", "„zwijamy obóz”", "Zwijamy w obóz",
                         "Gdzie i kiedy zwijamy obóz?", "Zwijamy obóz do Torunia?"):
            self.assertNotIn("Źródło", c.send("Toruń " + question), question)
            self.assertIsNone(c.evidence)
            self.assertIsNone(c.unknown, question)
        self.assertIn("Nie znam", c.send("Toruń zwiniemy obóz"))
        self.assertIsNone(c.evidence)
        self.assertEqual(before, self.path.read_bytes())

    def test_three_distinct_permissions_and_no_training_from_untrusted_text(self):
        c = self.chat()
        q = "Kiedy zwijamy obóz w Toruniu?"
        for ask, command, confirm in [(c.ask, "/ucz powrot", "/przyjmij"),
                                      (c.ask, "/przyklad powrot", "/zgoda"),
                                      (c.send, "/ucz powrot", "/zgoda"),
                                      (c.send, "/przyklad powrot", "/przyjmij"),
                                      (c.send, "/ucz nocleg", "/przyjmij"),
                                      (c.send, "/tylko powrot", "/przyjmij")]:
            ask(q)
            c.send(command)
            c.send(confirm)
            self.assertFalse(self.path.exists())
        with self.assertRaisesRegex(ValueError, "Przeciek"):
            separate_words(["zwijamy oboz"], ["A kiedy zwijamy obóz w Toruniu?"])
        separate_words(["zwijamy oboz"], ["Kiedy zwijamy?", "Czy to obóz?"])


class Shadow120(unittest.TestCase):
    def setUp(self):
        self.c = Chat()
        self.q = "Kiedy zwijamy obóz w Toruniu?"
        self.c.send(self.q)
        self.c.send("/przyklad powrot")
        self.c.send("/zgoda")
        self.c.build_candidate()
        self.grant = self.c.profile.rows("grant")[0]["id"]

    def test_form_trial_and_untrusted_inputs_do_not_start_comparisons(self):
        c = self.c
        c.send(self.q)
        self.assertIsNone(c.comparison)
        c.send("/porownaj 3")
        self.assertIn("Hostel", c.form("Toruń", "nocleg"))
        with self.assertRaises(ValueError):
            c.form("Toruń", "/zgoda")
        self.assertIn("18:05", c.send("/proba " + self.q))
        self.assertIn("Nie znam", c.ask(self.q))
        self.assertEqual(c.comparison["seen"], 0)
        self.assertIn("Nie znam", c.send(self.q))
        self.assertIsNone(c.evidence)
        self.assertIn("N+1 1", c.send("/ocen powrot"))
        self.assertIsNone(c.evidence)
        self.assertEqual(c.comparison["current"], 0)
        self.assertEqual(c.comparison["candidate"], 1)
        self.assertEqual(c.model.lessons, ())

    def test_question_budget_reserves_random_audit_then_exhausts(self):
        c = self.c
        c.send("/porownaj 2")
        self.assertIn("/ocen", c.send(self.q))
        self.assertNotIn("/ocen", c.send(self.q))
        with patch("aim_lang.chat.session.secrets.randbelow", return_value=0):
            self.assertIn("/ocen", c.send("Toruń wyjazd"))
            self.assertIn("pozostało 0", c.send("/pomin"))
            self.assertNotIn("/ocen", c.send("Toruń wyjazd"))
        self.assertEqual(c.comparison["random"], 1)
        self.assertEqual(c.comparison["seen"], 4)
        self.assertEqual(c.comparison["left"], 0)
        self.assertNotIn("Źródło", c.send("Toruń ile jedziemy"))
        self.assertEqual(c.comparison["seen"], 4)
        self.assertEqual(c.profile.rows("lesson"), ())

    def test_zero_budget_rejected_inputs_revocation_and_reset(self):
        c = self.c
        self.assertIn("limit", c.send("/porownaj 21"))
        self.assertIsNone(c.comparison)
        c.send("/porownaj 0")
        self.assertIn("N+1 powrót", c.send(self.q))
        self.assertNotIn("/ocen", c.send(self.q))
        self.assertIsNone(c.evidence)
        c.send("/porownaj stop")
        self.assertIsNone(c.comparison)
        c.send("/porownaj 2")
        c.send("/nowa")
        self.assertIsNone(c.comparison)
        c.send("/porownaj 2")
        c.send(self.q)
        c.send("/wycofaj " + self.grant)
        self.assertIsNone(c.comparison)
        self.assertIsNone(c.candidate)
        self.assertIn("wyłączone", c.send("/ocen powrot"))
        self.assertEqual(c.profile.rows(), ())
