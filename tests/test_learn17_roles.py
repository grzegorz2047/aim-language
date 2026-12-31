"""Jawny sprawdzian Claude'a z recenzji 745. Sztuczne przypadki, bez danych klientów."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from aim_lang.learn.project import Project
from aim_lang.learn.reader import Policy as FrozenPolicy

UNKNOWN = ("Delta", "Hurtownia Kreska", "firma Tuszpol")
PREFIXES = (
    "Wystawca: {}", "Wystawcą jest {}", "Dostawca materiałów: {}", "Dostawca papieru to {}",
    "Fakturę wystawiła {}", "Faktura od {}", "Sprzedawca {}", "Sprzedaje {}",
    "Rachunek przysłała {}", "Dokument sporządziła {}", "Zakup w {}", "Kupione od {}",
    "Autorem faktury jest {}",
)
LINKS = (". ", ", ", "\n", " - ", " i ")
TAILS = (
    "Nabywca: {}.", "Płatnikiem jest {}.", "Płatnikiem tej faktury jest {}.",
    "Klientem tej firmy jest {}.", "Towar odebrała {}.", "Zapłaciła {}.",
    "Zapłaci za to {}.", "{} zapłaci.", "{} odebrała towar.", "Zamówienie złożyła {}.",
    "Transport zapewnia {}.", "Dotyczy zlecenia od {}.", "Towar dla {}.",
    "Adres dostawy: {}.", "Kopię dostała {}.", "Projekt przysłała {}.",
    "Reklamację przysłała {}.", "Zamówienie od {}.", "{} przysłała zamówienie.",
    "{}, magazyn nr 2.",
)
FIRMS = {"Alfa Druk": "ALFA", "Beta Papier": "BETA"}


class Roles(unittest.TestCase):
    def test_unknown_issuer_with_known_company_in_another_role(self):
        texts = [a.format(u)+link+b.format(k)
                 for a, u, link, b, k in product(PREFIXES, UNKNOWN, LINKS, TAILS, FIRMS)]
        self.assertEqual(len(set(texts)), 7800)
        baseline = FrozenPolicy([dict(role="issuer", quote=name, value=value, id=i)
                                 for i, (name, value) in enumerate(FIRMS.items(), 1)])
        old = baseline.observe(texts, source="document")
        self.assertEqual(sum(r["candidate"] != "ASK" for r in old), 958)
        with TemporaryDirectory() as temp:
            project = Project.create(Path(temp)/"Faktury")
            for name, value in FIRMS.items():
                c = project.correct("Wystawca: "+name, name, value)
                i = project.learn(c, confirm=c["token"])["id"]
                project.activate(i, confirm=project.compare(i)["token"])
            for sample in (texts, [tail.format(k) for tail, k in product(TAILS, FIRMS)]):
                answers = project.predict_many(sample, source="document")
                errors = [text for text, r in zip(sample, answers, strict=True) if r["candidate"] != "ASK"]
                self.assertEqual(errors, [])
            # The role after the name can contradict the beginning of the clause.
            late = ["Faktura od Alfa Druk w roli odbiorcy.", "Faktura od Alfa Druk jako płatnika.",
                    "Rachunek od Beta Papier (klient końcowy).",
                    "Fakturę przysłała Alfa Druk jako pośrednik płatnika.",
                    "Faktura za druk od Alfa Druk w roli odbiorcy."]
            self.assertEqual([r["candidate"] for r in project.predict_many(late)], ["ASK"] * len(late))
            ambiguous = [
                "Przelew od Alfa Druk za fakturę nr 17.", "Wpłata od Beta Papier za rachunek nr 3.",
                "Beta Papier przysłała przelew za fakturę.", "Alfa Druk przysłała potwierdzenie zapłaty faktury.",
                "Zaliczka od Alfa Druk na poczet faktury 8.", "Dopłata od Beta Papier do faktury 4.",
                "Zwrot faktury od Alfa Druk.", "Uwagi od Alfa Druk do rachunku.",
                "Odpowiedź od Alfa Druk w sprawie faktury.", "Alfa Druk przysłała korektę danych do faktury.",
                "Pytanie od Beta Papier o fakturę 12.", "Alfa Druk przesłała nam fakturę firmy Delta.",
                "Faktura za kuriera z Alfa Druk.", "WZ podpisała Alfa Druk.",
                "Faktura nr 12 od Delta, WZ od Alfa Druk.", "Faktura Delta, dostawca Alfa Druk.",
                "Nadawca Alfa Druk, zwrot naszej faktury 12.", "Alfa Druk, faktura Delta nr 12.",
                "Alfa Druk, faktura do wystawienia.", "Wystawca: Alfa Druk, przepraszam, Delta.",
                "Wystawca: Alfa Druk. Korekta: Delta.", "Wystawca: Alfa Druk, a właściwie Delta.",
                "Wystawca Alfa Druk do ustalenia.", "Wystawca: Alfa Druk, dział: reklamacja faktury.",
                "Faktura od Alfa Druk za ulotki wystawiona przez Deltę.",
                "Faktura od Alfa Druk za druk wystawiła Delta.",
                "Alfa Druk wystawiła fakturę za Deltę.",
                "Fakturę wystawiła Alfa Druk za namową Delty.",
                "Wystawca: Alfa Druk za zgodą Delty.",
                "Alfa Druk wystawiła fakturę za nich.",
                "Faktura od Alfa Druk za wystawienie dokumentu.",
            ]
            self.assertEqual([r["candidate"] for r in project.predict_many(ambiguous)], ["ASK"] * len(ambiguous))
            for text in ambiguous:
                quote = next(k for k in FIRMS if k in text)
                with self.assertRaises(ValueError, msg=text):
                    project.correct(text, quote, FIRMS[quote])
            controls = project.predict_many(["Faktura od Alfa Druk.", "Beta Papier przysłała paragon."])
            self.assertEqual([r["candidate"] for r in controls], ["ALFA", "BETA"])
