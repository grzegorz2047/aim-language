"""Jawny sprawdzian Claude'a z recenzji 745. Sztuczne przypadki, bez danych klientów."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from aim_learn17 import Project
from aim_reader17 import Policy as FrozenPolicy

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
            controls = project.predict_many(["Faktura od Alfa Druk.", "Beta Papier przysłała paragon."])
            self.assertEqual([r["candidate"] for r in controls], ["ALFA", "BETA"])
