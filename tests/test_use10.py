"""Przykłady użytkowe do AIM 9.1, 9.2 i 10.0. Wyniki porównujemy z osobnymi wyliczeniami."""
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import re
import tempfile
import unittest

import numpy as np

from aim_lang.records.extensions import Artifact, compile_pair
from examples.use10 import uzyj

HERE = Path(__file__).resolve().parents[1] / "examples/use10"
FORMATS = "safetensors", "onnx"


def half_up(value, places):
    unit = Fraction(1, 10**places)
    whole, rest = divmod(value / unit, 1)
    return (whole + (rest >= Fraction(1, 2))) * unit


def comma(value, places=None):
    text = str(Decimal(value.numerator) / value.denominator)
    if places is not None:
        text = str(Decimal(text).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP))
    return text.replace(".", ",")


def cake(old, new, a_unit, b_unit, amounts):
    if not (50 <= old <= 600 and 50 <= new <= 600 and a_unit in (0, 1) and b_unit in (0, 1)):
        return "REFUSE Średnica od 5 do 60, jednostka 0 (cm) albo 1 (cale)."
    if a_unit != b_unit:
        return "REFUSE Podaj obie średnice w tej samej jednostce."
    ratio = Fraction(new, old) ** 2
    lines = ["Mnożnik " + comma(half_up(ratio, 2), 2)]
    return "\n".join(lines + [f"{a} → {comma(half_up(a * ratio, 1))}" for a in amounts if a])


def meal(people, minutes, oven, stock, urgent, times, ovens, dishes):
    """Porównuje krotki zamiast liczyć punkty. Czas przechodzi po kolei każdą minutę."""
    if not people or not minutes or oven > 1:
        return "REFUSE Podaj liczbę osób, czas w minutach i piekarnik 0 albo 1."

    def options(limit):
        found = []
        for n, need in enumerate(dishes, 1):
            if times[n-1] and any(need) and ovens[n-1] <= oven and times[n-1] <= limit:
                have = {p for p in range(6) if need[p] and stock[p]}
                buy = [(p + 1, need[p] * people - stock[p]) for p in range(6) if need[p] * people > stock[p]]
                found.append(((len(buy), -len(have & {p for p in range(6) if urgent[p]}), -len(have)), n, buy))
        return sorted(found, key=lambda x: x[:2])
    now = options(minutes)
    if now:
        rank, n, buy = now[0]
        text = f"Danie {n}" + (" (remis, wybrano niższy numer)" if sum(x[0] == rank for x in now) > 1 else "")
        text += ". Dokup:" + "".join(f" produkt {p} × {k};" for p, k in buy) if buy else ". Nic nie kupuj."
    else:
        rank, text = None, "BRAK Żadne danie nie pasuje."
    for limit in range(minutes + 1, 256):
        then = options(limit)
        if then and (rank is None or then[0][0] < rank):
            return text + f"\nOd {limit} min: danie {then[0][1]}"
    return text


class Use10Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {n: [Artifact.open(HERE / f"{n}.{ext}") for ext in FORMATS]
                      for n in ("gdzie", "tortownica", "zapasy")}

    def ask(self, name, rows):
        safe, onnx = [uzyj.ask(m, rows) for m in self.models[name]]
        self.assertEqual(safe, onnx)
        return safe

    def call(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = uzyj.main(list(map(str, args)))
        return code, out.getvalue(), err.getvalue()

    def test_artifacts_match_source(self):
        for name in self.models:
            pair = compile_pair((HERE / f"{name}.aim").read_text("utf-8"), HERE)
            for blob, ext in zip(pair, FORMATS):
                self.assertEqual(blob, (HERE / f"{name}.{ext}").read_bytes(), name)

    def test_catalog_covers_every_program(self):
        catalog = json.loads((HERE / "catalog.json").read_text("utf-8"))
        self.assertEqual(set(catalog), {f"use10/{p.name}" for p in HERE.glob("*.aim")})
        for path, (title, text, group, sample, hint) in catalog.items():
            self.assertTrue(title and text and group and hint)
            name = Path(path).stem
            answer, = self.ask(name, np.array([sample], np.uint8))
            self.assertRegex(answer, {"gdzie": "^OK strona 3", "tortownica": "300 → 432", "zapasy": "Od 45 min"}[name])

    # Gdzie to napisano?

    def test_empty_page_keeps_its_number(self):
        for end in ("", "\f"):
            hits = uzyj.search(("Wstęp\n\f\f\nMasz ZWROT\r\n  towaru" + end).encode(), "zwrot towaru")
            self.assertEqual([(h[0], h[1]) for h in hits], [("OK strona 3, wiersz 2", 3)])

    def test_search_matches_plain_scan(self):
        rng = random.Random(910)
        seen = dict.fromkeys(("OK", "CZĘŚĆ", "none"), 0)
        for _ in range(400):
            pages = ["".join(rng.choices("ab żŻ\n1.„”—", k=rng.randrange(60))) for _ in range(rng.randrange(1, 5))]
            pages[-1] += "a"  # Bez końcowej pustej strony, której nie dodaje się do dokumentu.
            quote = " ".join("".join(rng.choices("abż1.", k=rng.randrange(1, 4))) for _ in range(rng.randrange(1, 3)))
            expected = []
            for number, page in enumerate(pages, 1):
                pattern = r"\s+".join(map(re.escape, quote.split()))
                for m in re.finditer(f"(?=({pattern}))", page.lower()):
                    left, right = page[max(0, m.start()-1):m.start()+1], page[m.end(1)-1:m.end(1)+1]
                    cut = any(len(edge) == 2 and edge.isalnum() for edge in (left, right))
                    kind = "CZĘŚĆ SŁOWA" if cut else "OK"
                    line = page[:m.start()].count("\n") + 1
                    expected.append((f"{kind} strona {number}, wiersz {line}", number, m.start(), m.end(1)))
            data = "\f".join(pages).encode()
            for model in self.models["gdzie"]:
                self.assertEqual(uzyj.search(data, quote, program=model), expected, (pages, quote))
            seen["none"] += not expected
            for text, *_ in expected:
                seen[text.split()[0]] += 1
        self.assertTrue(all(n > 20 for n in seen.values()), seen)

    def test_punctuation_is_not_a_part_of_a_word(self):
        for text in ("„zwrot”", "a—zwrot–b", "zwrot…", "“zwrot”", "\u200bzwrot", "«zwrot»", "zw\u00adrot", "ZWROT\u00a0"):
            self.assertEqual([h[0] for h in uzyj.search(text.encode(), "zwrot")], ["OK strona 1, wiersz 1"], text)
        for text in ("zwrotów", "bezzwrot", "zwrot5", "5zwrot", "zwrotż", "zwrot\u00adu"):
            self.assertEqual([h[0].split()[0] for h in uzyj.search(text.encode(), "zwrot")], ["CZĘŚĆ"], text)
        self.assertEqual([h[0].split()[0] for h in uzyj.search("Umowa. 5 €".encode(), ".")], ["OK"])
        self.assertEqual([h[0].split()[0] for h in uzyj.search("Die STRASSE".encode(), "straße")], ["OK"])

    def test_one_changed_byte_never_matches(self):
        quote = bytes(range(97, 97 + 26)) + b"0123456789" + bytes(range(97, 97 + 12))
        rows = [uzyj.PLACE.pack(1, 1, 0, 0, bytes(8), bytes(8), quote, quote)]
        for i in range(48):
            for delta in (1, 128, 255):
                text = bytearray(quote)
                text[i] = (text[i] + delta) % 256
                rows.append(uzyj.PLACE.pack(1, 1, 0, 0, bytes(8), bytes(8), quote, bytes(text)))
        answers = self.ask("gdzie", np.frombuffer(b"".join(rows), np.uint8).reshape(-1, uzyj.PLACE.size))
        self.assertEqual(answers, ["OK strona 1, wiersz 1"] + [""] * 144)

    def test_changed_file_needs_a_new_quote(self):
        with tempfile.TemporaryDirectory() as folder:
            doc, card = Path(folder, "umowa.txt"), Path(folder, "karta.json")
            doc.write_bytes("Termin zwrotu: 14 dni".encode())
            self.assertEqual(self.call("gdzie", doc, "termin zwrotu", "--zapisz", card)[0], 0)
            saved = card.read_bytes()
            self.assertIn("OK strona 1", self.call("gdzie", doc, "--sprawdz", card)[1])
            doc.write_bytes("Nowy wstęp\fTermin zwrotu: 7 dni".encode())
            code, text, _ = self.call("gdzie", doc, "--sprawdz", card)
            self.assertEqual(code, 0)
            self.assertIn("ODŚWIEŻ strona 2, wiersz 1", text)
            self.assertIn("Poprzednio: strona 1, wiersz 1", text)
            self.assertNotIn("OK ", text)
            # Sam początek dłuższego słowa nie potwierdza zapisanego cytatu.
            doc.write_bytes("Termin zwrotuuu".encode())
            code, text, _ = self.call("gdzie", doc, "--sprawdz", card)
            self.assertEqual((code, text.split(" strona")[0]), (1, "CZĘŚĆ SŁOWA"))
            # Istniejącej karty nie zastępujemy.
            self.assertEqual(self.call("gdzie", doc, "termin", "--zapisz", card)[0], 2)
            self.assertEqual(card.read_bytes(), saved)

    def test_card_is_checked_before_use(self):
        with tempfile.TemporaryDirectory() as folder:
            doc, card = Path(folder, "umowa.txt"), Path(folder, "karta.json")
            doc.write_bytes(b"Mam kot i pies")
            code, text, _ = self.call("gdzie", doc, "kota", "--zapisz", card)
            self.assertEqual((code, card.exists()), (1, False))
            self.assertIn("Nie zapisano karty", text)
            self.assertEqual(self.call("gdzie", doc, "kot", "--zapisz", card)[0], 0)
            good = json.loads(card.read_text("utf-8"))
            self.assertEqual(good["miejsca"], ["strona 1, wiersz 1"])
            self.assertEqual(self.call("gdzie", doc, "pies", "--sprawdz", card)[0], 2)
            other = Path(folder, "inny.txt")
            other.write_bytes(b"kot")
            self.assertIn("Ta karta dotyczy pliku umowa.txt.", self.call("gdzie", other, "--sprawdz", card)[1])
            for bad in ([], None, "x", {}, good | {"sha256": ""}, good | {"sha256": 5}, good | {"cytat": 5},
                        good | {"miejsca": None}, good | {"miejsca": [1]}, good | {"sha256": good["sha256"].upper()+"A"}):
                card.write_text(json.dumps(bad), "utf-8")
                code, _, error = self.call("gdzie", doc, "--sprawdz", card)
                self.assertEqual((code, error.strip()), (2, "Błąd: " + uzyj.CARD), bad)

    def test_long_line_stays_readable(self):
        with tempfile.TemporaryDirectory() as folder:
            doc = Path(folder, "dlugi.txt")
            doc.write_bytes(b"kot i pies oraz " * 3000)
            text = self.call("gdzie", doc, "kot")[1]
            self.assertLess(len(text), 6000)
            self.assertIn("Pokazano 20 z 3000 miejsc", text)

    def test_changed_version_is_found_on_every_digest_byte(self):
        old = sha256(b"x").digest()[:8]
        rows = [uzyj.PLACE.pack(1, 1, 0, 0, old, old, b"a", b"a")]
        for i in range(8):
            new = bytearray(old)
            new[i] ^= 1
            rows.append(uzyj.PLACE.pack(1, 1, 0, 0, old, bytes(new), b"a", b"a"))
        answers = self.ask("gdzie", np.frombuffer(b"".join(rows), np.uint8).reshape(-1, uzyj.PLACE.size))
        self.assertEqual([a.split()[0] for a in answers], ["OK"] + ["ODŚWIEŻ"] * 8)

    # Zmień tortownicę

    def test_recipe_from_the_question(self):
        factor, amounts = uzyj.rescale(["mąka"], [160], 80, 60, (1, 1))
        self.assertEqual((factor, amounts), ("Mnożnik 0,56", ["90"]))

    def test_rounding_once_matches_fractions(self):
        rng = random.Random(920)
        cases = [(80, 60, 1, 1, [160]), (50, 600, 0, 0, [65535]*8), (600, 50, 0, 0, [1, 72, 65535]),
                 (49, 60, 0, 0, [1]), (60, 601, 0, 0, [1]), (0, 0, 0, 0, []), (65535, 65535, 0, 0, [1]),
                 (80, 60, 0, 1, [1]), (80, 60, 2, 2, [1]), (80, 60, 1, 255, [1])]
        cases += [(o, n, 0, 0, [rng.randrange(1, 65536)]) for o in range(50, 601, 11) for n in range(50, 601, 7)]
        cases += [(rng.randrange(45, 610), rng.randrange(45, 610), 1, 1,
                   [rng.choice((0, rng.randrange(65536), rng.randrange(20))) for _ in range(8)]) for _ in range(1500)]
        rows = b"".join(uzyj.CAKE.pack(o, n, a, b, *(x + [0]*8)[:8]) for o, n, a, b, x in cases)
        answers = self.ask("tortownica", np.frombuffer(rows, np.uint8).reshape(-1, uzyj.CAKE.size))
        for case, answer in zip(cases, answers, strict=True):
            self.assertEqual(answer, cake(*case), case)

    def test_long_recipe_keeps_order(self):
        amounts = list(range(1, 20))
        self.assertEqual(uzyj.rescale(list("abcdefghijklmnopqrs"), amounts, 100, 200)[1],
                         [str(4 * a) for a in amounts])

    # Zużyj zapasy

    def test_kitchen_against_every_minute(self):
        rng = random.Random(1000)
        none, one = [0]*6, [1, 0, 0, 0, 0, 0]
        # Każdy rodzaj odpowiedzi ma jawny przypadek, niezależny od losowania.
        table = [
            ((1, 30, 0, one, none, [30]+[0]*5, none, [one]+[none]*5), "Danie 1. Nic nie kupuj."),
            ((1, 30, 0, none, none, [30]+[0]*5, none, [one]+[none]*5), "Danie 1. Dokup: produkt 1 × 1;"),
            ((1, 30, 0, one, none, [30, 20]+[0]*4, none, [one, one]+[none]*4),
             "Danie 1 (remis, wybrano niższy numer). Nic nie kupuj."),
            ((1, 29, 0, one, none, [30]+[0]*5, none, [one]+[none]*5), "BRAK Żadne danie nie pasuje.\nOd 30 min: danie 1"),
            ((1, 255, 0, one, none, [30]+[0]*5, one, [one]+[none]*5), "BRAK Żadne danie nie pasuje."),
            ((0, 30, 0, one, none, [30]+[0]*5, none, [one]+[none]*5),
             "REFUSE Podaj liczbę osób, czas w minutach i piekarnik 0 albo 1."),
        ]
        cases = [case for case, _ in table]
        for _ in range(1200):
            pick = lambda values, n=6: [rng.choice(values) for _ in range(n)]
            cases.append((rng.choice((0, 1, 2, 3, 255)), rng.choice((0, 20, 44, 45, 60, 255)), rng.choice((0, 1, 1, 2)),
                          pick((0, 1, 4, 255)), pick((0, 0, 1)), pick((0, 20, 45, 46, 60, 255)), pick((0, 0, 1, 2)),
                          [pick((0, 0, 1, 2, 255)) if rng.random() < .8 else [0]*6 for _ in range(6)]))
            if rng.random() < .3:
                # Dwa dania o tych samych składnikach. Czas i piekarnik nadal mogą je różnić.
                one, two = rng.sample(range(6), 2)
                cases[-1][-1][one] = cases[-1][-1][two]
        rows = [[p, m, o, *s, *u, *t, *v, *(x for d in dishes for x in d)] for p, m, o, s, u, t, v, dishes in cases]
        answers = self.ask("zapasy", np.array(rows, np.uint8))
        self.assertEqual(answers[:len(table)], [text for _, text in table])
        for case, answer in zip(cases, answers, strict=True):
            self.assertEqual(answer, meal(*case), case)

    def test_oven_dish_wins_from_minute_45(self):
        table = uzyj.read_table(HERE / "kuchnia.tsv")
        rows = np.vstack([uzyj.kitchen(table, 2, m, 1)[0] for m in range(1, 256)])
        answers = self.ask("zapasy", rows)
        self.assertEqual([a.split(".")[0] for a in answers],
                         ["BRAK Żadne danie nie pasuje"]*24 + ["Danie 1"]*20 + ["Danie 2"]*211)
        # Bez piekarnika próg znika.
        self.assertNotIn("Od", self.ask("zapasy", uzyj.kitchen(table, 2, 44, 0)[0])[0])

    # Polecenia

    def test_commands(self):
        self.assertIn("zwrot\n    towaru»", self.call("gdzie", HERE / "regulamin.txt", "zwrot towaru")[1])
        self.assertTrue(self.call("gdzie", HERE / "regulamin.txt", "dni")[1].startswith("ASK Znalazłem 3 miejsca"))
        self.assertEqual(self.call("gdzie", HERE / "regulamin.txt", "gwarancja")[0], 1)
        self.assertIn("mąka: 160 → 90 g", self.call("forma", HERE / "ciasto.tsv", "--z", 8, "--na", 6, "--cale")[1])
        self.assertEqual(self.call("gdzie", HERE / "regulamin.txt", "zwro")[0], 1)
        cook = lambda *more: self.call("zapasy", HERE / "kuchnia.tsv", "--osoby", 2, "--czas", 40, *more)[1]
        self.assertEqual(cook("--piekarnik"), "Danie „Makaron z serem”. Nic nie kupuj.\nOd 45 min: danie „Zapiekanka z cukinią”\n")
        self.assertEqual(cook(), "Danie „Makaron z serem”. Nic nie kupuj.\n")
        self.assertIn("Dokup: makaron × 2;", self.call("zapasy", HERE / "kuchnia.tsv", "--osoby", 3, "--czas", 60)[1])

    def test_names_and_spreadsheet_files(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "plik.tsv")
            source = (HERE / "kuchnia.tsv").read_text("utf-8").replace("Makaron z serem", "Nowy produkt 1, danie 2")
            for text, encoding in ((source, "utf-8-sig"), (source, "utf-16"), (source.replace("\n", "\t\r\n"), "utf-8")):
                file.write_bytes(text.encode(encoding))
                self.assertIn("Danie „Nowy produkt 1, danie 2”. Nic",
                              self.call("zapasy", file, "--osoby", 2, "--czas", 30)[1])
            for a, b in (("45\t1", "45\t220"), ("25\t0", "0\t0"), ("Zupa pomidorowa", ""), ("ser\t", "\t")):
                self.assertIn(a, source)
                file.write_text(source.replace(a, b, 1), "utf-8")
                self.assertEqual(self.call("zapasy", file, "--osoby", 2, "--czas", 60)[0], 2, b)
            for encoding in ("cp1250", "utf-16-le"):
                file.write_bytes(source.encode(encoding))
                for command in (("zapasy", file, "--osoby", 2, "--czas", 60), ("forma", file, "--z", 20, "--na", 24),
                                ("gdzie", file, "ser")):
                    code, _, error = self.call(*command)
                    self.assertEqual((code, "UTF-8" in error), (2, True))

    def test_wrong_input_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder, "zle.tsv")
            for text in ("składnik\tilość\tjednostka\nmąka\t0,5\tkg\n", "składnik\tilość\tjednostka\nmąka\t1\n", "", "a\tb\n"):
                bad.write_text(text, "utf-8")
                self.assertEqual(self.call("forma", bad, "--z", 20, "--na", 24)[0], 2, text)
                self.assertEqual(self.call("zapasy", bad, "--osoby", 2, "--czas", 30)[0], 2, text)
        for old, new in (("20,55", "24"), ("4", "24"), ("nan", "24"), ("20", "61"), ("-20", "24"), ("7000", "24")):
            self.assertEqual(self.call("forma", HERE / "ciasto.tsv", f"--z={old}", f"--na={new}")[0], 2)
        for quote in ("", " ", "x"*49):
            self.assertEqual(self.call("gdzie", HERE / "regulamin.txt", quote)[0], 2)
        self.assertEqual(self.call("zapasy", HERE / "kuchnia.tsv", "--osoby", 0, "--czas", 30)[0], 2)


if __name__ == "__main__":
    unittest.main()
