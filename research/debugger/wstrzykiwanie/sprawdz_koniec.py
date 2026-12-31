"""Krok 4: czy zapisany wynik końcowy jest cały i czy da się go policzyć jeszcze raz. Niczego nie zapisuje.

    python research/debugger/wstrzykiwanie/sprawdz_koniec.py

Skrypt pomiaru poprawka_koniec.py zostaje taki, jaki był przy otwarciu zdań końcowych. Jego własne --odtworz porównuje
tylko zdania i werdykt. Tutaj porównujemy też sumy plików, podsumowania i trzy najczęstsze słowa z procentami.
"""

import json
import re
import sys

import numpy as np

import poprawka_koniec as koniec
import sprawdz_petla as petla
from sprawdz_poprawka import arrays
import uruchom
import wagi

PERCENT = 0.11   # Procenty w polu „trzy” mają jedną cyfrę po przecinku.


def digest(path):
    """Suma pliku z końcami wierszy LF, bo Git na Windowsie może je zamienić."""
    return petla.sha(path.read_bytes().replace(b"\r\n", b"\n"))


def files(saved, start):
    """Pliki planu, zdań, ustawień, programów i pomiaru: te same przy otwarciu, w wyniku i teraz."""
    return bool(start["pliki"]) and saved["pliki"] == start["pliki"] == {name: digest(wagi.HERE / name) for name in start["pliki"]}


def counted(saved):
    """Podsumowania i werdykt wynikają z zapisanych wierszy, a wiersze obejmują dokładnie zdania B, C i D."""
    data = json.loads((koniec.FOLDER / "zdania.json").read_text("utf-8"))
    wanted = [(g, k, t) for g in "BCD" for k, texts in data[g].items() for t in texts]
    again = json.loads(json.dumps(koniec.summaries(saved["zdania"], list(saved["podsumowanie"]))))
    return ([(r["grupa"], r["rodzaj"], r["zdanie"]) for r in saved["zdania"]] == wanted and again == saved["podsumowanie"]
            and koniec.verdict(again) == saved["werdykt"])


def same_words(a, b):
    """Te same słowa w tej samej kolejności, a procenty równe do zaokrąglenia."""
    number = r"(\d+\.\d)%"
    return re.sub(number, "%", a) == re.sub(number, "%", b) and np.allclose([float(x) for x in re.findall(number, a)], [float(x) for x in re.findall(number, b)], rtol=0, atol=PERCENT)


def replayed(saved, rows):
    rows = json.loads(json.dumps(rows))
    cells = lambda row: [row["zwykla"], *row["wersje"].values()]
    return (koniec.same(saved["zdania"], rows) and all(same_words(a["trzy"], b["trzy"]) for r, q in zip(saved["zdania"], rows) for a, b in zip(cells(r), cells(q)))
            and koniec.same(saved["podsumowanie"], koniec.summaries(rows, list(saved["podsumowanie"]))))


def main():
    saved, start = (json.loads(p.read_text("utf-8")) for p in (koniec.RESULT, koniec.START))
    rules = {"pliki te same co przy otwarciu zdań końcowych": files(saved, start), "podsumowania i werdykt wynikają z zapisanych zdań": counted(saved)}
    model = wagi.original()
    data = json.loads((koniec.FOLDER / "zdania.json").read_text("utf-8"))
    rows = koniec.measure(model, arrays(json.loads((koniec.FOLDER / "ustawienia.json").read_text("utf-8"))), {g: data[g] for g in "BCD"})
    rules["programy AIM zgodne z debuggerem"] = max(v["roznica_logitow_od_debuggera"] for r in rows for v in r["wersje"].values()) <= koniec.LOGIT
    rules["pomiar policzony teraz zgodny z zapisanym"] = replayed(saved, rows)
    for text, ok in rules.items():
        print("tak" if ok else "NIE", text)
    sys.exit(0 if all(rules.values()) else 1)


if __name__ == "__main__":
    uruchom.guard(main)
