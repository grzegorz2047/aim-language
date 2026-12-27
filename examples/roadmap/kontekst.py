"""Twelve public diagnostic pairs for Polish spelling. They must never be scored as unseen test data."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.lab7.ogonek import Editor, plain

# Brackets delimit the one word being scored. They are removed before prediction.
PAIRS = (
    ("Za domem rośnie [sad] jabłoniowy.", "W tej sprawie orzekł [sąd] okręgowy."),
    ("Lekarz przepisał [lek] na kaszel.", "Przed występem poczuł [lęk] przed publicznością."),
    ("Ten [kąt] ma dziewięćdziesiąt stopni.", "Na szafot wszedł [kat] z toporem."),
    ("Kurier przywiózł dwie [paczki] z książkami.", "Cukiernik usmażył [pączki] z różą."),
    ("Za płotem stanął [łoś] z porożem.", "Kupiłam ostatni [los] na loterię."),
    ("Na stole leżą trzy [wazy] z zupą.", "Ta paczka [waży] pół kilo."),
    ("Rozwiąż [zadanie] z fizyki.", "Klient zgłosił [żądanie] zwrotu pieniędzy."),
    ("To zwykła [laska] do chodzenia.", "Spotkała go wielka [łaska] przebaczenia."),
    ("W zoo żyje [zebra] w paski.", "Prześwietlenie wykazało złamane [żebra]."),
    ("Oddałem [część] pieniędzy.", "Goście wznieśli toast na [cześć] jubilata."),
    ("Sprawdziłem [stan] konta.", "Proszę, [stań] obok mnie."),
    ("Nie [palę] papierosów.", "Wbito w ziemię drewniane [pale]."),
)


def predict_pair(annotated, predict):
    before, tail = annotated.split("[")
    expected, after = tail.split("]")
    source = plain(before + expected + after)
    result = predict(source)
    if plain(result) != source:
        raise ValueError("Zmiana wykracza poza polskie znaki.")
    return expected, result[len(before):len(before)+len(expected)]


def score(predict):
    hits = full_pairs = 0
    for one, two in PAIRS:
        a, b = predict_pair(one, predict), predict_pair(two, predict)
        if a[0] == b[0] or plain(a[0]) != plain(b[0]):
            raise ValueError("Słowa nie tworzą pary.")
        hits += (a[0] == a[1]) + (b[0] == b[1])
        full_pairs += a[0] == a[1] and b[0] == b[1]
    return hits, full_pairs


if __name__ == "__main__":
    model = Editor()
    for name, predict in [("Sieć", model.raw), ("Edytor", model.restore)]:
        hits, pairs = score(predict)
        print(f"{name}. Słowa {hits}/{len(PAIRS)*2}, kompletne pary {pairs}/{len(PAIRS)}.")
