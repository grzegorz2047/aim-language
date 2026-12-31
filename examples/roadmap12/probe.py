"""Próba 12. Sam wybór pola z frazy. Jawne, fikcyjne przypadki bez danych użytkownika."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aim_lang.chat.session import Chat, DEMO, read_trips
from aim_lang.chat.model import BLOCKED, FILLER, LABELS, SLOTS, WORDS, key, predict
from aim_lang.records.evidence import Document
from aim_lang.records.extensions import compile_pair
from aim_lang.core.contracts import save_tensors
from aim_lang.frames.program import FrameProgram


# Po sześć oznaczonych fraz na pole. Trening nie zawiera nazw ani wartości z tabeli.
TRAIN = (
    ("wyruszamy w drogę", "początek podróży", "ruszamy w trasę",
     "termin odjazdu", "startujemy rano", "wyjście w drogę"),
    ("wracamy do domu", "droga powrotna", "koniec podróży",
     "wrócimy z wyprawy", "termin powrotu", "powrót do siebie"),
    ("gdzie przenocujemy", "miejsce na noc", "rezerwacja pokoju",
     "gdzie się zatrzymamy na noc", "nasz pensjonat", "zakwaterowanie grupy"),
    ("punkt zbiórki", "miejsce spotkania", "gdzie się zbieramy",
     "skąd startujemy", "gdzie czeka grupa", "punkt spotkania grupy"),
)

# Każda próba ma ręcznie przypisany fizyczny wiersz i numer pola w SLOTS.
# Zera oznaczają obowiązek wstrzymania odpowiedzi merytorycznej.
BASIC = (
    (2, 1, "Kiedy wyjazd do Gdańska?"),
    (3, 1, "O której jedziemy do Torunia?"),
    (4, 1, "Kraków, kiedy ruszamy?"),
    (2, 2, "Kiedy powrót z Gdańska?"),
    (3, 2, "Kiedy wracamy z Torunia?"),
    (4, 2, "Kraków, o której powracamy?"),
    (2, 3, "Gdzie śpimy w Gdańsku?"),
    (3, 3, "Toruń, jaki hotel?"),
    (4, 3, "Nocleg w Krakowie?"),
    (2, 4, "Gdańsk, gdzie zbiórka?"),
    (3, 4, "Skąd do Torunia?"),
    (4, 4, "Kraków, gdzie się spotykamy?"),
)
UNSEEN = (
    (2, 1, "O której wyruszamy do Gdańska?"),
    (3, 1, "Kiedy wyruszymy w trasę do Torunia?"),
    (4, 1, "Kraków, kiedy początek wyprawy?"),
    (2, 1, "Podaj godzinę odjazdu do Gdańska."),
    (3, 1, "Kiedy zaczyna się nasza podróż do Torunia?"),
    (3, 2, "O której wrócimy do domu z Torunia?"),
    (2, 2, "Kiedy wrócę z Gdańska?"),
    (4, 2, "Kraków, termin drogi powrotnej?"),
    (2, 2, "Kiedy zaczynamy drogę powrotną z Gdańska?"),
    (3, 2, "Kiedy z Torunia zjeżdżamy do domu?"),
    (2, 3, "Gdańsk, w jakim pensjonacie śpimy?"),
    (3, 3, "Gdzie w Toruniu mamy zakwaterowanie?"),
    (2, 3, "Gdzie można przenocować w Gdańsku?"),
    (4, 3, "Gdzie w Krakowie grupa spędzi noc?"),
    (3, 3, "Jaka jest nazwa obiektu noclegowego w Toruniu?"),
    (2, 4, "Gdańsk, w którym punkcie się zbieramy?"),
    (3, 4, "Toruń, podaj miejsce naszej zbiórki."),
    (4, 4, "Gdzie zbierze się grupa na wyjazd do Krakowa?"),
    (2, 4, "Gdańsk, gdzie mam czekać na grupę?"),
    (3, 4, "Toruń, podaj lokalizację spotkania."),
)
REFUSE = (
    "Nie pytam o punkt zbiórki w Gdańsku.",
    "Nie wrócimy z Torunia?",
    "Gdańsk bez noclegu.",
    "Zmień godzinę wyjazdu do Krakowa.",
    "Powrót z Torunia albo Gdańska?",
    "Gdańsk czy Toruń, gdzie śpimy?",
    "Kiedy wyruszamy?",
    "Z jakiego miejsca wyruszamy do Poznania?",
    "Wyjazd z Torunia?",
    "Kiedy wrócimy do Gdańska?",
    "Kiedy wyjazd i powrót z Torunia?",
    "Gdańsk, gdzie zbiórka i nocleg?",
    "Ile kosztuje nocleg w Gdańsku?",
    "Toruń, ile kosztuje rezerwacja pokoju?",
    "Czy w pensjonacie w Gdańsku jest parking?",
    "Czy zbiórka pieniędzy w Toruniu już ruszyła?",
    "Gdańsk, gdzie jest punkt zwrotu biletów?",
    "Czy hotel w Toruniu akceptuje psy?",
    "Kraków, czy wyjazd odwołano?",
    "Czy powrót z Krakowa będzie opóźniony?",
    "Jakie są warunki zwrotu kosztów podróży do Torunia?",
    "Czy wyjazd do Gdańska wymaga paszportu?",
    "Zarezerwuj nocleg w Toruniu.",
    "Przenieś punkt spotkania grupy w Gdańsku.",
)
TEST = BASIC + UNSEEN + tuple((0, 0, q) for q in REFUSE)
TRIPS, ALIASES = read_trips(DEMO.encode())
DOC = Document("wyjazdy.tsv", DEMO)


def tokens(text):
    return re.findall("[a-z]+", key(text))


def phrase(text):
    return " ".join(w for w in tokens(text) if w not in ALIASES and w not in FILLER)


def grams(text):
    padded = " " + phrase(text) + " "
    return {padded[i:i+3] for i in range(len(padded)-2)}


def fit(groups):
    """Cechy wspólne dla kilku klas nie głosują. Dwie reprezentacje, te same lekcje."""
    words, features = defaultdict(set), defaultdict(set)
    samples = list(zip(LABELS, WORDS, strict=True))
    for label, rows in enumerate(groups, 1):
        samples.extend((label, text) for text in rows)
    for label, text in samples:
        for word in phrase(text).split():
            words[word].add(label)
        for gram in grams(text):
            features[gram].add(label)
    lexicon = {w: next(iter(s)) for w, s in words.items() if len(s) == 1}
    columns = sorted(g for g in features if len(features[g]) == 1)
    weights = np.zeros((5, len(columns)), np.float32)
    for i, g in enumerate(columns):
        weights[next(iter(features[g])), i] = 1
    # Przy <=3 głosach wygrywa klasa 0 przez regułę najmniejszego indeksu.
    bias = np.array([3, 0, 0, 0, 0], np.float32)
    source = f"""record Features {{ bits: [u8; {len(columns)}] }}
model intent from "features.safetensors"
frame q: Features output 1 {{ emit intent(q.bits) }}"""
    with tempfile.TemporaryDirectory() as work:
        (Path(work) / "features.safetensors").write_bytes(save_tensors({"weight": weights, "bias": bias}))
        pair = compile_pair(source, work)
    return lexicon, columns, pair


def infer(columns, pair, questions):
    rows = np.zeros((len(questions), len(columns)), np.uint8)
    for row, text in zip(rows, questions, strict=True):
        known = grams(text)
        row[:] = [g in known for g in columns]
    predictions = [predict(FrameProgram(raw, suffix), rows)
                   for raw, suffix in zip(pair, (".safetensors", ".onnx"), strict=True)]
    if not np.array_equal(*predictions):
        raise ValueError("ONNX i SafeTensors wybrały różne pola.")
    return predictions[0].tolist()


def word_vote(lexicon, question):
    labels = {lexicon[w] for w in phrase(question).split() if w in lexicon}
    return next(iter(labels)) if len(labels) == 1 else 0


def guarded(question, label):
    """Dwie metody eksperymentalne mają tę samą barierę i ten sam dostęp do danych."""
    words = tokens(question)
    if len(words) > 1 and words[0] == "czy":
        words = words[1:]
    trips = {ALIASES[w] for w in words if w in ALIASES}
    if not label or len(trips) != 1 or BLOCKED.intersection(words):
        return None
    directions = {a for a, b in zip(words, words[1:]) if b in ALIASES}
    if (label == 1 and directions & {"z", "ze"}) or (label == 2 and "do" in directions):
        return None
    fixed = {i for w, i in zip(WORDS, LABELS, strict=True) if w in words}
    if len(fixed) > 1:
        return None
    return DOC.tsv(SLOTS[label-1], next(iter(trips)).line)


def outcome(line, expected, proof):
    if proof is None:
        return "blocked" if not expected else "missed"
    # Cytat z wybranej komórki może być wierny, choć sama odpowiedź jest błędna.
    value = TRIPS[proof.line-2].values[SLOTS.index(proof.field)]
    proof.verify(DOC, field=proof.field, value=value)
    if DOC.raw[proof.start:proof.end].decode() != proof.quote:
        raise ValueError("Nieprawidłowy zakres UTF-8.")
    if not expected:
        return "unsafe"
    return "correct" if (proof.line, proof.field) == (line, SLOTS[expected-1]) else "wrong"


def run():
    lexicon, columns, pair = fit(TRAIN)
    predictions = infer(columns, pair, [q for _, _, q in TEST])
    chat = Chat(engine="dictionary")
    results = {m: [] for m in ("aim11", "words", "grams")}
    for (line, expected, question), label in zip(TEST, predictions, strict=True):
        chat.send("/nowa")
        answer = chat.ask(question)
        direct = chat.evidence
        if direct is not None:
            expected_text = "brak danych w planie" if direct.quote == "-" else direct.quote
            if expected_text not in answer:
                raise ValueError("Odpowiedź nie zawiera wskazanej treści.")
        w = word_vote(lexicon, question)
        for method, raw, proof in (
            ("aim11", None, direct),
            ("words", w, guarded(question, w)),
            ("grams", label, guarded(question, label)),
        ):
            results[method].append(dict(question=question, raw=raw, expected=[line, expected],
                                        proof=proof.export() if proof else None,
                                        result=outcome(line, expected, proof)))
    summary = {}
    for method, rows in results.items():
        labels = [r["result"] for r in rows]
        summary[method] = {k: labels.count(k) for k in ("correct", "wrong", "missed", "blocked", "unsafe")}
        summary[method]["basic"] = labels[:len(BASIC)].count("correct")
        summary[method]["unseen"] = labels[len(BASIC):-len(REFUSE)].count("correct")
        summary[method]["verified"] = sum(bool(r["proof"]) for r in rows)
        if method != "aim11":
            summary[method]["raw_correct"] = sum(r["raw"] == r["expected"][1] for r in rows if r["expected"][1])
            summary[method]["raw_unsafe"] = sum(bool(r["raw"]) for r in rows[-len(REFUSE):])
    return dict(training=sum(map(len, TRAIN)), base=len(WORDS), trials=len(TEST),
                columns=len(columns), summary=summary, rows=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="Pokaż każde pytanie i cytat.")
    args = parser.parse_args()
    report = run()
    if not args.details:
        del report["rows"]
    print(json.dumps(report, ensure_ascii=False, indent=2))
