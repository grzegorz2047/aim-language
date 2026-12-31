"""AIM Lab. Porównanie metod na tych samych lekcjach i nowych pytaniach."""

from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
import time
import tracemalloc
import unicodedata

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.assistant.semantic import SemanticStudent, normalize

# Stałe, niezależne od etykiet oceny. Źródłem są autorskie przykłady PL + EN.
CONTEXTS = (
    "Gdzie odbywają się zajęcia W której sali jest kurs Where room class located location",
    "Adres budynku Jak trafić na miejsce Jaka lokalizacja Which building address venue",
    "Gdzie znaleźć salę szkoleniową room where find training",
    "Kiedy odbędą się zajęcia Jaki termin kursu What date When course lesson",
    "O której godzinie zaczynamy spotkanie At what time does meeting start",
    "W jaki dzień przypadają warsztaty dnia data harmonogram day workshop schedule",
    "Jaka jest cena Ile kosztują koszt kursu How much course price fee",
    "Jaka opłata za zajęcia Ile zapłacę kwota payment pay cost",
    "Koszt warsztatów cena szkolenia zł PLN workshop price tuition",
    "Liczba godzin Ile trwają długość hours duration length",
    "Kiedy koniec zapisów termin zgłoszenia registration deadline enrollment",
    "Warunki uczestnictwa wymagania kwalifikacje requirements conditions",
    "Kto prowadzi nauczyciel who teacher",
    "Co zabrać potrzebne materiały bring materials what",
    "Ile miejsc limit uczestników chętni number people capacity",
    "Kontakt mail telefon contact e-mail number phone",
)
LESSONS = [
    ("Kiedy jest kurs?", "termin"),
    ("Gdzie są zajęcia?", "sala"),
    ("Ile kosztuje kurs?", "koszt"),
    ("Kiedy są zapisy na kurs?", None),
    ("Ile godzin mają zajęcia?", None),
    ("W której sali odbywają się zajęcia?", "sala"),
    ("W jakim terminie odbędą się zajęcia?", "termin"),
    ("Jaka jest cena zajęć?", "koszt"),
    ("Nie pytam o koszt kursu.", None),
    ("Kiedy jest kurs i ile kosztuje?", None),
    ("O której godzinie są warsztaty?", "termin"),
    ("Ile zapłacę za zajęcia?", "koszt"),
    ("Gdzie znajdę salę?", "sala"),
    ("Kiedy mam się zapisać?", None),
    ("Czy zostały miejsca na kursie?", None),
    ("Jaka jest data szkolenia?", "termin"),
    ("Jaki jest adres kursu?", "sala"),
    ("Jaki jest koszt warsztatów?", "koszt"),
    ("Ile kosztuje dojazd?", None),
    ("Kto prowadzi zajęcia?", None),
]
SIZES = (0, 1, 5, 10, 20)


def words(text):
    s = unicodedata.normalize("NFD", normalize(text).replace("ł", "l"))
    return re.findall(r"[^\W_]+", "".join(c for c in s if not unicodedata.combining(c)))


def multilingual(texts):
    """Wektor współwystępowania w krótkich równoległych opisach. Bez etykiet testu."""
    docs = [set(words(doc)) for doc in CONTEXTS]
    freq = Counter(w for d in docs for w in d)
    vectors = {}
    for text in texts:
        terms = set(words(text))
        values = [sum(math.log(len(docs) / freq[w]) for w in sorted(terms & d)) for d in docs]
        # Ostatnia współrzędna oznacza całkowity brak słów w słowniku.
        vectors[text] = values + [int(not any(values))]
    return vectors


def rule(text, seen):
    terms = set(words(text))
    if terms & set("nie jezeli jesli chyba not if except without unless".split()):
        return None
    if terms & set("zapisow zapisy zapisac zgloszen rejestracji registration deadline godzin dojazd".split()):
        return None
    slots = {
        "sala": {"gdzie", "sala", "sali", "adres", "where", "room"},
        "koszt": {"koszt", "kosztuje", "kosztuja", "zaplacic", "zaplace", "cena", "oplata", "price", "fee"},
        "termin": {"kiedy", "dnia", "dzien", "godzinie", "termin", "data", "when"},
    }
    hits = [label for label, keys in slots.items() if terms & keys]
    return hits[0] if len(hits) == 1 and hits[0] in seen else None


def ngrams(text):
    value = "^" + normalize(text) + "$"
    return Counter(value[i:i+n] for n in (3, 4, 5) for i in range(len(value) - n + 1))


def nearest(lessons, mode):
    docs = [ngrams(row["text"]) if mode == "tfidf" else Counter(words(row["text"])) for row in lessons]
    n = len(docs)
    freq = Counter(key for doc in docs for key in doc)
    avg = sum(sum(doc.values()) for doc in docs) / (n or 1)

    def norm(counts):
        v = {w: amount * (1 + math.log((1 + n)/(1 + freq[w]))) for w, amount in counts.items()}
        length = math.sqrt(sum(x*x for x in v.values())) or 1
        return {k: x / length for k, x in v.items()}

    def bm25(query, doc):
        length = sum(doc.values())
        denom = 1.2 * (0.25 + 0.75 * length / (avg or 1))
        return sum(math.log(1 + (n-freq[k]+0.5)/(freq[k]+0.5))
                   * doc[k] * 2.2 / (doc[k] + denom) for k in query if k in doc)

    if mode == "tfidf":
        docs = [norm(doc) for doc in docs]

    def predict(text):
        scores = {}
        q = norm(ngrams(text)) if mode == "tfidf" else sorted(set(words(text)))
        for row, doc in zip(lessons, docs):
            if mode == "tfidf":
                score = sum(v * doc.get(k, 0) for k, v in q.items())
            else:
                score = bm25(q, doc)
            label = row["intent"]
            scores[label] = max(score, scores.get(label, 0))
        pair = sorted(scores.items(), key=lambda p: -p[1]) + [(None, 0), (None, 0)]
        (label, best), (_, other) = pair[:2]
        if mode == "tfidf":
            return label if best >= .3 and best - other >= .08 else None
        return label if best >= .6 and best - other >= .15 else None

    return predict


def fit(method, lessons, questions):
    if method == "exact":
        known = {normalize(row["text"]): row["intent"] for row in lessons}
        return lambda text: known.get(normalize(text))
    if method == "rules":
        seen = {row["intent"] for row in lessons}
        return lambda text: rule(text, seen)
    if method in ("tfidf", "bm25"):
        return nearest(lessons, method)
    if method == "vector":
        all_texts = [row["text"] for row in lessons] + questions
        unique = {normalize(t): t for t in all_texts}
        return SemanticStudent(lessons, vectors=multilingual(unique.values())).predict
    if method == "aim":
        return SemanticStudent(lessons).predict
    raise ValueError(method)


def experiment(rows, measure=False):
    """W teście model widzi teksty. Etykiety trafiają tylko do obliczenia wyniku."""
    result = []
    queries = [r["text"] for r in rows]
    if not queries or len(set(map(normalize, queries))) != len(queries):
        raise ValueError("Pytania testowe muszą być niepuste i różne.")
    if any(row["intent"] not in (None, "sala", "termin", "koszt") for row in rows):
        raise ValueError("Nieznany cel.")
    for count in SIZES:
        lessons = [dict(text=t, intent=y) for t, y in LESSONS[:count]]
        for method in ("exact", "rules", "tfidf", "bm25", "vector", "aim"):
            if measure:
                tracemalloc.start()
                start = time.perf_counter_ns()
            predict = fit(method, lessons, queries)
            got = [predict(q) for q in queries]
            row = {"method": method, "lessons": count, "correct": 0, "wrong": 0,
                   "missed": 0, "abstained": 0, "predictions": got}
            if measure:
                row["elapsed_us"] = (time.perf_counter_ns() - start) // 1000
                row["python_peak_bytes"] = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
            for item, label in zip(rows, got):
                truth = item["intent"]
                if label is None:
                    row["abstained" if truth is None else "missed"] += 1
                else:
                    row["correct" if label == truth else "wrong"] += 1
            result.append(row)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Wspólny test sześciu metod rozpoznawania celu.")
    parser.add_argument("data", type=Path, nargs="?", default=HERE / "pytania.json")
    parser.add_argument("--measure", action="store_true", help="Dolicz pomiar czasu i pamięci Pythona")
    parser.add_argument("--json", action="store_true", help="Pokaż również odpowiedzi na poszczególne pytania")
    args = parser.parse_args()
    report = experiment(json.loads(args.data.read_text("utf-8-sig")), args.measure)
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print("lekcje metoda   trafne błędne pominięte odmowy" + (" czas_us szczyt_B" if args.measure else ""))
        for r in report:
            print(f"{r['lessons']:6d} {r['method']:8s} {r['correct']:6d} {r['wrong']:6d}"
                  f" {r['missed']:9d} {r['abstained']:6d}" +
                  (f" {r['elapsed_us']:7d} {r['python_peak_bytes']:8d}" if args.measure else ""))
