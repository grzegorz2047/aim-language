"""Wersje Pytania z czatu podróżnego, rozwinięcie examples/roadmap10/learner.py."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
import unicodedata

import numpy as np

from aim_lang.records.extensions import compile_pair
from aim_lang.core.contracts import load_tensors, save_tensors
from aim_lang.frames.program import FrameProgram

# Wbudowane w moduł także w pojedynczym pliku pyz. Test porównuje z oryginałem.
SOURCE = """# Jedna flaga na słowo. Nieznane lub sprzeczne pytanie wymaga doprecyzowania.
record Question {
    topic: u8
    unknown: u8
    words: [u8; 64]
}
model intent from "intencje.safetensors"

frame q: Question output 1 {
    if q.topic != 1 || q.unknown != 0 || max(q.words) > 1 || sum(q.words) != 1 {
        emit 0
    } else {
        emit intent(q.words)
    }
}
"""
SLOTS = ("wyjazd", "powrot", "nocleg", "miejsce")
BASE = (
    "wyjazd wyjazdu wyjezdzamy wyjezdzam ruszamy start odjazd jedziemy",
    "powrot powrotu wracamy wracam powracamy wracac",
    "nocleg noclegi noclegu spimy spie hotel hotelu spanie",
    "miejsce skad zbiorka zbiorki spotkanie spotkania spotykamy",
)
WIDTH = 64
WORDS = tuple(w for group in BASE for w in group.split())
LABELS = tuple(n for n, group in enumerate(BASE, 1) for _ in group.split())


FILLER = frozenset(("a i kiedy ile ktorej o ktora godzinie gdzie moj nasz nasza jest to w we "
                    "do z ze na dla tam mamy prosze podaj mi sie bedzie jaki jaka").split())
BLOCKED = frozenset({"nie", "bez", "anuluj", "zmien", "usun", "zapisz", "zamiast", "czy", "albo", "lub"})
RESERVED = FILLER | BLOCKED | set(WORDS) | {"domu", "ok", "domyslny"}
ENGINES = ("dictionary", "safetensors", "onnx")


def encoded(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


RULES = {
    "version": "aim.chat.pl/1", "slots": list(SLOTS), "base": list(BASE),
    "ignored": sorted(FILLER), "blocked": sorted(BLOCKED), "reserved": sorted(RESERVED),
    "source_sha256": sha256(SOURCE.encode("utf-8")).hexdigest(),
    "weights": "intent/1: base 2, bias[0] 1, new columns -1 for ask and +1 for slot",
    "normalization": "casefold, ł → l, NFD bez akcentów",
    "guards": ["single-trip", "one-intent", "direction", "no-commands-in-data"],
}
RULE_ID = sha256(encoded(RULES)).hexdigest()


def valid_word(word):
    return isinstance(word, str) and bool(re.fullmatch("[a-z]{2,32}", word)) and word not in RESERVED


def valid_phrase(phrase):
    """Jedna kolumna oznacza cały zwrot, najwyżej trzy słowa po normalizacji."""
    if not isinstance(phrase, str) or not re.fullmatch(r"[a-z]{2,32}( [a-z]{2,32}){0,2}", phrase):
        return False
    return all(valid_word(word) for word in phrase.split())


def key(s):
    s = unicodedata.normalize("NFD", s.casefold().replace("ł", "l"))
    return "".join(c for c in s if not unicodedata.combining(c))


def initial():
    # Per-word features, class 0 wins on every untrained column.
    weights = np.zeros((5, WIDTH), np.float32)
    weights[LABELS, np.arange(len(WORDS))] = 2
    return save_tensors({"weight": weights, "bias": np.array([1, 0, 0, 0, 0], np.float32)})


def build(raw):
    # The compiler reads a classifier file. No question, alias or trip goes to this directory.
    with tempfile.TemporaryDirectory() as work:
        (Path(work) / "intencje.safetensors").write_bytes(raw)
        return compile_pair(SOURCE, work)


def cases():
    # All one-word inputs and several invalid combinations, including absent topic.
    data = np.zeros((WIDTH + 5, WIDTH + 2), np.uint8)
    data[:, 0] = 1
    data[:WIDTH, 2:] = np.eye(WIDTH, dtype=np.uint8)
    data[-4, 2:4] = 1
    data[-3, 2] = 2
    data[-2, 0], data[-2, 2] = 0, 1
    data[-1, 1:3] = 1
    return data


def predict(model, data):
    output, length, status = model.run(data)
    if np.any(status) or np.any(length != 1) or np.any(output > len(SLOTS)):
        raise ValueError("Błędny wynik programu pytanie.aim.")
    return output[:, 0]


def vocabulary(lessons):
    """Trójki (słowo, etykieta, kolumna) są w kolejności przyjęcia, również po usunięciu."""
    if len(lessons) > WIDTH - len(WORDS):
        raise ValueError("Brak wolnej cechy. Użyj /zapomnij słowo.")
    names, labels, columns = list(WORDS), list(LABELS), list(range(len(WORDS)))
    for word, label, index in lessons:
        if (not valid_phrase(word) or word in names or type(label) is not int or
                not 1 <= label <= len(SLOTS) or type(index) is not int or
                not len(WORDS) <= index < WIDTH or index in columns):
            raise ValueError("Kolizja lub błędna lekcja w słowniku.")
        names.append(word)
        labels.append(label)
        columns.append(index)
    return tuple(names), tuple(labels), tuple(columns)


def revision(lessons):
    return sha256(encoded([RULE_ID, lessons])).hexdigest()


@dataclass(frozen=True)
class Version:
    lessons: tuple
    names: tuple
    labels: tuple
    columns: tuple
    raw: bytes
    pair: tuple
    model: FrameProgram
    onnx: FrameProgram
    parent_key: str | None
    provisional: bool = False

    @property
    def key(self):
        return revision(self.lessons)

    @classmethod
    def restore(cls, lessons=()):
        """Odtwórz wyłącznie dozwolone przyrosty. Zewnętrzny plik nie podaje kodu ani wag."""
        return cls._compile(tuple(lessons), None)

    @classmethod
    def _compile(cls, lessons, previous):
        if (sha256(encoded(RULES)).hexdigest() != RULE_ID or
                sha256(SOURCE.encode("utf-8")).hexdigest() != RULES["source_sha256"]):
            raise ValueError("Zmieniona stała reguła.")
        names, labels, columns = vocabulary(lessons)
        layer = load_tensors(previous.raw if previous else initial())
        start = len(previous.lessons) if previous else 0
        weights = layer["weight"].copy()
        for word, label, index in lessons[start:]:
            # Jeden krok perceptronu na osobnej, pustej kolumnie.
            winner = int((weights[:, index] + layer["bias"]).argmax())
            if winner != 0:
                raise ValueError("Ta kolumna nie jest pusta.")
            weights[label, index] += 1
            weights[winner, index] -= 1
        raw = save_tensors({"weight": weights, "bias": layer["bias"]})
        pair = build(raw)
        safe, onnx = (FrameProgram(data, suffix) for data, suffix in
                      zip(pair, (".safetensors", ".onnx"), strict=True))
        expected = np.zeros(WIDTH + 5, np.uint8)
        expected[list(columns)] = labels
        for model in (safe, onnx):
            if not np.array_equal(predict(model, cases()), expected):
                raise ValueError("Wersja zmienia wcześniejszy wybór lub pomija odmowę.")
        parent_key = previous.key if previous else (revision(lessons[:-1]) if lessons else None)
        return cls(lessons, names, labels, columns, raw, pair, safe, onnx, parent_key)

    def with_words(self, pairs):
        lessons = list(self.lessons)
        available = iter(i for i in range(len(WORDS), WIDTH) if i not in self.columns)
        for word, label in pairs:
            index = next(available, None)
            if index is None:
                raise ValueError("Brak wolnej cechy. Użyj /zapomnij słowo.")
            lessons.append((word, label, index))
        if len(lessons) == len(self.lessons):
            raise ValueError("Brak nowych przykładów.")
        return self._compile(tuple(lessons), self)

    def classify(self, terms, has_topic=True, engine="dictionary"):
        if engine == "dictionary":
            if has_topic and len(terms) == 1:
                term = next(iter(terms))
                if term in self.names:
                    return self.labels[self.names.index(term)]
            return 0
        if engine not in ENGINES:
            raise ValueError("Nieznany wykonawca pytania.")
        row = np.zeros((1, WIDTH + 2), np.uint8)
        row[0, 0] = has_topic
        for term in terms:
            if term in self.names:
                row[0, 2 + self.columns[self.names.index(term)]] = 1
            else:
                row[0, 1] = 1
        return int(predict(self.model if engine == "safetensors" else self.onnx, row)[0])
