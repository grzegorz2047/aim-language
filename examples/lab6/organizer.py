"""Obsługa tekstu. Decyzję o kategorii i czasie podejmuje notes.aim."""
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np


HERE = Path(__file__).resolve().parent
LEXICON = {name: frozenset(words) for name, words in
           json.loads((HERE / "features.json").read_text("utf-8")).items()}
LABELS = ("Tło", "Zadanie", "Decyzja", "Pytanie")
HEADINGS = ("Pozostałe informacje", "Do zrobienia", "Decyzje", "Pytania")
FEATURES = ("question_mark", "interrogative", "task", "command", "promise", "necessary",
            "decision", "choice", "done", "negation", "time", "numeric_time",
            "infinitive", "request", "info", "cancelled")
TIME = re.compile(r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b|"
                  r"\b(?:0?[1-9]|[12]\d|3[01])[./](?:0?[1-9]|1[0-2])(?:[./]\d{2,4})?\b")
MAX_CHARS, MAX_LINES = 50000, 500


def flags(sentence):
    sentence = unicodedata.normalize("NFC", sentence).lower()
    words = re.findall(r"[a-ząćęłńóśźż]+", sentence)
    vocab = set(words)

    def has(key):
        return not vocab.isdisjoint(LEXICON[key])

    return [int(value) for value in (
        "?" in sentence, bool(words) and words[0] in LEXICON["interrogative"], has("task"),
        has("command"), has("promise"), has("necessary"), has("decision"), has("choice"),
        has("done"), has("negation"), has("time"), bool(TIME.search(sentence)),
        any(len(w) >= 4 and w.endswith("ć") for w in words),
        has("request"), has("info"), has("cancelled"))]


@dataclass
class Entry:
    text: str
    line: int
    original: int
    timed: bool
    label: int
    done: bool = False

    def change(self, label):
        if type(label) is not int or not 0 <= label < len(LABELS):
            raise ValueError("Nieznana kategoria.")
        self.label = label
        if label != 1:
            self.done = False


def split(text, sentences=True):
    if len(text) > MAX_CHARS or "\0" in text:
        raise ValueError("Podaj do 50 000 znaków zwykłego tekstu.")
    items = []
    for line, raw in enumerate(text.splitlines(), 1):
        parts = re.split(r"(?<=[.!?])\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ])", raw) if sentences else [raw]
        items.extend((line, part.strip()) for part in parts if part.strip())
    if not items:
        raise ValueError("Wpisz lub wklej notatkę.")
    if len(items) > MAX_LINES:
        raise ValueError("Podziel materiał na części po najwyżej 500 wypowiedzi.")
    return items


class Organizer:
    def __init__(self, path=HERE / "notes.onnx"):
        if __package__:
            from aim_lang.frames.program import FrameProgram
        else:
            sys.path.insert(0, str(HERE.parents[1]))
            from aim_lang.frames.program import FrameProgram
        self.program = FrameProgram.open(path)
        if self.program.width != 16 or self.program.spec["output"] != 2:
            raise ValueError("Wybierz model notes.onnx lub notes.safetensors.")

    def process(self, text, sentences=True):
        items = split(text, sentences)
        forms = np.asarray([flags(part) for _, part in items], np.uint8)
        out = []
        for i in range(0, len(forms), self.program.limit):
            results, length, status = self.program.run(forms[i:i+self.program.limit])
            if (np.any(status) or np.any(length != 2) or np.any(results[:, 0] > 3)
                    or np.any(results[:, 1] > 1)):
                raise ValueError("AIM zwrócił niepoprawne oznaczenia.")
            for j, (label, timed) in enumerate(results):
                line, part = items[i+j]
                out.append(Entry(part, line, int(label), bool(timed), int(label)))
        return out


def read_note(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_CHARS*4+4)
    if len(raw) > MAX_CHARS*4+3:
        raise ValueError("Plik przekracza limit 50 000 znaków.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("Zapisz notatkę jako zwykły tekst UTF-8.") from None
    if len(text) > MAX_CHARS or "\0" in text:
        raise ValueError("Wybierz tekst UTF-8 do 50 000 znaków.")
    return text


def warning(entry):
    return entry.label == 1 and flags(entry.text)[9] == 1


def filtered(entries, kind):
    if kind == "time":
        return [i for i, item in enumerate(entries) if item.timed]
    if kind == "review":
        return [i for i, item in enumerate(entries) if warning(item)]
    return [i for i, item in enumerate(entries) if kind is None or item.label == kind]


def markdown(entries):
    if not entries:
        raise ValueError("Najpierw uporządkuj notatkę.")
    lines = ["# Po spotkaniu"]
    for k in (1, 2, 3, 0):
        group = [item for item in entries if item.label == k]
        if not group:
            continue
        lines += ["", f"## {HEADINGS[k]}", ""]
        for item in group:
            mark = ("[x] " if item.done else "[ ] ") if k == 1 else ""
            caution = "**Sprawdź przeczenie** · " if warning(item) else ""
            # Cytowane słowa są tekstem, również przy wklejeniu znaczników HTML.
            plain = re.sub(r"([\\\[\]<>*_~\x60&])", r"\\\1", item.text)
            lines.append(f"- {mark}{caution}{plain}")
    return "\n".join(lines)+"\n"
