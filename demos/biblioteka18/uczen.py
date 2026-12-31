"""Uczeń AIM. Słowa pozostają poza grafem, dopasowanie i wybór cytatu są w wagach."""

from pathlib import Path
import re
import sys
import tempfile
import unicodedata

import numpy as np

if __package__:
    from importlib.resources import files
    HERE = files(__package__)
else:
    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.records.extensions import compile_pair
from aim_lang.core.contracts import save_tensors
from aim_lang.frames.program import FrameProgram, metadata

WIDTH = 128
LIMIT = 16
SOURCE = HERE.joinpath("uczen.aim").read_text(encoding="utf-8")
ENCODER = HERE.joinpath("uczen.py").read_bytes()


def words(question):
    if not isinstance(question, str) or not 1 <= len(question) <= 180 or not question.isprintable():
        raise ValueError("Pytanie wymaga od 1 do 180 widocznych znaków.")
    normalized = unicodedata.normalize("NFC", question).casefold().strip().removesuffix("?")
    normalized = re.sub(r"^proszę,? +", "", normalized)
    tokens = normalized.split()
    if not 2 <= len(tokens) <= 16 or not all(tok.isalpha() for tok in tokens):
        raise ValueError("Wpisz od 2 do 16 słów. Na końcu możesz dodać znak zapytania.")
    return tuple(tokens)


def memory(lessons):
    current = {}
    for item in lessons:
        current[words(item["question"])] = item["id"]
    if len(current) > LIMIT:
        raise ValueError("Pełny notes. Limit wynosi 16 różnych pytań.")
    return current


class Student:
    def __init__(self, lessons, count):
        known = memory(lessons)
        self.vocab = sorted({pair for text in known for pair in enumerate(text)})
        if len(self.vocab) > WIDTH:
            raise ValueError("Przekroczono 128 par pozycja i słowo.")
        self.index = {pair: j for j, pair in enumerate(self.vocab)}
        # Jedna jednostka ReLU na pytanie. Dla wektora bitowego x jej odpowiedź
        # to max(0, 1 - odległość Hamminga(x, wzorzec)). Nie ma progów podobieństwa.
        hidden = max(1, len(known))
        w = np.full((hidden, WIDTH), -1, np.float32)
        b = np.full(hidden, -1, np.float32)
        out = np.zeros((count + 1, hidden), np.float32)
        bias = np.zeros(count + 1, np.float32)
        bias[0] = 1
        for row, (text, label) in enumerate(known.items()):
            w[row, [self.index[p] for p in enumerate(text)]] = 1
            b[row] = 1 - len(text)
            out[label, row] = 2
        self.classifier = save_tensors({"layers.0.weight": w, "layers.0.bias": b,
                                        "layers.1.weight": out, "layers.1.bias": bias})
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "lekcje.safetensors").write_bytes(self.classifier)
            self.pair = compile_pair(SOURCE, directory)
        self.engines = [FrameProgram(buf, ext) for buf, ext in
                        zip(self.pair, (".safetensors", ".onnx"), strict=True)]
        self.count = count

    def teacher(self):
        names = [metadata(raw, ext).get("aim.teacher") for raw, ext in
                 zip(self.pair, (".safetensors", ".onnx"), strict=True)]
        if not names[0] or names[0] != names[1]:
            raise ValueError("Oba modele muszą deklarować tego samego nauczyciela.")
        return names[0]

    def features(self, text):
        data = np.zeros(WIDTH + 1, np.uint8)
        data[0] = len(text)
        for pair in enumerate(text):
            if pair in self.index:
                data[1+self.index[pair]] = 1
        return data

    def infer(self, batch):
        outputs = []
        for engine in self.engines:
            result, length, status = engine.run(np.stack(batch))
            if np.any(status) or np.any(length != 1) or np.any(result > self.count):
                raise ValueError("Niepoprawny wynik ucznia.")
            outputs.append(result[:, 0].tolist())
        if outputs[0] != outputs[1]:
            raise ValueError("ONNX i SafeTensors wskazały różne cytaty.")
        return outputs[0]

    def ask(self, question):
        return self.infer([self.features(words(question))])[0]

    def check(self, expected):
        # Kontrola wszystkich aktywnych przykładów, nieznanych słów i błędnych ramek.
        batch = [self.features(text) for text in expected]
        extra = np.zeros((4, WIDTH+1), np.uint8)
        extra[1, 0] = 1
        extra[2, :2] = 2
        extra[3, 1] = 1
        batch.extend(extra)
        for text in expected:
            item = self.features(text)
            item[0] += 1
            batch.append(item)
        if self.infer(batch) != list(expected.values()) + [0]*(len(batch)-len(expected)):
            raise ValueError("Nie zachowano poprzedniej lekcji lub odmowy.")
        return len(batch)
