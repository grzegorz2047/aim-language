"""Tiny, auditable session-only learner for a controlled Polish travel chat."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import tempfile

import numpy as np

from aim_lang.records.extensions import compile_pair
from aim_lang.core.contracts import load_tensors, save_tensors
from aim_lang.frames.program import FrameProgram

HERE = Path(__file__).resolve().parent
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


def initial():
    # Per-word features, class 0 wins on every untrained column.
    weights = np.zeros((5, WIDTH), np.float32)
    weights[LABELS, np.arange(len(WORDS))] = 2
    return save_tensors({"weight": weights, "bias": np.array([1, 0, 0, 0, 0], np.float32)})


def build(raw):
    # The compiler reads a classifier file. No question, alias or trip goes to this directory.
    with tempfile.TemporaryDirectory() as work:
        (Path(work) / "intencje.safetensors").write_bytes(raw)
        return compile_pair((HERE / "pytanie.aim").read_text("utf8"), work)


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


@dataclass(frozen=True)
class Version:
    names: tuple
    labels: tuple
    raw: bytes
    pair: tuple
    model: FrameProgram

    @property
    def key(self):
        return sha256(self.raw).hexdigest()[:12]

    @classmethod
    def checked(cls, names, labels, raw, pair):
        if len(set(names)) != len(names) or len(names) != len(labels) or len(names) > WIDTH:
            raise ValueError("Błędny słownik.")
        expected = np.zeros(WIDTH + 5, np.uint8)
        expected[:len(labels)] = labels
        safe, onnx = (FrameProgram(data, suffix) for data, suffix in
                      zip(pair, (".safetensors", ".onnx"), strict=True))
        for model in (safe, onnx):
            if not np.array_equal(predict(model, cases()), expected):
                raise ValueError("Wersja zmienia wcześniejszy wybór lub pomija odmowę.")
        return cls(names, labels, raw, pair, safe)

    @classmethod
    def base(cls):
        raw = (HERE / "intencje.safetensors").read_bytes()
        if raw != initial():
            raise ValueError("Zmieniona baza. Odtwórz demonstrator poleceniem python czat.py --build.")
        pair = tuple((HERE / ("pytanie" + ext)).read_bytes() for ext in (".safetensors", ".onnx"))
        return cls.checked(WORDS, LABELS, raw, pair)

    def teach(self, word, label):
        if not word or word in self.names or len(self.names) >= WIDTH or label not in range(1, 5):
            raise ValueError("Wymagane jest jedno nowe słowo i wolna kolumna.")
        layer = load_tensors(self.raw)
        w = layer["weight"].copy()
        index = len(self.names)
        # One multiclass perceptron update on a one-hot input. Freeze all previous columns.
        winner = int((w[:, index] + layer["bias"]).argmax())
        if winner != 0:
            raise ValueError("Ta kolumna nie jest pusta.")
        w[label, index] += 1
        w[winner, index] -= 1
        raw = save_tensors({"weight": w, "bias": layer["bias"]})
        return self.checked(self.names + (word,), self.labels + (label,), raw, build(raw))
