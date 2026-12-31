"""Deterministyczny trening liniowego klasyfikatora intencji na własnych przykładach."""
import argparse
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aim_lang.core.contracts import Contract
from examples.lab6.organizer import FEATURES, HERE, LABELS, Organizer, flags
from aim_lang.core.models import export_classifier


def corpus(path):
    rows = []
    for line in path.read_text("utf-8").splitlines():
        label, text = line.split("\t", 1)
        if label not in ("0", "1", "2", "3") or not text.strip():
            raise ValueError("Błędny przykład treningowy.")
        rows.append((int(label), text))
    return rows


def train():
    rows = corpus(HERE / "train.tsv")
    x = np.asarray([flags(text)+[1] for _, text in rows], dtype=np.float64)
    targets = np.eye(4)[[label for label, _ in rows]]
    weights = np.zeros((x.shape[1], 4))
    # Regresja wieloklasowa. Pełny gradient, stały krok i łagodna regularyzacja L2.
    for _ in range(1500):
        scores = x @ weights
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        weights -= 0.6 * (x.T @ (p-targets) / len(x) + 0.001*weights)
    layer = (weights[:-1].T.astype(np.float32), weights[-1].astype(np.float32))
    return export_classifier([layer], Contract(FEATURES, LABELS))[0]


def audit():
    rows = corpus(HERE / "audit.tsv")
    seen = {text.casefold() for _, text in corpus(HERE / "train.tsv")}
    if any(text.casefold() in seen for _, text in rows):
        raise ValueError("Przykład kontrolny użyty w treningu.")
    text = "\n".join(sentence for _, sentence in rows)
    entries = Organizer().process(text, sentences=False)
    if entries != Organizer(HERE / "notes.safetensors").process(text, sentences=False):
        raise ValueError("Niezgodne formaty wykonania.")
    matrix = np.zeros((4, 4), dtype=int)
    for (expected, phrase), item in zip(rows, entries, strict=True):
        matrix[expected, item.label] += 1
        if expected != item.label:
            print(f"{LABELS[expected]} → {LABELS[item.label]}   {phrase}")
    print("Wiersze oczekiwane, kolumny otrzymane", ", ".join(LABELS))
    print(matrix)
    print(f"Trafienia {matrix.trace()}/{matrix.sum()}")
    return matrix


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="Sprawdź gotowe modele bez treningu")
    if parser.parse_args().audit:
        audit()
    else:
        raw = train()
        (HERE / "intent.safetensors").write_bytes(raw)
        print(f"Zapisano intent.safetensors ({len(raw)} B)")
