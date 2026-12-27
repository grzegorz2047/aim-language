"""Jakość tekstu i czas obsługi dokumentu. Bez otwierania okna i zapisu notatek."""
import json
import os
from pathlib import Path
import sys
from statistics import median
from time import perf_counter_ns

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from examples.lab7.ogonek import HERE, Editor, encode, plain, words


def quality(reference, candidate):
    if len(reference) != len(candidate) or plain(candidate) != plain(reference):
        raise ValueError("Zmiana tekstu poza znakami diakrytycznymi.")
    expected = correct = incorrect = unnecessary = 0
    for original, predicted, base in zip(reference, candidate, plain(reference)):
        if original != base:
            expected += 1
            if predicted == original:
                correct += 1
            elif predicted != base:
                incorrect += 1
        elif predicted != original:
            unnecessary += 1
    phrases = list(words(reference))
    return dict(required=expected, restored=correct, wrong_accent=incorrect,
                missing=expected-correct-incorrect, unnecessary=unnecessary,
                words=len(phrases), exact_words=sum(candidate[i:i+len(w)] == w for i, w in phrases),
                lines=len(reference.splitlines()),
                exact_lines=sum(a == b for a, b in zip(reference.splitlines(), candidate.splitlines())))


def measure(function, *args):
    start = perf_counter_ns()
    result = function(*args)
    return result, round((perf_counter_ns()-start)/1000, 3)


def evaluate(rounds=21):
    reference = (HERE / "audit.txt").read_text("utf-8")
    source = plain(reference)
    editor, first = measure(Editor)
    restored, cold = measure(editor.restore, source)
    raw = editor.raw(source)
    rows, _ = encode(source)
    durations = {"encode": [], "graph": [], "restore": []}
    checks = {"encode": lambda value: np.array_equal(rows, value[0]),
              "graph": lambda value: np.array_equal(labels, value),
              "restore": lambda value: restored == value}
    labels = editor.infer(rows)
    for _ in range(rounds):
        for name, function, data in [("encode", encode, source), ("graph", editor.infer, rows),
                                     ("restore", editor.restore, source)]:
            result, us = measure(function, data)
            if not checks[name](result):
                raise ValueError("Wynik zmienił się pomiędzy powtórzeniami.")
            durations[name].append(us)
    return dict(characters=len(reference), records=len(rows),
                abstained=sum(p.ambiguous for p in editor.suggestions(source)),
                raw=quality(reference, raw), default=quality(reference, restored),
                load_first_us=first, first_restore_us=cold,
                median_us={key: median(series) for key, series in durations.items()}, rounds_us=durations)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
