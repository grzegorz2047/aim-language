"""Independent quality study. No training, network, corpus text output or user files."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from examples.lab7.ogonek import Editor, HERE, plain, words

SOURCE = "https://raw.githubusercontent.com/UniversalDependencies/UD_Polish-LFG/r2.19/pl_lfg-ud-train.conllu"
DIGEST = "ac2ca65589af5789d2f18255fd80bb5cd07a7b278179e62165f1cf65bfc9acc2"
METHODS = ("unchanged", "dictionary", "raw", "editor")


def key(text):
    return " ".join(plain(unicodedata.normalize("NFC", text)).lower().split())


def sample(sentences, training, count=2000):
    """Deduplicate by normalized input, even if the target differs."""
    known = {key(s) for s in re.split(r"(?<=[.!?])\s+|\n+", training)}
    unique = {}
    for sentence in sentences:
        normalized = key(sentence)
        if normalized and normalized not in known:
            unique.setdefault(normalized, unicodedata.normalize("NFC", sentence))
    if len(unique) < count:
        raise ValueError("Za mało niezależnych zdań.")
    selected = sorted(unique, key=lambda x: sha256(x.encode("utf8")).digest())[:count]
    return [unique[x] for x in selected]


def vocabulary(training):
    counts = defaultdict(Counter)
    for _, word in words(training):
        counts[plain(word).lower()][word.lower()] += 1
    # Prefer leaving an ambiguous spelling intact on equal frequency, then lexical order.
    return {k: min(c, key=lambda w: (-c[w], w != k, w)) for k, c in counts.items()}


def lookup(src, table):
    out = list(src)
    for start, word in words(src):
        new = table.get(word.lower(), word)
        for i, (x, y) in enumerate(zip(word, new, strict=True)):
            out[start+i] = y.upper() if x.isupper() else y
    return "".join(out)


def evaluate(gold, prediction):
    src = plain(gold)
    if plain(prediction) != src:
        raise ValueError("Niedozwolona zmiana tekstu.")
    marks = correct = clean = damage = 0
    for start, original in words(src):
        expected = gold[start:start+len(original)]
        actual = prediction[start:start+len(original)]
        if expected != original:
            marks += 1
            correct += expected == actual
        else:
            clean += 1
            damage += original != actual
    return marks, correct, clean, damage, int(prediction == gold)


def interval(delta, totals, seed=89):
    """Percentile paired bootstrap. A sentence is the resampling unit."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(50):
        indices = rng.integers(len(delta), size=(100, len(delta)))
        den = totals[indices].sum(axis=1)
        keep = den > 0
        scores.extend(delta[indices].sum(axis=1)[keep] * 100.0 / den[keep])
    return np.percentile(scores, [2.5, 97.5]).round(3).tolist()


def study(lines, training, model):
    table = vocabulary(training)
    rows = {name: [] for name in METHODS}
    for line in lines:
        src = plain(line)
        variants = (src, lookup(src, table), model.raw(src), model.restore(src))
        for name, result in zip(METHODS, variants, strict=True):
            rows[name].append(evaluate(line, result))
    results = {}
    base = np.array(rows["dictionary"])
    for name in METHODS:
        data = np.array(rows[name])
        m, c, n, damage, exact = map(int, data.sum(axis=0))
        result = dict(marked=m, correct=c, marked_pct=round(100*c/m, 3), unchanged=n,
                      unnecessary=damage, unnecessary_pct=round(100*damage/n, 3),
                      exact=exact, sentences=len(lines), exact_pct=round(100*exact/len(lines), 3))
        if name in ("raw", "editor"):
            delta = data[:, 1] - base[:, 1]
            diff = 100*int(delta.sum())/m
            ci = interval(delta, base[:, 0])
            result.update(gain_pp=round(diff, 3), paired_95_pp=ci,
                          quality_gate=bool(diff >= 5 and ci[0] > 0))
        results[name] = result
    return results


def main(path):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Nieznany plik lub zmienione końce wierszy. Użyj oryginalnego wydania r2.19.")
    lines = (s[9:] for s in raw.decode("utf8").splitlines() if s.startswith("# text = "))
    training = (HERE / "train.txt").read_text("utf8")
    chosen = sample(lines, training)
    result = {"source": SOURCE, "source_sha256": DIGEST,
              "sample_sha256": sha256("\n".join(chosen).encode("utf8")).hexdigest(),
              "model_sha256": sha256((HERE / "marks.onnx").read_bytes()).hexdigest(),
              "train_sha256": sha256(training.encode("utf8")).hexdigest(),
              "results": study(chosen, training, Editor())}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Podaj ścieżkę do pl_lfg-ud-train.conllu z " + SOURCE)
    main(sys.argv[1])
