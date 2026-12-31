"""Uczenie i ocena małej sieci następnego słowa w generatorze AIM."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from aim_lang.core.contracts import save_tensors as save

from .program import PARAMS, bucket, check_weights, shapes


SCALE = 48


@dataclass(frozen=True)
class Corpus:
    families: frozenset
    minutes: np.ndarray
    labels: np.ndarray
    digest: str


def corpus(g, path):
    raw = Path(path).read_bytes()
    lines = raw.decode("utf-8").splitlines()
    if not 1 <= len(lines) <= 10000:
        raise ValueError("Korpus wymaga od 1 do 10 000 wierszy JSONL.")
    families, minutes, labels = set(), [], []
    words = g.words
    for i, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != {"family", "minutes", "words"}:
                raise ValueError
            family = row["family"]
            if not isinstance(family, str) or not family.strip():
                raise ValueError
            t = row["minutes"]
            if type(t) is not int or not 0 <= t <= 65535:
                raise ValueError
            chosen = row["words"]
            if (not isinstance(chosen, list) or len(chosen) != len(g.choices) or
                    any(word not in group for word, group in zip(chosen, g.choices))):
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"{path}, wiersz {i}. Sprawdź rodzinę, czas i słownik choose.") from exc
        families.add(family.strip().casefold())
        minutes.append(t if any(k == "u16" for _, k, _ in g.fields) else 0)
        labels.append([words.index(w) for w in chosen])
    return Corpus(frozenset(families), np.array(minutes), np.array(labels), sha256(raw).hexdigest())


def split(g, train, valid):
    a, b = corpus(g, train), corpus(g, valid)
    if a.families & b.families or set(map(tuple, a.labels)) & set(map(tuple, b.labels)):
        raise ValueError("Zbiory treningu i oceny muszą mieć rozłączne rodziny i sekwencje fraz.")
    return a, b


def observations(g, examples):
    labels = examples.labels
    prev = np.zeros_like(labels)
    prev[:, 1:] = labels[:, :-1]
    topics = np.array([bucket(v) for v in examples.minutes])
    n, steps = labels.shape
    return (prev.ravel(), np.repeat(topics, steps), np.tile(np.arange(steps), n), labels.ravel())


def row_mask(g):
    mask = np.zeros((len(g.choices), len(g.words)), bool)
    for i, options in enumerate(g.choices):
        mask[i, [g.words.index(w) for w in options]] = True
    return mask


def softmax(logits, allowed):
    masked = np.where(allowed, logits, -np.inf)
    values = np.exp(masked - masked.max(axis=1, keepdims=True))
    return values / values.sum(axis=1, keepdims=True)


def fit(g, examples, seed=7, epochs=160):
    """Pełny gradient entropii krzyżowej, optymalizacja embeddingów i projekcji."""
    if type(seed) is not int or not 0 <= seed < 2**32 or type(epochs) is not int or not 1 <= epochs <= 2000:
        raise ValueError("Podaj ziarno od 0 do 2^32−1 i liczbę epok od 1 do 2000.")
    prev, topic, step, target = observations(g, examples)
    if len(target) * len(g.words) > 2_000_000:
        raise ValueError("Korpus jest zbyt duży dla tego słownika.")
    allowed = row_mask(g)[step]
    index = np.arange(len(target))
    rng = np.random.default_rng(seed)
    arrays = [rng.normal(0, 0.18, size) for size in shapes(g).values()]
    embed, context, position, projection, bias = arrays
    bias.fill(0)
    losses = []
    for epoch in range(epochs):
        x = embed[prev] + context[topic] + position[step]
        hidden = np.maximum(0, x)
        p = softmax(hidden @ projection + bias, allowed)
        if epoch in (0, epochs - 1):
            losses.append(float(-np.log(p[index, target]).mean()))
        p[index, target] -= 1
        p /= len(target)
        dx = (p @ projection.T) * (x > 0)
        for table, keys in ((embed, prev), (context, topic), (position, step)):
            np.add.at(table, keys, -0.75 * dx)
        projection -= 0.75 * (hidden.T @ p)
        bias -= 0.75 * p.sum(axis=0)
        # Zakres bias odpowiada kwadratowi skali użytej dla dwóch macierzy.
        np.clip(bias, -127 / SCALE**2, 127 / SCALE**2, out=bias)
    weights = {k: np.clip(np.rint(v * (SCALE**2 if k == PARAMS[-1] else SCALE)),
                          -127, 127).astype(np.int64)
               for k, v in zip(PARAMS, arrays)}
    check_weights(g, weights)
    return weights, losses


def bigrams(g, train, conditional=False):
    """Liczniki P(fraza | poprzednia fraza, pozycja[, grupa czasu]), wygładzanie +1."""
    prev, topic, step, label = observations(g, train)
    v = len(g.words)
    counts = np.ones((4 if conditional else 1, len(g.choices), v, v), np.int64)
    np.add.at(counts, (topic if conditional else 0, step, prev, label), 1)
    return counts


def quality(g, weights, train, valid):
    """Porównaj następny symbol przy znanym prawidłowym prefiksie."""
    prev, topic, step, target = observations(g, valid)
    if len(target) * len(g.words) > 2_000_000:
        raise ValueError("Korpus jest zbyt duży dla tego słownika.")
    allowed = row_mask(g)[step]
    embed, context, position, projection, bias = (weights[k] for k in PARAMS)
    hidden = np.maximum(0, embed[prev] + context[topic] + position[step])
    logits = (hidden @ projection + bias) / SCALE**2
    table = bigrams(g, train)
    richer = bigrams(g, train, True)
    ids = g.tables()[0]
    guesses = {
        "embedding": softmax(logits, allowed),
        "bigram": softmax(np.log(table[0, step, prev]), allowed),
        "context_bigram": softmax(np.log(richer[topic, step, prev]), allowed),
        "first_options": np.eye(len(g.words))[ids[step, 0]],
    }
    report = {"messages": len(valid.labels), "symbols": len(target)}
    for name, probs in guesses.items():
        # Rozstrzygaj remisy w kolejności choose, również przy ponownym użyciu frazy.
        candidates = ids[step]
        favorite = np.take_along_axis(probs, candidates, axis=1).argmax(axis=1)
        found = candidates[np.arange(len(target)), favorite] == target
        report[name] = {
            "next_correct": int(found.sum()),
            "all_with_true_prefix": int(found.reshape(valid.labels.shape).all(axis=1).sum()),
            "cross_entropy": (None if name == "first_options" else
                              float(-np.log(probs[np.arange(len(target)), target]).mean())),
        }
    return report


def train_writer(g, train_path, valid_path, *, seed=7, epochs=160):
    train, valid = split(g, train_path, valid_path)
    weights, losses = fit(g, train, seed, epochs)
    meta = {"aim.kind": "writer", "aim.format": "7", "aim.vocabulary": g.vocab_id,
            "aim.train_sha256": train.digest, "aim.seed": str(seed), "aim.epochs": str(epochs)}
    raw = save(weights, metadata=meta)
    report = {"train_rows": len(train.labels), "train_families": sorted(train.families),
              "valid_families": sorted(valid.families), "valid_sha256": valid.digest,
              "vocabulary": list(g.words), "train_losses": losses, "bytes": len(raw),
              "parameters": sum(w.size for w in weights.values()), "metadata": meta,
              "quality": quality(g, weights, train, valid)}
    return raw, report
