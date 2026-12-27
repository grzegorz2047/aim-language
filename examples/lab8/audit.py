"""Próby jakości na w pełni odtwarzalnych autorskich danych."""
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from examples.lab8.art import harbor, resize
from examples.lab8.dublety import Engine, HERE, Match, descriptors, grid, residual
from examples.lab8.train import examples
from examples.lab5.art import toucan


def transformations(first, other, edited, bird):
    h, w = first.shape[:2]
    return [
        ("replica", first.copy()),
        ("half_size", resize(first, w//2, h//2)),
        ("exposure_plus_18", np.minimum(first.astype(np.int16)+18, 255).astype(np.uint8)),
        ("posterize", (first//32)*32+16),
        ("crop", first[h//8:-h//8, w//8:-w//8]),
        ("mirror", first[:, ::-1]),
        ("boat_removed", edited),
        ("different_harbor", other),
        ("different_subject", bird),
    ]


def evaluate():
    engine = Engine()
    rows, labels = examples(8888, 4096)
    y = engine.classify(rows)
    safe = Engine(HERE / "pairs.safetensors")
    np.testing.assert_array_equal(y, safe.classify(rows))
    table = np.zeros((2, 2), int)
    np.add.at(table, (labels, (y>0).astype(int)), 1)
    groups = [np.bincount(y[k::8], minlength=3).tolist() for k in range(8)]
    bird = toucan()
    challenge = {}
    for seed in range(201,211):
        first = harbor(320, 208, seed)
        other = harbor(320, 208, seed+100)
        edited = harbor(320, 208, seed, boat=False)
        cases = transformations(first, other, edited, bird)
        images = [first] + [image for _, image in cases]
        vectors = descriptors(np.stack([grid(img) for img in images]))
        features = residual(vectors[:1], vectors[1:])
        predicted = engine.classify(features)
        np.testing.assert_array_equal(predicted, safe.classify(features))
        for index, (key, image) in enumerate(cases):
            row = challenge.setdefault(key, dict(pairs=0, shown=0, close=0))
            match = Match(0,1,int(predicted[index]), int(features[index].sum()))
            match.inspect(grid(first,32), grid(image,32))
            row["pairs"] += 1
            row["shown"] += int(match.grade > 0)
            row["close"] += int(match.grade > 0 and match.close)
    return dict(generator_seed=8888, confusion=table.tolist(), grades_per_group=groups, artwork=challenge)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
