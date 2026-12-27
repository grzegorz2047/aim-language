"""Generate three known signs, with separate deterministic data splits."""
import argparse
import csv
from pathlib import Path
import random


def draw(label, x, y, rng):
    line = {(i, 0) for i in range(-2, 3)}
    shapes = (line | {(0, i) for i in range(-2, 3)}, line,
              {(i, j * i) for i in range(-2, 3) for j in (-1, 1)})
    ink = rng.randint(175, 255)
    return bytes(ink if (c - x, r - y) in shapes[label] else rng.randrange(26)
                 for r in range(8) for c in range(8))


def make(directory):
    directory.mkdir(exist_ok=True, parents=True)
    for index, (split, count) in enumerate((("centered", 12), ("train", 96),
                                             ("validation", 20), ("test", 30))):
        rng = random.Random(120 + index)
        with (directory / (split + ".csv")).open("w", encoding="utf-8", newline="") as file:
            csv_out = csv.writer(file, lineterminator="\n")
            csv_out.writerow([*(f"p{i}" for i in range(64)), "label"])
            for i in range(count):
                for label in range(3):
                    x, y = (3, 3) if split == "centered" else (rng.randint(2, 5), rng.randint(2, 5))
                    csv_out.writerow([*draw(label, x, y, rng), label])
    # Three known signs, an empty cell and an unfinished frame.
    rng = random.Random(99)
    data = b"".join(draw(label, 3, 3, rng) for label in range(3))
    (directory / "sample.bin").write_bytes(data + bytes(64) + b"\x01\xff")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    make(parser.parse_args().out)
