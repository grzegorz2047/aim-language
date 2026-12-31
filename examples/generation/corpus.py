"""Odtwórz syntetyczne rodziny językowe Lab drukarni. Użyj nowego katalogu."""

import argparse
import json
from pathlib import Path
from random import Random
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aim_lang.generation.program import parse_generation


def samples(grammar, heldout):
    """Dziewięć rodzin pierwszych dwóch fraz, rozłączność całej trójki."""
    rng = Random(737 if heldout else 173)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                if ((a + b + c) % 3 == 1) != heldout:
                    continue
                choices = [group[i] for group, i in zip(grammar.choices, (a, b, c))]
                for k in range(10 if a == b else 2):
                    # Preferowany rejestr zależy od długości pracy. Co piąty wzór ma inny rejestr.
                    style = rng.randrange(3) if k % 5 == 4 else a
                    duration = rng.randint(*[(1, 60), (61, 240), (241, 1500)][style])
                    yield {"family": f"wzór-{a}{b}{c}", "minutes": duration, "words": choices}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    g, _ = parse_generation(Path(__file__).with_name("notice.aim").read_text("utf-8"))
    folder.mkdir(parents=True)
    for heldout, name in [(False, "train"), (True, "valid")]:
        with (folder / f"{name}.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for row in samples(g, heldout):
                print(json.dumps(row, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
