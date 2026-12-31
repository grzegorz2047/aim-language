"""Zapisz wagi propozycji AIM i wypisz raport uczenia w JSON."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.planning.training import train_proposer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=HERE / "train.csv")
    parser.add_argument("--valid", type=Path, default=HERE / "valid.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--output", type=Path, default=Path("weights.safetensors"))
    args = parser.parse_args()
    try:
        if args.output.suffix.lower() != ".safetensors":
            raise ValueError("Podaj nowe wyjście z rozszerzeniem .safetensors.")
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("Plik już istnieje. Podaj nową nazwę przez --output.")
        blob, report = train_proposer(args.train, args.valid, args.seed)
        with args.output.open("xb") as target:
            target.write(blob)
        print(json.dumps({**report, "output": str(args.output)}, indent=2))
    except (ValueError, OSError) as error:
        parser.exit(1, f"train: {error}\n")


if __name__ == "__main__":
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
