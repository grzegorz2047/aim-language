"""Punkt odniesienia AIM 6.0. Dwa limity, do ośmiu przedmiotów, jedna skrzynia."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ITEMS = [(4, 3, 7), (2, 2, 4), (2, 1, 4)]


def payload(items, mass, space, masks):
    """Prepare only valid items. The model checks the choice, limits and score."""
    if len(items) > 8 or any(len(row) != 3 for row in items):
        raise ValueError("Skrzynia przyjmuje do ośmiu trójek liczb.")
    if any(type(n) is not int or not 1 <= n <= 255 for row in items for n in row):
        raise ValueError("Każdy przedmiot musi mieć trzy wartości od 1 do 255.")
    if any(type(n) is not int or not 0 <= n <= 255 for n in (mass, space)):
        raise ValueError("Podaj limity od 0 do 255.")
    if any(type(mask) is not int or not 0 <= mask <= 255 for mask in masks):
        raise ValueError("Maska musi mieścić się w bajcie.")
    rows = np.zeros((len(masks), 34), np.uint8)
    rows[:, :2] = mass, space
    for i, item in enumerate(items):
        rows[:, 2+i:26:8] = item
    rows[:, 26:] = (np.array(masks, np.uint8)[:, None] >> np.arange(8, dtype=np.uint8)) & 1
    return rows


def examine(program, items, mass, space, proposals=None):
    """Only exhaustive coverage justifies OPTIMAL in this pilot."""
    if len(items) > 8:
        raise ValueError("Skrzynia przyjmuje do ośmiu trójek liczb.")
    masks = list(range(1 << len(items))) if proposals is None else list(proposals)
    rows = payload(items, mass, space, masks)
    if not masks:
        return {"verdict": "UNKNOWN", "checked": 0}
    output, length, status = program.run(rows)
    if status.any():
        raise ValueError("Błąd wykonania weryfikatora.")
    best = None
    for mask, row, n in zip(masks, output, length, strict=True):
        answer = row[:n].tobytes()
        if answer in (b"!", b"-"):
            continue
        points, kg, litres = map(int, answer.split(b","))
        if best is None or (points, -mask) > (best["points"], -best["mask"]):
            best = dict(mask=mask, points=points, kg=kg, litres=litres)
    if best is None:
        return {"verdict": "UNKNOWN", "checked": len(rows)}
    all_seen = set(masks).issuperset(range(1 << len(items)))
    return dict(verdict="OPTIMAL" if all_seen else "FEASIBLE", checked=len(rows), **best)


def compile_verifier():
    from aim_lang.frames.compiler import compile_frames
    return compile_frames((HERE / "crate.aim").read_text("utf8"), HERE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item", type=int, nargs=3, action="append", metavar=("KG", "L", "PUNKTY"))
    parser.add_argument("--kg", type=int, default=4)
    parser.add_argument("--litres", type=int, default=3)
    parser.add_argument("--masks", nargs="+", type=int,
                        help="Sprawdź tylko wskazane maski zamiast wszystkich.")
    args = parser.parse_args()
    sys.path.insert(0, str(HERE.parents[1]))
    from aim_lang.frames.program import FrameProgram
    try:
        results = [examine(FrameProgram(blob, ext), args.item or ITEMS, args.kg, args.litres, args.masks)
                   for blob, ext in zip(compile_verifier(), (".safetensors", ".onnx"), strict=True)]
        if results[0] != results[1]:
            raise ValueError("Rozbieżność między ONNX i SafeTensors.")
        print(json.dumps(results[0]))
    except ValueError as exc:
        parser.exit(1, f"crate: {exc}\n")


if __name__ == "__main__":
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
