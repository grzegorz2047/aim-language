"""Narysuj cztery cyfry w pliku tekstowym i rozpoznaj je przez ONNX."""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort


HERE = Path(__file__).resolve().parent
INK = {".": 0, "+": 8, "#": 16}


def pixels(text):
    rows = [line.split() for line in text.splitlines()]
    if (len(rows) != 8 or any(len(row) != 4 for row in rows)
            or any(len(field) != 8 for row in rows for field in row)):
        raise ValueError("Potrzeba 8 wierszy po 4 pola o szerokości 8 znaków.")
    try:
        # Kolumny tekstu to kolejne pola, każde czytamy wierszami.
        values = [INK[p] for i in range(4) for row in rows for p in row[i]]
    except KeyError as error:
        raise ValueError("Rysuj znakami . + #") from error
    return np.array(values, np.float32).reshape(4, 64)


def recognize(model, text):
    fields = pixels(text)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    runtime = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    scores, = runtime.run(["output"], {"input": fields})
    return "".join(map(str, scores.argmax(axis=1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("picture", nargs="?", type=Path, default=HERE / "year.txt")
    parser.add_argument("--model", type=Path, default=HERE / "fields.batch4.onnx")
    args = parser.parse_args()
    try:
        picture = args.picture.read_text(encoding="utf-8-sig")
        digits = recognize(args.model, picture)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(picture.rstrip())
    print(f"\nOdczyt {digits}")


if __name__ == "__main__":
    main()
