"""Uruchom sam plik ONNX na pierwszych polach ze zbioru testowego."""

import argparse
import csv
from itertools import islice
from pathlib import Path

import numpy as np
import onnxruntime as ort


def read_fields(path, count):
    if not 1 <= count <= 32:
        raise ValueError("Pokaz obejmuje od 1 do 32 pól.")
    fields = bytearray()
    labels = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = [f"r{i//8}c{i%8}" for i in range(64)] + ["label"]
        if next(reader, None) != header:
            raise ValueError("Użyj test.csv utworzonego przez prepare.py.")
        for row in islice(reader, count):
            if (len(row) != 65 or any(not v.isascii() or not v.isdecimal() for v in row)
                    or any(int(v) > 16 for v in row[:-1]) or int(row[-1]) > 9):
                raise ValueError(f"Wiersz {reader.line_num} zawiera niepoprawne pole.")
            fields.extend(int(v) for v in row[:-1])
            labels.append(row[-1])
    if len(labels) != count:
        raise ValueError(f"W pliku jest tylko {len(labels)} pól.")
    return bytes(fields), labels


def run(model, fields):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    try:
        session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        out, status = session.run(["output", "status"], {"input": np.frombuffer(fields, np.uint8)})
    except Exception as error:
        # ONNX Runtime używa kilku niepowiązanych klas wyjątków natywnych.
        raise ValueError(f"Użyj zwykłego programu reader.opt.onnx. Błąd ONNX: {error}") from error
    if status.item() != 0:
        raise ValueError(f"Błąd programu AIM, kod {status.item()}.")
    return out.tobytes().decode("ascii").splitlines()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Zwykły program reader.opt.onnx")
    parser.add_argument("test", type=Path, help="Testowy CSV z nagłówkiem")
    parser.add_argument("--count", type=int, default=5, help="Liczba pól 1…32")
    args = parser.parse_args()
    try:
        fields, labels = read_fields(args.test, args.count)
        decisions = run(args.model, fields)
        if len(decisions) != len(labels):
            raise ValueError("Oczekiwano dokładnie jednej odpowiedzi na każde pole.")
    except (OSError, ValueError, csv.Error, RuntimeError) as error:
        parser.exit(1, f"demo: {error}\n")
    print("Pole\tEtykieta\tOdczyt")
    for number, (label, decision) in enumerate(zip(labels, decisions), 1):
        print(f"{number}\t{label}\t\t{decision}")


if __name__ == "__main__":
    main()
