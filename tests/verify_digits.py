"""Sprawdź odczyty całego programu ONNX na 1797 polach testowych UCI."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort


def run(part):
    path, rows = part
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    model = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    data = bytes(v for row in rows for v in row[:-1])
    state = np.empty(0, np.float32)
    result = bytearray()
    for i in range(0, len(data), 251):
        # Porcja 251 bajtów celowo przecina granice ramek.
        stop = i + 251 >= len(data)
        out, status, state, done = model.run(
            ["output", "status", "state_out", "halted"],
            {"input": np.frombuffer(data[i:i + 251], np.uint8),
             "state": state, "final": np.array(stop)})
        if status.item() or done.item() != stop:
            raise RuntimeError(f"Błąd programu po {i} bajtach.")
        result.extend(out.tobytes())
    answers = result.decode("ascii").splitlines()
    if len(answers) != len(rows) or any(c not in "0123456789?" or len(c) != 1 for c in answers):
        raise RuntimeError("Program nie zwrócił jednej decyzji na pole.")
    return answers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 9))
    args = parser.parse_args()
    with args.test.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        if next(reader) != [f"r{i//8}c{i%8}" for i in range(64)] + ["label"]:
            parser.error("Podaj test.csv przygotowany przez examples/digits/prepare.py.")
        rows = [list(map(int, row)) for row in reader]
    if len(rows) != 1797 or any(len(row) != 65 or not 0 <= row[-1] <= 9 or
                                not all(0 <= v <= 16 for v in row[:-1]) for row in rows):
        parser.error("Niepoprawny zbiór testowy UCI.")
    start = time.perf_counter()
    parts = [(args.model, rows[i:i + 100]) for i in range(0, len(rows), 100)]
    decisions = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for section in pool.map(run, parts):
            decisions.extend(section)
            print(f"{len(decisions)}/{len(rows)}  {time.perf_counter() - start:.1f} s", flush=True)
    correct = sum(str(row[-1]) == answer for row, answer in zip(rows, decisions, strict=True))
    accepted = len(decisions) - decisions.count("?")
    print(f"Poprawne przyjęte {correct}/{accepted}, błędne {accepted - correct}, "
          f"odrzucone {len(rows) - accepted}.")
    if not (accepted >= 1500 and correct / accepted >= 0.98):
        raise SystemExit("Sprawdź model, próg i dane testowe.")
