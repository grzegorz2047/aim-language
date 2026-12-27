"""Sprawdź korekty w strumieniowym ONNX na rozłącznych próbkach UCI."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples" / "digits" / "adaptive.aim"
HEADER = [f"r{i//8}c{i%8}" for i in range(64)] + ["label"]
CORRECTIONS = 256
TEST_STRIDE = 10


def read_rows(path, expected):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != HEADER:
            raise ValueError(f"{path} wymaga nagłówka przygotowanego przez prepare.py.")
        rows = []
        for row in reader:
            if (len(row) != 65 or any(not v.isascii() or not v.isdecimal() for v in row)
                    or any(int(v) > 16 for v in row[:-1]) or int(row[-1]) > 9):
                raise ValueError(f"{path}, wiersz {reader.line_num} zawiera błędne pole.")
            rows.append(bytes(map(int, row)))
    if len(rows) != expected:
        raise ValueError(f"{path} powinien zawierać {expected} pól.")
    return rows


def shift(pixels):
    """Przesunięcie o kolumnę w prawo. Lewy brzeg wypełnia tło, prawy wypada."""
    return b"".join(b"\0" + pixels[i:i + 7] for i in range(0, 64, 8))


def split(train, test):
    if len(train) <= CORRECTIONS or not test:
        raise ValueError("Za mało pól do rozdzielenia próbek.")
    base = train[:-CORRECTIONS]
    labeled = [shift(r[:-1]) + r[-1:] for r in train[-CORRECTIONS:]]
    selected = test[::TEST_STRIDE]
    queries = [shift(r[:-1]) + b"\xff" for r in selected]
    # Porównujemy same obrazy po przekształceniu, bez etykiet i bajtu sterującego.
    seen = set()
    for group in (base, labeled, queries):
        images = {r[:-1] for r in group}
        if not seen.isdisjoint(images):
            raise ValueError("To samo pole występuje w różnych częściach eksperymentu.")
        seen.update(images)
    return base, b"".join(labeled), b"".join(queries), [r[-1] for r in selected]


def build(directory, base, compiler):
    source = directory / "adaptive.aim"
    shutil.copyfile(SOURCE, source)
    with (directory / "base.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(base)
    subprocess.run([sys.executable, compiler, "build", "--stream", "-O", "--layout",
                    "sparse", source], check=True, stdout=sys.stderr,
                   env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    return source.with_suffix(".opt.stream.onnx").read_bytes()


def run(blob, corrections, queries, chunk=251):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(blob, options, providers=["CPUExecutionProvider"])
    state = np.empty(0, np.float32)
    answers = bytearray()
    for data, reading in ((corrections, False), (queries, True)):
        for start in range(0, len(data), chunk):
            final = reading and start + chunk >= len(data)
            out, status, state, done = session.run(
                ["output", "status", "state_out", "halted"],
                {"input": np.frombuffer(data[start:start + chunk], np.uint8),
                 "state": state, "final": np.array(final)})
            if status.item() or done.item() != final or not np.isfinite(state).all():
                raise RuntimeError(f"Błąd ONNX po {start} bajtach, status {status.item()}.")
            if not reading and out.size:
                raise RuntimeError("Program wypisał wynik podczas korekty.")
            answers.extend(out.tobytes())
    lines = answers.splitlines()
    if len(lines) != len(queries) // 65 or any(len(c) != 1 or not c.isdigit() for c in lines):
        raise RuntimeError("Oczekiwano dokładnie jednej cyfry na zapytanie.")
    return list(map(int, lines))


def compare(labels, before, after):
    pairs = [(old == y, new == y) for y, old, new in zip(labels, before, after, strict=True)]
    return {"tested": len(pairs), "correct_before": sum(old for old, _ in pairs),
            "correct_after": sum(new for _, new in pairs),
            "fixed": pairs.count((False, True)), "regressed": pairs.count((True, False))}


def benchmark(data, compiler):
    start = time.perf_counter()
    train = read_rows(data / "train.csv", 3823)
    test = read_rows(data / "test.csv", 1797)
    base, corrections, queries, labels = split(train, test)
    with tempfile.TemporaryDirectory() as tmp:
        blob = build(Path(tmp), base, compiler)
    # Oba wykonania używają wyłącznie bajtów tego samego modelu. Żadne nie widzi etykiet testu.
    with ThreadPoolExecutor(max_workers=2) as pool:
        adapted = pool.submit(run, blob, corrections, queries)
        before = run(blob, b"", queries)
        after = adapted.result()
    return {"base": len(base), "labeled": CORRECTIONS, "onnx_bytes": len(blob),
            **compare(labels, before, after), "seconds": round(time.perf_counter() - start, 2)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Katalog z train.csv i test.csv z prepare.py")
    parser.add_argument("--compiler", type=Path, default=ROOT / "aim.py",
                        help="Ścieżka do aim.py lub spakowanego kompilatora .pyz")
    args = parser.parse_args()
    try:
        print(json.dumps(benchmark(args.data, args.compiler), indent=2))
    except (OSError, ValueError, csv.Error, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"verify_adaptive_digits: {error}\n")
