"""Dłuższy test wszystkich par bajtów w modelu examples/calc.onnx."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort


@lru_cache(maxsize=1)
def session():
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    path = Path(__file__).resolve().parents[1] / "examples" / "calc.onnx"
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def verify_row(a):
    # Jeden model przetwarza 256 kolejnych par ze wspólnym stanem.
    data = np.empty(512, dtype=np.uint8)
    data[::2] = a
    data[1::2] = np.arange(256, dtype=np.uint8)
    output, = session().run(["output"], {"input": data})
    expected = "".join(f"{a+b} {a-b}\n" for b in range(256)).encode()
    if output.tobytes() != expected:
        raise AssertionError(f"Błędna suma, różnica lub format dla a = {a}.")
    return 256


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        total = sum(pool.map(verify_row, range(256)))
    print(f"OK — {total} par, {2 * total} wyników arytmetycznych.")
