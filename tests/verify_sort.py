"""Sprawdź model sortowania dla wszystkich 511 ciągów złożonych z 0 i 255."""

import itertools
from pathlib import Path

import numpy as np
import onnxruntime as ort


def verify():
    path = Path(__file__).resolve().parents[1] / "examples" / "sort.onnx"
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    total = 0
    for size in range(9):
        for data in itertools.product((0, 255), repeat=size):
            output, status = session.run(None, {"input": np.array(data, dtype=np.uint8)})
            expected = (" ".join(map(str, sorted(data))) + "\n").encode()
            if status.item() != 0 or output.tobytes() != expected:
                raise AssertionError((data, output.tobytes(), status.item(), expected))
            total += 1
    print(f"OK — {total} ciągów o długościach 0…8 z wartościami 0 i 255.")


if __name__ == "__main__":
    verify()
