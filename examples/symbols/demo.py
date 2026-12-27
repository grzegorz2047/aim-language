"""Run the streaming ONNX reader. Only NumPy, ONNX Runtime and the model are needed."""
import argparse
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort


def read(model, source, chunk=17):
    if chunk < 1:
        raise ValueError("Porcja musi być większa od zera.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    state = np.empty(0, dtype=np.float32)
    result = bytearray()
    while True:
        data = source.read(chunk)
        piece, status, state, done = session.run(None, {
            "input": np.frombuffer(data, np.uint8),
            "state": state,
            "final": np.array(not data),
        })
        if status.item():
            raise ValueError(f"Program zwrócił kod {status.item()}.")
        result.extend(piece.tobytes())
        if done.item():
            return bytes(result)
        if not data:
            raise ValueError("Brak sygnału STOP po końcu wejścia.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--chunk", type=int, default=17)
    args = parser.parse_args()
    with args.data.open("rb") as source:
        sys.stdout.buffer.write(read(args.model, source, args.chunk))
