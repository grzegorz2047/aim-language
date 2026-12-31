"""Dłuższy test wszystkich par bajtów dla *, / i % w samodzielnych grafach ONNX."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import operator
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aim_lang.core.compiler import compile_source
from aim_lang.core.onnx_export import export_onnx


OPERATIONS = {"*": operator.mul, "/": operator.floordiv, "%": operator.mod}


@lru_cache(maxsize=3)
def session(op):
    source = f"""
        let a: u8 = 0
        let ready = false
        for b in input {{
            if ready {{ print a {op} b print "," }}
            else {{ a = b ready = true }}
        }}
    """
    weights = compile_source(source, optimize=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(export_onnx(weights), options, providers=["CPUExecutionProvider"])


def verify_row(a):
    for op, operation in OPERATIONS.items():
        model = session(op)
        first = 0 if op == "*" else 1
        row = np.array([a, *range(first, 256)], np.uint8)
        output, *status = model.run(None, {"input": row})
        expected = "".join(f"{operation(a, b)}," for b in range(first, 256)).encode()
        if output.tobytes() != expected or (status and status[0].item() != 0):
            raise AssertionError(f"Błędny wynik dla {a} {op} b.")
        if first:
            # Druga para dzieli przez zero. Nawet pierwszy poprawny wynik musi zniknąć.
            output, code = model.run(None, {"input": np.array([a, 1, 0], np.uint8)})
            if output.size or code.item() != 3:
                raise AssertionError(f"Błędna obsługa {a} {op} 0.")
    return 256


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        total = sum(pool.map(verify_row, range(256)))
    print(f"OK — {total} par na operator, {3 * total} przypadków łącznie.")
