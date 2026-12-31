"""Weryfikacja dwóch sposobów wykonania sort.aim z tablicą na 32 bajty dla 1000 losowych wejść."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random
import sys
import time

import numpy as np
import onnxruntime as ort
from safetensors.numpy import load

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aim_lang.core.compiler import compile_source
from aim_lang.core.runtime import infer
from aim_lang.core.sparse import output_pair


def verify_batch(batch):
    safe, graph, inputs = batch
    weights = load(safe)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    model = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
    for data in inputs:
        expected = (" ".join(map(str, sorted(data))) + "\n").encode()
        actual = infer(weights, data)
        out, status = model.run(None, {"input": np.frombuffer(data, np.uint8)})
        if actual != expected or out.tobytes() != expected or status.item() != 0:
            raise AssertionError((data, expected, actual, out.tobytes(), status.item()))
    return len(inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 32 or args.samples <= 0:
        parser.error("Podaj liczbę procesów 1…32 i dodatnią liczbę próbek.")
    source = ((ROOT / "examples/sort.aim").read_text("utf8")
              .replace("[u8; 8] = [0; 8]", "[u8; 32] = [0; 32]").replace("u4", "u8").replace("limit 8", "limit 32"))
    safe, graph = output_pair(compile_source(source, optimize=True))
    rng = random.Random(2026)
    data = [rng.randbytes(rng.randrange(33)) for _ in range(args.samples)]
    print(f"SafeTensors {len(safe)} B, ONNX {len(graph)} B, "
          f"{args.samples} próbek, {args.jobs} procesów.", flush=True)
    jobs = [(safe, graph, data[i:i+5]) for i in range(0, len(data), 5)]
    start = time.monotonic()
    total = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for count in pool.map(verify_batch, jobs):
            total += count
            if total % 100 == 0:
                print(f"{total}/{args.samples} ({time.monotonic() - start:.1f} s)", flush=True)
    print(f"OK — {total} próbek zgodnych z sorted() w obu formatach.")


if __name__ == "__main__":
    main()
