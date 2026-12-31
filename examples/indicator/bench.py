"""Pomiar pojedynczych ramek RGB po załadowaniu strumieniowego modelu ONNX."""

import argparse
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from aim_lang.core.profiling import peak_bytes
from aim_lang.core.streaming import Stream


RED = bytes([230, 32, 55])
GREEN = bytes([30, 210, 50])
BLUE = bytes([42, 71, 238])
GRAY = bytes([128, 128, 128])
PATTERN = (
    RED, RED, GRAY, RED, RED, RED, RED, GREEN, GREEN, BLUE,
    GREEN, GREEN, GREEN, GREEN, RED, RED, GRAY, GRAY, GREEN, GREEN,
)
# Oczekiwane zdarzenia w każdej dwudziestce, pozycje liczone od zera.
WEAK = "słaby sygnał\n".encode("utf-8")
EXPECTED = {2: WEAK, 5: b"stan: czerwony\n", 12: b"stan: zielony\n", 16: WEAK}


def measure(model, frames, warmup):
    if model.suffix.lower() != ".onnx":
        raise ValueError("Wybierz strumieniowy plik ONNX.")
    if not model.is_file():
        raise ValueError("Najpierw wykonaj aim build --stream -O --layout auto "
                         "examples/indicator/indicator.aim")
    if frames < 1 or warmup < 0:
        raise ValueError("Potrzeba co najmniej jednej ramki i nieujemnej liczby rozgrzewek.")
    stream = Stream.open(model)
    for i in range(warmup):
        stream.feed(PATTERN[i % len(PATTERN)])
    stream.reset()
    times = np.empty(frames, dtype=np.int64)
    events = 0
    for i in range(frames):
        j = i % len(PATTERN)
        pixel = PATTERN[j]
        start = time.perf_counter_ns()
        output = stream.feed(pixel)
        times[i] = time.perf_counter_ns() - start
        if output != EXPECTED.get(j, b"") or stream.halted:
            raise ValueError(f"Niezgodny wynik w ramce {i + 1}: {output!r}.")
        events += bool(output)
    if stream.feed(final=True) or not stream.halted:
        raise ValueError("Niepoprawne zakończenie transmisji.")
    p50, p99 = np.percentile(times, [50, 99]) / 1e6
    return {
        "frames": frames, "warmup": warmup, "events": events,
        "p50_ms": round(float(p50), 4), "p99_ms": round(float(p99), 4),
        "feed_seconds": round(float(times.sum()) / 1e9, 3),
        "peak_process_bytes": peak_bytes(), "model_bytes": model.stat().st_size,
        "onnxruntime": ort.__version__, "python": platform.python_version(),
        "provider": stream.session.get_providers()[0], "threads": 1,
        "cpu": platform.processor() or platform.machine(), "platform": platform.platform(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=HERE / "indicator.opt.stream.onnx")
    parser.add_argument("--frames", type=int, default=10_000)
    parser.add_argument("--warmup", type=int, default=100)
    args = parser.parse_args()
    try:
        result = measure(args.model, args.frames, args.warmup)
    except (OSError, ValueError) as error:
        parser.exit(1, f"bench: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
