"""Porównaj czas decide dwóch wersji AIM na przemian, wywołanie po wywołaniu.

Każda wersja działa w osobnym procesie i czeka na polecenie, więc nigdy nie liczą jednocześnie.
Kontrolą obciążenia komputera jest ten sam kod NumPy w obu procesach.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
BATCHES = (1, 32, 256)
# Tyle samo wywołań w obu wersjach. Pierwsze rozgrzewa i nie wchodzi do wyniku.
REPEATS = {1: 21, 32: 7, 256: 4}


def worker(root, compile_c):
    """Polecenie to metoda, partia, liczba powtórzeń i pierwszy wiersz. Odpowiedź to czasy w ns."""
    sys.path[:0] = [str(root), str(root / "examples/decisions")]
    import numpy as np
    import bench
    try:
        from aim_lang.records.extensions import Artifact
    except ModuleNotFoundError:  # wersje do 25.0.1
        from aim_extensions import Artifact

    rows = bench.generate_dataset(256)
    methods = {ext[1:]: Artifact.open(root / "examples/decisions" / ("crate" + ext)).run
               for ext in (".onnx", ".safetensors")}
    methods["numpy"] = bench.numpy_exact_batch
    expected = bench.numpy_exact_batch(rows)
    library, folder = None, tempfile.TemporaryDirectory()
    if compile_c:
        library, _ = bench.compile_c_library(Path(folder.name))
    checked = dict(methods, **({"c": bench.make_c_ctypes_runner(library, 256)} if compile_c else {}))
    for name, run in checked.items():
        if not all(np.array_equal(a, b) for a, b in zip(run(rows), expected, strict=True)):
            raise SystemExit(f"Niezgodny wynik: {name}")
    print("ready", flush=True)
    for line in sys.stdin:
        name, batch, repeats, first = line.split()
        batch, first = int(batch), int(first)
        run = bench.make_c_ctypes_runner(library, batch) if name == "c" else methods[name]
        times = []
        for i in range(int(repeats)):
            # Każda runda bierze inne wiersze, ale obie wersje te same.
            data = rows[(np.arange(batch) + first + i * batch) % 256]
            start = time.perf_counter_ns()
            run(data)
            times.append(time.perf_counter_ns() - start)
        print(json.dumps(times), flush=True)
    if library is not None:
        bench.unload_c_library(library)
    folder.cleanup()


def measure(before, rounds):
    import statistics as st
    environment = {**os.environ, **{f"{name}_NUM_THREADS": "1" for name in ("OPENBLAS", "OMP", "MKL")}}
    sides = {}
    for side, root in (("before", before), ("after", HERE.parents[1])):
        sides[side] = subprocess.Popen(
            [sys.executable, "-B", __file__, "--worker", str(root), *(["--with-c"] if side == "after" else [])],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=environment, cwd=root)
    try:
        for p in sides.values():
            if p.stdout.readline() != "ready\n":
                raise RuntimeError("Proces pomiarowy nie wystartował.")

        def ask(side, name, batch, start):
            p = sides[side]
            print(name, batch, REPEATS[batch], start, file=p.stdin, flush=True)
            # Pierwsze wywołanie po przerwie rozgrzewa pamięć podręczną.
            return st.median(json.loads(p.stdout.readline())[1:]) / 1000

        report = []
        for batch in BATCHES:
            samples = {}
            for i in range(rounds):
                for name in ("onnx", "safetensors", "numpy"):
                    order = ("before", "after") if i % 2 else ("after", "before")
                    for side in order:
                        samples.setdefault((name, side), []).append(ask(side, name, batch, i * 37))
                samples.setdefault(("c", "after"), []).append(ask("after", "c", batch, i * 37))
            for name in ("onnx", "safetensors", "numpy", "c"):
                item = {"batch": batch, "method": name}
                for side in sides:
                    if values := samples.get((name, side)):
                        low, middle, high = st.quantiles(values, n=4)
                        item[side + "_us"] = dict(median=round(middle, 2), q1=round(low, 2), q3=round(high, 2))
                if name != "c":
                    pairs = [a / b for a, b in zip(samples[name, "before"], samples[name, "after"], strict=True)]
                    low, middle, high = st.quantiles(pairs, n=4)
                    item["ratio"] = dict(median=round(middle, 3), q1=round(low, 3), q3=round(high, 3))
                report.append(item)
        return report
    finally:
        for p in sides.values():
            p.stdin.close()
            p.wait(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, help="Katalog źródeł starszej wersji, na przykład 7.0")
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--with-c", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker, args.with_c)
    if args.before is None or args.rounds < 2:
        parser.error("Podaj --before i co najmniej 2 rundy.")
    report = measure(args.before.resolve(), args.rounds)
    size = {side: (root / "examples/decisions/crate.onnx").stat().st_size
            for side, root in (("before", args.before), ("after", HERE.parents[1]))}
    result = {"rounds": args.rounds, "onnx_bytes": size, "results": report}
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    for item in report:
        cells = [f"{item[side + '_us']['median']:>10.1f}" if side + "_us" in item else " " * 10
                 for side in ("before", "after")]
        ratio = item.get("ratio")
        print(f"B={item['batch']:<4}{item['method']:<12}", *cells,
              "  {median}x [{q1}, {q3}]".format(**ratio) if ratio else "")


if __name__ == "__main__":
    main()
