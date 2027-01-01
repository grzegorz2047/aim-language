"""Czas i szczyt pamięci całych poleceń convert i verify dla sieci z if i jednym wyjściem, w dwóch wersjach AIM.

  python research/net-warunek/koszt.py STARA NOWA [POWTÓRZENIA]

Wersje działają na przemian, każde polecenie w osobnym procesie. Działa na Linuksie.
"""

import os
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

CASES = {"mała sieć, 1 warunek": (16, 1), "200 małych warunków": (16, 200),
         "3 warunki, osobne wagi po 8 MiB w gałęziach, razem 48 MiB": (1448, 3)}


def network(n, count):
    """Każdy warunek wybiera między dwoma MatMul. W dużej sieci każdy ma własną wagę, w pozostałych jest wspólna."""
    rng = np.random.default_rng(0)
    own = count * 2 if n > 1000 else 1
    weights = {f"w{i}": rng.normal(0, 1 / n ** .5, (n, n)).astype(np.float32) for i in range(own)}
    weights["prog"] = np.float32(0)
    nodes, last = [], "x"
    for i in range(count):
        ends = []
        for side, kind in enumerate(("Relu", "Tanh")):
            out = f"g{i}_{side}"
            ends.append(helper.make_graph(
                [helper.make_node("MatMul", [last, f"w{(2 * i + side) % own}"], [f"m{i}_{side}"]),
                 helper.make_node(kind, [f"m{i}_{side}"], [out])], out, [],
                [helper.make_tensor_value_info(out, T.FLOAT, [1, n])]))
        nodes += [helper.make_node("ReduceMean", [last], [f"s{i}"], keepdims=0),
                  helper.make_node("Greater", [f"s{i}", "prog"], [f"t{i}"]),
                  helper.make_node("If", [f"t{i}"], [f"y{i}"], then_branch=ends[0], else_branch=ends[1])]
        last = f"y{i}"
    graph = helper.make_graph(nodes, "siec", [helper.make_tensor_value_info("x", T.FLOAT, [1, n])],
                              [helper.make_tensor_value_info(last, T.FLOAT, [1, n])],
                              [numpy_helper.from_array(np.asarray(v), k) for k, v in weights.items()])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def measure(repo, *args):
    """Sekundy i szczyt pamięci procesu w MiB."""
    begin = time.perf_counter()
    process = subprocess.Popen([sys.executable, str(repo / "aim.py"), *map(str, args)], cwd=repo, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
    _, status, usage = os.wait4(process.pid, 0)
    if status:
        raise SystemExit(f"Polecenie {args[0]} zakończyło się kodem {os.waitstatus_to_exitcode(status)}.")
    return time.perf_counter() - begin, usage.ru_maxrss / 1024


def main():
    versions = dict(zip(("dawniej", "teraz"), (Path(p).resolve() for p in sys.argv[1:3]), strict=True))
    repeats = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    for title, args in CASES.items():
        with TemporaryDirectory() as folder:
            model = Path(folder) / "siec.onnx"
            onnx.save(network(*args), model)
            found = {(command, name): [] for command in ("convert", "verify") for name in versions}
            for i in range(repeats):
                for name, repo in list(versions.items())[::-1 if i % 2 else 1]:
                    program = Path(folder) / f"{name}{i}.aim"
                    found["convert", name].append(measure(repo, "convert", model, "-o", program))
                    found["verify", name].append(measure(repo, "verify", program, "--against", model))
                    for path in Path(folder).glob(f"{name}{i}.*"):
                        path.unlink()
        print(title, flush=True)
        for (command, name), values in found.items():
            times, sizes = zip(*values)
            print(f"  {command}, {name}: {statistics.median(times):.2f} s ({min(times):.2f}–{max(times):.2f}), "
                  f"szczyt {statistics.median(sizes):.0f} MiB ({min(sizes):.0f}–{max(sizes):.0f})", flush=True)


if __name__ == "__main__":
    main()
