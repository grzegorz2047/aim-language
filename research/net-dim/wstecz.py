"""Porównanie poleceń bez --dim w dwóch wersjach AIM: wyniki co do bajtu, czas i szczyt pamięci.

  python research/net-dim/wstecz.py STARA NOWA

Przykłady net z repozytorium budujemy, zamieniamy z powrotem i porównujemy z oryginałem w obu wersjach.
Pamięć i czas mierzymy na przemian w osobnych procesach.
"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import os
import statistics
import subprocess
import sys
import tempfile
import time

# ru_maxrss przechodzi z procesu, który uruchamia polecenie. VmHWM dotyczy tylko samego polecenia.
MEASURE = ("import runpy,sys; sys.argv=sys.argv[1:]\n"
           "try: runpy.run_path(sys.argv[0], run_name='__main__')\n"
           "finally: print(next(int(line.split()[1]) // 1024 for line in open('/proc/self/status')\n"
           "                    if line.startswith('VmHWM')), file=sys.stderr)")


def aim(repo, folder, *args):
    start = time.perf_counter()
    done = subprocess.run([sys.executable, "-c", MEASURE, str(repo / "aim.py"), *map(str, args)], cwd=folder,
                          capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(repo), "OPENBLAS_NUM_THREADS": "1"})
    *error, peak = done.stderr.splitlines()
    return (done.returncode, done.stdout, error), int(peak), time.perf_counter() - start


def example(repo, path):
    """Wszystkie komunikaty i skróty wszystkich plików po build, convert i verify jednego przykładu."""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        for item in path.parent.iterdir():
            if item.is_file():
                (folder / item.name).write_bytes(item.read_bytes())
        said = []
        built = path.with_suffix(".onnx").name
        for args in (["build", path.name], ["convert", built, "-o", "nowy.aim"],
                     ["convert", built, "-o", "drugi.aim", "--json"],
                     ["verify", "nowy.aim", "--against", built],
                     ["verify", path.name, "--against", built, "--json"],
                     ["verify", "nowy.aim", "--against", built, "--cases", "brak.json"],
                     ["inspect", "nowy.aim"], ["check", "nowy.aim"]):
            said.append(aim(repo, folder, *args)[0])
        files = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}
        return said, files


def big(folder):
    import numpy as np
    from onnx import TensorProto as T, helper, numpy_helper, save
    rng = np.random.default_rng(0)
    for name, width in (("maly", 64), ("duzy", 2048)):
        weights = [numpy_helper.from_array(rng.normal(size=(width, width)).astype(np.float32) / width ** .5, f"w{i}")
                   for i in range(4)]
        nodes, last = [], "x"
        for i in range(4):
            nodes += [helper.make_node("MatMul", [last, f"w{i}"], [f"h{i}"]),
                      helper.make_node("Tanh", [f"h{i}"], [f"t{i}" if i < 3 else "y"])]
            last = f"t{i}"
        graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", T.FLOAT, [1, width])],
                                  [helper.make_tensor_value_info("y", T.FLOAT, [1, width])], weights)
        save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8),
             folder / f"{name}.onnx")


def main():
    versions = [Path(p).resolve() for p in sys.argv[1:3]]
    paths = [p for p in sorted((versions[1] / "examples").rglob("*.aim"))
             if "opset" in (text := p.read_text(encoding="utf-8-sig", errors="replace")) and "net " in text
             and (versions[0] / p.relative_to(versions[1])).exists()]  # Nowsze przykłady nie mają z czym się porównać.
    with ThreadPoolExecutor(3) as pool:
        old, new = (list(pool.map(lambda p: example(repo, p), paths)) for repo in versions)
    different = [str(p) for p, a, b in zip(paths, old, new) if a != b]
    codes = [step[0] for said, _ in new for step in said]
    print(f"Przykłady: {len(paths)}, poleceń: {len(codes)}, kod 0: {codes.count(0)}, różnice: {different}")
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        big(folder)
        for name, limit, rounds in (("maly", "64MiB", 9), ("duzy", "256MiB", 3)):
            for command in (("convert", f"{name}.onnx", "-o", "siec.aim"),
                            ("verify", "siec.aim", "--against", f"{name}.onnx")):
                found = {repo: [] for repo in versions}
                for round_ in range(rounds):
                    for repo in versions if round_ % 2 else versions[::-1]:
                        if command[0] == "convert":
                            for path in folder.glob("siec*"):
                                path.unlink()
                        (code, *_), peak, spent = aim(repo, folder, *command, "--max-weights", limit)
                        assert code == 0, (command, _)
                        found[repo].append((peak, spent))
                print(f"{name} {command[0]}: " + "; ".join(
                    f"{label} {statistics.median(p for p, _ in found[r])} MiB ({min(p for p, _ in found[r])}–"
                    f"{max(p for p, _ in found[r])}), {statistics.median(t for _, t in found[r]):.2f} s "
                    f"({min(t for _, t in found[r]):.2f}–{max(t for _, t in found[r]):.2f})"
                    for label, r in zip(("przed", "po"), versions)))
    return bool(different)


if __name__ == "__main__":
    raise SystemExit(main())
