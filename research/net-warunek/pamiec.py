"""Szczyt pamięci i czas verify dla sieci z if, w dwóch wersjach AIM, każdy pomiar w osobnym procesie.

  python research/net-warunek/pamiec.py STARA NOWA [POWTÓRZENIA]
"""

from pathlib import Path
import json
import statistics
import subprocess
import sys

CASES = {"jeden duży if, waga 64 MiB w obu gałęziach": ("duzy", 4096, 1, 0),
         "40 warunków, wspólna waga 4 MiB": ("wiele", 1024, 40, 0),
         "120 warunków, wspólna waga 1 MiB": ("wiele", 512, 120, 0),
         "200 małych warunków": ("wiele", 16, 200, 0),
         "mały if, 20 000 własnych prób": ("wiele", 16, 1, 20000)}
WORKER = r"""
import json, sys, time
repo, kind, n, count, rows = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
sys.path.insert(0, repo)
from hashlib import sha256
import numpy as np
from safetensors.numpy import save
from aim_lang.net.build import build_net
from aim_lang.net.limits import Limits
from aim_lang.net.syntax import parse_net
from aim_lang.net.verify import compare

rng = np.random.default_rng(0)
arrays = {"w": rng.normal(0, 1 / n, (n, n)).astype(np.float32), "prog": np.zeros((1, 1), np.float32)}
raw = save(arrays)
lines, last = [], "x"
for i in range(count):
    other = f"tanh({last})" if kind == "wiele" else f"let n{i} = {last} @ w relu(n{i})"
    lines.append(f"let p{i} = reducemax({last}, axes=[1]) let y{i} = if p{i} > prog "
                 f"{{ let m{i} = {last} @ w relu(m{i}) }} else {{ {other} }}")
    last = f"y{i}"
source = (f'opset 17 ir 8 weights "w.safetensors" sha256 "{sha256(raw).hexdigest()}" weight w: [f32; {n}, {n}] '
          f"weight prog: [f32; 1, 1] net s(x: [f32; 1, {n}]) -> [f32; 1, {n}] {{ {' '.join(lines)} return {last} }}")
limits = Limits(1 << 30)
model = build_net(parse_net(source), {"w.safetensors": raw}, limits)
del raw, arrays

def peak():
    text = open("/proc/self/status").read()
    return int(text.split("VmHWM:")[1].split()[0]) / 1024, int(text.split("VmRSS:")[1].split()[0]) / 1024
cases = rng.normal(0, 1, (rows, 1, n)).astype(np.float32) if rows else None
open("/proc/self/clear_refs", "w").write("5")  # Szczyt liczymy od tego miejsca.
start = peak()[1]
begin = time.perf_counter()
exact = compare(model, model, cases)["exact"]
print(json.dumps([time.perf_counter() - begin, peak()[0] - start, exact]))
"""


def main():
    versions = dict(zip(("dawniej", "teraz"), (str(Path(p).resolve()) for p in sys.argv[1:3])))
    repeats = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    for title, args in CASES.items():
        found = {name: [] for name in versions}
        for _ in range(repeats):
            for name, repo in versions.items():
                found[name].append(json.loads(subprocess.run(
                    [sys.executable, "-c", WORKER, repo, *map(str, args)], cwd=repo, check=True,
                    capture_output=True, text=True).stdout))
        print(title)
        for name, values in found.items():
            times, sizes = [v[0] for v in values], [v[1] for v in values]
            print(f"  {name}: szczyt +{statistics.median(sizes):.0f} MiB ({min(sizes):.0f}–{max(sizes):.0f}), "
                  f"czas {statistics.median(times):.2f} s ({min(times):.2f}–{max(times):.2f}), "
                  f"zgodne: {all(v[2] for v in values)}")


if __name__ == "__main__":
    main()
