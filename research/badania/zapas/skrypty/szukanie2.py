import json, os, resource, sys, threading, time
from pathlib import Path
sys.path.insert(0, "research/debugger")
from netdbg import backups, causes, synthetic
from netdbg.model import Model, fetch
from netdbg.session import Session

name, starts = sys.argv[1], sys.argv[2].split(",") if len(sys.argv) > 2 else []
began, why, last = time.time(), [], [0.0]
LIMIT, HOURS = 6_000_000_000, 3
def rss():
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
def watch():
    while not why:
        if rss() > LIMIT: why.append("memory")
        if time.time() - began > HOURS * 3600: why.append("time")
        time.sleep(0.5)
def progress(done, total, stage):
    if time.time() - last[0] > 60:
        last[0] = time.time(); print(f"{round(last[0] - began)} s  {stage}: {done}/{total}", flush=True)
if name == "trial":
    s = Session(synthetic.control(), None, [synthetic.SENTENCE]); args = s.map_input(["ryba kot"] , 0, 1, False, None)
else:
    folder = fetch(None); s = Session(causes.identify(Model.load(folder), folder), None, None); args = s.map_input([], 64, 31003, False, None)
threading.Thread(target=watch, daemon=True).start()
r = backups.Backups(s.causes).run(**args, measure=None, method="zero", pos=-1, starts=starts, progress=progress, stopped=lambda: bool(why))
Path(f"{name}.json").write_text(json.dumps(r, ensure_ascii=False), "utf-8")
print(json.dumps({k: r[k] for k in ("model", "revision", "kind", "source", "starts", "runs", "stopped", "seconds", "notes")}, ensure_ascii=False))
print("why", why, "peak_bytes", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
import hashlib, platform
import numpy as np
f = lambda x: "-" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)
print("sha256", hashlib.sha256(Path(f"{name}.json").read_bytes()).hexdigest(), "numpy", np.__version__, "python", platform.python_version(), "format", r["format"])
for n, x in enumerate(r["sets"], 1):
    print(f"\nSET {n}: {' + '.join(x['pieces'])} | {x['kind']} | {x['status']}")
    for half in ("found", "checked"):
        h = x.get(half)
        if h:
            print(" ", half, *(f"{k}={f(h.get(k))}" for k in ("together", "extra", "sure")))
            for y in h["members"]:
                print("    ", *(f"{k}={f(y.get(k))}" for k in ("piece", "alone", "need", "covered", "usual", "without", "error", "texts")))
row = lambda p: print("  ", *(f"{k}={f(p.get(k))}" for k in ("piece", "ahead", "share", "takes_over", "rise")))
for key in ("ahead", "rise"):
    print(f"\nTOP 20 by {key}")
    for p in sorted(r["parts"], key=lambda p: -(p[key] if p[key] is not None else -1e9))[:20]: row(p)
print("\nNAMED")
for p in r["parts"]:
    if p["piece"] in "L0.H5 L2.MLP L9.MLP L11.MLP L15.H6 L15.H7 L15.H8 L17.H0 L23.H0 L23.MLP L27.MLP L28.MLP L29.H2 L29.MLP".split(): row(p)
