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
    folder = fetch(None); s = Session(causes.identify(Model.load(folder), folder), None, None); args = s.map_input([], 64, 31001, False, None)
threading.Thread(target=watch, daemon=True).start()
r = backups.Backups(s.causes).run(**args, measure=None, method="zero", pos=-1, starts=starts, progress=progress, stopped=lambda: bool(why))
Path(f"{name}.json").write_text(json.dumps(r, ensure_ascii=False), "utf-8")
print(json.dumps({k: r[k] for k in ("model", "revision", "kind", "source", "starts", "runs", "stopped", "seconds", "notes")}, ensure_ascii=False))
print("why", why, "peak_bytes", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
