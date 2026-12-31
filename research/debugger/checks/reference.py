"""Porównaj debugger z implementacją wzorcową (transformers) i zmierz czas oraz pamięć.

Wymaga torch i transformers, których sam debugger nie potrzebuje.
    python research/debugger/checks/reference.py -o research/debugger/checks/reference.json
"""

import argparse
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from netdbg.model import REPO, REVISION, Model, fetch
from netdbg.runner import Runner
from netdbg.session import EXAMPLES, Session

SENTENCES = [*EXAMPLES, "Water boils at one hundred degrees", "Ala ma kota, a kot ma",
             " ".join(["A small robot walks through the garden and counts the red flowers."] * 9)]


def difference(a, b):
    return {"max": float(np.abs(a - b).max()), "equal_bits": float((a.view(np.int32) == b.view(np.int32)).mean()),
            "bit_identical": bool(np.array_equal(a, b)), "same_answers": bool((a.argmax(-1) == b.argmax(-1)).all())}


def memory(model, work):
    """Szczyt pamięci w osobnym procesie, bez torch. VmHWM, bo ru_maxrss dziedziczy szczyt procesu nadrzędnego."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from netdbg.model import Model;"
            "from netdbg.session import Session; s = Session(Model.load(sys.argv[2])); ids = s.m.encode('The capital of France is');"
            f"{work};print(next(int(x.split()[1]) // 1024 for x in open('/proc/self/status') if x.startswith('VmHWM')))")
    return int(subprocess.run([sys.executable, "-c", code, str(ROOT), str(model)], check=True, capture_output=True, text=True).stdout)


def timed(work, count=5):
    times = []
    for _ in range(count):
        start = time.perf_counter()
        work()
        times.append(1000 * (time.perf_counter() - start))
    return round(statistics.median(times), 1)


def main():
    import torch
    import transformers
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model")
    p.add_argument("-o", "--output", required=True)
    a = p.parse_args()
    folder = fetch(a.model)
    m = Model.load(folder)
    r = Runner(m)
    refs = {k: transformers.LlamaForCausalLM.from_pretrained(folder, dtype=torch.float32, attn_implementation=k).eval()
            for k in ("eager", "sdpa")}

    def reference(kind, ids):
        with torch.no_grad():
            return refs[kind](torch.tensor([ids])).logits[0].numpy()
    rows = []
    for text in SENTENCES:
        ids = m.encode(text)
        ours, eager = r.run(ids).logits, reference("eager", ids)
        rows.append({"tokens": len(ids), "text": text if len(ids) < 40 else text[:66] + "…", "debugger": difference(ours, eager),
                     "reference_itself_sdpa": difference(reference("sdpa", ids), eager)})
    s = Session(m)
    short, long = m.encode(SENTENCES[0]), m.encode(SENTENCES[-1])
    base = r.run(short)
    first = time.perf_counter()
    s.weights("L23.H4")
    first = round(1000 * (time.perf_counter() - first))
    time_ms = {
        f"przebieg, {len(short)} tokenów": timed(lambda: r.run(short)),
        f"przebieg, {len(long)} tokenów": timed(lambda: r.run(long)),
        "zmiana w L23, ciąg dalszy od L23": timed(lambda: r.run(short, ["L23.H4=off"], base=base)),
        "ślad odpowiedzi, pierwszy poziom": timed(lambda: s.trail(short)),
        "ślad, drugi poziom": timed(lambda: s.trail(short, path=[["L23.H4", 4]])),
        "sprawdzenie 14 części wyłączeniem": timed(lambda: s.verify(short, [{"edit": f"L{l}.H0=off"} for l in range(16, 30)]), 3),
        "pierwszy widok wag (z tabelami wspólnymi)": first,
        "kolejny widok wag głowicy": timed(lambda: (s.static._cache.pop(("view", s_piece), None), s.weights("L10.H1")), 3),
        "widok wag neuronu": timed(lambda: (s.static._cache.pop(("view", s_neuron), None), s.weights("L10.N17")), 3),
        "kod AIM głowicy: budowa i dwa porównania": timed(lambda: s.aim("L23.H4", short), 3)}
    result = {
        "model": REPO, "revision": REVISION, "logits": rows,
        "largest_difference": max(x["debugger"]["max"] for x in rows),
        "largest_difference_reference_itself": max(x["reference_itself_sdpa"]["max"] for x in rows),
        "bit_identical": all(x["debugger"]["bit_identical"] for x in rows),
        "same_answers": all(x["debugger"]["same_answers"] for x in rows), "time_ms_median": time_ms,
        "peak_memory_mb": {"wczytanie i jeden przebieg": memory(folder, "s.run(ids=ids)"),
                           "z widokiem wag i kodem AIM": memory(folder, "s.run(ids=ids); s.weights('L23.H4'); s.weights('L10.N17'); s.aim('L23.H4', ids)")},
        "machine": {"system": platform.system(), "cpu_threads": __import__("os").cpu_count(), "python": platform.python_version(),
                    "numpy": np.__version__, "torch": torch.__version__, "transformers": transformers.__version__}}
    Path(a.output).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    from netdbg.model import parse_piece
    s_piece, s_neuron = parse_piece("L10.H1"), parse_piece("L10.N17")
    main()
