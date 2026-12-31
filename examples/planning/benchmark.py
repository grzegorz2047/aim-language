"""Zmierz całe wywołania planistów i sprawdź każde rozstrzygnięcie metodą bitową."""

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
from random import Random
import sys
from time import perf_counter_ns

import numpy as np
import onnxruntime as rt
from safetensors import SafetensorError
from safetensors.numpy import load

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from examples.roadmap import balance
from aim_lang.planning.graph import (DEADLINE, EXACT, INFEASIBLE, LEARNED, LPT, NONE, OPTIMAL, PROPOSER,
                           REPAIR, SLOTS, UNKNOWN, build_plan, run_plan)
from aim_lang.core.profiling import peak_bytes


PATHS = ("none", "deadline", "lpt", "repair", "proposer", "dp")
GROUPS = ("uniform24", "short", "repeated", "dominant", "loose_bound", "deadlines", "invalid")


def pack(jobs, deadline=65535):
    return np.array([len(jobs), *jobs, *([0] * (24 - len(jobs))),
                     deadline % 256, deadline // 256], np.uint8)


def cases(count, seed, mixed):
    rng = Random(seed)
    for _ in range(count):
        yield "uniform24", pack([rng.randint(1, 255) for _ in range(24)])
    rng = Random(seed + 1)
    for i in range(mixed):
        yield "short", pack([rng.randint(1, 255) for _ in range(i % 9)])
        yield "repeated", pack(rng.choices([7, 21, 35, 63, 105], k=2 + i % 23))
        jobs = [255] + [rng.randint(1, 8) for _ in range(1 + i % 23)]
        rng.shuffle(jobs)
        yield "dominant", pack(jobs)
        k = rng.randint(1, 63)
        # Optimum 6k przekracza ograniczenie 5k. Termin bywa osiągalny albo niemożliwy.
        yield "loose_bound", pack([3 * k, 3 * k, 4 * k], (5 + i % 2) * k)
        jobs = [rng.randint(1, 255) for _ in range(1 + i % 24)]
        optimum = max(balance.loads(jobs, balance.exact(jobs)))
        yield "deadlines", pack(jobs, optimum - 1 + i % 3)
        broken = pack([20, 40])
        index, value = [(0, 25), (2, 0), (24, 1)][i % 3]
        broken[index] = value
        yield "invalid", broken


def python_bitset(raw):
    """Obsłuż taki sam rekord i termin jak w modelu. Wynik przydziału jest dokładny."""
    n, *payload = raw.tolist()
    times = payload[:24]
    if n > 24 or 0 in times[:n] or any(times[n:]):
        return np.zeros(5, np.int64), NONE, 1
    jobs = times[:n]
    deadline = payload[24] + 256 * payload[25]
    if deadline < balance.bound(jobs):
        return np.array([INFEASIBLE, 0, 0, 0, 0], np.int64), DEADLINE, 0
    mask = balance.exact(jobs)
    a, b = balance.loads(jobs, mask)
    if max(a, b) > deadline:
        return np.array([INFEASIBLE, 0, 0, 0, 0], np.int64), EXACT, 0
    return np.array([OPTIMAL, mask, a, b, max(a, b)], np.int64), EXACT, 0


def unpack(result):
    output, path, status = result
    return output.tolist(), int(path), int(status)


def check(name, frame, result, oracle):
    """Dopuszczamy symetryczne maski, ale każdy koszt sprawdzamy niezależnie."""
    out, path, status = result
    gold, route, error = oracle
    if status != error:
        raise ValueError(f"{name}: błędny status {status}, oczekiwano {error}.")
    if error or route == DEADLINE:
        valid = result == oracle
    elif out[0] == UNKNOWN:
        valid = name.startswith("fast_") and path == NONE and out == [0] * 5
    elif out[0] == INFEASIBLE:
        valid = not name.startswith("fast_") and result == oracle
    else:
        jobs = frame[1:1 + int(frame[0])].tolist()
        a, b = balance.loads(jobs, out[1])
        valid = (out == [OPTIMAL, out[1], a, b, max(a, b)] and gold[0] == OPTIMAL
                 and out[4] == gold[4] and path in (LPT, REPAIR, LEARNED, EXACT))
        if path != EXACT:
            valid &= out[4] == balance.bound(jobs)
        if name == "reference":
            valid &= result == oracle
        if name.startswith("fast_"):
            valid &= path != EXACT
    if not valid:
        raise ValueError(f"{name}: rekord {frame.tolist()}, wynik {result}, wzorzec {oracle}.")


def timed(fn):
    start = perf_counter_ns()
    result = fn()
    return result, round((perf_counter_ns() - start) / 1e6, 4)


def sample(fn, frames):
    for frame in frames[:8]:
        fn(frame)
    times = []
    for frame in frames:
        start = perf_counter_ns()
        fn(frame)
        times.append(perf_counter_ns() - start)
    median, p95 = np.percentile(times, [50, 95]) / 1000
    return {"p50_us": round(float(median), 3), "p95_us": round(float(p95), 3),
            "records_per_second": round(1e9 * len(frames) / sum(times), 1)}


def compile_pair(mode, proposal):
    options = rt.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    (safe, graph), build_ms = timed(lambda: build_plan(mode=mode, proposal=proposal))
    tensors, safe_ms = timed(lambda: load(safe))
    model, ort_ms = timed(lambda: rt.InferenceSession(graph, options,
                                                     providers=["CPUExecutionProvider"]))
    costs = {"build_pair_ms": build_ms, "bytes": {"onnx": len(graph), "safetensors": len(safe)},
             "load_ms": {"onnx": ort_ms, "safetensors": safe_ms},
             "dp_state_bytes": 0 if mode == "fast" else SLOTS * 8}
    return costs, {"safetensors": lambda frame: run_plan(tensors, frame),
                   "onnx": lambda frame: model.run(None, {"input": frame})}


def variants(proposal_path):
    yield "reference", "reference", None
    weights = {"lpt": None, "random": {PROPOSER: np.random.default_rng(42).integers(
        0, 256, (8, 24)).astype(np.float32)}}
    if proposal_path is not None:
        weights["trained"] = load(Path(proposal_path).read_bytes())
    for name, proposal in weights.items():
        for mode in ("fast", "exact"):
            yield mode + "_" + name, mode, proposal


def summary(counter):
    paths = {key: counter[key] for key in PATHS}
    count = sum(paths.values())
    confirmed = sum(paths[key] for key in ("lpt", "repair", "proposer"))
    return {"count": count, "optimal": counter["optimal"], "infeasible": counter["infeasible"],
            "unknown": counter["unknown"], "invalid": counter["invalid"],
            "confirmed": confirmed, "confirmed_rate": confirmed / count, "paths": paths}


def measure(*, count=10000, seed=501, timed_count=512, proposal=None):
    if count < 1 or timed_count < 1:
        raise ValueError("Podaj dodatnie --count i --timed.")
    mixed = min(count, 128)
    report = {
        "config": {"count": count, "seed": seed, "mixed_per_group": mixed,
                   "timed": min(timed_count, count), "warmup": min(timed_count, count, 8),
                   "random_weight_seed": 42, "proposal": str(proposal) if proposal else None},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "onnxruntime": rt.__version__, "platform": platform.platform(),
                        "cpu": platform.processor(), "threads_ort": 1},
        "methods": {},
    }
    methods = report["methods"]
    pairs = {}
    counts = {}
    for name, mode, params in variants(proposal):
        methods[name], pairs[name] = compile_pair(mode, params)
        counts[name] = {group: Counter() for group in GROUPS}

    frames = []
    lpt = repair = 0
    for group, raw in cases(count, seed, mixed):
        expected = unpack(python_bitset(raw))
        if group == "uniform24":
            if len(frames) < timed_count:
                frames.append(raw)
            jobs = raw[1:25].tolist()
            lower = balance.bound(jobs)
            initial = balance.greedy(jobs)
            direct = max(balance.loads(jobs, initial)) == lower
            lpt += int(direct)
            repair += int(direct or max(balance.loads(jobs, balance.improve(jobs, initial))) == lower)
        for name, pair in pairs.items():
            safe = unpack(pair["safetensors"](raw))
            onnx = unpack(pair["onnx"](raw))
            if safe != onnx:
                raise ValueError(f"{name}: rekord {raw.tolist()}, NumPy {safe}, ONNX {onnx}.")
            check(name, raw, safe, expected)
            output, path, status = safe
            stats = counts[name][group]
            stats[PATHS[path]] += 1
            stats["invalid" if status else ("unknown", "optimal", "infeasible")[output[0]]] += 1
    report["uniform_baseline"] = {"lpt": lpt, "lpt_repair": repair}
    report["python_bitset"] = sample(python_bitset, frames)
    for name, pair in pairs.items():
        groups = {g: summary(c) for g, c in counts[name].items()}
        methods[name]["groups"] = groups
        methods[name]["timing"] = {backend: sample(fn, frames) for backend, fn in pair.items()}
        resolved = groups["uniform24"]["confirmed"]
        if name.endswith("_lpt") and resolved != repair:
            raise ValueError("Niezgodność z niezależnym LPT z poprawką.")
        if name.startswith("exact_"):
            fast = methods[name.replace("exact_", "fast_")]["groups"]["uniform24"]["confirmed"]
            if resolved != fast:
                raise ValueError("Tryby fast i exact rozstrzygnęły różne liczby kolejek bez DP.")
    report["process_peak_bytes"] = peak_bytes()
    return report


def print_table(report):
    cfg = report["config"]
    print(f"Kolejki po 24 prace, n={cfg['count']}, ziarno {cfg['seed']}, pomiar n={cfg['timed']}")
    print("metoda | potwierdzone bez DP | DP | UNKNOWN | p50 µs | p95 µs | rekordy/s")
    for name, model in report["methods"].items():
        group = model["groups"]["uniform24"]
        for backend, t in model["timing"].items():
            print(f"{name} {backend} | {group['confirmed']} | {group['paths']['dp']} | "
                  f"{group['unknown']} | {t['p50_us']} | {t['p95_us']} | {t['records_per_second']}")
    t = report["python_bitset"]
    print(f"python_bitset | 0 | {cfg['count']} | 0 | {t['p50_us']} | {t['p95_us']} | "
          f"{t['records_per_second']}")
    print("Pozostałe grupy oraz koszty budowy i wczytania znajdziesz w raporcie --json.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=501)
    parser.add_argument("--timed", type=int, default=512)
    parser.add_argument("--proposal", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        result = measure(count=args.count, seed=args.seed, timed_count=args.timed,
                         proposal=args.proposal)
        if args.json:
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            print_table(result)
    except (OSError, ValueError, SafetensorError) as error:
        parser.exit(1, f"benchmark: {error}\n")
