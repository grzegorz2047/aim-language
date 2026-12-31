"""Sprawdź treść, pokrycie i koszt generowania na niezależnych rekordach."""

import argparse
import ctypes as ct
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from random import Random
import re
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnxruntime as ort

from aim_lang.frames.program import ort_session
from aim_lang.generation.program import PARAMS, assemble, decode_generation, execute
from aim_lang.generation.model import bigrams, quality, split
from aim_lang.core.profiling import peak_bytes


HERE = Path(__file__).resolve().parent
SEED = 7049
FLAGS = ["-std=c17", "-O3", "-march=native", "-Wall", "-Wextra", "-fPIC", "-shared",
         "-finput-charset=UTF-8", "-fexec-charset=UTF-8"]
SHORT = (("literal", "Nr "), ("copy", "job"), ("literal", ", "), ("copy", "minutes"), ("literal", " min."))
# Niezależny język odniesienia, nie korzysta z generatora AIM.
LANGUAGE = re.compile(
    r"(?:Potwierdzamy|Przyjęliśmy|Zaplanowano) zlecenie ([0-9]{6})\. "
    r"(?:Czas pracy|Druk potrwa|Planowany czas druku) ([0-9]+) min\. "
    r"(?:Zachowaj numer|Zapisz numer zlecenia|Zachowaj potwierdzenie)\."
)


def records(n):
    rng = Random(SEED)
    values = (0, 1, 9, 10, 59, 60, 61, 99, 100, 240, 241, 999, 1000, 9999, 10000, 65535)
    rows = []
    for i in range(n):
        job = list(f"{rng.randrange(1000000):06}".encode())
        if i % 10 == 9:
            job[(i // 10) % 6] = rng.choice((0, 10, 32, 46, 47, 58, 65, 255))
        minutes = values[(i // 2) % len(values)] if i % 2 == 0 else rng.randrange(65536)
        rows.append(job + [minutes % 256, minutes // 256, rng.randrange(256)])
    return np.array(rows, np.uint8)


def verify(rows, outputs, *, short=False, template_only=False):
    """Pełna kontrola każdego rekordu i obowiązkowych odmów, także bajtów po tekście."""
    out, length, status, path = outputs
    counts = dict(main=0, template=0, bad_input=0, budget=0, invalid_accepted=0)
    for i, record in enumerate(rows):
        job = bytes(record[:6])
        minutes = str(int(record[6]) + 256 * int(record[7]))
        size = len(f"Zaplanowano zlecenie 000000. Czas pracy {minutes} min. Zachowaj numer.".encode())
        if not job.isdigit():
            expected = 1, 0
            counts["bad_input"] += 1
        elif size <= out.shape[1] and not template_only:
            expected = 0, 1
            counts["main"] += 1
        elif short and len(f"Nr 000000, {minutes} min.".encode()) > out.shape[1]:
            expected = 2, 0
            counts["budget"] += 1
        else:
            expected = 0, 2
            counts["template"] += 1
        if expected != (status[i], path[i]) or not 0 <= length[i] <= out.shape[1] or out[i, length[i]:].any():
            raise ValueError(f"Wiersz {i}, błędny status, źródło lub długość.")
        text = bytes(out[i, :length[i]]).decode()
        if path[i] == 1:
            match = LANGUAGE.fullmatch(text)
            valid = match and match.groups() == (job.decode(), minutes)
        elif path[i] == 2:
            message = (f"Nr {job.decode()}, {minutes} min." if short else
                       f"Potwierdzamy zlecenie {job.decode()}. Czas pracy {minutes} min. Zachowaj numer.")
            valid = text == message
        else:
            valid = not text
        if not valid:
            raise ValueError(f"Wiersz {i}, niezgodność pól lub reguły.")
    return counts


def equivalent(expected, actual):
    if len(actual) != 4 or any(a.dtype != b.dtype or not np.array_equal(a, b)
                               for a, b in zip(expected, actual)):
        raise ValueError("Niezgodne wyniki wykonawców.")


def coverage(g, weights, rows):
    rng = np.random.default_rng(SEED)
    random = {k: rng.integers(-127, 128, v.shape, dtype=np.int64) for k, v in weights.items()}
    result = {}
    for key, grammar, params in [
            ("trained", g, weights),
            ("random", g, random),
            ("positive", g, {k: np.full_like(v, 127) for k, v in weights.items()}),
            ("negative", g, {k: np.full_like(v, -127) for k, v in weights.items()}),
            ("ties", g, {k: np.zeros_like(v) for k, v in weights.items()}),
            ("tight", replace(g, limit=64, template=SHORT), random),
            ("tiny", replace(g, limit=20, template=SHORT), weights),
    ]:
        safe, raw = assemble(grammar, params)
        program = decode_generation(safe)
        session = ort_session(raw)
        summary = {}
        for start in range(0, len(rows), 256):
            batch = rows[start:start+256]
            expected = execute(*program, batch)
            equivalent(expected, session.run(None, {"input": batch}))
            checked = verify(batch, expected, short=grammar.template == SHORT)
            for k, v in checked.items():
                summary[k] = summary.get(k, 0) + v
        result[key] = summary
    return result


def timed(call, *args):
    start = perf_counter_ns()
    result = call(*args)
    return result, (perf_counter_ns() - start) / 1000


def c_methods(dest, g, weights, train, batch):
    """C ma rozmiary skompilowane dla ABI notice, sprawdź układ przed wejściem."""
    packed = np.concatenate([weights[k].ravel() for k in PARAMS]).astype(np.int32)
    if packed.size != 334 or batch.shape[1] != 9 or g.limit != 128 or g.tables()[0].tolist() != [
            [1, 2, 3], [4, 5, 6], [7, 8, 9]]:
        raise ValueError("Implementacja C jest przygotowana dla notice.aim.")
    lib_path = (dest / ("notice.dll" if os.name == "nt" else "notice.so")).resolve()
    _, compile_us = timed(subprocess.check_call, ["gcc", *FLAGS, str(HERE / "notice.c"), "-o", str(lib_path)])
    lib, load_us = timed(ct.CDLL, str(lib_path))
    lib.notice.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_int] + [ct.c_void_p] * 4
    lib.notice.restype = lib.precompute.restype = None
    lib.precompute.argtypes = [ct.c_void_p, ct.c_void_p]
    table = np.empty((4, 256, 3), np.uint8)
    _, setup = timed(lib.precompute, packed.ctypes.data, table.ctypes.data)
    # Dla porównania zachłanny bigram z kontekstem czasowym. Tylko cztery możliwe wyniki.
    counts = bigrams(g, train, True)
    triples = np.zeros((4, 3), np.uint8)
    for topic in range(4):
        prev = 0
        for i, group in enumerate(g.tables()[0]):
            prev = int(group[np.argmax(counts[topic, i, prev, group])])
            triples[topic, i] = prev
    n = len(batch)
    buffers = [np.empty((n, 128), np.uint8), *(np.empty(n, np.int64) for _ in range(3))]

    def native(mode):
        lookup = triples if mode == 2 else table
        args = [batch.ctypes.data_as(ct.c_void_p), n, packed.ctypes.data_as(ct.c_void_p),
                lookup.ctypes.data_as(ct.c_void_p), mode, *(b.ctypes.data for b in buffers)]

        def invoke():
            lib.notice(*args)
            return buffers

        return invoke

    return {name: native(k) for k, name in enumerate(("c_net", "c_lut", "c_bigram", "c_template"))}, {
        "gcc": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
        "flags": FLAGS, "compile_us": compile_us, "load_us": load_us, "cache_us": setup,
        "cache_bytes": table.nbytes, "bigram_bytes": triples.nbytes}


def speed(dest, rows, train, rounds):
    safe = (HERE / "notice.safetensors").read_bytes()
    model = (HERE / "notice.onnx").read_bytes()
    (g, weights), safe_us = timed(decode_generation, safe)
    session, onnx_us = timed(ort_session, model)
    width = min(len(rows), 100)
    batch = np.empty((width, 9), np.uint8)
    methods, setup = c_methods(dest, g, weights, train, batch)
    ports = (np.empty((width, 128), np.uint8), *(np.empty(width, np.int64) for _ in range(3)))
    binding = session.io_binding()
    binding.bind_cpu_input("input", batch)
    for k, v in zip(("output", "length", "status", "path"), ports):
        binding.bind_output(k, "cpu", 0, v.dtype.type, v.shape, v.ctypes.data)

    def ort_run():
        session.run_with_iobinding(binding)
        return ports

    methods.update(onnx=ort_run, safe=lambda: execute(g, weights, batch))
    lengths = []
    for i in range(0, len(rows), width):
        batch[:] = rows[i:i+width]
        expected = execute(g, weights, batch)
        lengths.extend(expected[1][expected[2] == 0].tolist())
        for name, run in methods.items():
            output = run()
            if name in ("c_bigram", "c_template"):
                verify(batch, output, template_only=name == "c_template")
            else:
                equivalent(expected, output)

    order, rng = list(methods), Random(SEED)
    elapsed = {key: [] for key in methods}
    for _ in range(rounds):
        for start in range(0, len(rows), width):
            batch[:] = rows[start:start+width]
            rng.shuffle(order)
            for name in order:
                _, duration = timed(methods[name])
                elapsed[name].append(duration)
    times = {key: {"p50_us": median(v), "p95_us": float(np.percentile(v, 95)),
                   "calls": len(v), "mean_us_per_record": sum(v) / (len(v)*width)}
             for key, v in elapsed.items()}
    return {"safe_decode_us": safe_us, "onnx_session_us": onnx_us, "safe_bytes": len(safe),
            "onnx_bytes": len(model), "batch": width, "rounds": rounds, "methods": times,
            "mean_length": sum(lengths) / len(lengths), "c": setup}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists() or not 100 <= args.count <= 10000 or args.count % 100 or args.rounds < 1:
        parser.error("Wybierz nowy folder, dodatnią liczbę rund oraz 100…10000 rekordów co 100.")
    args.output.mkdir(parents=True)
    rows = records(args.count)
    g, weights = decode_generation((HERE / "notice.safetensors").read_bytes())
    train, valid = split(g, HERE / "data/train.jsonl", HERE / "data/valid.jsonl")
    report = {"seed": SEED, "records": len(rows), "sha256": sha256(rows).hexdigest(),
              "python": platform.python_version(), "os": platform.platform(),
              "numpy": np.__version__, "ort": ort.__version__, "threads": 1,
              "quality": quality(g, weights, train, valid),
              "speed": speed(args.output, rows, train, args.rounds),
              "coverage": coverage(g, weights, rows), "peak_process_bytes": peak_bytes()}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (args.output / "results.json").write_text(text + "\n", "utf-8")
    print(text)


if __name__ == "__main__":
    main()
