"""Benchmark skrzyni examples/decisions/crate.aim (AIM 6, etap 5.9) vs C (-O3 -march=native) i Python."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns
from typing import Any, Callable

THREAD_ENV_KEYS = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

if __name__ == "__main__":
    for _key in THREAD_ENV_KEYS:
        os.environ[_key] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnx
import onnxruntime as ort
import safetensors

from aim_lang.records import source as records
from aim_lang.records import decisions
from aim_lang.frames import program
from aim_lang.core.profiling import peak_bytes


HERE = Path(__file__).resolve().parent
CRATE_AIM = HERE / "crate.aim"
REFERENCE_C = HERE / "reference.c"
RECORD_BYTES = 28
DEFAULT_SEED = 202606
DEFAULT_RECORDS = 1024
DEFAULT_BATCHES = (1, 32, 256, 1024)


def _timed_ms(fn: Callable[[], Any]) -> tuple[Any, float]:
    start = perf_counter_ns()
    result = fn()
    return result, round((perf_counter_ns() - start) / 1e6, 4)


def generate_dataset(count: int = DEFAULT_RECORDS, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Wygeneruj nowy deterministyczny zbiór skrzyń (ogólne, z brakującymi pozycjami, krawędzie/remisy)."""
    rng = random.Random(seed)
    rows = np.zeros((count, RECORD_BYTES), dtype=np.uint8)

    fixed_edges = [
        # pusta skrzynia z min=0 (OPTIMAL mask=0, pts=0)
        (0, 0, 0, [0] * 8, [0] * 8, [0] * 8),
        # pusta skrzynia z min=1 (INFEASIBLE)
        (10, 10, 1, [0] * 8, [0] * 8, [0] * 8),
        # nieobecny przedmiot (mass=0) ma wysokie punkty — nie wolno go wybrać!
        (5, 5, 0, [0, 3, 2, 0, 0, 0, 0, 0], [0, 2, 2, 0, 0, 0, 0, 0], [255, 10, 10, 255, 0, 0, 0, 0]),
        # remis dwóch pojedynczych przedmiotów -> mniejsza maska (bit 0 = 1)
        (5, 5, 0, [5, 5, 0, 0, 0, 0, 0, 0], [5, 5, 0, 0, 0, 0, 0, 0], [42, 42, 0, 0, 0, 0, 0, 0]),
        # maksymalna suma punktów 8*255 = 2040 (OPTIMAL mask=255)
        (255, 255, 2040, [30] * 8, [30] * 8, [255] * 8),
        # minimum 2041 > 8*255 (INFEASIBLE)
        (255, 255, 2041, [30] * 8, [30] * 8, [255] * 8),
        # przykład z planu 6.0 (OPTIMAL mask=6, pts=8)
        (4, 3, 0, [4, 2, 2, 0, 0, 0, 0, 0], [3, 2, 1, 0, 0, 0, 0, 0], [7, 4, 4, 0, 0, 0, 0, 0]),
        # 0 kg i 0 litrów z nieobecnym i darmowym przedmiotem (mass=0 nieobecny -> mask=0)
        (0, 0, 0, [0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0], [100, 10, 0, 0, 0, 0, 0, 0]),
    ]

    for idx in range(count):
        if idx < len(fixed_edges):
            kg, litres, minimum, mass, size, points = fixed_edges[idx]
        else:
            kind = rng.random()
            if kind < 0.65:
                # Ogólna pełna skrzynia 8 przedmiotów
                mass = [rng.randint(1, 64) for _ in range(8)]
                size = [rng.randint(1, 64) for _ in range(8)]
                points = [rng.randint(1, 255) for _ in range(8)]
                kg = rng.randint(10, 220)
                litres = rng.randint(10, 220)
                minimum = rng.randint(0, 450) if rng.random() < 0.65 else rng.randint(451, 1100)
            elif kind < 0.85:
                # Rzadka skrzynia z 1..5 brakującymi pozycjami (mass=0, możliwe niezerowe size/points)
                present_count = rng.randint(3, 7)
                absent = set(rng.sample(range(8), 8 - present_count))
                mass = [0 if i in absent else rng.randint(1, 70) for i in range(8)]
                size = [rng.randint(0, 40) if i in absent else rng.randint(1, 70) for i in range(8)]
                points = [rng.randint(0, 255) if i in absent else rng.randint(1, 255) for i in range(8)]
                kg = rng.randint(5, 200)
                litres = rng.randint(5, 200)
                minimum = rng.randint(0, 350)
            else:
                # Skrzynie z remisami i wąskimi ograniczeniami
                base_m = rng.randint(5, 35)
                base_s = rng.randint(5, 35)
                base_p = rng.randint(10, 120)
                mass = [base_m + rng.randint(0, 4) for _ in range(8)]
                size = [base_s + rng.randint(0, 4) for _ in range(8)]
                points = [base_p if rng.random() < 0.6 else base_p + rng.randint(1, 5) for _ in range(8)]
                kg = rng.randint(base_m, base_m * 5)
                litres = rng.randint(base_s, base_s * 5)
                minimum = rng.randint(0, base_p * 5)

        rows[idx, 0] = kg
        rows[idx, 1] = litres
        rows[idx, 2] = minimum & 0xFF
        rows[idx, 3] = (minimum >> 8) & 0xFF
        rows[idx, 4:12] = mass
        rows[idx, 12:20] = size
        rows[idx, 20:28] = points
    return rows


def python_exact_batch(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Silne czyste odniesienie w Pythonie: przegląd podzbiorów wyłącznie obecnych pozycji."""
    n = len(rows)
    out = np.empty((n, 3), dtype=np.int64)
    status = np.zeros(n, dtype=np.int64)
    raw = rows.tobytes()
    for r in range(n):
        base = r * 28
        kg = raw[base]
        litres = raw[base + 1]
        minimum = raw[base + 2] | (raw[base + 3] << 8)
        items = []
        for i in range(8):
            m = raw[base + 4 + i]
            if m:
                items.append((m, raw[base + 12 + i], raw[base + 20 + i], 1 << i))
        k = len(items)
        found = False
        best_mask = 0
        best_pts = 0
        # Iteracyjny przegląd 2^k podzbiorów
        for sub in range(1 << k):
            ms = ss = ps = mask = 0
            tmp = sub
            idx = 0
            while tmp:
                if tmp & 1:
                    m, s, p, b = items[idx]
                    ms += m
                    ss += s
                    ps += p
                    mask |= b
                tmp >>= 1
                idx += 1
            if ms <= kg and ss <= litres and ps >= minimum:
                if not found or ps > best_pts or (ps == best_pts and mask < best_mask):
                    found = True
                    best_mask = mask
                    best_pts = ps
        if found:
            out[r, 0] = 2
            out[r, 1] = best_mask
            out[r, 2] = best_pts
        else:
            out[r, 0] = 3
            out[r, 1] = 0
            out[r, 2] = 0
    return out, status


_MASK_BITS = ((np.arange(256, dtype=np.uint8)[:, None] >> np.arange(8, dtype=np.uint8)) & 1).astype(np.int64)
_MASK_IDS = np.arange(256, dtype=np.int64)


def numpy_exact_batch(rows: np.ndarray, chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Wektorowe NumPy dla wszystkich 256 masek (w paczkach po maks. 256 wierszy)."""
    n = len(rows)
    out = np.empty((n, 3), dtype=np.int64)
    status = np.zeros(n, dtype=np.int64)
    for start in range(0, n, chunk):
        part = rows[start:start + chunk]
        m = len(part)
        kg = part[:, 0].astype(np.int64)[:, None]
        litres = part[:, 1].astype(np.int64)[:, None]
        minimum = (part[:, 2].astype(np.int64) | (part[:, 3].astype(np.int64) << 8))[:, None]
        mass = part[:, 4:12].astype(np.int64)
        size = part[:, 12:20].astype(np.int64)
        points = part[:, 20:28].astype(np.int64)

        absent = (mass == 0).astype(np.int64)
        bad_present = (absent @ _MASK_BITS.T) != 0
        mass_sum = mass @ _MASK_BITS.T
        size_sum = size @ _MASK_BITS.T
        pts_sum = points @ _MASK_BITS.T

        valid = (~bad_present) & (mass_sum <= kg) & (size_sum <= litres) & (pts_sum >= minimum)
        keys = np.where(valid, pts_sum * 256 - _MASK_IDS[None, :], -(1 << 60))
        best = keys.argmax(axis=1)
        idx = np.arange(m)
        ok = valid.any(axis=1)
        dest = out[start:start + m]
        dest[:, 0] = np.where(ok, 2, 3)
        dest[:, 1] = np.where(ok, best, 0)
        dest[:, 2] = np.where(ok, pts_sum[idx, best], 0)
    return out, status


def make_aim_safe_runner(safe_bytes: bytes) -> tuple[Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], int]:
    """Wykonawca SafeTensors z automatycznym podziałem na paczki <= max_batch."""
    meta = program.metadata(safe_bytes, ".safetensors")
    max_batch = int(json.loads(meta["aim.decide"])["max_batch"])
    inner = decisions.prepare_decision(safe_bytes)

    def run(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(rows)
        if n <= max_batch:
            return inner(rows)
        out = np.empty((n, 3), dtype=np.int64)
        status = np.empty(n, dtype=np.int64)
        for start in range(0, n, max_batch):
            end = min(n, start + max_batch)
            o, s = inner(rows[start:end])
            out[start:end] = o
            status[start:end] = s
        return out, status

    return run, max_batch


def compile_c_library(work_dir: Path) -> tuple[ctypes.CDLL, dict[str, Any]]:
    """Skompiluj reference.c z flagami -O3 -march=native -std=c11."""
    cc = shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        raise RuntimeError("Nie znaleziono kompilatora gcc ani clang w PATH.")
    ext = ".dll" if sys.platform == "win32" else ".so"
    lib_path = work_dir / f"crate_ref{ext}"
    flags = ["-O3", "-march=native", "-std=c11", "-shared"]
    if sys.platform != "win32":
        flags.append("-fPIC")
    cmd = [cc, *flags, str(REFERENCE_C), "-o", str(lib_path)]
    _, compile_ms = _timed_ms(lambda: subprocess.run(cmd, check=True, capture_output=True, text=True))
    version_line = subprocess.run([cc, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]

    lib = ctypes.CDLL(str(lib_path))
    lib.solve_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.solve_batch.restype = None
    lib.solve_schedule_timed.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.solve_schedule_timed.restype = None

    info = {
        "compiler": Path(cc).name,
        "version": version_line,
        "flags": flags,
        "compile_ms": compile_ms,
        "binary_bytes": lib_path.stat().st_size,
    }
    return lib, info


def unload_c_library(lib: ctypes.CDLL) -> None:
    """Zwolnij uchwyt biblioteki DLL na Windows przed usunięciem katalogu tymczasowego."""
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.FreeLibrary.argtypes = [ctypes.c_void_p]
        kernel32.FreeLibrary.restype = ctypes.c_int
        kernel32.FreeLibrary(ctypes.c_void_p(lib._handle))


def make_c_ctypes_runner(lib: ctypes.CDLL, batch: int) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    out = np.empty((batch, 3), dtype=np.int64)
    status = np.empty(batch, dtype=np.int64)
    out_ptr = out.ctypes.data
    status_ptr = status.ctypes.data
    solve = lib.solve_batch

    def run(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        solve(rows.ctypes.data, batch, out_ptr, status_ptr)
        return out, status

    return run


def make_c_internal_timer(
    lib: ctypes.CDLL,
    dataset: np.ndarray,
    batch: int,
) -> Callable[[np.ndarray, int], list[float]]:
    out = np.empty((batch, 3), dtype=np.int64)
    status = np.empty(batch, dtype=np.int64)
    out_ptr = out.ctypes.data
    status_ptr = status.ctypes.data
    ds_ptr = dataset.ctypes.data
    total_rows = len(dataset)
    timed = lib.solve_schedule_timed

    def measure(chunk_indices: np.ndarray, inner_repeats: int) -> list[float]:
        idx = np.ascontiguousarray(chunk_indices, dtype=np.int64)
        buf = np.empty(len(idx), dtype=np.float64)
        timed(ds_ptr, total_rows, batch, idx.ctypes.data, len(idx), inner_repeats, out_ptr, status_ptr, buf.ctypes.data)
        _ = (dataset, idx, out, status)
        return [round(float(v), 4) for v in buf]

    return measure


def verify_all(
    dataset: np.ndarray,
    *,
    aim_safe_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    onnx_sess: ort.InferenceSession,
    c_lib: ctypes.CDLL,
) -> dict[str, Any]:
    """Sprawdź identyczność wszystkich 5 metod na całym zbiorze przed pomiarem."""
    ref_out, ref_st = python_exact_batch(dataset)
    np_out, np_st = numpy_exact_batch(dataset)
    st_out, st_st = aim_safe_fn(dataset)
    ox_out, ox_st = onnx_sess.run(["output", "status"], {"input": dataset})
    c_out = np.empty_like(ref_out)
    c_st = np.empty_like(ref_st)
    c_lib.solve_batch(dataset.ctypes.data, len(dataset), c_out.ctypes.data, c_st.ctypes.data)

    for name, o, s in (
        ("numpy_exact", np_out, np_st),
        ("aim_safetensors", st_out, st_st),
        ("aim_onnx", ox_out, ox_st),
        ("c_reference", c_out, c_st),
    ):
        if not np.array_equal(o, ref_out) or not np.array_equal(s, ref_st):
            diff = int(np.flatnonzero((o != ref_out).any(axis=1) | (s != ref_st))[0])
            raise ValueError(
                f"Rozbieżność {name} na rekordzie {diff}: got={o[diff].tolist()} st={s[diff]}, "
                f"want={ref_out[diff].tolist()} st={ref_st[diff]}."
            )

    if np.any(ref_st != 0):
        raise ValueError("Oczekiwano status=0 dla wszystkich poprawnych rekordów skrzyni.")
    optimal = int((ref_out[:, 0] == 2).sum())
    infeasible = int((ref_out[:, 0] == 3).sum())
    return {
        "verified_records": len(dataset),
        "mismatches": 0,
        "verdicts": {"OPTIMAL": optimal, "INFEASIBLE": infeasible},
    }


def run_benchmark(
    *,
    records: int = DEFAULT_RECORDS,
    batches: list[int] | None = None,
    series: int = 5,
    calls: int = 24,
    warmup: int = 4,
    seed: int = DEFAULT_SEED,
    output_path: Path | None = None,
) -> dict[str, Any]:
    if records < 1 or series < 1 or calls < 1 or warmup < 0:
        raise ValueError("Wymagane: records/series/calls >= 1, warmup >= 0.")
    batch_list = list(batches or DEFAULT_BATCHES)
    if any(b < 1 or b > records for b in batch_list):
        raise ValueError(f"Wszystkie rozmiary --batches muszą należeć do 1…{records}.")

    source = CRATE_AIM.read_text(encoding="utf-8")
    (safe_bytes, onnx_bytes), compile_ms = _timed_ms(
        lambda: records.compile_record(source, HERE)
    )
    (aim_safe_fn, max_batch), safe_load_ms = _timed_ms(lambda: make_aim_safe_runner(safe_bytes))
    onnx_sess, onnx_load_ms = _timed_ms(lambda: program.ort_session(onnx_bytes))
    dataset = np.ascontiguousarray(generate_dataset(records, seed), dtype=np.uint8)

    with tempfile.TemporaryDirectory(prefix="aim-bench6-") as tmp:
        c_lib, c_info = compile_c_library(Path(tmp))
        try:
            correctness = verify_all(
                dataset,
                aim_safe_fn=aim_safe_fn,
                onnx_sess=onnx_sess,
                c_lib=c_lib,
            )

            batch_reports = []
            for b_idx, batch in enumerate(batch_list):
                # Stałe pod-partie dla powtarzalności (pełna rotacja po zbiorze jeśli records > batch).
                chunks = [
                    np.ascontiguousarray(dataset[i:i + batch], dtype=np.uint8)
                    for i in range(0, (records // batch) * batch, batch)
                ]
                c_ctypes_fn = make_c_ctypes_runner(c_lib, batch)
                c_internal = make_c_internal_timer(c_lib, dataset, batch)
                methods: dict[str, Callable[[np.ndarray], Any]] = {
                    "aim_onnx": lambda arr: onnx_sess.run(["output", "status"], {"input": arr}),
                    "aim_safetensors": aim_safe_fn,
                    "numpy_exact": numpy_exact_batch,
                    "python_exact": python_exact_batch,
                    "c_ctypes": c_ctypes_fn,
                }
                all_names = [*methods.keys(), "c_native_internal"]

                # Dobierz liczbę wywołań w serii i powtórzeń wewnętrznych dla bardzo szybkiego jądra C.
                calls_per_method: dict[str, int] = {}
                c_inner_repeats = 1
                probe_idx = np.array([0], dtype=np.int64)
                for name in all_names:
                    sample = chunks[0]
                    if name == "c_native_internal":
                        dt_s = c_internal(probe_idx, 1)[0] / 1e6
                        if dt_s < 50e-6:
                            c_inner_repeats = max(1, min(512, int(200e-6 / max(dt_s, 1e-7))))
                        calls_per_method[name] = calls
                    else:
                        t0 = perf_counter_ns()
                        methods[name](sample)
                        dt_s = (perf_counter_ns() - t0) / 1e9
                        calls_per_method[name] = max(1, min(calls, int(0.8 / max(dt_s, 1e-9))))

                # Rozgrzewka (wspólny harmonogram indeksów)
                for i in range(warmup):
                    ci = i % len(chunks)
                    sample = chunks[ci]
                    for name, fn in methods.items():
                        if calls_per_method[name] > 1 or i == 0:
                            fn(sample)
                    c_internal(np.array([ci], dtype=np.int64), c_inner_repeats)

                raw_by_method: dict[str, list[list[float]]] = {n: [] for n in all_names}
                series_medians: dict[str, list[float]] = {n: [] for n in all_names}
                method_orders: list[list[str]] = []
                series_seeds: list[int] = []
                series_schedules: list[list[int]] = []

                for s in range(series):
                    s_seed = seed + 1009 * (s + 1) + b_idx * 37
                    series_seeds.append(s_seed)
                    # Ten sam harmonogram partii dla każdej metody w serii (prefiks dla wolniejszych metod).
                    schedule = [(s * calls + i) % len(chunks) for i in range(calls)]
                    series_schedules.append(schedule)
                    order = list(all_names)
                    random.Random(s_seed).shuffle(order)
                    method_orders.append(order)
                    for name in order:
                        count = calls_per_method[name]
                        chosen = schedule[:count]
                        if name == "c_native_internal":
                            samples = c_internal(np.array(chosen, dtype=np.int64), c_inner_repeats)
                        else:
                            fn = methods[name]
                            samples = []
                            for ci in chosen:
                                sample = chunks[ci]
                                t0 = perf_counter_ns()
                                fn(sample)
                                samples.append(round((perf_counter_ns() - t0) / 1000.0, 4))
                        raw_by_method[name].append(samples)
                        series_medians[name].append(round(float(statistics.median(samples)), 4))

                method_stats: dict[str, Any] = {}
                for name in all_names:
                    all_samples = [v for chunk in raw_by_method[name] for v in chunk]
                    p50 = round(float(statistics.median(series_medians[name])), 4)
                    p50_all = round(float(np.percentile(all_samples, 50)), 4)
                    p95 = round(float(np.percentile(all_samples, 95)), 4)
                    entry: dict[str, Any] = {
                        "p50_us": p50,
                        "p50_all_samples_us": p50_all,
                        "p95_us": p95,
                        "us_per_record": round(p50 / batch, 6),
                        "records_per_sec": round(batch * 1e6 / p50, 2) if p50 else None,
                        "calls_per_series": calls_per_method[name],
                        "sample_count": len(all_samples),
                        "series_medians_us": series_medians[name],
                        "raw_samples_us": raw_by_method[name],
                    }
                    if name == "c_native_internal":
                        entry["inner_repeats"] = c_inner_repeats
                        entry["zero_samples"] = sum(1 for v in all_samples if v == 0.0)
                    method_stats[name] = entry
                paired_ctypes_diff = [
                    round(a - b, 4)
                    for a, b in zip(series_medians["c_ctypes"], series_medians["c_native_internal"])
                ]
                fastest = min(all_names, key=lambda n: method_stats[n]["p50_us"])
                batch_reports.append(
                    {
                        "batch": batch,
                        "chunk_count": len(chunks),
                        "series_seeds": series_seeds,
                        "series_schedule_lengths": [len(s) for s in series_schedules],
                        "method_order": method_orders,
                        "fastest_method": fastest,
                        "paired_ctypes_minus_native_us": {
                            "by_series": paired_ctypes_diff,
                            "median_us": round(float(statistics.median(paired_ctypes_diff)), 4),
                        },
                        "methods": method_stats,
                    }
                )
        finally:
            unload_c_library(c_lib)

    blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
    report = {
        "schema_version": 1,
        "task": "AIM 6 stage 5.9 — examples/decisions/crate.aim",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "safetensors": safetensors.__version__,
            "blas": blas.get("name"),
            "blas_version": blas.get("version"),
            "platform": platform.platform(),
            "cpu": platform.processor() or platform.machine(),
            "threads": 1,
            "seed": seed,
            "records": records,
            "series": series,
            "batches": batch_list,
        },
        "compiler_c": c_info,
        "sizes_bytes": {
            "safetensors": len(safe_bytes),
            "onnx": len(onnx_bytes),
            "safe_max_batch": max_batch,
        },
        "setup_ms": {
            "compile_record": compile_ms,
            "load_safetensors": safe_load_ms,
            "load_onnx": onnx_load_ms,
            "compile_c": c_info["compile_ms"],
        },
        "peak_process_bytes": peak_bytes(),
        "correctness": correctness,
        "batches": batch_reports,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def format_summary(report: dict[str, Any]) -> str:
    env = report["environment"]
    cc = report["compiler_c"]
    lines = [
        f"AIM 6 crate.aim benchmark | CPU: {env['cpu']} | Python {env['python']} | "
        f"NumPy {env['numpy']} | ORT {env['onnxruntime']} | C: {cc['version']} {' '.join(cc['flags'])}",
        f"Rekordy: {env['records']} (OPTIMAL={report['correctness']['verdicts']['OPTIMAL']}, "
        f"INFEASIBLE={report['correctness']['verdicts']['INFEASIBLE']}, różnice=0) | "
        f"Serie: {env['series']} | RAM: {report['peak_process_bytes']:,} B",
        f"Rozmiary: safe={report['sizes_bytes']['safetensors']} B (max_batch={report['sizes_bytes']['safe_max_batch']}), "
        f"onnx={report['sizes_bytes']['onnx']} B, c_bin={cc['binary_bytes']} B",
        "Przygotowanie [ms]: " + ", ".join(f"{k}={v:.2f}" for k, v in report["setup_ms"].items()),
    ]
    for row in report["batches"]:
        lines.append(f"\nB={row['batch']} (najszybsza: {row['fastest_method']})")
        for name, st in row["methods"].items():
            lines.append(
                f"  {name:20s} p50={st['p50_us']:10.2f} µs  p95={st['p95_us']:10.2f} µs  "
                f"{st['records_per_sec'] or 'n/d'!s:>12} rec/s"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, default=DEFAULT_RECORDS)
    parser.add_argument("--batches", nargs="+", type=int, default=None)
    parser.add_argument("--series", type=int, default=5)
    parser.add_argument("--calls", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    records = 64 if args.quick and args.records == DEFAULT_RECORDS else args.records
    batches = args.batches if args.batches is not None else ([1, 32] if args.quick else list(DEFAULT_BATCHES))
    series = 3 if args.quick and args.series == 5 else args.series
    calls = 4 if args.quick and args.calls == 24 else args.calls
    warmup = 2 if args.quick and args.warmup == 4 else args.warmup

    try:
        report = run_benchmark(
            records=records,
            batches=batches,
            series=series,
            calls=calls,
            warmup=warmup,
            seed=args.seed,
            output_path=args.output,
        )
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"bench: {exc}\n")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_summary(report))


if __name__ == "__main__":
    main()
