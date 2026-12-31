"""Powtarzalny pomiar bazowy AIM 3.0 (etap 3.1 planu AIM 4.0)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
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
    # Ustaw limit 1 wątku przed załadowaniem NumPy i ONNX Runtime.
    for _key in THREAD_ENV_KEYS:
        os.environ[_key] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnx
import onnxruntime as ort
import safetensors

from examples.benchmarks.cases import (
    PreparedCase,
    ROOT,
    make_classifier_methods,
    prepare_digits,
    prepare_press,
    prepare_signal,
)
from aim_lang.core.profiling import peak_bytes


CASE_BUILDERS = {
    "press": lambda quick, digits_source, digits_dir: prepare_press(quick=quick),
    "signal": lambda quick, digits_source, digits_dir: prepare_signal(quick=quick),
    "digits": lambda quick, digits_source, digits_dir: prepare_digits(
        digits_source=digits_source, digits_dir=digits_dir, quick=quick
    ),
}
BUDGETED_PROGRAM_METHODS = frozenset({"aim3_onnx", "aim3_safetensors"})


def verify_outputs(
    methods: dict[str, Callable[[Any], Any]],
    payloads: list[Any],
    expected: list[Any],
    *,
    equal_fn: Callable[[Any, Any], bool] | None = None,
) -> None:
    """Sprawdź dokładną zgodność wszystkich metod na wszystkich partiach przed pomiarem."""
    if len(payloads) != len(expected):
        raise ValueError("Liczba partii wejściowych nie odpowiada liczbie wyników wzorcowych.")
    for name, fn in methods.items():
        for index, (payload, want) in enumerate(zip(payloads, expected, strict=True)):
            actual = fn(payload)
            same = (actual == want) if equal_fn is None else equal_fn(actual, want)
            if not same:
                raise ValueError(
                    f"Błąd poprawności przed pomiarem dla metody {name!r} na partii {index}."
                )


def _git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.stdout.strip() or None if proc.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def collect_environment(*, seed: int, series: int, batches: list[int], quick: bool) -> dict[str, Any]:
    """Zbierz metadane środowiska, wersji bibliotek i limitów wątków."""
    blas_info = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "safetensors": safetensors.__version__,
        "blas": blas_info.get("name"),
        "blas_version": blas_info.get("version"),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "threads": 1,
        "thread_env": {key: os.environ.get(key) for key in THREAD_ENV_KEYS},
        "git_commit": _git_commit(),
        "seed": seed,
        "series": series,
        "batches": list(batches),
        "quick": quick,
    }


def run_series_timing(
    methods: dict[str, Callable[[Any], Any]],
    payloads: list[Any],
    expected: list[Any],
    *,
    batch: int,
    series: int,
    warmup: int,
    default_calls: int,
    target_series_s: float,
    seed: int,
    seed_offset: int = 0,
    max_single_call_s: float = 0.0,
    budgeted_methods: frozenset[str] = frozenset(),
    prior_call_s: dict[str, tuple[int, float]] | None = None,
    equal_fn: Callable[[Any, Any], bool] | None = None,
    candidate_names: tuple[str, ...] = (),
    python_baseline_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Zweryfikuj aktywne metody, wykonaj rozgrzewkę i pomiar w seriach o zmiennej kolejności."""
    if not payloads:
        raise ValueError("Lista partii pomiarowych nie może być pusta.")
    if series < 1 or default_calls < 1 or warmup < 0:
        raise ValueError("Parametry series, calls muszą być >= 1, a warmup >= 0.")

    skipped: dict[str, dict[str, Any]] = {}
    active: dict[str, Callable[[Any], Any]] = {}
    probe_s: dict[str, float] = {}
    calls_per_method: dict[str, int] = {}
    warmup_per_method: dict[str, int] = {}
    verified_payloads: dict[str, int] = {}

    for name, fn in methods.items():
        if name in budgeted_methods and max_single_call_s > 0.0 and prior_call_s and name in prior_call_s:
            prev_batch, prev_s = prior_call_s[name]
            if prev_batch > 0 and prev_s > 0.0:
                est_s = prev_s * (batch / prev_batch)
                if est_s > max_single_call_s:
                    skipped[name] = {
                        "status": "skipped_budget",
                        "estimated_single_call_s": round(est_s, 4),
                        "max_single_call_s": max_single_call_s,
                        "basis_batch": prev_batch,
                        "basis_single_call_s": round(prev_s, 6),
                    }
                    continue

        # Pojedyncza sonda z natychmiastową kontrolą poprawności na payloads[0].
        t0 = perf_counter_ns()
        actual0 = fn(payloads[0])
        elapsed_s = (perf_counter_ns() - t0) / 1e9
        same0 = (actual0 == expected[0]) if equal_fn is None else equal_fn(actual0, expected[0])
        if not same0:
            raise ValueError(
                f"Błąd poprawności przed pomiarem dla metody {name!r} na partii 0."
            )
        probe_s[name] = elapsed_s
        if prior_call_s is not None and name in budgeted_methods:
            prior_call_s[name] = (batch, elapsed_s)
        if name in budgeted_methods and max_single_call_s > 0.0 and elapsed_s > max_single_call_s:
            skipped[name] = {
                "status": "skipped_budget",
                "estimated_single_call_s": round(elapsed_s, 4),
                "max_single_call_s": max_single_call_s,
                "basis_batch": batch,
                "basis_single_call_s": round(elapsed_s, 6),
            }
            continue

        active[name] = fn
        if elapsed_s <= 0.0:
            calls_per_method[name] = default_calls
        else:
            calls_per_method[name] = max(1, min(default_calls, int(target_series_s / elapsed_s)))
        if warmup == 0:
            warmup_per_method[name] = 0
        elif elapsed_s >= 0.05:
            warmup_per_method[name] = 1
        else:
            warmup_per_method[name] = min(warmup, len(payloads))
        needed = min(len(payloads), max(1, calls_per_method[name], warmup_per_method[name]))
        if needed > 1:
            verify_outputs({name: fn}, payloads[1:needed], expected[1:needed], equal_fn=equal_fn)
        verified_payloads[name] = needed

    if not active:
        raise ValueError(f"Wszystkie metody zostały pominięte budżetem dla B={batch}.")

    # Rozgrzewka przed seriami pomiarowymi (dla wolnych metod sonda na payloads[0] już wystarczy).
    for name, fn in active.items():
        extra_warmup = (
            max(0, warmup_per_method[name] - 1)
            if probe_s[name] >= 1.0
            else warmup_per_method[name]
        )
        for i in range(extra_warmup):
            fn(payloads[i % len(payloads)])

    raw_by_method: dict[str, list[list[float]]] = {name: [] for name in active}
    series_medians: dict[str, list[float]] = {name: [] for name in active}
    series_p95s: dict[str, list[float]] = {name: [] for name in active}
    method_orders: list[list[str]] = []
    series_seeds: list[int] = []

    names_base = list(active.keys())
    for s in range(series):
        s_seed = seed + 1009 * (s + 1) + seed_offset
        series_seeds.append(s_seed)
        order = list(names_base)
        random.Random(s_seed).shuffle(order)
        method_orders.append(order)
        for name in order:
            fn = active[name]
            count = calls_per_method[name]
            samples_us: list[float] = []
            for i in range(count):
                payload = payloads[i % len(payloads)]
                t0 = perf_counter_ns()
                fn(payload)
                samples_us.append(round((perf_counter_ns() - t0) / 1000.0, 4))
            raw_by_method[name].append(samples_us)
            series_medians[name].append(round(float(statistics.median(samples_us)), 4))
            series_p95s[name].append(round(float(np.percentile(samples_us, 95)), 4))

    results: dict[str, Any] = {}
    for name in methods:
        if name in skipped:
            results[name] = skipped[name]
            continue
        all_samples = [v for chunk in raw_by_method[name] for v in chunk]
        p50_us = round(float(statistics.median(series_medians[name])), 4)
        p95_us = round(float(np.percentile(all_samples, 95)), 4)
        if p50_us <= 0.0:
            p50_us = 0.0001
        results[name] = {
            "status": "ok",
            "p50_us": p50_us,
            "p95_us": p95_us,
            "us_per_record": round(p50_us / batch, 6),
            "records_per_sec": round(batch * 1e6 / p50_us, 2),
            "calls_per_series": calls_per_method[name],
            "warmup_calls": warmup_per_method[name],
            "verified_payloads": verified_payloads[name],
            "series_medians_us": series_medians[name],
            "series_p95_us": series_p95s[name],
            "raw_samples_us": raw_by_method[name],
        }

    ok_names = [name for name, item in results.items() if item["status"] == "ok"]
    fastest = min(ok_names, key=lambda n: results[n]["p50_us"])
    if python_baseline_names is None:
        py_pool = [n for n in ok_names if n not in candidate_names]
    else:
        py_pool = [n for n in ok_names if n in python_baseline_names]
    comparison: dict[str, Any] = {
        "fastest_method": fastest,
        "fastest_p50_us": results[fastest]["p50_us"],
    }
    if py_pool:
        fastest_py = min(py_pool, key=lambda n: results[n]["p50_us"])
        comparison["fastest_python_method"] = fastest_py
        comparison["fastest_python_p50_us"] = results[fastest_py]["p50_us"]
        vs: dict[str, Any] = {}
        for cand in candidate_names:
            if cand not in results or results[cand]["status"] != "ok":
                continue
            cand_p50 = results[cand]["p50_us"]
            py_p50 = results[fastest_py]["p50_us"]
            wins = sum(
                a < b for a, b in zip(results[cand]["series_medians_us"], results[fastest_py]["series_medians_us"])
            )
            vs[cand] = {
                "speedup_vs_fastest_python": round(py_p50 / cand_p50, 4),
                "wins_vs_fastest_python": wins,
                "series_count": series,
            }
        comparison["candidates_vs_fastest_python"] = vs

    return {
        "batch": batch,
        "payload_pool": len(payloads),
        "series_seeds": series_seeds,
        "method_order": method_orders,
        "methods": results,
        "comparison": comparison,
    }


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_artifacts(directory: Path, prepared_cases: list[PreparedCase]) -> dict[str, Any]:
    """Zapisz zamrożone pliki odniesienia AIM 3.0 i manifest SHA-256."""
    if directory.exists():
        if not directory.is_dir():
            raise ValueError(f"Ścieżka --save-artifacts nie jest katalogiem: {directory}.")
        if any(directory.iterdir()):
            raise ValueError(f"Katalog --save-artifacts musi być nowy lub pusty: {directory}.")
    else:
        directory.mkdir(parents=True)
    manifest: dict[str, Any] = {"files": {}}
    for case in prepared_cases:
        entries = {
            f"{case.name}.opt.safetensors": case.aim3.safe_bytes,
            f"{case.name}.opt.onnx": case.aim3.onnx_bytes,
            f"{case.name}.classifier.safetensors": case.classifier_safe_bytes,
            f"{case.name}.classifier.onnx": case.classifier_onnx_bytes,
        }
        for filename, blob in entries.items():
            (directory / filename).write_bytes(blob)
            manifest["files"][filename] = {
                "case": case.name,
                "bytes": len(blob),
                "sha256": _sha256_hex(blob),
            }
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def benchmark_case(
    case: PreparedCase,
    *,
    scopes: list[str],
    batches: list[int],
    series: int,
    calls: int,
    warmup: int,
    seed: int,
    target_series_s: float,
    max_aim3_single_call_s: float,
) -> dict[str, Any]:
    """Zmierz wybrany przypadek dla zakresu program i/lub classifier."""
    scope_reports: dict[str, Any] = {}
    pool_size = max(1, min(calls, 32))
    case_offset = sum(ord(ch) for ch in case.name) * 31

    if "program" in scopes:
        prior_aim3: dict[str, tuple[int, float]] = {}
        rows = []
        for idx, batch in enumerate(batches):
            payloads = case.make_program_payloads(batch, pool_size, seed + case_offset + batch)
            expected = [case.program_reference(data) for data in payloads]
            row = run_series_timing(
                case.program_methods,
                payloads,
                expected,
                batch=batch,
                series=series,
                warmup=warmup,
                default_calls=calls,
                target_series_s=target_series_s,
                seed=seed,
                seed_offset=case_offset + idx * 17,
                max_single_call_s=max_aim3_single_call_s,
                budgeted_methods=BUDGETED_PROGRAM_METHODS,
                prior_call_s=prior_aim3,
                candidate_names=("aim3_onnx", "aim3_safetensors"),
            )
            rows.append(row)
        scope_reports["program"] = {"batches": rows}

    if "classifier" in scopes:
        table_fn = case.classifier_table_factory() if case.classifier_table_factory else None
        rows = []
        for idx, batch in enumerate(batches):
            payloads = case.make_classifier_payloads(batch, pool_size, seed + 500 + case_offset + batch)
            _, class_methods, clf_prepare_ms = make_classifier_methods(
                case.layers,
                case.classifier_onnx_bytes,
                batch,
                extra_table_fn=table_fn,
                extra_table_name=case.classifier_table_name or "classifier_numpy_table",
            )
            if table_fn is not None:
                clf_prepare_ms[case.classifier_table_name] = case.classifier_table_setup_ms
            ref_name = "classifier_numpy_bias_rows"
            expected = [class_methods[ref_name](arr).copy() for arr in payloads]
            row = run_series_timing(
                class_methods,
                payloads,
                expected,
                batch=batch,
                series=series,
                warmup=warmup,
                default_calls=calls,
                target_series_s=target_series_s,
                seed=seed,
                seed_offset=10000 + case_offset + idx * 17,
                equal_fn=lambda a, b: bool(np.array_equal(a, b)),
                candidate_names=("classifier_onnx",),
            )
            row["prepare_ms"] = clf_prepare_ms
            rows.append(row)
        scope_reports["classifier"] = {"batches": rows}

    return {
        "name": case.name,
        "description": case.description,
        "frame_bytes": case.frame_bytes,
        "lookup_table_feasible": case.lookup_table_feasible,
        "lookup_table_note": case.lookup_table_note,
        "dataset": case.dataset_info,
        "program_info": case.aim3.program_info,
        "setup_ms": case.setup_ms,
        "sizes_bytes": case.sizes_bytes,
        "correctness": case.correctness,
        "scopes": scope_reports,
    }


def format_summary(report: dict[str, Any]) -> str:
    """Sformatuj zwięzłą, czytelną tabelę wyników do wypisania na stdout."""
    env = report["environment"]
    lines = [
        f"AIM 3.0 baseline | CPU: {env['cpu']} | Python {env['python']} | "
        f"NumPy {env['numpy']} | ORT {env['onnxruntime']} | wątki: {env['threads']} | "
        f"serie: {env['series']} | ziarno: {env['seed']}",
        f"Szczyt RAM procesu: {report['peak_process_bytes']:,} B",
    ]
    for case_name, data in report["cases"].items():
        lines.append("")
        lines.append(f"=== {case_name} ({data['frame_bytes']} B/rekord) — {data['description']} ===")
        lines.append(
            "Rozmiary: "
            + ", ".join(f"{k}={v} B" for k, v in data["sizes_bytes"].items())
        )
        lines.append(
            "Przygotowanie [ms]: "
            + ", ".join(f"{k}={v:.2f}" for k, v in data["setup_ms"].items())
        )
        for scope_name, scope_data in data["scopes"].items():
            lines.append(f"  [{scope_name}]")
            for row in scope_data["batches"]:
                batch = row["batch"]
                comp = row["comparison"]
                lines.append(
                    f"    B={batch} (najszybsza: {comp['fastest_method']} {comp['fastest_p50_us']:.2f} µs)"
                )
                for m_name, stats in row["methods"].items():
                    if stats["status"] != "ok":
                        lines.append(
                            f"      {m_name:28s} pominięto budżetem "
                            f"(szac. {stats['estimated_single_call_s']:.2f} s > "
                            f"{stats['max_single_call_s']:.2f} s)"
                        )
                    else:
                        lines.append(
                            f"      {m_name:28s} p50={stats['p50_us']:11.2f} µs  "
                            f"p95={stats['p95_us']:11.2f} µs  "
                            f"{stats['records_per_sec']:12.1f} rec/s"
                        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=("press", "signal", "digits"),
        default=["press", "signal", "digits"],
        help="Przypadki do pomiaru (domyślnie: wszystkie 3).",
    )
    parser.add_argument(
        "--scopes",
        nargs="+",
        choices=("program", "classifier"),
        default=["program", "classifier"],
        help="Zakres pomiaru: cały program i/lub sam klasyfikator.",
    )
    parser.add_argument(
        "--batches",
        nargs="+",
        type=int,
        default=None,
        help="Rozmiary partii B (domyślnie: 1 4 32 1024; w --quick: 1 4).",
    )
    parser.add_argument(
        "--series",
        type=int,
        default=None,
        help="Liczba niezależnych serii z losowaną kolejnością (domyślnie: 5; minimum 5 bez --quick).",
    )
    parser.add_argument(
        "--calls",
        type=int,
        default=None,
        help="Maksymalna liczba wywołań na metodę w serii (domyślnie: 32; w --quick: 4).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="Liczba wywołań rozgrzewkowych na metodę (domyślnie: 8; w --quick: 2).",
    )
    parser.add_argument(
        "--target-series-s",
        type=float,
        default=0.75,
        help="Docelowy budżet czasu na jedną metodę w serii dla automatycznego doboru powtórzeń.",
    )
    parser.add_argument(
        "--max-aim3-single-call-s",
        type=float,
        default=None,
        help="Limit szacowanego czasu pojedynczego wywołania AIM 3.0 w sekundach (0 = bez limitu; domyślnie: 15).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Ziarno losowania partii i kolejności metod.")
    parser.add_argument(
        "--digits-source",
        choices=("auto", "uci", "synthetic"),
        default="auto",
        help="Źródło danych cyfr (auto szuka dist/digits, inaczej dane syntetyczne).",
    )
    parser.add_argument(
        "--digits-dir",
        type=Path,
        default=None,
        help="Katalog z plikami train.csv i test.csv dla przykładu cyfr.",
    )
    parser.add_argument("--quick", action="store_true", help="Krótki przebieg kontrolny offline/CI.")
    parser.add_argument("--output", type=Path, default=None, help="Zapisz pełny raport JSON do pliku.")
    parser.add_argument("--json", action="store_true", help="Wypisz pełny JSON na stdout zamiast tabeli.")
    parser.add_argument(
        "--save-artifacts",
        type=Path,
        default=None,
        help="Zapisz zamrożone pliki AIM 3.0 (.onnx/.safetensors) oraz manifest SHA-256.",
    )
    return parser


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Zweryfikuj argumenty i wykonaj pełny pomiar bazowy AIM 3.0."""
    batches = args.batches if args.batches is not None else ([1, 4] if args.quick else [1, 4, 32, 1024])
    series = args.series if args.series is not None else (3 if args.quick else 5)
    calls = args.calls if args.calls is not None else (4 if args.quick else 32)
    warmup = args.warmup if args.warmup is not None else (2 if args.quick else 8)
    max_single_s = (
        args.max_aim3_single_call_s
        if args.max_aim3_single_call_s is not None
        else (5.0 if args.quick else 15.0)
    )
    target_series_s = 0.25 if args.quick and args.target_series_s == 0.75 else args.target_series_s

    if any(b < 1 for b in batches):
        raise ValueError("Wszystkie rozmiary partii --batches muszą być dodatnie.")
    if not args.quick and series < 5:
        raise ValueError("Bez flagi --quick wymagane jest co najmniej 5 serii (--series >= 5).")
    if series < 1 or calls < 1 or warmup < 0:
        raise ValueError("Wymagane: --series >= 1, --calls >= 1, --warmup >= 0.")
    if max_single_s < 0.0:
        raise ValueError("--max-aim3-single-call-s nie może być ujemne.")
    if target_series_s <= 0.0:
        raise ValueError("--target-series-s musi być dodatnie.")

    # Zachowaj unikalność zachowując kolejność użytkownika (ważne dla szacowania budżetu B=1 -> 1024).
    ordered_cases = list(dict.fromkeys(args.cases))
    ordered_scopes = list(dict.fromkeys(args.scopes))
    ordered_batches = list(dict.fromkeys(batches))

    prepared_list: list[PreparedCase] = []
    for name in ordered_cases:
        prepared_list.append(CASE_BUILDERS[name](args.quick, args.digits_source, args.digits_dir))

    manifest = None
    if args.save_artifacts is not None:
        manifest = save_artifacts(args.save_artifacts, prepared_list)

    case_reports: dict[str, Any] = {}
    for case in prepared_list:
        case_reports[case.name] = benchmark_case(
            case,
            scopes=ordered_scopes,
            batches=ordered_batches,
            series=series,
            calls=calls,
            warmup=warmup,
            seed=args.seed,
            target_series_s=target_series_s,
            max_aim3_single_call_s=max_single_s,
        )

    report: dict[str, Any] = {
        "schema_version": 1,
        "environment": collect_environment(
            seed=args.seed,
            series=series,
            batches=ordered_batches,
            quick=args.quick,
        ),
        "peak_process_bytes": peak_bytes(),
        "cases": case_reports,
    }
    if manifest is not None:
        report["artifacts_manifest"] = manifest
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        report = run_benchmark(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"baseline: {error}\n")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_summary(report))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
