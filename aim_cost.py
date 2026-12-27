"""AIM 8.0 (etapy 7.5 i 7.6): pakiety oceny, analiza kosztów i obliczenia całkowite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from aim_cost_eval import (
    PACK_FORMAT,
    SCHEMA_VERSION,
    build_pack,
    decode_case_input,
    save_pack,
    sha256_file,
    verify_pack,
)
from aim_cost_int import (
    analyze_model,
    build_integer_onnx,
    measure_pair,
    optimize_integer,
    prove_classifier,
)

__all__ = [
    "PACK_FORMAT",
    "SCHEMA_VERSION",
    "analyze_model",
    "build_integer_onnx",
    "build_pack",
    "decode_case_input",
    "main",
    "measure_pair",
    "optimize_integer",
    "prove_classifier",
    "save_pack",
    "sha256_file",
    "verify_pack",
]


def _format_pack_check(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"Pakiet: {report['name']} v{report['version']} (ziarno {report['seed']})",
        f"Artefakty: {s['artifacts_ok']}/{s['artifacts_total']} zgodnych"
        f" (braki: {s['missing_files']}, zmiany wersji: {s['version_mismatches']})",
        f"Przypadki ręczne: {s['cases_passed']}/{s['cases_total']} zgodnych"
        f" (wspólne błędy: {s['common_bugs']}, rozbieżności wykonawców: {s['executor_mismatches']},"
        f" błędy wykonania: {s['execution_errors']})",
    ]
    for item in report["artifact_checks"]:
        if not item["ok"]:
            if item["kind"] == "missing":
                lines.append(f"  BRAK [{item['role']}]: {item['path']}")
            else:
                lines.append(
                    f"  ZMIANA WERSJI [{item['role']}]: {item['path']}"
                    f" (oczekiwano {item['expected_sha256'][:12]}, jest {item['actual_sha256'][:12]})"
                )
    for case in report["case_results"]:
        if not case["ok"]:
            if case["kind"] == "common_bug":
                lines.append(
                    f"  WSPÓLNY BŁĄD [{case['id']}]: oba wykonawcy zwróciły "
                    f"{case['safetensors']['bytes']} (status {case['safetensors']['status']}), "
                    f"oczekiwano {case['expected_bytes']} (status {case['expected_status']})"
                )
            elif case["kind"] == "executor_mismatch":
                lines.append(
                    f"  ROZBIEŻNOŚĆ [{case['id']}]: "
                    f"SafeTensors={case['safetensors']['bytes']}/{case['safetensors']['status']}, "
                    f"ONNX={case['onnx']['bytes']}/{case['onnx']['status']}"
                )
            else:
                lines.append(f"  BŁĄD [{case['id']}]: {case.get('error', case['kind'])}")
    lines.append("OK" if report["ok"] else "NIEZALICZONY")
    return "\n".join(lines)


def _format_report(report: dict[str, Any]) -> str:
    lines = [
        f"Model: {report['path']} ({report['file_bytes']} B, sha256 {report['sha256'][:12]})",
        f"Rodzaj: {report.get('kind', '?')} · format: {report.get('format_version', '?')}",
    ]
    if "input_bytes" in report:
        lines.append(
            f"Wejście: {report['input_bytes']} B · limit partii: {report.get('max_batch', '?')}"
        )
    if "onnx" in report:
        ox = report["onnx"]
        lines.append(f"ONNX: {ox['nodes']} węzłów, {ox['initializers']} stałych/wag")
    if report.get("classifiers"):
        for clf in report["classifiers"]:
            proof = clf["proof"]
            tag = f"TAK ({proof['mode']})" if proof["eligible"] else f"NIE — {proof['reason']}"
            lines.append(f"Klasyfikator {clf['name']}: arytmetyka całkowita {tag}")
            for layer in proof.get("layers", []):
                lines.append(
                    f"  warstwa {layer['layer']} ({layer['in_features']}→{layer['out_features']}): "
                    f"[{layer['min_sum']}, {layer['max_sum']}], "
                    f"i32={layer['fits_int32']}, f32_exact={layer['fits_float32_exact']}"
                )
    if report.get("measurements"):
        for row in report["measurements"]:
            lines.append(
                f"  B={row['batch']}: p50={row['p50_us']:.2f} µs, p95={row['p95_us']:.2f} µs"
            )
    return "\n".join(lines)


def _format_integer(report: dict[str, Any]) -> str:
    lines = [
        f"Decyzja: {'ZAAKCEPTOWANO' if report['accepted'] else 'ZOSTAWIONO ORYGINAŁ'}"
        f" (wybrano: {report['selected']})",
    ]
    if report.get("reason"):
        lines.append(f"Powód: {report['reason']}")
    if report.get("mode"):
        lines.append(f"Tryb: {report['mode']} (input_max={report['input_max']}, semantyka={report['semantics']})")
    if "orig_bytes" in report and "int_bytes" in report:
        lines.append(f"Rozmiar ONNX: {report['orig_bytes']} B → {report['int_bytes']} B")
    if report.get("output"):
        lines.append(f"Zapisano: {report['output']}")
    for row in report.get("batches", []):
        lines.append(
            f"  B={row['batch']}: oryg {row['orig_p50_us']:.2f}/{row['orig_p95_us']:.2f} µs → "
            f"int {row['int_p50_us']:.2f}/{row['int_p95_us']:.2f} µs "
            f"(p50 ×{row['speedup_p50']:.2f}, p95 ×{row['speedup_p95']:.2f})"
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aim cost", description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Utwórz pakiet oceny 7.5 ze skrótami SHA-256")
    p_pack.add_argument("--name", required=True)
    p_pack.add_argument("--version", default="1.0")
    p_pack.add_argument("--seed", type=int, required=True)
    p_pack.add_argument("--source", type=Path, required=True)
    p_pack.add_argument("--safetensors", type=Path, required=True)
    p_pack.add_argument("--onnx", type=Path, required=True)
    p_pack.add_argument("--weights", type=Path)
    p_pack.add_argument("--dictionary", type=Path, action="append", default=[])
    p_pack.add_argument("--dataset", type=Path, action="append", default=[])
    p_pack.add_argument("--prep-json", type=Path, required=True, help="Plik JSON z opisem przygotowania danych")
    p_pack.add_argument("--cases-json", type=Path, required=True, help="Plik JSON z listą ręcznych przypadków")
    p_pack.add_argument("-o", "--output", type=Path, required=True)
    p_pack.add_argument("--json", action="store_true")

    p_check = sub.add_parser("check", help="Zweryfikuj pakiet oceny 7.5 i wykryj wspólne błędy")
    p_check.add_argument("pack", type=Path)
    p_check.add_argument("--json", action="store_true")

    p_rep = sub.add_parser("report", help="Raport kosztu i dowodów zakresów modelu (7.6)")
    p_rep.add_argument("model", type=Path)
    p_rep.add_argument("--input-max", type=int, default=255)
    p_rep.add_argument("--semantics", choices=("aim", "exact-int"), default="aim")
    p_rep.add_argument("--batches", type=int, nargs="+", default=[1, 128, 2048])
    p_rep.add_argument("--measure", action="store_true")
    p_rep.add_argument("--trials", type=int, default=15)
    p_rep.add_argument("--seed", type=int, default=707)
    p_rep.add_argument("--json", action="store_true")

    p_int = sub.add_parser("integer", help="Opcjonalne obniżenie całkowite ONNX z bramką pomiaru (7.6)")
    p_int.add_argument("safetensors", type=Path)
    p_int.add_argument("onnx", type=Path)
    p_int.add_argument("--input-max", type=int, default=255)
    p_int.add_argument("--semantics", choices=("aim", "exact-int"), default="aim")
    p_int.add_argument("--batches", type=int, nargs="+", default=[128, 2048])
    p_int.add_argument("--trials", type=int, default=21)
    p_int.add_argument("--seed", type=int, default=707)
    p_int.add_argument("--min-speedup", type=float, default=1.05)
    p_int.add_argument("-o", "--output", type=Path)
    p_int.add_argument("--json", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.cmd == "pack":
            prep = json.loads(args.prep_json.read_text(encoding="utf-8-sig"))
            cases = json.loads(args.cases_json.read_text(encoding="utf-8-sig"))
            artifacts: dict[str, Any] = {
                "source": args.source,
                "model_safetensors": args.safetensors,
                "model_onnx": args.onnx,
                "dictionaries": args.dictionary,
                "datasets": args.dataset,
            }
            if args.weights is not None:
                artifacts["weights"] = args.weights
            pack = build_pack(
                name=args.name,
                version=args.version,
                seed=args.seed,
                preparation=prep,
                artifacts=artifacts,
                cases=cases,
                base_dir=args.output.resolve().parent,
            )
            saved = save_pack(args.output, pack, overwrite=False)
            payload = {"ok": True, "output": str(saved), "name": pack["name"], "cases": len(pack["cases"])}
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(f"Zapisano pakiet oceny: {saved} ({len(pack['cases'])} przypadków ręcznych)")
            return 0

        if args.cmd == "check":
            report = verify_pack(args.pack)
            if args.json:
                print(json.dumps(report, ensure_ascii=False, indent=2))
            else:
                print(_format_pack_check(report))
            return 0 if report["ok"] else 1

        if args.cmd == "report":
            report = analyze_model(
                args.model,
                input_max=args.input_max,
                semantics=args.semantics,
                batch_sizes=tuple(args.batches),
                measure=args.measure,
                trials=args.trials,
                seed=args.seed,
            )
            if args.json:
                print(json.dumps(report, ensure_ascii=False, indent=2))
            else:
                print(_format_report(report))
            return 0

        report = optimize_integer(
            args.safetensors,
            args.onnx,
            batches=tuple(args.batches),
            trials=args.trials,
            seed=args.seed,
            input_max=args.input_max,
            semantics=args.semantics,
            min_speedup=args.min_speedup,
            output=args.output,
        )
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(_format_integer(report))
        return 0
    except (OSError, ValueError, KeyError, json.JSONDecodeError, RecursionError) as exc:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        else:
            print(f"aim cost: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
