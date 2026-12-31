"""Odtwarzalny raport etapów 7.5 i 7.6 na przykładzie Ogonka (plus kontrola notes i mosaic)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import onnxruntime as ort

from aim_lang.tools.cost import analyze_model, build_pack, optimize_integer, save_pack, verify_pack
from examples.lab7 import ogonek


MANUAL_CASES = [
    {
        "id": "zazolc-0-z-keep",
        "origin": "manual",
        "description": "Wyraz 'zażółć' (pozycja 0, 'z'): oczekiwane pozostawienie 'z' (klasa 0).",
        "one_hot_indices": {"indices": [26, 26, 26, 26, 25, 0, 25, 14, 11], "alphabet_size": 27},
        "expected_bytes": [0],
        "expected_status": 0,
    },
    {
        "id": "zazolc-2-z-dot",
        "origin": "manual",
        "description": "Wyraz 'zażółć' (pozycja 2, 'z'): oczekiwane 'ż' (klasa 1).",
        "one_hot_indices": {"indices": [26, 26, 25, 0, 25, 14, 11, 2, 26], "alphabet_size": 27},
        "expected_bytes": [1],
        "expected_status": 0,
    },
    {
        "id": "zazolc-3-o-acute",
        "origin": "manual",
        "description": "Wyraz 'zażółć' (pozycja 3, 'o'): oczekiwane 'ó' (klasa 1).",
        "one_hot_indices": {"indices": [26, 25, 0, 25, 14, 11, 2, 26, 26], "alphabet_size": 27},
        "expected_bytes": [1],
        "expected_status": 0,
    },
    {
        "id": "zazolc-4-l-stroke",
        "origin": "manual",
        "description": "Wyraz 'zażółć' (pozycja 4, 'l'): oczekiwane 'ł' (klasa 1).",
        "one_hot_indices": {"indices": [25, 0, 25, 14, 11, 2, 26, 26, 26], "alphabet_size": 27},
        "expected_bytes": [1],
        "expected_status": 0,
    },
    {
        "id": "zrodlo-0-z-acute",
        "origin": "manual",
        "description": "Wyraz 'źródło' (pozycja 0, 'z'): oczekiwane 'ź' (klasa 2).",
        "one_hot_indices": {"indices": [26, 26, 26, 26, 25, 17, 14, 3, 11], "alphabet_size": 27},
        "expected_bytes": [2],
        "expected_status": 0,
    },
    {
        "id": "lodz-3-z-acute",
        "origin": "manual",
        "description": "Wyraz 'łódź' (pozycja 3, 'z'): oczekiwane 'ź' (klasa 2).",
        "one_hot_indices": {"indices": [26, 11, 14, 3, 25, 26, 26, 26, 26], "alphabet_size": 27},
        "expected_bytes": [2],
        "expected_status": 0,
    },
    {
        "id": "piekny-2-e-ogonek",
        "origin": "manual",
        "description": "Wyraz 'piękny' (pozycja 2, 'e'): oczekiwane 'ę' (klasa 1).",
        "one_hot_indices": {"indices": [26, 26, 15, 8, 4, 10, 13, 24, 26], "alphabet_size": 27},
        "expected_bytes": [1],
        "expected_status": 0,
    },
    {
        "id": "swieto-0-s-acute",
        "origin": "manual",
        "description": "Wyraz 'święto' (pozycja 0, 's'): oczekiwane 'ś' (klasa 1).",
        "one_hot_indices": {"indices": [26, 26, 26, 26, 18, 22, 8, 4, 19], "alphabet_size": 27},
        "expected_bytes": [1],
        "expected_status": 0,
    },
    {
        "id": "prosze-5-e-ogonek",
        "origin": "manual",
        "description": "Wyraz 'proszę' (pozycja 5, 'e'): oczekiwane 'ę' (klasa 1).",
        "one_hot_indices": {"indices": [17, 14, 18, 25, 4, 26, 26, 26, 26], "alphabet_size": 27},
        "expected_bytes": [1],
        "expected_status": 0,
    },
    {
        "id": "czysty-0-c-keep",
        "origin": "manual",
        "description": "Wyraz 'czysty' (pozycja 0, 'c'): oczekiwane pozostawienie 'c' (klasa 0).",
        "one_hot_indices": {"indices": [26, 26, 26, 26, 2, 25, 24, 18, 19], "alphabet_size": 27},
        "expected_bytes": [0],
        "expected_status": 0,
    },
    {
        "id": "czysty-1-z-keep",
        "origin": "manual",
        "description": "Wyraz 'czysty' (pozycja 1, 'z'): oczekiwane pozostawienie 'z' (klasa 0).",
        "one_hot_indices": {"indices": [26, 26, 26, 2, 25, 24, 18, 19, 24], "alphabet_size": 27},
        "expected_bytes": [0],
        "expected_status": 0,
    },
    {
        "id": "sad-0-s-keep",
        "origin": "manual",
        "description": "Wyraz 'sad' (pozycja 0, 's'): oczekiwane pozostawienie 's' (klasa 0).",
        "one_hot_indices": {"indices": [26, 26, 26, 26, 18, 0, 3, 26, 26], "alphabet_size": 27},
        "expected_bytes": [0],
        "expected_status": 0,
    },
]


def make_pack(dest: Path) -> Path:
    lab7 = ROOT / "examples" / "lab7"
    pack = build_pack(
        name="ogonek-lab7-control",
        version="1.0",
        seed=707,
        preparation={
            "encoding": "9 pozycji × 27 symboli one-hot (a…z = 0…25, granica słowa = 26), szerokość 243 B",
            "normalization": "ogonek.plain() — usunięcie polskich diakrytyków, małe litery",
            "note": "Ręcznie wpisane przypadki regresji dla zamrożonego modelu marks.aim z AIM Lab 07.",
            "classes": {"0": "bez zmiany", "1": "standardowy znak diakrytyczny", "2": "ź"},
        },
        artifacts={
            "source": {"path": lab7 / "marks.aim", "version": "lab7"},
            "weights": {"path": lab7 / "weights.safetensors", "version": "lab7"},
            "model_safetensors": {"path": lab7 / "marks.safetensors", "version": "7.0"},
            "model_onnx": {"path": lab7 / "marks.onnx", "version": "7.0"},
            "dictionaries": [],
            "datasets": [
                {"path": lab7 / "audit.txt", "role": "audit_text", "version": "lab7"},
                {"path": lab7 / "marks.test.csv", "role": "regression_csv", "version": "lab7"},
            ],
        },
        cases=MANUAL_CASES,
        base_dir=dest.resolve().parent,
    )
    return save_pack(dest, pack, overwrite=True)


def run_report(output_path: Path, *, batches: tuple[int, ...] = (128, 2048), trials: int = 25, seed: int = 707) -> dict:
    pack_path = HERE / "ogonek_pack.json"
    if not pack_path.exists():
        make_pack(pack_path)
    pack_check = verify_pack(pack_path)
    if not pack_check["ok"]:
        raise RuntimeError(f"Pakiet ogonek_pack.json nie przeszedł weryfikacji: {pack_check['summary']}")

    lab7 = ROOT / "examples" / "lab7"
    text = ogonek.plain((lab7 / "audit.txt").read_text(encoding="utf-8"))
    rows = ogonek.records(text)

    analyses = {
        "marks_u8": analyze_model(lab7 / "marks.safetensors", input_max=255, batch_sizes=batches, base_dir=ROOT),
        "marks_binary": analyze_model(lab7 / "marks.safetensors", input_max=1, batch_sizes=batches, base_dir=ROOT),
        "marks_onnx": analyze_model(lab7 / "marks.onnx", input_max=255, batch_sizes=batches, base_dir=ROOT),
        "notes": analyze_model(ROOT / "examples" / "lab6" / "notes.safetensors", input_max=255, batch_sizes=batches, base_dir=ROOT),
        "mosaic": analyze_model(ROOT / "examples" / "lab5" / "mosaic.safetensors", input_max=255, batch_sizes=batches, base_dir=ROOT),
    }

    opt_u8 = optimize_integer(
        lab7 / "marks.safetensors",
        lab7 / "marks.onnx",
        batches=batches,
        trials=trials,
        warmup=5,
        seed=seed,
        input_max=255,
        semantics="aim",
        rows=rows,
    )
    opt_bin = optimize_integer(
        lab7 / "marks.safetensors",
        lab7 / "marks.onnx",
        batches=batches,
        trials=trials,
        warmup=5,
        seed=seed,
        input_max=1,
        semantics="aim",
        rows=rows,
    )

    report = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "threads": 1,
            "seed": seed,
            "trials": trials,
            "warmup": 5,
            "batches": list(batches),
            "audit_rows": int(len(rows)),
        },
        "pack_check": pack_check,
        "analyses": analyses,
        "integer_optimization": {
            "unconstrained_u8": opt_u8,
            "bounded_binary_0_1": opt_bin,
        },
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-pack", action="store_true", help="Odtwórz ogonek_pack.json")
    parser.add_argument("--output", type=Path, default=HERE / "ogonek_report.json")
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--batches", type=int, nargs="+", default=[128, 2048])
    args = parser.parse_args()
    if args.make_pack:
        path = make_pack(HERE / "ogonek_pack.json")
        print(f"Zapisano {path}")
    report = run_report(args.output, batches=tuple(args.batches), trials=args.trials)
    for key in ("unconstrained_u8", "bounded_binary_0_1"):
        item = report["integer_optimization"][key]
        print(
            f"{key}: accepted={item['accepted']} mode={item.get('mode')} "
            f"bytes={item['orig_bytes']}->{item.get('int_bytes')} "
            f"batches={item['batches']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
