"""Przenośne sprawdzenie portów language.onnx w Chromium (ONNX Runtime Web) względem aim_lang.text.editor.Editor.infer."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aim_lang.text.editor import Editor, _session
from aim_lang.text.model import STATES


DEFAULT_MODEL_DIR = ROOT / "examples" / "text9" / "model"
WEB_SCRIPT = HERE / "text9_web.mjs"
PORT_NAMES = ("scores", "best", "decision", "status")


def port_digest(array: np.ndarray) -> list[Any]:
    """Zwróć kanoniczny opis portu [dtype, shape, sha256_le] zgodny z TypedArray w JS."""
    little = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
    return [array.dtype.name, list(array.shape), sha256(little.tobytes()).hexdigest()]


def prepare_text_batch(editor: Editor, name: str, text: str) -> dict[str, Any]:
    """Zamień polski tekst użytkownika na macierz int32[B, 12] i metadane słów."""
    records = editor._prepare(text)
    if not records:
        raise ValueError(f"Tekst {name!r} nie zawiera żadnych słów do sprawdzenia.")
    matrix = np.asarray([r["ids"] for r in records], dtype=np.int32)
    meta = [
        {"original": r["original"], "choices": r["choices"], "start": r["start"], "end": r["end"]}
        for r in records
    ]
    return {"name": name, "matrix": matrix, "words": meta}


def default_batches(editor: Editor) -> list[dict[str, Any]]:
    """Zestaw domyślny: pojedynczy rekord (B=1), partia zdań (B>1) i przypadki graniczne/błędne."""
    vocab_size = int(len(editor.params["prior"]))
    single = prepare_text_batch(editor, "single_record", "W tej sprawie orzekl sad okregowy.")
    single_batch = {
        "name": "single_record",
        "matrix": np.ascontiguousarray(single["matrix"][:1], dtype=np.int32),
        "words": single["words"][:1],
    }
    multi_batch = prepare_text_batch(
        editor,
        "context_pairs_batch",
        "Za domem rosnie sad jabloniowy. W tej sprawie orzekl sad okregowy. Prosze sprawdzic zrodlo.",
    )
    clamp = lambda v: min(v, vocab_size - 1)
    boundary_rows = np.asarray([
        [0, 0, 0, 0, clamp(1), -1, -1, -1, -1, -1, -1, -1],
        [clamp(1), clamp(2), clamp(3), clamp(4), clamp(1), clamp(2), clamp(3), clamp(4), clamp(5), clamp(6), clamp(7), clamp(8)],
        [clamp(1), 0, clamp(2), 0, clamp(1), clamp(2), -1, -1, -1, -1, -1, -1],
        [0, 0, 0, 0, vocab_size, -1, -1, -1, -1, -1, -1, -1],
        [0, 0, 0, 0, -2, -1, -1, -1, -1, -1, -1, -1],
        [0, 0, 0, 0, clamp(1), -1, clamp(1), -1, -1, -1, -1, -1],
    ], dtype=np.int32)
    boundary_batch = {"name": "boundary_and_invalid_batch", "matrix": boundary_rows, "words": None}
    return [single_batch, multi_batch, boundary_batch]


def load_cases_json(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Plik --cases-json musi zawierać niepustą listę obiektów {name, rows}.")
    batches: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not isinstance(item.get("rows"), list):
            raise ValueError(f"Przypadek #{idx} w --cases-json wymaga pól name i rows.")
        matrix = np.asarray(item["rows"], dtype=np.int32)
        if matrix.ndim != 2 or matrix.shape[1] != 12 or not 1 <= len(matrix) <= 4096:
            raise ValueError(f"Przypadek {item['name']!r}: wymagana macierz int32[B, 12] dla B=1…4096.")
        batches.append({"name": item["name"], "matrix": np.ascontiguousarray(matrix, dtype=np.int32), "words": None})
    return batches


def verify_python_parity(
    editor_st: Editor,
    editor_ox: Editor,
    batches: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Porównaj SafeTensors i ONNX w Pythonie oraz wylicz oczekiwane skróty portów dla WWW."""
    verified: list[dict[str, Any]] = []
    for batch in batches:
        matrix = batch["matrix"]
        st_ports = editor_st.infer(matrix)
        ox_ports = editor_ox.infer(matrix)
        if len(st_ports) != 4 or len(ox_ports) != 4:
            raise ValueError(f"Batch {batch['name']}: oczekiwano 4 portów wyjściowych.")
        for port_name, a, b in zip(PORT_NAMES, st_ports, ox_ports, strict=True):
            if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
                raise ValueError(
                    f"Rozbieżność Python SafeTensors vs ONNX w batchu {batch['name']!r}, porcie {port_name!r}."
                )
        scores, best, decision, status = st_ports
        expected = [port_digest(p) for p in st_ports]
        decoded_rows: list[dict[str, Any]] = []
        words_meta = batch.get("words")
        for i in range(len(matrix)):
            row_info: dict[str, Any] = {
                "index": i,
                "best": int(best[i]),
                "decision": STATES[int(decision[i])],
                "status": int(status[i]),
            }
            if words_meta is not None and i < len(words_meta):
                w = words_meta[i]
                row_info["original"] = w["original"]
                if int(status[i]) == 0 and int(best[i]) < len(w["choices"]):
                    row_info["winner"] = w["choices"][int(best[i])]
            decoded_rows.append(row_info)
        verified.append({
            "name": batch["name"],
            "shape": list(matrix.shape),
            "values": matrix.flatten().tolist(),
            "expected_ports": expected,
            "decoded": decoded_rows,
        })
    return verified


def run_web_check(
    *,
    model_dir: Path = DEFAULT_MODEL_DIR,
    model_onnx: Path | None = None,
    texts: list[str] | None = None,
    cases_json: Path | None = None,
    skip_browser: bool = False,
    timeout: int = 120,
    tamper_expected: bool = False,
) -> dict[str, Any]:
    """Uruchom pełną kontrolę Python SafeTensors == ONNX == Chromium ORT-Web WASM."""
    onnx_path = Path(model_onnx) if model_onnx is not None else Path(model_dir) / "language.onnx"
    if not onnx_path.is_file():
        raise ValueError(f"Nie znaleziono modelu ONNX: {onnx_path}")
    onnx_bytes = onnx_path.read_bytes()
    model_sha = sha256(onnx_bytes).hexdigest()

    editor_st = Editor(model_dir, backend="safetensors")
    editor_ox = Editor(model_dir, backend="onnx")
    # Ładujemy w Pythonie dokładnie te bajty ONNX, których skrót raportujemy i wysyłamy do WWW.
    if model_onnx is not None:
        try:
            custom_session = _session(onnx_bytes)
        except Exception as exc:
            raise ValueError(f"Nie można otworzyć wskazanego pliku ONNX ({onnx_path}): {exc}") from exc
        inputs = custom_session.get_inputs()
        outputs = custom_session.get_outputs()
        if (
            len(inputs) != 1
            or inputs[0].name != "input"
            or inputs[0].type != "tensor(int32)"
            or len(inputs[0].shape) != 2
            or inputs[0].shape[1] != 12
        ):
            raise ValueError(
                f"Wskazany model ONNX ({onnx_path}) nie ma wymaganego wejścia input: int32[B, 12]."
            )
        if tuple(o.name for o in outputs) != PORT_NAMES:
            raise ValueError(
                f"Wskazany model ONNX ({onnx_path}) nie ma wymaganych portów wyjściowych {PORT_NAMES}."
            )
        editor_ox.model = custom_session

    batches = default_batches(editor_st)
    if texts:
        for idx, text in enumerate(texts, 1):
            batches.append(prepare_text_batch(editor_st, f"custom_text_{idx}", text))
    if cases_json is not None:
        batches.extend(load_cases_json(Path(cases_json)))

    verified = verify_python_parity(editor_st, editor_ox, batches)
    if tamper_expected:
        # Celowe uszkodzenie skrótu do testów negatywnych.
        verified[0]["expected_ports"][0][2] = "0" * 64

    total_rows = sum(b["shape"][0] for b in verified)
    total_ports = sum(len(b["expected_ports"]) for b in verified)

    if skip_browser:
        return {
            "ok": not tamper_expected,
            "model_path": onnx_path.as_posix(),
            "model_sha256": model_sha,
            "python_st_onnx_ok": True,
            "web_checked": False,
            "total_rows": total_rows,
            "total_ports": total_ports,
            "batches": [
                {
                    "name": b["name"],
                    "rows": b["shape"][0],
                    "ports_checked": len(b["expected_ports"]),
                    "ok": not (tamper_expected and idx == 0),
                    "decoded": b["decoded"],
                }
                for idx, b in enumerate(verified)
            ],
        }

    payload = {
        "model_path": str(onnx_path.resolve()),
        "model_sha256": model_sha,
        "batches": [
            {
                "name": b["name"],
                "shape": b["shape"],
                "values": b["values"],
                "expected_ports": b["expected_ports"],
            }
            for b in verified
        ],
    }
    proc = subprocess.run(
        ["node", str(WEB_SCRIPT)],
        input=json.dumps(payload).encode("utf-8"),
        capture_output=True,
        cwd=ROOT,
        timeout=timeout,
    )
    stdout = proc.stdout.decode("utf-8", errors="replace").strip()
    stderr = proc.stderr.decode("utf-8", errors="replace").strip()
    if not stdout:
        raise ValueError(f"Brak wyjścia JSON z text9_web.mjs (rc={proc.returncode}): {stderr}")
    web_report = json.loads(stdout)
    web_batches = web_report.get("batches")
    if not isinstance(web_batches, list) or len(web_batches) != len(verified):
        raise ValueError(
            f"Niekompletny raport z text9_web.mjs: oczekiwano {len(verified)} partii, "
            f"otrzymano {len(web_batches) if isinstance(web_batches, list) else 'brak'}."
        )
    merged_batches = []
    for py_b, web_b in zip(verified, web_batches, strict=True):
        if (
            not isinstance(web_b, dict)
            or web_b.get("name") != py_b["name"]
            or web_b.get("rows") != py_b["shape"][0]
            or web_b.get("ports_checked") != len(py_b["expected_ports"])
        ):
            raise ValueError(
                f"Niezgodne metadane partii z text9_web.mjs dla {py_b['name']!r}."
            )
        item = {
            "name": py_b["name"],
            "rows": py_b["shape"][0],
            "ports_checked": web_b["ports_checked"],
            "ok": bool(web_b.get("ok")),
            "elapsed_ms": web_b.get("elapsed_ms"),
            "decoded": py_b["decoded"],
        }
        if "mismatches" in web_b:
            item["mismatches"] = web_b["mismatches"]
        merged_batches.append(item)
    ok = (
        proc.returncode == 0
        and bool(web_report.get("ok"))
        and all(b["ok"] for b in merged_batches)
    )
    result: dict[str, Any] = {
        "ok": ok,
        "model_path": onnx_path.as_posix(),
        "model_sha256": model_sha,
        "python_st_onnx_ok": True,
        "web_checked": True,
        "init_ms": web_report.get("init_ms"),
        "output_names": web_report.get("output_names"),
        "total_rows": total_rows,
        "total_ports": total_ports,
        "batches": merged_batches,
    }
    if not ok and web_report.get("error"):
        result["error"] = web_report["error"]
    return result


def _format_human(report: dict[str, Any]) -> str:
    mode = "Python + Chromium ORT-Web" if report["web_checked"] else "tylko Python"
    lines = [
        f"Model: {report['model_path']} (sha256 {report['model_sha256'][:12]})",
        f"Zakres: {mode} · rekordy: {report['total_rows']} · porty: {report['total_ports']}",
    ]
    if report.get("init_ms") is not None:
        lines.append(f"Start sesji WASM: {report['init_ms']:.2f} ms")
    for batch in report["batches"]:
        status = "OK" if batch["ok"] else "BŁĄD"
        timing = f", {batch['elapsed_ms']:.2f} ms" if batch.get("elapsed_ms") is not None else ""
        lines.append(f"  [{status}] {batch['name']} (B={batch['rows']}, porty={batch['ports_checked']}{timing})")
        if batch["name"].startswith("custom_text_"):
            for row in batch["decoded"]:
                orig = row.get("original", "?")
                win = row.get("winner", orig)
                lines.append(f"      {orig} -> {win} ({row['decision']}, status={row['status']})")
    if report.get("error"):
        lines.append(f"Błąd: {report['error']}")
    lines.append("OK" if report["ok"] else "NIEZALICZONY")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--model-onnx", type=Path)
    parser.add_argument("--text", action="append", default=[], help="Własne polskie zdanie do sprawdzenia")
    parser.add_argument("--text-file", type=Path, help="Plik tekstowy UTF-8 do sprawdzenia")
    parser.add_argument("--cases-json", type=Path, help="Plik JSON z listą {name, rows: [[12 liczb], ...]}")
    parser.add_argument("--skip-browser", action="store_true", help="Sprawdź tylko zgodność w Pythonie")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        texts = list(args.text)
        if args.text_file is not None:
            texts.append(args.text_file.read_text(encoding="utf-8-sig"))
        report = run_web_check(
            model_dir=args.model_dir,
            model_onnx=args.model_onnx,
            texts=texts,
            cases_json=args.cases_json,
            skip_browser=args.skip_browser,
            timeout=args.timeout,
        )
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(_format_human(report))
        return 0 if report["ok"] else 1
    except (OSError, ValueError, KeyError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        else:
            print(f"text9_web: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
