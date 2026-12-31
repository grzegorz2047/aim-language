"""Etap 7.5: powtarzalne pakiety oceny, wersjonowanie i ręczne dane kontrolne."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA_VERSION = 1
PACK_FORMAT = "aim.eval_pack/1"
MAX_PACK_BYTES = 8 * 1024 * 1024
TEXT_EXTENSIONS = frozenset({".aim", ".txt", ".csv", ".tsv", ".json", ".md"})
RESERVED_ROLES = frozenset({"source", "weights", "model_safetensors", "model_onnx"})
REQUIRED_EXTENSIONS = {
    "source": ".aim",
    "model_safetensors": ".safetensors",
    "model_onnx": ".onnx",
}


def _is_int(value: Any) -> bool:
    return type(value) is int


def _require_bytes_list(values: Any, label: str) -> list[int]:
    if not isinstance(values, list) or not all(_is_int(v) and 0 <= v <= 255 for v in values):
        raise ValueError(f"{label}: oczekiwano listy bajtów 0…255.")
    return values


def sha256_file(path: str | Path, *, text_lf: bool = False) -> tuple[str, int]:
    """Zwróć (skrót SHA-256 hex, rozmiar pliku w bajtach).

    Dla text_lf=True normalizuje CRLF -> LF przed haszowaniem, aby pakiety
    tekstowe były odtwarzalne między Windows (CRLF) i Linux (LF).
    """
    file_path = Path(path)
    if text_lf:
        raw = file_path.read_bytes().replace(b"\r\n", b"\n")
        return sha256(raw).hexdigest(), len(raw)
    digest = sha256()
    size = 0
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _format_ref_path(path: Path, base_dir: Path | None) -> str:
    resolved = path.resolve()
    if base_dir is not None:
        try:
            rel = os.path.relpath(resolved, base_dir.resolve())
            return Path(rel).as_posix()
        except ValueError:
            pass
    return resolved.as_posix()


def _resolve_ref_path(raw: str, base_dir: Path) -> Path:
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    return (base_dir / candidate).resolve()


def decode_case_input(case: dict[str, Any]) -> bytes:
    """Zdekoduj wejście ręcznego przypadku kontrolnego do surowych bajtów."""
    present = [key for key in ("input_bytes", "input_hex", "one_hot_indices") if key in case]
    if len(present) != 1:
        raise ValueError(
            f"Przypadek {case.get('id', '?')!r}: podaj dokładnie jedno z pól "
            "input_bytes, input_hex albo one_hot_indices."
        )
    key = present[0]
    if key == "input_bytes":
        return bytes(_require_bytes_list(case["input_bytes"], "input_bytes"))
    if key == "input_hex":
        raw = case["input_hex"]
        if not isinstance(raw, str):
            raise ValueError("input_hex musi być napisem.")
        try:
            return bytes.fromhex(raw)
        except ValueError as exc:
            raise ValueError("Niepoprawny zapis szesnastkowy input_hex.") from exc
    spec = case["one_hot_indices"]
    if not isinstance(spec, dict):
        raise ValueError("one_hot_indices musi być obiektem z polami indices i alphabet_size.")
    indices = spec.get("indices")
    alpha = spec.get("alphabet_size")
    if not _is_int(alpha) or not 1 <= alpha <= 256:
        raise ValueError("alphabet_size musi należeć do zakresu 1…256.")
    if not isinstance(indices, list) or not indices or not all(_is_int(i) and 0 <= i < alpha for i in indices):
        raise ValueError(f"indices: oczekiwano niepustej listy liczb 0…{alpha - 1}.")
    out = bytearray(len(indices) * alpha)
    for pos, idx in enumerate(indices):
        out[pos * alpha + idx] = 1
    return bytes(out)


def _record_artifact(
    path: str | Path,
    role: str,
    base_dir: Path | None,
    *,
    version: str | None = None,
) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"Brak pliku artefaktu ({role}): {file_path}")
    expected_ext = REQUIRED_EXTENSIONS.get(role)
    if expected_ext is not None and file_path.suffix.lower() != expected_ext:
        raise ValueError(f"Artefakt {role} wymaga pliku z rozszerzeniem {expected_ext}: {file_path}")
    is_text = file_path.suffix.lower() in TEXT_EXTENSIONS
    hash_mode = "text-lf" if is_text else "raw"
    digest, size = sha256_file(file_path, text_lf=is_text)
    entry: dict[str, Any] = {
        "role": role,
        "path": _format_ref_path(file_path, base_dir),
        "sha256": digest,
        "bytes": size,
        "hash_mode": hash_mode,
    }
    if version is not None:
        if not isinstance(version, str) or not version.strip():
            raise ValueError(f"Wersja artefaktu ({role}) musi być niepustym napisem.")
        entry["version"] = version.strip()
    return entry


def _normalize_case(case: dict[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(case, dict):
        raise ValueError(f"Przypadek #{index} musi być obiektem JSON.")
    case_id = case.get("id")
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError(f"Przypadek #{index}: brak niepustego pola id.")
    if case.get("origin") != "manual":
        raise ValueError(f"Przypadek {case_id!r}: pole origin musi mieć wartość 'manual'.")
    description = case.get("description", "")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(f"Przypadek {case_id!r}: podaj opis oczekiwanej odpowiedzi.")
    # Walidacja formatu wejścia.
    decode_case_input(case)
    expected_bytes = _require_bytes_list(case.get("expected_bytes"), f"expected_bytes ({case_id})")
    expected_status = case.get("expected_status", 0)
    if not _is_int(expected_status) or expected_status < 0:
        raise ValueError(f"Przypadek {case_id!r}: expected_status musi być nieujemną liczbą całkowitą.")
    clean: dict[str, Any] = {
        "id": case_id.strip(),
        "origin": "manual",
        "description": description.strip(),
        "expected_bytes": expected_bytes,
        "expected_status": expected_status,
    }
    for key in ("input_bytes", "input_hex", "one_hot_indices"):
        if key in case:
            clean[key] = case[key]
    return clean


def build_pack(
    *,
    name: str,
    version: str = "1.0",
    seed: int,
    preparation: dict[str, Any],
    artifacts: dict[str, Any],
    cases: list[dict[str, Any]],
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Zbuduj manifest pakietu oceny AIM 7.5 ze skrótami SHA-256 wszystkich zależności."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Nazwa pakietu musi być niepustym napisem.")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Wersja pakietu musi być niepustym napisem.")
    if not _is_int(seed):
        raise ValueError("Ziarno (seed) musi być liczbą całkowitą.")
    if not isinstance(preparation, dict) or not preparation:
        raise ValueError("Pole preparation musi być niepustym opisem przygotowania danych.")
    if not isinstance(artifacts, dict):
        raise ValueError("Pole artifacts musi być obiektem.")
    for required in ("source", "model_safetensors", "model_onnx"):
        if not artifacts.get(required):
            raise ValueError(f"Brak wymaganego artefaktu: {required}.")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Podaj co najmniej jeden ręczny przypadek kontrolny.")

    base = Path(base_dir).resolve() if base_dir is not None else None
    recorded: dict[str, Any] = {}
    for key in ("source", "model_safetensors", "model_onnx", "weights"):
        raw = artifacts.get(key)
        if raw is None:
            continue
        if isinstance(raw, dict):
            recorded[key] = _record_artifact(raw["path"], key, base, version=raw.get("version"))
        else:
            recorded[key] = _record_artifact(raw, key, base)
    for list_key in ("dictionaries", "datasets"):
        items = artifacts.get(list_key) or []
        if not isinstance(items, list):
            raise ValueError(f"Pole artifacts.{list_key} musi być listą.")
        recorded_list = []
        for idx, item in enumerate(items):
            if isinstance(item, dict):
                role = item.get("role") or f"{list_key}[{idx}]"
                if role in RESERVED_ROLES:
                    raise ValueError(
                        f"Zarezerwowana rola {role!r} nie może być użyta w artifacts.{list_key}."
                    )
                recorded_list.append(_record_artifact(item["path"], role, base, version=item.get("version")))
            else:
                recorded_list.append(_record_artifact(item, f"{list_key}[{idx}]", base))
        recorded[list_key] = recorded_list
    all_roles = [role for role, _ in _iter_artifact_entries(recorded)]
    if len(set(all_roles)) != len(all_roles):
        raise ValueError("Powtórzona nazwa roli w artifacts pakietu oceny.")

    clean_cases = [_normalize_case(case, idx) for idx, case in enumerate(cases)]
    ids = [c["id"] for c in clean_cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Powtórzone identyfikatory przypadków kontrolnych.")

    return {
        "schema_version": SCHEMA_VERSION,
        "format": PACK_FORMAT,
        "name": name.strip(),
        "version": version.strip(),
        "seed": seed,
        "preparation": preparation,
        "artifacts": recorded,
        "cases": clean_cases,
    }


def save_pack(path: str | Path, pack: dict[str, Any], *, overwrite: bool = False) -> Path:
    dest = Path(path)
    if dest.exists() and not overwrite:
        raise ValueError(f"Plik pakietu już istnieje: {dest}. Podaj nową nazwę.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(pack, ensure_ascii=False, indent=2) + "\n"
    mode = "w" if overwrite else "x"
    with dest.open(mode, encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return dest


def _iter_artifact_entries(artifacts: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    entries: list[tuple[str, dict[str, Any]]] = []
    for key in ("source", "weights", "model_safetensors", "model_onnx"):
        if key in artifacts and artifacts[key] is not None:
            entries.append((key, artifacts[key]))
    for list_key in ("dictionaries", "datasets"):
        items = artifacts.get(list_key) or []
        if not isinstance(items, list):
            raise ValueError(f"Pole artifacts.{list_key} musi być listą.")
        for idx, item in enumerate(items):
            role = item.get("role") if isinstance(item, dict) and item.get("role") else f"{list_key}[{idx}]"
            if role in RESERVED_ROLES:
                raise ValueError(
                    f"Zarezerwowana rola {role!r} nie może być użyta w artifacts.{list_key}."
                )
            entries.append((role, item))
    return entries


def _run_artifact(artifact: Any, data: bytes) -> tuple[list[int], int]:
    arr = np.frombuffer(data, dtype=np.uint8)
    if artifact.single:
        if len(arr) != artifact.width:
            raise ValueError(f"Program wymaga dokładnie {artifact.width} bajtów wejścia (otrzymano {len(arr)}).")
        ports = artifact.run(arr)
    else:
        if len(arr) != artifact.width:
            raise ValueError(f"Rekord wymaga dokładnie {artifact.width} bajtów wejścia (otrzymano {len(arr)}).")
        ports = artifact.run(arr[None])
    out, status, _ = artifact.result(ports, 0)
    return list(out), int(status)


def verify_pack(pack_path: str | Path, *, base_dir: str | Path | None = None) -> dict[str, Any]:
    """Zweryfikuj integralność plików i zgodność obu wykonawców z ręcznymi przypadkami."""
    path = Path(pack_path)
    if not path.is_file():
        raise ValueError(f"Nie znaleziono pliku pakietu: {path}")
    if path.stat().st_size > MAX_PACK_BYTES:
        raise ValueError("Plik pakietu przekracza limit 8 MiB.")
    try:
        pack = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"Uszkodzony JSON pakietu oceny: {exc}") from exc

    if not isinstance(pack, dict):
        raise ValueError("Manifest pakietu musi być obiektem JSON.")
    if pack.get("schema_version") != SCHEMA_VERSION or pack.get("format") != PACK_FORMAT:
        raise ValueError(f"Nieobsługiwana wersja schematu pakietu (oczekiwano {PACK_FORMAT}).")
    if not isinstance(pack.get("name"), str) or not pack["name"].strip():
        raise ValueError("Brak nazwy pakietu.")
    if not _is_int(pack.get("seed")):
        raise ValueError("Brak poprawnego ziarna (seed) w pakiecie.")
    if not isinstance(pack.get("preparation"), dict) or not pack["preparation"]:
        raise ValueError("Brak opisu przygotowania danych (preparation) w pakiecie.")
    artifacts = pack.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("Brak sekcji artifacts w pakiecie.")
    for required in ("source", "model_safetensors", "model_onnx"):
        if required not in artifacts or not isinstance(artifacts[required], dict):
            raise ValueError(f"Brak wymaganego wpisu artifacts.{required}.")
    raw_cases = pack.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Pakiet musi zawierać co najmniej jeden ręczny przypadek kontrolny.")
    cases = [_normalize_case(case, idx) for idx, case in enumerate(raw_cases)]

    artifact_entries = _iter_artifact_entries(artifacts)
    all_roles = [role for role, _ in artifact_entries]
    if len(set(all_roles)) != len(all_roles):
        raise ValueError("Powtórzona nazwa roli w artifacts pakietu oceny.")

    base = Path(base_dir).resolve() if base_dir is not None else path.resolve().parent
    artifact_checks: list[dict[str, Any]] = []
    missing_files = 0
    version_mismatches = 0
    artifacts_ok = 0

    for role, entry in artifact_entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not isinstance(entry.get("sha256"), str):
            raise ValueError(f"Niepoprawny wpis artefaktu: {role}.")
        target = _resolve_ref_path(entry["path"], base)
        expected_ext = REQUIRED_EXTENSIONS.get(role)
        if expected_ext is not None and target.suffix.lower() != expected_ext:
            raise ValueError(f"Artefakt {role} wymaga pliku z rozszerzeniem {expected_ext}: {entry['path']}")
        expected_sha = entry["sha256"].lower()
        if not target.is_file():
            missing_files += 1
            artifact_checks.append({
                "role": role,
                "path": entry["path"],
                "ok": False,
                "kind": "missing",
                "expected_sha256": expected_sha,
            })
            continue
        hash_mode = entry.get("hash_mode", "raw")
        if hash_mode not in ("raw", "text-lf"):
            raise ValueError(f"Nieznany tryb skrótu hash_mode={hash_mode!r} dla artefaktu {role}.")
        actual_sha, actual_size = sha256_file(target, text_lf=(hash_mode == "text-lf"))
        if actual_sha != expected_sha:
            version_mismatches += 1
            artifact_checks.append({
                "role": role,
                "path": entry["path"],
                "ok": False,
                "kind": "sha256_mismatch",
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "bytes": actual_size,
            })
            continue
        artifacts_ok += 1
        item: dict[str, Any] = {
            "role": role,
            "path": entry["path"],
            "ok": True,
            "kind": "ok",
            "sha256": actual_sha,
            "bytes": actual_size,
        }
        if "version" in entry:
            item["version"] = entry["version"]
        artifact_checks.append(item)

    case_results: list[dict[str, Any]] = []
    cases_passed = 0
    common_bugs = 0
    executor_mismatches = 0
    execution_errors = 0

    # Pobieramy ścieżki wyłącznie z dedykowanych pól, nigdy ze współdzielonego słownika ról.
    st_path = _resolve_ref_path(artifacts["model_safetensors"]["path"], base)
    onnx_path = _resolve_ref_path(artifacts["model_onnx"]["path"], base)
    if st_path.resolve() == onnx_path.resolve():
        raise ValueError("model_safetensors i model_onnx muszą wskazywać różne pliki.")
    if st_path.is_file() and onnx_path.is_file():
        from aim_lang.records.extensions import Artifact

        st_art = None
        onnx_art = None
        load_error: str | None = None
        try:
            st_art = Artifact(st_path.read_bytes(), ".safetensors")
            onnx_art = Artifact(onnx_path.read_bytes(), ".onnx")
        except (ValueError, KeyError, OSError) as exc:
            load_error = str(exc)

        if load_error is not None:
            execution_errors = len(cases)
            for case in cases:
                case_results.append({
                    "id": case["id"],
                    "description": case["description"],
                    "ok": False,
                    "kind": "load_error",
                    "error": load_error,
                })
        else:
            assert st_art is not None and onnx_art is not None
            for case in cases:
                data = decode_case_input(case)
                exp_bytes = case["expected_bytes"]
                exp_status = case["expected_status"]
                try:
                    st_bytes, st_status = _run_artifact(st_art, data)
                    onnx_bytes, onnx_status = _run_artifact(onnx_art, data)
                except Exception as exc:
                    execution_errors += 1
                    case_results.append({
                        "id": case["id"],
                        "description": case["description"],
                        "ok": False,
                        "kind": "runtime_error",
                        "error": str(exc),
                    })
                    continue

                st_match = st_bytes == exp_bytes and st_status == exp_status
                onnx_match = onnx_bytes == exp_bytes and onnx_status == exp_status
                exec_equal = st_bytes == onnx_bytes and st_status == onnx_status
                if st_match and onnx_match:
                    cases_passed += 1
                    case_results.append({
                        "id": case["id"],
                        "description": case["description"],
                        "ok": True,
                        "kind": "ok",
                        "expected_bytes": exp_bytes,
                        "expected_status": exp_status,
                        "actual_bytes": st_bytes,
                        "actual_status": st_status,
                    })
                elif exec_equal:
                    common_bugs += 1
                    case_results.append({
                        "id": case["id"],
                        "description": case["description"],
                        "ok": False,
                        "kind": "common_bug",
                        "expected_bytes": exp_bytes,
                        "expected_status": exp_status,
                        "safetensors": {"bytes": st_bytes, "status": st_status},
                        "onnx": {"bytes": onnx_bytes, "status": onnx_status},
                    })
                else:
                    executor_mismatches += 1
                    case_results.append({
                        "id": case["id"],
                        "description": case["description"],
                        "ok": False,
                        "kind": "executor_mismatch",
                        "expected_bytes": exp_bytes,
                        "expected_status": exp_status,
                        "safetensors": {"bytes": st_bytes, "status": st_status, "matches_expected": st_match},
                        "onnx": {"bytes": onnx_bytes, "status": onnx_status, "matches_expected": onnx_match},
                    })
    else:
        for case in cases:
            case_results.append({
                "id": case["id"],
                "description": case["description"],
                "ok": False,
                "kind": "skipped_missing_model",
            })

    summary = {
        "artifacts_total": len(artifact_checks),
        "artifacts_ok": artifacts_ok,
        "missing_files": missing_files,
        "version_mismatches": version_mismatches,
        "cases_total": len(cases),
        "cases_passed": cases_passed,
        "common_bugs": common_bugs,
        "executor_mismatches": executor_mismatches,
        "execution_errors": execution_errors,
    }
    ok = (
        missing_files == 0
        and version_mismatches == 0
        and cases_passed == len(cases)
        and common_bugs == 0
        and executor_mismatches == 0
        and execution_errors == 0
    )
    return {
        "ok": ok,
        "schema_version": SCHEMA_VERSION,
        "format": PACK_FORMAT,
        "name": pack["name"],
        "version": pack.get("version", ""),
        "seed": pack["seed"],
        "preparation": pack["preparation"],
        "artifact_checks": artifact_checks,
        "case_results": case_results,
        "summary": summary,
    }
