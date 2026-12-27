"""Lokalny, anonimowy protokół próby użytkowników AIM 8.9 (bez treści osobistych i bez symulacji)."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import sys
from typing import Any


HERE = Path(__file__).resolve().parent
DEFAULT_TASKS_PATH = HERE / "tasks.json"

TASKS_SCHEMA = "aim.usability9.tasks/1"
SESSION_SCHEMA = "aim.usability9.session/1"
WORKFLOWS = ("manual_baseline", "aim_text_studio")
SETS = ("set_a", "set_b")
PARTICIPANT_RE = re.compile(r"^P[0-9]{2,4}$")
CHECKLIST_RE = re.compile(r"^\s*[-*]\s*\[[ xX]\]\s*(.+?)\s*$")
WORD_RE = re.compile(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]+")

ALLOWED_SESSION_KEYS = frozenset({
    "schema",
    "origin",
    "participant_id",
    "cell",
    "offline_verified",
    "app_version",
    "runs",
})
ALLOWED_RUN_KEYS = frozenset({
    "position",
    "workflow",
    "set",
    "duration_s",
    "reverted_edits",
    "missed_tasks",
    "false_negation_promises",
    "remaining_diacritic_errors",
})
METRICS = (
    "duration_s",
    "reverted_edits",
    "missed_tasks",
    "false_negation_promises",
    "remaining_diacritic_errors",
)
CROSSOVER_CELLS = (
    {"cell": 0, "order": [("manual_baseline", "set_a"), ("aim_text_studio", "set_b")]},
    {"cell": 1, "order": [("aim_text_studio", "set_a"), ("manual_baseline", "set_b")]},
    {"cell": 2, "order": [("manual_baseline", "set_b"), ("aim_text_studio", "set_a")]},
    {"cell": 3, "order": [("aim_text_studio", "set_b"), ("manual_baseline", "set_a")]},
)


def sha256_text_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return sha256(raw).hexdigest()


def _load_tasks(tasks_path: Path = DEFAULT_TASKS_PATH) -> dict[str, Any]:
    data = json.loads(tasks_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("schema") != TASKS_SCHEMA:
        raise ValueError(f"Niepoprawny schemat pliku zadań (oczekiwano {TASKS_SCHEMA}).")
    return data


def _require_participant_id(participant_id: Any) -> str:
    if not isinstance(participant_id, str) or not PARTICIPANT_RE.fullmatch(participant_id):
        raise ValueError(
            "Identyfikator uczestnika musi być anonimowym kodem P01…P9999 (bez imion, maili i spacji)."
        )
    return participant_id


def _is_nonneg_number(value: Any, *, allow_float: bool = False) -> bool:
    if type(value) is bool:
        return False
    if type(value) is int:
        return value >= 0
    if allow_float and type(value) is float:
        return value >= 0.0 and value == value and value != float("inf")
    return False


def generate_schedule(participants: int) -> dict[str, Any]:
    """Wygeneruj zbalansowany harmonogram 4-komórkowy (AB/BA × set_a/set_b)."""
    if type(participants) is not int or not 1 <= participants <= 9999:
        raise ValueError("Liczba uczestników musi należeć do zakresu 1…9999.")
    width = max(2, len(str(participants)))
    assignments = []
    counts = [0, 0, 0, 0]
    for i in range(participants):
        cell_idx = i % 4
        counts[cell_idx] += 1
        pid = f"P{i + 1:0{width}d}"
        cell = CROSSOVER_CELLS[cell_idx]
        assignments.append({
            "participant_id": pid,
            "cell": cell_idx,
            "runs": [
                {"position": pos, "workflow": wf, "set": st}
                for pos, (wf, st) in enumerate(cell["order"], 1)
            ],
        })
    return {
        "schema": "aim.usability9.schedule/1",
        "participants": participants,
        "cell_counts": counts,
        "balanced": participants >= 4 and participants % 4 == 0,
        "assignments": assignments,
    }


def init_session(participant_id: str, cell: int, *, app_version: str = "") -> dict[str, Any]:
    """Utwórz pusty anonimowy szablon sesji (bez wyników symulowanych)."""
    pid = _require_participant_id(participant_id)
    if type(cell) is not int or not 0 <= cell <= 3:
        raise ValueError("Numer komórki musi należeć do zakresu 0…3.")
    if not isinstance(app_version, str):
        raise ValueError("app_version musi być napisem.")
    order = CROSSOVER_CELLS[cell]["order"]
    return {
        "schema": SESSION_SCHEMA,
        "origin": "human",
        "participant_id": pid,
        "cell": cell,
        "offline_verified": False,
        "app_version": app_version.strip(),
        "runs": [
            {
                "position": pos,
                "workflow": wf,
                "set": st,
                "duration_s": None,
                "reverted_edits": None,
                "missed_tasks": None,
                "false_negation_promises": None,
                "remaining_diacritic_errors": None,
            }
            for pos, (wf, st) in enumerate(order, 1)
        ],
    }


def score_markdown(
    set_name: str,
    markdown_text: str,
    *,
    tasks_path: Path = DEFAULT_TASKS_PATH,
) -> dict[str, Any]:
    """Oceń eksport Markdown względem rubryki — bez zachowywania treści użytkownika."""
    if set_name not in SETS:
        raise ValueError("Wybierz zestaw set_a albo set_b.")
    tasks_doc = _load_tasks(tasks_path)
    spec = tasks_doc["sets"][set_name]
    source_path = (tasks_path.resolve().parent / spec["file"]).resolve()
    if not source_path.is_file():
        raise ValueError(f"Brak pliku źródłowego zestawu: {spec['file']}")
    actual_sha = sha256_text_lf(source_path)
    if actual_sha != spec["sha256"]:
        raise ValueError(f"Zmieniono plik zestawu {spec['file']} (niezgodny skrót SHA-256).")

    checklist_items = [m.group(1).lower() for line in markdown_text.splitlines() if (m := CHECKLIST_RE.match(line))]
    missed_task_ids: list[str] = []
    for task in spec["expected_tasks"]:
        kws = [kw.lower() for kw in task["required_keywords"]]
        if not any(all(kw in item for kw in kws) for item in checklist_items):
            missed_task_ids.append(task["id"])

    false_negation_ids: list[str] = []
    for trap in spec["negation_traps"]:
        kws = [kw.lower() for kw in trap["trap_keywords"]]
        if any(all(kw in item for kw in kws) for item in checklist_items):
            false_negation_ids.append(trap["id"])

    checklist_text = "\n".join(checklist_items)
    remaining_targets = {t["wrong_ascii"].lower() for t in spec["diacritic_targets"]}
    # Mierzymy braki diakrytyków wyłącznie na liniach listy zadań, aby zakres był identyczny
    # dla pracy ręcznej (sama lista) i eksportu aim text studio (lista + tło/pytania/decyzje).
    checklist_words = [w.lower() for w in WORD_RE.findall(checklist_text)]
    remaining_count = sum(1 for w in checklist_words if w in remaining_targets)
    full_words = [w.lower() for w in WORD_RE.findall(markdown_text)]
    full_remaining_count = sum(1 for w in full_words if w in remaining_targets)

    return {
        "set": set_name,
        "checklist_count": len(checklist_items),
        "missed_tasks": len(missed_task_ids),
        "missed_task_ids": missed_task_ids,
        "false_negation_promises": len(false_negation_ids),
        "false_negation_ids": false_negation_ids,
        "remaining_diacritic_errors": remaining_count,
        "diacritic_scope": "checklist_only",
        "full_document_diacritic_errors": full_remaining_count,
    }


def _validate_session(data: Any, path: Path) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"{path}: sesja musi być obiektem JSON.")
    extra = set(data) - ALLOWED_SESSION_KEYS
    if extra:
        raise ValueError(f"{path}: niedozwolone pola (ryzyko danych osobistych): {sorted(extra)}.")
    if data.get("schema") != SESSION_SCHEMA:
        raise ValueError(f"{path}: niepoprawny schemat (oczekiwano {SESSION_SCHEMA}).")
    if data.get("origin") != "human":
        raise ValueError(f"{path}: pole origin musi mieć wartość 'human' (bez symulowanych wyników).")
    _require_participant_id(data.get("participant_id"))
    cell = data.get("cell")
    if type(cell) is not int or not 0 <= cell <= 3:
        raise ValueError(f"{path}: pole cell musi należeć do zakresu 0…3.")
    if type(data.get("offline_verified")) is not bool:
        raise ValueError(f"{path}: pole offline_verified musi być bool.")
    if not isinstance(data.get("app_version", ""), str):
        raise ValueError(f"{path}: pole app_version musi być napisem.")
    runs = data.get("runs")
    if not isinstance(runs, list) or len(runs) != 2:
        raise ValueError(f"{path}: wymagane są dokładnie 2 przebiegi (runs).")
    expected_order = CROSSOVER_CELLS[cell]["order"]
    seen_wf, seen_sets, seen_pos = set(), set(), set()
    for idx, run in enumerate(runs):
        if not isinstance(run, dict):
            raise ValueError(f"{path}: przebieg #{idx} musi być obiektem.")
        r_extra = set(run) - ALLOWED_RUN_KEYS
        if r_extra:
            raise ValueError(f"{path}: niedozwolone pola w runs[{idx}]: {sorted(r_extra)}.")
        pos, wf, st = run.get("position"), run.get("workflow"), run.get("set")
        if pos not in (1, 2) or wf not in WORKFLOWS or st not in SETS:
            raise ValueError(f"{path}: niepoprawny position/workflow/set w runs[{idx}].")
        if (wf, st) != expected_order[pos - 1]:
            raise ValueError(
                f"{path}: niezgodność z komórką {cell} w runs[{idx}]: "
                f"pozycja {pos} wymaga {expected_order[pos - 1]}, podano ({wf!r}, {st!r})."
            )
        seen_pos.add(pos)
        seen_wf.add(wf)
        seen_sets.add(st)
        for metric in METRICS:
            val = run.get(metric)
            if not _is_nonneg_number(val, allow_float=(metric == "duration_s")):
                raise ValueError(f"{path}: brak lub błędna wartość metryki {metric} w runs[{idx}].")
        if run["missed_tasks"] > 4:
            raise ValueError(f"{path}: missed_tasks w runs[{idx}] przekracza maksymalną wartość 4.")
        if run["false_negation_promises"] > 2:
            raise ValueError(f"{path}: false_negation_promises w runs[{idx}] przekracza maksymalną wartość 2.")
    if seen_pos != {1, 2} or seen_wf != set(WORKFLOWS) or seen_sets != set(SETS):
        raise ValueError(f"{path}: sesja musi obejmować oba tryby pracy i oba zestawy (set_a, set_b).")
    return data


def _aggregate_subset(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    by_wf: dict[str, dict[str, Any]] = {}
    for wf in WORKFLOWS:
        wf_stats: dict[str, Any] = {}
        for metric in METRICS:
            vals = [float(r[metric]) for s in sessions for r in s["runs"] if r["workflow"] == wf]
            wf_stats[metric] = {
                "median": round(median(vals), 3),
                "min": round(min(vals), 3),
                "max": round(max(vals), 3),
            }
        by_wf[wf] = wf_stats

    paired: dict[str, float] = {}
    for metric in METRICS:
        deltas = []
        for s in sessions:
            m_map = {r["workflow"]: float(r[metric]) for r in s["runs"]}
            deltas.append(m_map["aim_text_studio"] - m_map["manual_baseline"])
        paired[metric] = round(median(deltas), 3)
    return {"count": len(sessions), "by_workflow": by_wf, "paired_median_delta_studio_minus_manual": paired}


def summarize_sessions(session_paths: list[Path]) -> dict[str, Any]:
    """Zbuduj anonimowe podsumowanie wyników wyłącznie z zatwierdzonych sesji ludzi."""
    sessions: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    cell_counts = [0, 0, 0, 0]

    for path in session_paths:
        p = Path(path)
        if not p.is_file():
            raise ValueError(f"Nie znaleziono pliku sesji: {p}")
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        valid = _validate_session(data, p)
        pid = valid["participant_id"]
        if pid in seen_ids:
            raise ValueError(f"Powtórzony identyfikator uczestnika: {pid}.")
        seen_ids.add(pid)
        cell_counts[valid["cell"]] += 1
        sessions.append(valid)

    total = len(sessions)
    offline_sessions = [s for s in sessions if s["offline_verified"]]
    balanced = total >= 4 and len(set(cell_counts)) == 1
    if total == 0:
        status = "no_human_sessions"
    elif not balanced:
        status = "unbalanced_or_small"
    else:
        status = "ready"

    result: dict[str, Any] = {
        "schema": "aim.usability9.summary/1",
        "status": status,
        "participants_total": total,
        "offline_verified_count": len(offline_sessions),
        "cell_counts": cell_counts,
        "balanced": balanced,
        "all_sessions": _aggregate_subset(sessions) if sessions else None,
        "offline_only": _aggregate_subset(offline_sessions) if offline_sessions else None,
    }
    return result


def format_summary_markdown(summary: dict[str, Any]) -> str:
    """Sformatuj anonimowe podsumowanie Markdown (zero danych osobowych i cytatów)."""
    if summary["participants_total"] == 0:
        return (
            "# Podsumowanie próby użytkowników 8.9\n\n"
            "Brak wyników osób testujących — protokół gotowy do użycia po wydaniu kandydującym.\n"
        )
    lines = [
        "# Podsumowanie próby użytkowników 8.9 (anonimowe)",
        "",
        f"- Status: `{summary['status']}`",
        f"- Uczestnicy: **{summary['participants_total']}** "
        f"(zweryfikowane offline: **{summary['offline_verified_count']}**)",
        f"- Rozkład komórek (0–3): `{summary['cell_counts']}` (zbalansowane: `{summary['balanced']}`)",
        "",
        "| Wskaźnik | Ręcznie (mediana) | `aim text studio` (mediana) | Różnica sparowana (`studio − ręcznie`) |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "duration_s": "Czas [s]",
        "reverted_edits": "Cofnięte poprawki",
        "missed_tasks": "Przeoczone zadania",
        "false_negation_promises": "Fałszywe obietnice (przeczenia)",
        "remaining_diacritic_errors": "Pozostałe braki diakrytyków",
    }
    agg = summary["all_sessions"]
    for metric in METRICS:
        m_val = agg["by_workflow"]["manual_baseline"][metric]["median"]
        s_val = agg["by_workflow"]["aim_text_studio"][metric]["median"]
        d_val = agg["paired_median_delta_studio_minus_manual"][metric]
        lines.append(f"| {labels[metric]} | {m_val:.3f} | {s_val:.3f} | {d_val:+.3f} |")
    lines.append("")
    lines.append("Wartości ujemne różnicy oznaczają poprawę względem pracy ręcznej.")
    if summary["offline_only"] is not None:
        lines.extend([
            "",
            f"## Wyłącznie sesje zweryfikowane offline (`offline_verified = true`, n = {summary['offline_only']['count']})",
            "",
            "| Wskaźnik | Ręcznie (mediana) | `aim text studio` (mediana) | Różnica sparowana (`studio − ręcznie`) |",
            "|---|---:|---:|---:|",
        ])
        off = summary["offline_only"]
        for metric in METRICS:
            m_val = off["by_workflow"]["manual_baseline"][metric]["median"]
            s_val = off["by_workflow"]["aim_text_studio"][metric]["median"]
            d_val = off["paired_median_delta_studio_minus_manual"][metric]
            lines.append(f"| {labels[metric]} | {m_val:.3f} | {s_val:.3f} | {d_val:+.3f} |")
    else:
        lines.extend(["", "Brak sesji z potwierdzonym `offline_verified = true`."])
    return "\n".join(lines) + "\n"


def _write_new(path: Path, content: str) -> Path:
    if path.exists():
        raise ValueError(f"Plik już istnieje: {path}. Podaj nową nazwę.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sched = sub.add_parser("schedule", help="Zbalansowany harmonogram 4-komórkowy")
    p_sched.add_argument("--participants", type=int, default=8)
    p_sched.add_argument("--json", action="store_true")

    p_init = sub.add_parser("init-session", help="Utwórz pusty anonimowy plik sesji")
    p_init.add_argument("--participant", required=True)
    p_init.add_argument("--cell", type=int, required=True)
    p_init.add_argument("--app-version", default="")
    p_init.add_argument("-o", "--output", type=Path, required=True)

    p_score = sub.add_parser("score-markdown", help="Policz błędy w eksportowanym Markdown bez zapisu treści")
    p_score.add_argument("--set", dest="set_name", choices=SETS, required=True)
    p_score.add_argument("markdown", type=Path)
    p_score.add_argument("--tasks", type=Path, default=DEFAULT_TASKS_PATH)
    p_score.add_argument("--json", action="store_true")

    p_sum = sub.add_parser("summarize", help="Anonimowe podsumowanie plików sesji")
    p_sum.add_argument("sessions", nargs="*", type=Path)
    p_sum.add_argument("--format", choices=("md", "json"), default="md")
    p_sum.add_argument("-o", "--output", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "schedule":
            sched = generate_schedule(args.participants)
            if args.json:
                print(json.dumps(sched, ensure_ascii=False, indent=2))
            else:
                print(f"Uczestnicy: {sched['participants']} · komórki: {sched['cell_counts']} · zbalansowane: {sched['balanced']}")
                for row in sched["assignments"]:
                    seq = " → ".join(f"{r['workflow']}({r['set']})" for r in row["runs"])
                    print(f"  {row['participant_id']} [komórka {row['cell']}]: {seq}")
            return 0

        if args.cmd == "init-session":
            session = init_session(args.participant, args.cell, app_version=args.app_version)
            out = _write_new(args.output, json.dumps(session, ensure_ascii=False, indent=2) + "\n")
            print(f"Utworzono pustą sesję: {out}")
            return 0

        if args.cmd == "score-markdown":
            res = score_markdown(args.set_name, args.markdown.read_text(encoding="utf-8-sig"), tasks_path=args.tasks)
            if args.json:
                print(json.dumps(res, ensure_ascii=False, indent=2))
            else:
                print(
                    f"Zestaw {res['set']}: pozycje={res['checklist_count']}, "
                    f"przeoczone={res['missed_tasks']}, fałszywe_przeczenia={res['false_negation_promises']}, "
                    f"braki_diakrytyków={res['remaining_diacritic_errors']}"
                )
            return 0

        summary = summarize_sessions(list(args.sessions))
        output = (
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
            if args.format == "json"
            else format_summary_markdown(summary)
        )
        if args.output is not None:
            _write_new(args.output, output)
            print(f"Zapisano podsumowanie: {args.output}")
        else:
            print(output, end="")
        return 0
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"usability9: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
