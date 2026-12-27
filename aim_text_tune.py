"""Zgoda, dostrajanie zamkniętego słownika, walidacja i wybór wersji."""
from collections import Counter
import json
import os
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile

import numpy as np

from aim_text import Editor
from aim_text_model import ASSETS, PARAMS, artifacts, digest, encode, publish
from aim_text_profile import (_fingerprints, check_splits, editable, edits, plain, verify, words)
from aim_text_train import history_for, history_set, optimize, read_lines


def replace_local(path, data):
    path = Path(path)
    with NamedTemporaryFile("wb", delete=False, dir=path.parent) as tmp:
        name = Path(tmp.name)
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def example(original, accepted):
    verify(original)
    verify(accepted)
    if not original.strip() or plain(original) != plain(accepted):
        raise ValueError("Para może różnić się tylko brakującymi polskimi znakami.")
    left, right = list(words(original)), list(words(accepted))
    selected = []
    revision = digest(original.encode())
    for source, target in zip(left, right, strict=True):
        if source.original != target.original:
            selected.append(dict(start=source.start, end=source.end, original=source.original,
                                 replacement=target.original, source_hash=revision))
    if edits(original, selected) != accepted or not left:
        raise ValueError("Przykład zmienia chroniony fragment lub nie zawiera słów.")
    return {"text": original, "accepted": accepted, "consent": True}


def examples(path):
    rows = []
    path = Path(path)
    if path.stat().st_size > 32*1024*1024:
        raise ValueError("Przekroczono limit 32 MiB dziennika.")
    for line in path.read_text("utf-8-sig").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        if (not isinstance(row, dict) or set(row) != {"text", "accepted", "consent"}
                or row["consent"] is not True):
            raise ValueError("Każdy przykład wymaga osobnego potwierdzenia użycia do nauki.")
        rows.append(example(row["text"], row["accepted"]))
    return rows


def record(path, text, accepted, *, consent=False):
    if consent is not True:
        raise ValueError("Zaznacz „Użyj do nauki” dla tego przykładu.")
    data = examples(path) if Path(path).exists() else []
    data.append(example(text, accepted))
    replace_local(path, b"".join(encode(r)+b"\n" for r in data))
    return len(data)


def forget(path, number):
    data = examples(path)
    if type(number) is not int or not 1 <= number <= len(data):
        raise ValueError("Nie ma takiego numeru przykładu.")
    data.pop(number-1)
    replace_local(path, b"".join(encode(r)+b"\n" for r in data))
    return len(data)


def stats(base, trial, valid):
    """Przed i po na tych samych uszkodzeniach i wierszach. Bez cytatów."""
    results = {}
    gates = []
    for percent in (0, 40, 100):
        records = Counter()
        for truth in valid:
            rng = random.Random("aim89/" + truth)
            damaged = "".join(plain(c) if c != plain(c) and rng.random() < percent/100
                              else c for c in truth)
            candidates = base._prepare(damaged)
            before = base._rank(candidates, "network")
            after = trial._rank(candidates, "network")
            expected = list(words(truth))
            hit = [True, True]
            for a, b, t in zip(before, after, expected, strict=True):
                if not editable(a["original"], t.original):
                    raise ValueError("Niezgodne zakresy słów w walidacji.")
                group = "missing" if a["original"] != t.original else "clean"
                freq = ("unknown" if not a["seen"] else "once" if a["seen"] == 1 else "frequent")
                kinds = ["all", group, freq]
                if a["known"] >= 2:
                    kinds.append("ambiguous")
                for kind in kinds:
                    records[kind] += 1
                for i, (name, row) in enumerate((("before", a), ("after", b))):
                    correct = row["suggestion"] == t.original
                    hit[i] &= correct
                    for kind in kinds:
                        records[name, kind] += int(correct)
                    if row["state"] == "REVIEW":
                        records[name, "review"] += 1
            for i, name in enumerate(("before", "after")):
                records[name, "exact"] += int(hit[i])
        if not records["all"]:
            raise ValueError("Brak słów w walidacji.")
        report = {"documents": len(valid)}
        for kind in ("all", "clean", "missing", "unknown", "once", "frequent", "ambiguous"):
            total = records[kind]
            a, b = records["before", kind], records["after", kind]
            if b < a and (kind in ("all", "clean") or (a-b)*100 > 5*total):
                gates.append(f"{percent}/{kind}")
            report[kind] = {"n": total, "before": a, "after": b,
                            "evidence": "small" if min(total, len(valid)) < 100 else "descriptive"}
        if records["after", "exact"] < records["before", "exact"]:
            gates.append(f"{percent}/exact")
        for field in ("exact", "review"):
            report[field] = {name: records[name, field] for name in ("before", "after")}
        results[str(percent)] = report
    return {"profiles": results, "regressions": gates}


def audit(model, previous=None):
    trial = Editor(model)
    out = {"version": trial.version, "files": trial.manifest["files"],
           "report": trial.manifest["report"]}
    if previous is not None:
        before = Editor(previous)
        for key in ("lexicon.json", *ASSETS):
            if before.files[key] != trial.files[key]:
                raise ValueError(f"Niedozwolona podmiana {key}.")
        changes = {name: int(np.count_nonzero(before.params[name] != trial.params[name]))
                   for name in PARAMS}
        out.update(parent=before.version, changes=changes)
        if not sum(changes.values()):
            raise ValueError("Wagi nie zmieniły się.")
    return out


def _validate(base, valid):
    history = base.manifest.get("history")
    if not history:
        raise ValueError("Brak historii uczenia. Odtwórz model przed strojeniem.")
    known = history_set(history)
    if any(fp[:12] in known for line in valid for fp in _fingerprints(line)):
        raise ValueError("Walidacja zawiera materiał z wcześniejszego treningu.")


def tune(model, journal, valid_path, dest, *, seed=901):
    base = Editor(model)
    approved = examples(journal)
    valid = read_lines(valid_path)
    # Validation files contain one example per line. A journal entry can be a whole note.
    train = [line.strip() for row in approved for line in row["accepted"].splitlines() if line.strip()]
    check_splits(train, valid)
    _validate(base, valid)
    samples = []
    for pair in approved:
        rows = base._prepare(pair["text"])
        for row, token in zip(rows, words(pair["accepted"]), strict=True):
            target = token.original
            if target not in row["choices"] or target.lower() not in base.mapping:
                if target != row["original"]:
                    raise ValueError("Nowa forma wymaga osobnej przebudowy słownika.")
                continue
            if len(row["choices"]) < 2:
                continue
            ids = row["ids"][4:4+len(row["choices"])]
            samples.append((row["ids"][:4], row["choices"].index(target), ids))
    if not samples:
        raise ValueError("Brak znanych par do strojenia przy tym słowniku.")
    params = optimize(base.params, samples, seed, local=True)
    changes = {k: int(np.count_nonzero(v != base.params[k])) for k, v in params.items()}
    if not sum(changes.values()):
        raise ValueError("Wagi nie zmieniły się.")
    lexicon = json.loads(base.files["lexicon.json"])
    files = artifacts(params, lexicon, {k: base.files[k] for k in ASSETS})
    if files["lexicon.json"] != base.files["lexicon.json"]:
        raise ValueError("Niedozwolona podmiana słownika.")
    trial = Editor(model)
    trial.params = params
    report = stats(base, trial, valid)
    report.update(parent=base.version, changes=changes, seed=seed, examples=len(approved),
                  samples=len(samples), validation_digest=digest(encode(valid)))
    if report["regressions"]:
        return dict(report, published=False)
    report.update(published=True)
    publish(dest, files, report, history=history_for(train, base.manifest["history"]))
    return report


def activate(registry, model, *, confirm=False, valid_path=None):
    """Jawny wybór. W rejestrze lokalnym przechowujemy też poprzedni komplet plików."""
    if confirm is not True:
        raise ValueError("Potwierdź wybór wybranej wersji.")
    registry = Path(registry)
    if (registry / "manifest.json").exists():
        raise ValueError("Rejestr musi być innym katalogiem niż model.")
    trial = Editor(model)
    active = registry / "active.json"
    previous = None
    if active.exists():
        before = Editor(registry)
        previous = before.root.name
        audit(model, registry)
        report = trial.manifest["report"]
        if report.get("parent") != before.version or not valid_path:
            raise ValueError("Wymagana zgodna wersja bazowa i ponowna walidacja.")
        valid = read_lines(valid_path)
        _validate(trial, valid)
        if (not valid or digest(encode(valid)) != report.get("validation_digest")
                or stats(before, trial, valid)["regressions"]):
            raise ValueError("Niezgodne dane lub pogorszenie po walidacji.")
    elif trial.manifest["report"].get("parent"):
        raise ValueError("Najpierw wybierz model bazowy.")
    identifier = digest(encode(trial.manifest))
    dest = registry / "versions" / identifier
    if not dest.exists():
        publish(dest, trial.files, trial.manifest["report"], history=trial.manifest.get("history"))
    if digest((dest / "manifest.json").read_bytes()) != identifier:
        raise ValueError("Niezgodna kopia zapasowa.")
    audit(dest)
    state = {"active": identifier, "previous": previous}
    replace_local(active, encode(state))
    return state


def rollback(registry):
    registry = Path(registry)
    active = registry / "active.json"
    state = json.loads(active.read_bytes())
    if not isinstance(state, dict):
        raise ValueError("Niepoprawny rejestr wersji.")
    previous = state.get("previous")
    current = state.get("active")
    if not isinstance(current, str) or not re.fullmatch("[0-9a-f]{64}", current):
        raise ValueError("Niepoprawny rejestr wersji.")
    if not isinstance(previous, str) or not re.fullmatch("[0-9a-f]{64}", previous):
        raise ValueError("Brak poprzedniej wersji.")
    dest = registry / "versions" / previous
    if digest((dest / "manifest.json").read_bytes()) != previous:
        raise ValueError("Zmieniono poprzednią wersję.")
    audit(dest)
    state = {"active": previous, "previous": state["active"]}
    replace_local(active, encode(state))
    return state
