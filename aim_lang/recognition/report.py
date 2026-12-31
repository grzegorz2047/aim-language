"""Raporty, niezależna walidacja czytników i audyt programów recognize."""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from .program import Reader, _decode, _encode, _reader
from .runtime import CORRECTED, MATCH, MAX_BATCH, PIXELS, STATUS, require


@dataclass
class Dataset:
    labels: list
    rows: np.ndarray
    groups: list
    digest: str


def dataset(path, spec):
    path = Path(path)
    require(path.stat().st_size <= 32*1024**2, "Plik prób przekracza 32 MiB.")
    raw = path.read_bytes()
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    require(next(reader, []) == ["group", "label", "pixels"], "Wymagany nagłówek group,label,pixels.")
    labels, groups, rows, seen = [], [], [], {}
    for fields in reader:
        context = f"{path}, linia {reader.line_num}"
        require(len(fields) == 3, f"{context}. Potrzebne trzy kolumny.")
        group, label, pixels = fields
        require(bool(group.strip()) and group.isprintable() and len(group) <= 128 and group.strip() == group,
                f"{context}. Niepoprawny identyfikator grupy.")
        if label != "-":
            require(label.isascii() and label.isdecimal() and len(label) == spec.fields,
                    f"{context}. Potrzeba {spec.fields} cyfr albo znaku -.")
            check = sum(t[int(d)] for d, t in zip(label, spec.tables))
            require(check % spec.modulus == spec.remainder, f"{context}. Numer nie spełnia reguły. "
                    "Użyj - dla przypadku wymagającego odmowy.")
        values = pixels.split()
        require(len(values) == spec.width and all(s.isascii() and s.isdecimal() and
                len(s) <= 3 and int(s) <= 255 for s in values),
                f"{context}. Podaj {spec.width} bajtów rozdzielonych spacjami.")
        row = bytes(map(int, values))
        require(row not in seen, f"{context}. Powtórzony formularz.")
        seen[row] = reader.line_num
        groups.append(group)
        labels.append(label)
        rows.append(row)
    require(bool(rows), "Brak formularzy po nagłówku.")
    values = np.frombuffer(b"".join(rows), np.uint8).reshape(len(rows), spec.width)
    return Dataset(labels, values, groups, sha256(raw).hexdigest())


def _digits(data):
    return {bytes(d) for d in data.rows.reshape(-1, PIXELS) if np.any(d)}


def disjoint(training, validation):
    require(not set(training.groups).intersection(validation.groups),
            "Wspólne grupy w treningu i walidacji.")
    require(_digits(training).isdisjoint(_digits(validation)),
            "Powtórzony obraz pola w treningu i walidacji.")


def records(reader, rows):
    """Przekaż diagnostykę w kolejności formularzy. Tylko MATCH otrzymuje tekst."""
    for start in range(0, len(rows), MAX_BATCH):
        result = reader.run(rows[start:start+MAX_BATCH])
        for i, record in enumerate(zip(*result)):
            text, size, code, top, suggestion, confidence, checked, valid, margin, ids, scores = record
            yield {
                "row": start+i, "status": STATUS[int(code)], "code": int(code),
                "output": bytes(text[:size]).decode("ascii"),
                "original": bytes(top).decode("ascii") if top.any() else "",
                "suggestion": bytes(suggestion).decode("ascii") if suggestion.any() else "",
                "confidence": int(confidence), "checked": int(checked), "valid": int(valid),
                "margin": int(margin), "top_ids": ids.tolist(), "top_scores": scores.tolist(),
            }


def _outcomes(reader, data):
    matched, wrong, fixed, misled = set(), set(), set(), set()
    counts = dict.fromkeys(STATUS, 0)
    for result, label in zip(records(reader, data.rows), data.labels, strict=True):
        counts[result["status"]] += 1
        if result["code"] == MATCH:
            (matched if label == result["output"] else wrong).add(result["row"])
        elif result["code"] == CORRECTED:
            (fixed if label == result["suggestion"] else misled).add(result["row"])
    summary = {"rows": len(data.rows), "groups": len(set(data.groups)), "sha256": data.digest,
               "statuses": counts, "correct_matches": len(matched), "wrong_matches": len(wrong),
               "correct_suggestions": len(fixed), "wrong_suggestions": len(misled),
               "required_refusal": data.labels.count("-")}
    return summary, matched, wrong, misled


def report(program, path):
    reader = Reader.open(program)
    return _outcomes(reader, dataset(path, reader.spec))[0]


def _changed(spec, old, updated, require_change):
    require(len(old) == len(updated) and all(
        a.shape == b.shape for x, y in zip(old, updated) for a, b in zip(x, y)),
        "Zmieniony układ warstw czytnika.")
    changed = sum(int(np.count_nonzero(a.view("u4") != b.view("u4")))
                  for x, y in zip(old, updated) for a, b in zip(x, y))
    require(changed or not require_change, "Wagi są identyczne.")
    return {"ok": True, "model": spec.model, "changed_values": changed}


def audit(before, after, *, require_change=False):
    a, b = map(Path, (before, after))
    first, old = _decode(a.read_bytes(), a.suffix.lower())
    second, updated = _decode(b.read_bytes(), b.suffix.lower())
    require(first == second, "Zmieniono regułę, ranking, próg lub deklarację.")
    return _changed(first, old, updated, require_change)


class RejectedUpdate(ValueError):
    def __init__(self, message, result):
        super().__init__(message)
        self.result = result


def update(program, candidate, validate, output, *, training=None, min_groups=8):
    """Zachowaj stary plik. Publikuj po zysku i bez nowych błędów w żadnym wierszu."""
    from aim_lang.core.replacement import _publish

    src, dest = Path(program), Path(output)
    suffix = src.suffix.lower()
    require(suffix in (".safetensors", ".onnx") and dest.suffix.lower() == suffix,
            "Wskaż skompilowany program oraz kopię w tym samym formacie.")
    require(dest.parent.is_dir() and not dest.exists() and not dest.is_symlink(),
            "Podaj nowy plik wynikowy w istniejącym katalogu.")
    require(type(min_groups) is int and min_groups >= 2, "Wymagane co najmniej dwie grupy walidacji.")
    spec, old = _decode(src.read_bytes(), suffix)
    new = _reader(Path(candidate))
    result = _changed(spec, old, new, True)
    data = dataset(validate, spec)
    require(len(set(data.groups)) >= min_groups, f"Walidacja wymaga co najmniej {min_groups} grup.")
    result["warnings"] = []
    if training is not None:
        train = dataset(training, spec)
        disjoint(train, data)
        result["training_sha256"] = train.digest
    else:
        result["warnings"].append("Brak danych treningowych. Nie sprawdzono rozłączności ze zbiorem walidacji.")
    before, correct, wrong, misled = _outcomes(Reader(spec, old), data)
    after, accepted, bad, suggested = _outcomes(Reader(spec, new), data)
    result.update(before=before, after=after, regressions=sorted(correct - accepted),
                  new_errors=sorted(bad - wrong), new_wrong_suggestions=sorted(suggested - misled))
    if (correct - accepted or bad - wrong or suggested - misled or len(accepted) <= len(correct)):
        result["ok"] = False
        raise RejectedUpdate("Wymagany wzrost liczby poprawnych MATCH bez utraty wcześniejszych "
                             "i bez nowych błędów lub mylnych sugestii.", result)
    raw = _encode(spec, new, suffix)
    other, tested = _decode(raw, suffix)
    require(spec == other, "Zmieniona deklaracja w kopii.")
    _changed(spec, old, tested, True)
    # Na tych samych obrazach sprawdź każdy port obu wykonawców przed publikacją.
    graph = Reader.from_bytes(raw if suffix == ".onnx" else _encode(spec, tested, ".onnx"), ".onnx")
    safe = Reader(spec, tested)
    for start in range(0, len(data.rows), MAX_BATCH):
        part = data.rows[start:start+MAX_BATCH]
        require(all(np.array_equal(a, b) for a, b in zip(safe.run(part), graph.run(part), strict=True)),
                "Różnica ONNX i SafeTensors dla kandydatury.")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / dest.name
        staged.write_bytes(raw)
        _publish(staged, dest)
    return {**result, "output": str(dest)}


def main(argv):
    parser = argparse.ArgumentParser(prog="aim reader", description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, help_text):
        child = sub.add_parser(name, help=help_text, allow_abbrev=False)
        child.add_argument("program", type=Path)
        child.add_argument("--json", action="store_true")
        return child

    demo = command("demo", "Pokaż decyzje dla demo.csv lub własnego zbioru.")
    demo.add_argument("--data", type=Path)
    score = command("report", "Policz zgodności, pomyłki, sugestie i odmowy.")
    score.add_argument("--data", type=Path, required=True)
    compare = command("audit", "Porównaj czytniki, reguły i połączenia.")
    compare.add_argument("after", type=Path)
    compare.add_argument("--require-change", action="store_true")
    replace = command("update", "Sprawdź wymianę czytnika i zapisz nowy model.")
    replace.add_argument("candidate", type=Path)
    replace.add_argument("--validate", type=Path, required=True)
    replace.add_argument("--training", type=Path)
    replace.add_argument("--min-groups", type=int, default=8)
    replace.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            reader = Reader.open(args.program)
            data = dataset(args.data or args.program.with_name("demo.csv"), reader.spec)
            for record in records(reader, data.rows):
                if args.json:
                    print(json.dumps(record))
                else:
                    print(record["row"], record["status"], record["original"] or "-",
                          record["output"] or "-", record["suggestion"] or "-", record["confidence"])
            return 0
        if args.command == "report":
            result = report(args.program, args.data)
        elif args.command == "audit":
            result = audit(args.program, args.after, require_change=args.require_change)
        else:
            result = update(args.program, args.candidate, args.validate, args.output,
                            training=args.training, min_groups=args.min_groups)
        print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2))
        return 0
    except (ValueError, OSError, csv.Error) as exc:
        if args.json:
            print(json.dumps({**getattr(exc, "result", {}), "ok": False, "error": str(exc)},
                             ensure_ascii=False))
        else:
            print(f"aim reader: {exc}", file=sys.stderr)
        return 1
