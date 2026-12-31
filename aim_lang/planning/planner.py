"""Źródła plan, API użytkownika oraz walidacja programów AIM 5."""

from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from safetensors import SafetensorError
from aim_lang.core.contracts import load_tensors

from aim_lang.frames.program import metadata, ort_session
from .graph import (MAX_JOBS, MODES, PROPOSER, SLOTS, _mode, build_plan,
                           run_plan, verify_masks)
from .training import _dataset, group_ids, load_proposer, score_proposer, train_proposer
from aim_lang.core.syntax import TOKEN, Tokens


def _tokens(source):
    return ((m.group(), m.start()) for m in TOKEN.finditer(source)
            if not m.group().isspace() and not m.group().startswith("#"))


@dataclass(frozen=True)
class Plan:
    name: str
    mode: str
    budget: int
    weights: Path | None = None
    train: Path | None = None
    valid: Path | None = None
    seed: int = 42

    def proposer(self):
        if self.train:
            return load_proposer(train_proposer(self.train, self.valid, self.seed)[0])
        if self.weights:
            return load_proposer(self.weights.read_bytes())
        return None

    def compile(self):
        return build_plan(mode=self.mode, budget=self.budget, proposal=self.proposer())


def parse_plan(source, base_dir="."):
    """Read the bounded two-machine scheduling declaration. Never train on check."""
    tokens = Tokens(source, _tokens(source))

    def number(end):
        value = tokens.token
        if not (value.isascii() and value.isdecimal() and len(value) <= 10 and int(value) <= end):
            tokens.error(f"Oczekiwano liczby całkowitej 0…{end}.")
        tokens.advance()
        return int(value)

    def filename(extension):
        token = tokens.token
        if not token.startswith('"'):
            tokens.error("Podaj nazwę pliku w cudzysłowie.")
        try:
            path = Path(base_dir) / json.loads(token)
        except ValueError:
            tokens.error("Niepoprawny zapis ścieżki.")
        if path.suffix.lower() != extension:
            tokens.error(f"Oczekiwano pliku {extension}.")
        tokens.advance()
        return path

    tokens.expect("plan")
    name = tokens.identifier()
    tokens.expect("{")
    for key, value in (("jobs", str(MAX_JOBS)), ("machines", "2"), ("minimize", "makespan")):
        tokens.expect(key)
        tokens.expect(value)
        tokens.accept(";")
    tokens.expect("mode")
    mode = tokens.token
    if mode not in MODES:
        tokens.error("Wybierz tryb fast, exact albo reference.")
    tokens.advance()
    tokens.accept(";")
    tokens.expect("workspace")
    budget = number(2**32-1)
    if mode != "fast" and budget < SLOTS:
        tokens.error(f"Dokładne planowanie wymaga {SLOTS} pozycji pamięci.")
    tokens.accept(";")
    weights = train = valid = None
    seed = 42
    if tokens.token in ("train", "proposer"):
        if mode == "reference":
            tokens.error("Tryb reference nie przyjmuje propozycji.")
        fit = tokens.accept("train")
        tokens.expect("proposer")
        tokens.expect("from")
        if fit:
            train = filename(".csv")
            tokens.expect("validate")
            valid = filename(".csv")
            tokens.expect("seed")
            seed = number(2**32-1)
        else:
            weights = filename(".safetensors")
        tokens.accept(";")
    tokens.expect("}")
    tokens.accept(";")
    if tokens.token:
        tokens.error("Po deklaracji plan nie umieszczaj innych instrukcji.")
    return Plan(name, mode, budget, weights, train, valid, seed)


def encode_jobs(jobs, deadline=None):
    """Build the public uint8[27] record, without implicit narrowing."""
    values = list(jobs)
    if len(values) > MAX_JOBS or any(type(v) is not int or not 1 <= v <= 255 for v in values):
        raise ValueError("Podaj od 0 do 24 całkowitych czasów po 1…255 minut.")
    if deadline is not None and (type(deadline) is not int or not 0 <= deadline < 65535):
        raise ValueError("Termin musi należeć do zakresu 0…65534.")
    end = 65535 if deadline is None else deadline
    return bytes([len(values), *values, *([0] * (MAX_JOBS-len(values))), end % 256, end // 256])


def certifies_lower_bound(jobs, masks, deadline=None):
    """False can mean the lower bound is unattainable, even for an optimal plan."""
    values = list(masks)
    if any(type(m) is not int or not -(2**63) <= m < 2**63 for m in values):
        raise ValueError("Maski muszą być liczbami całkowitymi int64.")
    return verify_masks(encode_jobs(jobs, deadline), np.asarray(values, np.int64)).tolist()


def _result(record, response):
    values, path, status = response
    if int(status):
        raise ValueError(f"Błędny rekord planowania, status {int(status)}.")
    verdict, mask, a, b, minutes = map(int, values)
    labels = ("UNKNOWN", "OPTIMAL", "INFEASIBLE")
    paths = ("NONE", "DEADLINE", "LPT", "REPAIR", "LEARNED", "EXACT")
    if not 0 <= verdict < len(labels) or not 0 <= int(path) < len(paths):
        raise ValueError("Nieznany wynik planowania.")
    jobs = list(record[1:1+record[0]])
    deadline = int.from_bytes(record[-2:], "little")
    left, right = [], []
    if verdict == 1:
        for i in range(len(jobs)):
            (left if mask & (1 << i) else right).append(i)
        if (not 0 <= mask < 1 << len(jobs) or minutes != max(a, b) or minutes > deadline
                or a != sum(jobs[i] for i in left) or b != sum(jobs[i] for i in right)):
            raise ValueError("Niespójna maska lub koszt wyniku.")
    elif any((mask, a, b, minutes)):
        raise ValueError("Przydział bez potwierdzenia optymalności.")
    return dict(jobs=jobs, deadline=None if deadline == 65535 else deadline,
                verdict=labels[verdict], mask=mask, a=a, b=b, minutes=minutes,
                path=paths[int(path)], status=0, jobs_a=left, jobs_b=right)


def plan_jobs(tensors, jobs, deadline=None):
    """Return a structured result with zero-based job indices for each machine."""
    record = encode_jobs(jobs, deadline)
    return _result(record, run_plan(tensors, record))


def _artifact(raw, ext):
    """Check all constants, subgraphs, ports and metadata against the AIM 5 recipe."""
    meta = metadata(raw, ext)
    mode = meta.get("aim.mode")
    if mode not in MODES or meta != {"aim.kind": "plan", "aim.format": "5", "aim.mode": mode}:
        raise ValueError("Nieprawidłowe metadane planu AIM 5.")
    if ext == ".safetensors":
        try:
            tensors = load_tensors(raw)
        except SafetensorError as exc:
            raise ValueError("Nieprawidłowe wagi planu.") from exc
        if mode != _mode(tensors):
            raise ValueError("Niezgodny tryb obliczeń planisty.")
        count = len(tensors)
    else:
        import onnx
        from aim_lang.core.replacement import _require_inline_tensors
        model = onnx.load_model_from_string(raw)
        _require_inline_tensors(model)
        count = len(model.graph.initializer)
        tensors = {}
        for item in model.graph.initializer:
            if item.name == PROPOSER:
                if (list(item.dims) != [8, MAX_JOBS] or item.data_type != onnx.TensorProto.FLOAT
                        or len(item.raw_data) != 8 * MAX_JOBS * 4):
                    raise ValueError("Błędny tensor propozycji.")
                tensors[PROPOSER] = onnx.numpy_helper.to_array(item)
        canonical = build_plan(mode=mode, proposal=tensors or None)[1]
        if model.SerializeToString(deterministic=True) != onnx.load_model_from_string(
                canonical).SerializeToString(deterministic=True):
            raise ValueError("Zmieniono graf planisty, weryfikator lub stałe ONNX.")
    return mode, tensors, count


def inspect_plan(raw, ext):
    mode, tensors, count = _artifact(raw, ext)
    slots = 0 if mode == "fast" else SLOTS
    return dict(kind="plan", format_version="5", file_bytes=len(raw), mode=mode,
                tensors=count, jobs=MAX_JOBS, machines=2, steps=MAX_JOBS if slots else 0,
                workspace_slots=slots, table_bytes=slots * 8,
                proposals=8 if PROPOSER in tensors else 0)


def compare(before, after, name):
    """Provide the standard audit result for a pair of independently verified plans."""
    if name != "proposer":
        raise ValueError("W planie możesz zmieniać tylko proposer.")
    m, x, n = _artifact(before.read_bytes(), before.suffix.lower())
    m2, y, n2 = _artifact(after.read_bytes(), after.suffix.lower())
    if m != m2 or n != n2 or PROPOSER not in x or PROPOSER not in y:
        raise ValueError("Różne tryby planowania lub brak warstwy proposer.")
    changed = int(np.count_nonzero(x[PROPOSER].view("u4") != y[PROPOSER].view("u4")))
    return n, {PROPOSER}, {PROPOSER: changed} if changed else {}


class RejectedUpdate(ValueError):
    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


def improve_plan(program, candidate, validate, output=None, *, min_groups=32, max_regressions=0):
    """Require a net gain on an independent set under an explicit regression budget."""
    if type(min_groups) is not int or min_groups < 2:
        raise ValueError("Potrzebne są co najmniej dwie różne grupy walidacyjne.")
    if type(max_regressions) is not int or max_regressions < 0:
        raise ValueError("Limit regresji nie może być ujemny.")
    from aim_lang.core.replacement import _publish
    from aim_lang.core.audit import audit
    program, candidate = Path(program), Path(candidate)
    ext = program.suffix.lower()
    dest = Path(output) if output else program.with_suffix(".updated" + ext)
    if dest.suffix.lower() != ext or dest.is_symlink() or dest.exists():
        raise ValueError("Wskaż nową ścieżkę o rozszerzeniu takim jak oryginał.")
    if not dest.parent.is_dir():
        raise ValueError(f"Nie istnieje katalog docelowy {dest.parent}.")
    original = program.read_bytes()
    mode, tensors, _ = _artifact(original, ext)
    if PROPOSER not in tensors:
        raise ValueError("Plan nie zawiera warstwy proposer.")
    raw_weights = candidate.read_bytes()
    weights = load_proposer(raw_weights)
    data = _dataset(validate)
    provenance = json.loads(metadata(raw_weights, ".safetensors").get("aim.proposer", "{}"))
    warnings = []
    if not isinstance(provenance, dict):
        raise ValueError("Niepoprawne metadane pochodzenia propozycji.")
    if data.digest == provenance.get("train_sha256"):
        raise ValueError("Plik walidacyjny jest kopią treningowego.")
    groups = provenance.get("train_groups")
    if groups is None:
        warnings.append("Brak informacji o grupach treningowych. Sprawdź rozłączność zbiorów.")
    elif not isinstance(groups, list) or not all(isinstance(s, str) and len(s) == 64 for s in groups):
        raise ValueError("Błędna lista grup treningowych.")
    elif group_ids(data).intersection(groups):
        raise ValueError("Walidacja zawiera grupy z treningu, również po zmianie kolejności prac.")
    if len(data.groups) < min_groups:
        raise RejectedUpdate(f"Walidacja ma {len(data.groups)} grup, minimum to {min_groups}.",
                             rows=len(data.rows), groups=len(data.groups), min_groups=min_groups)
    if len(data.groups) < len(data.rows):
        warnings.append("Walidacja zawiera powtórzenia lub permutacje tych samych kolejek.")
    baseline = score_proposer({PROPOSER: tensors[PROPOSER]}, validate)
    updated = score_proposer(weights, validate)
    if not data.digest == baseline["sha256"] == updated["sha256"]:
        raise ValueError("Zmieniono dane w czasie walidacji.")
    losses = sorted(set(baseline["confirmed_rows"]) - set(updated["confirmed_rows"]))
    if len(losses) > max_regressions:
        raise RejectedUpdate(f"Regresja na {len(losses)} kolejkach przy limicie {max_regressions}, "
                             f"pierwszy wiersz {losses[0]}.", regressions=losses,
                             max_regressions=max_regressions, before=baseline["confirmed"],
                             after=updated["confirmed"], groups=len(data.groups))
    if updated["confirmed"] <= baseline["confirmed"]:
        raise RejectedUpdate("Brak dodatkowych potwierdzeń w walidacji.", regressions=losses,
                             before=baseline["confirmed"], after=updated["confirmed"])
    raw = build_plan(mode=mode, proposal=weights)[int(ext == ".onnx")]
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".aim-") as directory:
        staged = Path(directory) / dest.name
        staged.write_bytes(raw)
        report = audit(program, staged, name="proposer", require_change=True)
        if not report["ok"]:
            raise ValueError(report["error"])
        if program.read_bytes() != original:
            raise ValueError("Zmieniono oryginał po rozpoczęciu walidacji.")
        _publish(staged, dest)
    return dict(ok=True, output=str(dest), rows=updated["rows"], groups=updated["groups"],
                warnings=warnings, min_groups=min_groups, max_regressions=max_regressions,
                before=baseline["confirmed"],
                after=updated["confirmed"], regressions=losses, sha256=updated["sha256"], audit=report)


def _input(args):
    if (args.rows_json or any(getattr(args, key, None) for key in
                              ("trace", "resume", "save_state", "rows", "live", "text"))
            or getattr(args, "chunk_size", None) is not None):
        raise ValueError("Plan przyjmuje --jobs, --bytes albo --stdin bez opcji ramek i strumieni.")
    if args.jobs is not None:
        return encode_jobs(args.jobs, args.deadline)
    if args.deadline is not None:
        raise ValueError("--deadline wymaga --jobs.")
    data = sys.stdin.buffer.read(28) if args.stdin else bytes(args.bytes or [])
    if len(data) != 27:
        raise ValueError("Podaj czasy przez --jobs lub rekord złożony z 27 bajtów.")
    return data


def _render(result, as_json):
    if as_json:
        print(json.dumps(result, ensure_ascii=False))
        return
    print(f"{result['verdict']} ({result['path']})")
    if result["verdict"] == "OPTIMAL":
        for key in ("a", "b"):
            jobs = ", ".join(str(i + 1) for i in result["jobs_" + key])
            print(f"{key.upper()} · {result[key]} min · zlecenia {jobs or '—'}")
        print(f"Czas {result['minutes']} min · maska {result['mask']}")
    elif result["verdict"] == "UNKNOWN":
        print("Brak dowodu optimum. Termin może być osiągalny. Powtórz z modelem exact lub reference.")


def _execute(raw, ext, record):
    _, tensors, _ = _artifact(raw, ext)
    if ext == ".safetensors":
        return _result(record, run_plan(tensors, record))
    session = ort_session(raw)
    response = session.run(None, {"input": np.frombuffer(record, np.uint8)})
    return _result(record, response)


def run(args):
    result = _execute(args.model.read_bytes(), args.model.suffix.lower(), _input(args))
    _render(result, args.json)


def command(args, write):
    path = args.source
    if any(getattr(args, k, None) for k in ("layout", "precision", "optimize", "stream")) or (
            getattr(args, "batch", None) is not None):
        raise ValueError("Plan wymaga własnego układu, bez -O, --layout, --precision, --stream i --batch.")
    plan = parse_plan(path.read_text("utf-8-sig"), path.parent)
    if args.command == "check":
        if plan.train:
            if _dataset(plan.train).groups & _dataset(plan.valid).groups:
                raise ValueError("Trening i walidacja mają wspólne grupy kolejek.")
        else:
            plan.proposer()
        print(f"OK: {plan.name} ({plan.mode}, 0…24 zleceń, 2 stanowiska)")
        return
    if args.command == "train":
        if not plan.train:
            raise ValueError("W planie brakuje deklaracji train proposer.")
        target = path.with_suffix(".proposer.safetensors")
        raw, report = train_proposer(plan.train, plan.valid, plan.seed)
        write([target], [raw])
        for key in ("train", "validation"):
            row = report[key]
            print(f"{key}: {row['repair']} → {row['confirmed']} / {row['rows']}")
        for warning in report["warnings"]:
            print(warning, file=sys.stderr)
        return
    exts = (".safetensors", ".onnx")
    if args.command == "build":
        targets = [path.with_suffix(ext) for ext in exts]
        for dep in (path, plan.weights, plan.train, plan.valid):
            if dep and any(t.resolve() == dep.resolve() or
                           (t.exists() and dep.exists() and t.samefile(dep)) for t in targets):
                raise ValueError("Kolizja z plikiem wejściowym. Zmień nazwę źródła.")
        write(targets, plan.compile())
        return
    record = _input(args)
    first, second = [_execute(raw, ext, record)
                     for raw, ext in zip(plan.compile(), exts, strict=True)]
    if first != second:
        raise ValueError("Rozbieżność programu planującego w ONNX i SafeTensors.")
    print("OK: zgodne wyniki planu ONNX i SafeTensors.", file=sys.stderr)
    _render(first, args.json)
