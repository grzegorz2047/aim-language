"""Sprawdź pochodzenie pól rekordu i uruchom program AIM w obu formatach."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
from functools import lru_cache
from graphlib import CycleError, TopologicalSorter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np

from . import sources
from aim_lang.records.extensions import compile_pair, FORMATS, source_kind
from aim_lang.records.source import tokens
from aim_lang.records.schema import Schema
from .sources_cli import explain_selection
from aim_lang.frames.program import FrameProgram


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _filename(name, suffix, field):
    sources._string(name, field)
    _check(Path(name).name == name and name.endswith(suffix)
           and not any(c in name for c in "/\\:"), f"Pole {field} wymaga nazwy pliku {suffix} obok opisu wiązania.")


def _file(directory, name):
    path = directory / name
    _check(not path.is_symlink() and path.resolve().parent == directory,
           "Plik projektu nie może być dowiązaniem.")
    return path


@lru_cache(maxsize=64)
def _regular_day(day, zone):
    # Minuta dnia ma sens tylko wtedy, gdy identyfikuje dokładnie jedną chwilę.
    start = datetime.fromisoformat(day)
    for i in range(1440):
        local = start + timedelta(minutes=i)
        first = local.replace(tzinfo=zone)
        if (first.utcoffset() != first.replace(fold=1).utcoffset()
                or first.astimezone(timezone.utc).astimezone(zone).replace(tzinfo=None) != local):
            return False
    return True


def _standalone(source):
    # Schema can load model weights while parsing. Validate before any dependency
    # lookup so the result cannot depend on the caller's current directory.
    message = "Wiązanie wymaga samodzielnego programu record z frame, bez zewnętrznych modeli."
    _check(source_kind(source) == "record", message)
    depth = 0
    for token, _ in tokens(source):
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
            _check(depth >= 0, "Błąd nawiasów programu.")
        elif depth == 0:
            _check(token not in {"model", "adapter", "import", "action", "decide"}, message)
    _check(depth == 0, "Błąd nawiasów programu.")


def read_config(path):
    """Przeczytaj konfigurację bez otwierania plików, do których się odwołuje."""
    raw = sources._read(path)
    cfg = sources._json(raw)
    sources._object(cfg, ("version", "program", "manifest", "scope", "item", "day", "zone", "fields"),
                    ("interval", "results"))
    _check(cfg["version"] == 22, "Wymagana wersja wiązania 22.")
    for key in ("scope", "item", "zone"):
        sources._string(cfg[key], key)
    sources._day(cfg["day"])
    try:
        zone = ZoneInfo(cfg["zone"])
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise ValueError("Nieznana strefa czasu lub brak bazy tzdata.") from exc
    results = cfg.get("results", {})
    _check(isinstance(results, dict), "Brak słownika wyników.")
    for code, label in results.items():
        _check(re.fullmatch(r"0|[1-9][0-9]{0,2}", code) and int(code) < 256,
               "Kod wyniku musi być bajtem.")
        sources._string(label, "opis wyniku")
    _filename(cfg["program"], ".aim", "program")
    _filename(cfg["manifest"], ".json", "manifest")
    fields = cfg["fields"]
    _check(isinstance(fields, dict) and fields, "Wiązanie wymaga słownika pól rekordu AIM.")
    for name, spec in fields.items():
        sources._string(name, "nazwa pola")
        _check(isinstance(spec, dict), f"Sprawdź opis pola {name}.")
        keys = ["type", "user" if "user" in spec else "intent"]
        if "user" in spec:
            _check(spec["user"] is True, f"Pole {name} wymaga user=true.")
        else:
            sources._string(spec.get("intent"), "intent")
            for key in ("via", "when"):
                if key in spec:
                    keys.append(key)
                    sources._string(spec[key], key)
        kind = spec.get("type")
        _check(kind in ("enum", "integer", "minute"), f"Sprawdź typ pola {name}.")
        if kind == "enum":
            keys.append("values")
            values = spec.get("values")
            _check(isinstance(values, dict) and 1 <= len(values) <= 256
                   and all(sources._string(k, name) and type(v) is int for k, v in values.items())
                   and len(set(values.values())) == len(values), f"Sprawdź słownik i zakres pola {name}.")
        if "label" in spec:
            sources._string(spec["label"], "label")
        sources._object(spec, keys, ("label",))
    # Kolejność kluczy JSON nie ma znaczenia. Cyklu nie spełni żaden układ rekordu.
    dependencies = TopologicalSorter()
    for name, spec in fields.items():
        for key in ("via", "when"):
            if key not in spec:
                continue
            dependencies.add(name, spec[key])
            ref = fields.get(spec[key], {})
            _check(ref.get("type") == "enum" and "user" not in ref,
                   f"Pole {name} wymaga wcześniejszego potwierdzonego słownika dla {key}.")
            if key == "when":
                _check(not {"?", "*", "none"}.intersection(ref["values"]),
                       f"Pole {spec[key]} zawiera zastrzeżony warunek.")
    try:
        dependencies.prepare()
    except CycleError as exc:
        cycle = " → ".join(exc.args[1])
        raise ValueError(f"Cykl zależności via/when w polach wiązania: {cycle}.") from exc
    if "interval" in cfg:
        pair = cfg["interval"]
        _check(isinstance(pair, list) and len(pair) == 2 and pair[0] != pair[1]
               and all(isinstance(k, str) and k in fields and fields[k]["type"] == "minute"
                       and "user" not in fields[k] for k in pair)
               and all(fields[pair[0]].get(k) == fields[pair[1]].get(k) for k in ("via", "when")),
               "Przedział wymaga dwóch potwierdzonych godzin dla tego samego przedmiotu.")
    return raw, cfg, zone


def _load(path):
    raw, cfg, zone = read_config(path)
    program = _file(path.parent, cfg["program"])
    manifest = _file(path.parent, cfg["manifest"])
    source = sources._read(program).decode("utf8")
    _standalone(source)
    schema = Schema(source, path.parent)
    fields = cfg["fields"]
    _check(fields.keys() == schema.fields.keys(),
           "Wiązanie musi zawierać dokładnie pola rekordu AIM.")
    earlier = set()
    for row in schema.layout:
        name = row["name"]
        spec = fields[name]
        _check(not row["shape"], f"Pole {name} musi być skalarem.")
        for key in ("via", "when"):
            if key in spec:
                _check(spec[key] in earlier,
                       f"Pole {name} wymaga wcześniejszego potwierdzonego słownika dla {key}.")
        kind = spec["type"]
        measure = schema.measures.get(name, {})
        if kind == "enum":
            _check("unit" not in measure and all(row["low"] <= v <= row["high"] for v in spec["values"].values()),
                   f"Sprawdź słownik i zakres pola {name}.")
        else:
            # Wyłącznie użytkownik może podać czas trwania w minutach.
            units = ("min",) if kind == "minute" else ()
            if kind == "integer":
                units = ("days", "min") if "user" in spec else ("days",)
            _check(measure.get("unit") in units and measure.get("scale") == 1,
                   f"Sprawdź typ, jednostkę i skalę pola {name}. "
                   "Wymagane min lub days w skali 1. Czas trwania w minutach podaje użytkownik.")
        earlier.add(name)
    return cfg, zone, schema, manifest, program, raw


def _snapshot(path, scope):
    """Odcisk całej wersji i osobne pokwitowania query dla każdego celu."""
    meta, raw, selected, _, checks, _ = sources._load(path, scope)
    receipt = [dict(spec=selected[key], state=checks[key]["state"],
                    actual=checks[key].get("actual_sha256")) for key in sorted(selected)]
    versions = {intent: sources._digest(dict(version=19, unit=unit,
                conditions=meta.get("conditions", {}).get(intent), sources=receipt))
                for intent, unit in meta["units"].items()}
    return sha256(raw).hexdigest(), versions


@lru_cache(maxsize=4)
def models(source):
    return tuple(FrameProgram(data, fmt) for data, fmt in zip(compile_pair(source), FORMATS))


def _run(pair, raw):
    batch = np.frombuffer(raw, dtype=np.uint8).reshape(1, -1)
    outputs = []
    for model in pair:
        out, n, status = model.run(batch)
        _check(not status[0] and n[0] > 0, "Program AIM nie zwrócił pełnej decyzji.")
        outputs.append(out[0, :n[0]].tolist())
    _check(outputs[0] == outputs[1], "Niezgodne wyniki ONNX i SafeTensors.")
    return outputs[0]


def _binding_path(path):
    path = Path(path)
    _check(not path.is_symlink(), "Opis wiązania nie może być dowiązaniem.")
    return path.resolve()


def _same_program(path, config_raw, program, source):
    return (not path.is_symlink() and not program.is_symlink() and sources._read(path) == config_raw
            and sources._read(program).decode("utf8") == source)


def check(path, *, today=None):
    """Sprawdź cały projekt bez odpytywania pól i wykonywania decyzji."""
    path = _binding_path(path)
    cfg, zone, schema, manifest, program, config_raw = _load(path)
    simulated = today is not None
    today = sources._day(today) if simulated else datetime.now(zone).date().isoformat()
    meta, raw, selected, records, states, _ = sources._load(manifest)
    issues, receipts = [], []
    for sid, state in sorted(states.items()):
        status = state["state"]
        if status == "READ" and not state["checked"] <= today <= state["expires"]:
            status = "STALE_SOURCE"
        if status != "READ":
            issues.append(f"{sid} · {status}")
        receipts.append({k: state[k] for k in ("source_id", "source_sha256", "checked", "expires", "state")})
    for name, spec in cfg["fields"].items():
        if "user" in spec:
            continue
        intent = spec["intent"]
        if intent not in meta["units"]:
            issues.append(f"Nieznany cel {intent} dla pola {name}.")
        elif meta["units"][intent] != ("days" if spec["type"] == "integer" else "text"):
            issues.append(f"Niezgodna jednostka celu {intent} dla pola {name}.")
    _check(not issues, " · ".join(issues))
    sources._links(records, selected)
    pair = models(schema.source)
    # Odczytujemy wszystkie zakresy, nawet gdy żaden wpis nie pasuje do pytania.
    _, checked_raw, _, _, checked_states, _ = sources._load(manifest)
    _check(_same_program(path, config_raw, program, schema.source) and raw == checked_raw
           and states == checked_states, "Projekt zmienił się podczas kontroli. Powtórz sprawdzenie.")
    return dict(status="READY_TO_READ", day=cfg["day"], zone=cfg["zone"], today=today,
                simulated_today=simulated, manifest_sha256=sha256(raw).hexdigest(), sources=receipts,
                models={fmt: m.digest for fmt, m in zip(FORMATS, pair)})


def bind(path, values, *, today=None, prepare_only=False, _expected=None):
    """Zwróć decyzję i dowody. prepare_only sprawdza cały rekord bez jego wykonania."""
    path = _binding_path(path)
    cfg, zone, schema, manifest, program, config_raw = _load(path)
    if _expected is not None:
        _check((sha256(config_raw).hexdigest(), sha256(schema.source.encode()).hexdigest()) == _expected[:2],
               "Program lub wiązanie zmieniły się podczas eksportu.")
    simulated_today = today is not None
    today = datetime.now(zone).date().isoformat() if today is None else sources._day(today)
    day, scope = cfg["day"], cfg["scope"]
    allowed = {k for k, spec in cfg["fields"].items() if "user" in spec}
    _check(isinstance(values, dict) and values.keys() <= allowed,
           "Możesz ustawić tylko pola oznaczone user=true.")
    result = dict(scope=scope, item=cfg["item"], day=day, zone=cfg["zone"], today=today,
                  simulated_today=simulated_today, historical=day < today,
                  fields={}, evidence={}, output=None, field=None)

    def stop(reason, name=None, decision="ASK"):
        return dict(result, decision=decision, reason=reason, field=name)

    try:
        if not _regular_day(day, zone):
            return stop("CLOCK_CHANGE")
    except OverflowError:
        return stop("INVALID_DATE")
    snapshot = _snapshot(manifest, scope)
    _check(_expected is None or snapshot[0] == _expected[2], "Manifest zmienił się podczas eksportu.")
    result["manifest_sha256"] = snapshot[0]
    packed = {}
    for row in schema.layout:
        name = row["name"]
        field = cfg["fields"][name]
        user, kind = "user" in field, field["type"]
        unit = "code" if kind == "enum" else schema.measures[name]["unit"]
        if user:
            value = values.get(name)
            if value is None or value == "":
                return stop("MISSING_FIELD", name, "CLARIFY")
            if not isinstance(value, str):
                return stop("INVALID_TYPE", name, "CLARIFY")
            result["evidence"][name] = dict(origin="user")
        else:
            subject = result["fields"][field["via"]]["original"] if "via" in field else cfg["item"]
            condition = result["fields"][field["when"]]["original"] if "when" in field else "?"
            intent = field["intent"]
            _check(intent in snapshot[1], f"Nieznany cel dla pola {name}.")
            try:
                answer = sources.query(manifest, scope=scope, subject=subject, intent=intent, day=day,
                                       today=today, condition=condition)
            except (OSError, sources.SourceError):
                return stop("INVALID_SOURCE", name)
            if answer["manifest_sha256"] != snapshot[1][intent]:
                return stop("VERSION_CHANGED", name)
            result["evidence"][name] = dict(origin="source", query=answer["query"],
                        claims=answer["evidence"], replaced=answer["replaced"], omitted=answer["omitted"],
                        slots=answer["slots"], coverage=answer["coverage"])
            if answer["decision"] == "CLARIFY" and answer.get("missing_field") == "condition":
                return stop("UNSUPPORTED_CONDITION", name)
            if answer["decision"] != "HIT":
                return stop(answer["reason"], name, answer["decision"])
            # Zwykłe query dopuszcza ogólną regułę "*". Wiązanie when wymaga
            # potwierdzenia wprost dla wybranego warunku, także po zmianie punktu.
            if "when" in field and not any(
                    claim["fields"]["condition"]["value"] == condition for claim in answer["evidence"]):
                return stop("NO_CLAIM", name)
            if answer["unit"] != ("days" if kind == "integer" else "text"):
                return stop("WRONG_UNIT", name)
            value = answer["value"]
        bad = "CLARIFY" if user else "ASK"
        if kind == "minute":
            parts = [day, value, cfg["zone"]] if user else value.split(" ")
            if len(parts) != 3 or parts[0] != day or parts[2] != cfg["zone"]:
                return stop("WRONG_DAY_OR_ZONE", name, bad)
            if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", parts[1]):
                return stop("INVALID_TIME", name, bad)
            num = int(parts[1][:2]) * 60 + int(parts[1][3:])
        elif kind == "integer":
            if not re.fullmatch(r"0|[1-9][0-9]*", value):
                return stop("INVALID_INTEGER", name, bad)
            if len(value) > len(str(row["high"])):
                return stop("OUT_OF_RANGE", name, bad)
            num = int(value)
        else:
            if value not in field["values"]:
                return stop("UNKNOWN_KEY", name, bad)
            num = field["values"][value]
        if not row["low"] <= num <= row["high"]:
            return stop("OUT_OF_RANGE", name, bad)
        result["fields"][name] = dict(original=value, value=num, unit=unit)
        packed[name] = num if kind == "enum" else dict(value=str(num), unit=unit)
    if "interval" in cfg:
        start, end = cfg["interval"]
        if result["fields"][start]["value"] >= result["fields"][end]["value"]:
            return stop("INVALID_INTERVAL", end)
    raw = schema.encode(packed)
    pair = models(schema.source)

    def current():
        try:
            return (_same_program(path, config_raw, program, schema.source)
                    and _snapshot(manifest, scope) == snapshot)
        except (OSError, sources.SourceError):
            return False

    if not current():
        return stop("VERSION_CHANGED")
    fingerprints = {fmt: m.digest for fmt, m in zip(FORMATS, pair)}
    if prepare_only:
        return dict(result, decision="READY", reason="PREPARED", models=fingerprints)
    output = _run(pair, raw)
    # Both runtimes must finish before the last check. Never publish a decision
    # if a new notice or program replaced the inputs during execution.
    if not current():
        return stop("VERSION_CHANGED")
    label = cfg.get("results", {}).get(str(output[0]))
    return dict(result, decision="HIT", reason="EXECUTED", message=label, output=output,
                models=fingerprints)


def describe(result):
    lines = [f'{result["item"]} · {result["zone"]} · dzień sprawy (day) {result["day"]}'
             f' · weryfikacja (today) {result["today"]}']
    if result["simulated_today"]:
        lines.append("Symulacja z datą weryfikacji podaną przez --today.")
    if result["historical"]:
        lines.append("Symulacja historyczna. Wynik dotyczy minionego dnia.")
    if result["decision"] == "HIT":
        lines.append(result.get("message") or f'Wynik AIM {result["output"]}')
    else:
        where = f' · pole {result["field"]}' if result["field"] else ""
        lines.append(f'{result["decision"]} · {result["reason"]}{where} · pominięto wykonanie.')
    for name, proof in result["evidence"].items():
        facts = result["fields"].get(name)
        origin = ("podane przez użytkownika" if proof["origin"] == "user" else
                  ", ".join(f'{c["source_id"]}/{c["claim_id"]}' for c in proof["claims"]) or "brak potwierdzenia")
        if len(proof.get("slots", [])) > 4:
            origin = "za dużo wpisów " + ", ".join(proof["slots"])
        value = f'{facts["original"]} → {facts["value"]} {facts["unit"]}' if facts else "?"
        lines.append(f"{name} · {value} · {origin}")
        lines.extend(explain_selection(proof))
    return "\n".join(lines)


def main(argv):
    parser = argparse.ArgumentParser(prog="aim bind", description=__doc__, allow_abbrev=False)
    parser.add_argument("binding", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--set", dest="values", action="append", default=[], metavar="POLE=WARTOŚĆ",
                      help="Ustaw pole użytkownika, np. przyjazd=18:15")
    mode.add_argument("--check", action="store_true", help="Sprawdź projekt i wszystkie źródła bez obliczenia")
    parser.add_argument("--today", help="Dzień weryfikacji źródeł do testu YYYY-MM-DD")
    parser.add_argument("--json", action="store_true", help="Pełne dane i dowody")
    args = parser.parse_args(argv)
    try:
        if args.check:
            report = check(args.binding, today=args.today)
            if args.json:
                print(json.dumps(report, ensure_ascii=False))
            else:
                print(f'Źródła gotowe do odczytu · {len(report["sources"])} · {report["today"]}'
                      + (" · symulacja --today" if report["simulated_today"] else ""))
                print("Nie wykonywano decyzji. Odczyt może wymagać dodatkowych danych.")
            return 0
        values = {}
        for item in args.values:
            key, eq, value = item.partition("=")
            _check(eq and key and key not in values, "Wymagane niepowtarzalne POLE=WARTOŚĆ.")
            values[key] = value
        result = bind(args.binding, values, today=args.today)
        print(json.dumps(result, ensure_ascii=False) if args.json else describe(result))
        return 0
    except (OSError, ValueError, RecursionError) as exc:
        if args.check and args.json:
            print(json.dumps(dict(ok=False, error=str(exc)), ensure_ascii=False))
        else:
            print(f"AIM bind · {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
