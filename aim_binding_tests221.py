"""Testy deklaratywne programu AIM z wiązaniem źródeł."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import aim_binding22 as binding
import aim_sources19 as sources


_RESULT = ("decision", "reason", "field", "output")
_EXTRA = ("omitted", "replaced")


def _validate_case(case, fields, users):
    sources._object(case, ("name", "today", "inputs", "expect"))
    sources._string(case["name"], "name")
    sources._day(case["today"])
    inputs = case["inputs"]
    if not (isinstance(inputs, dict) and inputs.keys() <= users
            and all(isinstance(value, str) for value in inputs.values())):
        raise ValueError("inputs wymaga pól użytkownika z wartościami tekstowymi.")
    expected = case["expect"]
    sources._object(expected, (*_RESULT, "claims"), _EXTRA)
    if expected["decision"] not in ("HIT", "CLARIFY", "ASK", "CONFLICT"):
        raise ValueError("Nieznana decyzja w expect.decision.")
    sources._string(expected["reason"], "expect.reason")
    field = expected["field"]
    if field is not None and not (isinstance(field, str) and field in fields):
        raise ValueError("expect.field musi być nazwą pola rekordu lub null.")
    output = expected["output"]
    if output is not None and not (isinstance(output, list)
                                   and all(type(v) is int and 0 <= v <= 255 for v in output)):
        raise ValueError("expect.output wymaga listy bajtów lub null.")
    for kind in ("claims", *_EXTRA):
        if kind not in expected:
            continue
        group = expected[kind]
        if not isinstance(group, dict) or not group.keys() <= fields.keys() - users:
            raise ValueError(f"expect.{kind} wymaga nazw pól pobieranych ze źródeł.")
        for key, ids in group.items():
            if not (isinstance(ids, list) and all(sources._id(i) for i in ids) and ids == sorted(set(ids))):
                raise ValueError(f"expect.{kind}.{key} wymaga posortowanych identyfikatorów bez powtórzeń.")


def read_cases(path, fields):
    """Sprawdź strukturę pliku bez uruchamiania wiązania."""
    obj = sources._json(sources._read(Path(path)))
    sources._object(obj, ("tests",))
    cases = sources._list(obj["tests"], "tests")
    if not cases:
        raise ValueError("Brak przypadków w tests.")
    users = {k for k, spec in fields.items() if "user" in spec}
    seen = set()
    # Filtr wybiera przypadki do wykonania dopiero po weryfikacji całego pliku.
    for index, case in enumerate(cases, 1):
        try:
            _validate_case(case, fields, users)
            if case["name"] in seen:
                raise ValueError(f'Powtórzona nazwa „{case["name"]}”.')
            seen.add(case["name"])
        except ValueError as exc:
            raise ValueError(f"Test {index} · {exc}") from exc
    return cases


def _suite(path, fields, match):
    cases = read_cases(path, fields)
    if match is None:
        return cases
    if not isinstance(match, str) or not match.strip():
        raise ValueError("Opcja -k wymaga niepustego fragmentu nazwy.")
    chosen = [case for case in cases if match.casefold() in case["name"].casefold()]
    if not chosen:
        raise ValueError("Żaden test nie pasuje do filtra -k.")
    return chosen


def _actual(answer):
    result = {key: answer[key] for key in _RESULT}
    for kind in ("claims", *_EXTRA):
        result[kind] = {
            key: sorted(row["claim_id"] for row in proof[kind])
            for key, proof in answer["evidence"].items() if proof["origin"] == "source"
        }
    return result


def _matches(expected, actual):
    for key, value in expected.items():
        if key in _EXTRA:
            # Brak odczytu pola różni się od odczytu, który zwrócił pustą listę.
            if any(actual[key].get(name) != ids for name, ids in value.items()):
                return False
        elif actual[key] != value:
            return False
    return True


def run(path, cases, *, match=None):
    """Uruchom wybrane przypadki bez zapisu. Brak lub błąd danych to też testowalny wynik."""
    path = binding._binding_path(path)
    config = binding._load(path)[0]
    tests = []
    for case in _suite(cases, config["fields"], match):
        actual = _actual(binding.bind(path, case["inputs"], today=case["today"]))
        expected = case["expect"]
        tests.append(dict(name=case["name"], expected=expected, actual=actual,
                          ok=_matches(expected, actual)))
    passed = sum(test["ok"] for test in tests)
    return dict(ok=passed == len(tests), total=len(tests), passed=passed, failed=len(tests)-passed,
                tests=tests)


def command(args):
    try:
        if len(args.extra_paths) != 1 or Path(args.extra_paths[0]).suffix.lower() != ".json":
            raise ValueError("Użyj aim test binding.json przypadki.json [-k FRAGMENT] [--json].")
        report = run(args.source, args.extra_paths[0], match=args.match)
    except (OSError, ValueError, RecursionError) as exc:
        if args.json:
            print(json.dumps(dict(ok=False, error=str(exc)), ensure_ascii=False))
        else:
            print(f"AIM test · {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        for test in report["tests"]:
            if not test["ok"]:
                print("Niezgodność ·", test["name"])
                print("  Oczekiwano", json.dumps(test["expected"], ensure_ascii=False))
                print("  Otrzymano ", json.dumps(test["actual"], ensure_ascii=False))
        print(f'Testy wiązania · {report["passed"]}/{report["total"]}')
    return int(not report["ok"])
