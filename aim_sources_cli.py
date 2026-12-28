"""Interfejs wiersza poleceń do wersjonowanych źródeł AIM."""
import argparse
import json
from pathlib import Path
import sys


def explain_selection(result):
    reasons = {"LOWER_RANK": "niższa ranga", "EARLIER_START": "wcześniejszy początek",
               "GENERAL_RULE": "reguła ogólna"}
    for row in result.get("omitted", []):
        if row["conflicting"]:
            yield (f"  Pominięty wpis · {row['source_id']} / {row['claim_id']} · "
                   f"{row['value']} · {reasons[row['reason']]}")
    for row in result.get("replaced", []):
        value = row.get("fields", {}).get("value", {}).get("value", row["quote"])
        yield (f"  Poprzedni wpis · {row['source_id']} / {row['claim_id']} · {value} · "
               f"zastąpiony przez {', '.join(row.get('by', []))}")


def describe(result):
    labels = {"HIT": "Odpowiedź", "ASK": "Brak odpowiedzi",
              "CONFLICT": "Sprzeczne wpisy", "CLARIFY": "Doprecyzuj"}
    decision = result["decision"]
    lines = [f"{labels[decision]} ({decision})"]
    q = result.get("query", {})
    if q.get("scope") and q.get("day"):
        lines.append(f"Zakres {q['scope']} · na {q['day']}")
    if decision == "HIT":
        unit = result.get("unit")
        lines.append(str(result["value"]) + (f" {unit}" if unit not in ("text", "date", "bool", None) else ""))
    elif decision == "CLARIFY":
        lines.append(str(result.get("missing_field", "")) + " → " +
                     " / ".join(map(str, result.get("options", []))))
    if result.get("reason"):
        meaning = {
            "SEPARATE_CONTEXT": "Sformułuj pojedyncze pytanie. Podaj grupę i datę osobno.",
            "CONTROL": "To pytanie jest poza zakresem projektu.",
            "UNKNOWN_QUESTION": "Wybierz cel w rozmowie lub sprawdź nową lekcję.",
            "UNKNOWN_CONDITION": "Podany warunek nie występuje w słowniku.",
            "UNCONFIRMED_CLAIM": "Trzeba zatwierdzić odczyt dokumentu.",
            "UNREAD_SOURCE": "Brak kompletnego odczytu źródła.",
            "STALE_SOURCE": "Trzeba odświeżyć źródło.",
            "CHANGED_SOURCE": "Treść dokumentu się zmieniła.",
            "MATCH": "Potwierdzono w źródłach.",
        }.get(result["reason"])
        lines.append("Powód · " + (meaning or result["reason"]))
    for row in result.get("evidence", []):
        excerpt = row["quote"]
        if excerpt.startswith("{"):
            excerpt = " ".join(line.strip() for line in excerpt.splitlines())
        lines.append(f"  {row['source_id']} / {row['claim_id']} · {excerpt}")
    lines.extend(explain_selection(result))
    return "\n".join(lines)


def check_cases(path, cases):
    from aim_sources19 import query
    suite = json.loads(cases.read_text("utf8"))
    if not isinstance(suite, list) or not suite:
        raise ValueError("Oczekuję niepustej listy przypadków.")
    results = []
    for i, row in enumerate(suite, 1):
        if not isinstance(row, dict) or set(row) != {"query", "expect"}:
            raise ValueError(f"Próba {i} wymaga query i expect.")
        fields, expected = row["query"], row["expect"]
        if not isinstance(fields, dict) or not set(fields) <= {"scope","intent","subject","day","condition"} or not all(
                isinstance(v, str) for v in fields.values()):
            raise ValueError(f"Próba {i} zawiera nieznane pole lub wartość.")
        if not isinstance(expected, dict) or "decision" not in expected:
            raise ValueError(f"Próba {i} wymaga expect.decision.")
        got = query(path, **{**dict.fromkeys(("scope", "intent", "subject", "day"), ""), **fields})
        got["claims"] = sorted(e["claim_id"] for e in got.get("evidence", []))
        errors = {k: {"expect": v, "actual": got.get(k)} for k,v in expected.items()
                  if k not in got or type(v) is not type(got[k]) or got[k] != v}
        results.append({"case": i, "passed": not errors, "diff": errors})
    return {"passed": sum(r["passed"] for r in results), "total": len(results), "cases": results}


def main(argv):
    if argv[:1] == ["replace"]:
        from aim_replace221 import main as replace_main
        return replace_main(argv[1:])
    from aim_sources19 import query, review, confirm
    parser = argparse.ArgumentParser(prog="aim sources", description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    cmd.add_parser("replace", help="Porównaj i zatwierdź nowe wersje źródeł CSV lub JSON")
    for action, help_text in (("ask", "Zapytaj o jeden fakt"), ("review", "Pokaż pola i dowody"),
                              ("confirm", "Zatwierdź sprawdzoną wersję prozy"),
                              ("test", "Porównaj decyzje z plikiem przypadków JSON")):
        p = cmd.add_parser(action, help=help_text, allow_abbrev=False)
        p.add_argument("manifest", type=Path)
        p.add_argument("--json", action="store_true", help="Wynik do dalszego przetwarzania")
        if action == "ask":
            for key, desc in (("scope","zakres, np. lipowa"), ("intent","cel, np. odbior"),
                              ("subject","przedmiot, np. papier"), ("day","dzień odniesienia RRRR-MM-DD"),
                              ("condition","warunek, np. plomba")):
                p.add_argument("--"+key, default="?" if key=="condition" else "", help=desc)
        elif action == "confirm":
            p.add_argument("--confirm", required=True, metavar="KOD")
        elif action == "test":
            p.add_argument("cases", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "ask":
            result = query(args.manifest, scope=args.scope, intent=args.intent, subject=args.subject,
                           day=args.day, condition=args.condition)
        elif args.action == "test":
            result = check_cases(args.manifest, args.cases)
        elif args.action == "review":
            result = review(args.manifest)
        else:
            result = confirm(args.manifest, args.confirm)
        if args.action == "ask" and not args.json:
            print(describe(result))
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(args.action == "test" and result["passed"] != result["total"])
    except (OSError, ValueError, RecursionError) as error:
        print(f"AIM sources · {error}", file=sys.stderr)
        return 2
