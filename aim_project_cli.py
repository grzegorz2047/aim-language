"""Commands for assistant declarations. Directory-based projects keep their old CLI."""
import argparse
import json
from pathlib import Path
import time

import aim_project21 as project
from aim_assistant20 import check, encode, digest
import aim_facts21 as facts


def command(args, write_outputs):
    path = args.source
    if args.command == "test":
        check(len(args.extra_paths) == 1 and args.extra_paths[0].suffix.lower() == ".json"
              and (args.match is None or args.match.strip()), "Użyj aim test PROGRAM.aim ROZMOWY.json [-k NAZWA].")
        result = project.scenarios(path, args.extra_paths[0], args.match)
        if args.json:
            print(json.dumps(result, ensure_ascii=False))
        else:
            for err in result["errors"]:
                print(f"{err['name']}, tura {err['turn']} • {err['say']}")
                print("Oczekiwano", json.dumps(err["expected"], ensure_ascii=False))
                print("Otrzymano", json.dumps(err["actual"], ensure_ascii=False))
            print(f"Rozmowy {result['passed']}/{result['total']} • tury {result['turns']}")
        return int(not result["ok"])
    if args.command == "pack":
        from aim_pack21 import pack
        check(not any(getattr(args, key) is not None for key in
              ("from_csv", "key", "before", "after", "delimiter", "tolerance", "examples")) and not args.wizard,
              "Asystent nie obsługuje opcji porównania CSV.")
        report = pack(path, args.output, args.include, preview=args.preview, title=args.title, confirm=args.confirm)
        print(json.dumps(report, ensure_ascii=False, indent=None if args.json else 2))
        return 0
    check(not any(getattr(args, key, None) for key in ("optimize", "stream", "layout", "target", "precision")),
          "Dla projektu assistant użyj check albo build bez parametrów ramek.")
    info = facts.validate(path)
    plan, lex = project.public(path)
    check(plan == info["plan"], "Projekt uległ zmianie.")
    signature = project.contract(plan, lex)
    print(f"Asystent {plan['name']} • {signature}")
    for name, spec in plan["goals"].items():
        print(f"  {name} ({spec['type']}) ← {', '.join(spec['needs'])}")
    for warning in [*info["warnings"], *project.warnings(plan, lex)]:
        print("Uwaga •", warning)
    print("Wagi ONNX i SafeTensors wybierają decyzję oraz dowody z maksymalnie czterech wpisów.")
    print("Środowisko obsługuje rozmowę, daty, pliki, uprawnienia, cytaty i kolejność odczytów.")
    if args.command == "build":
        from aim_sources19_model import policy_pair
        weights = policy_pair()
        manifest = dict(version=21, plan=plan, contract=signature, lexicon=lex,
                        model_sha256=[digest(blob) for blob in weights],
                        sources_sha256=(info["review"] or {}).get("manifest_sha256"))
        targets = [path.with_suffix(ext) for ext in (".safetensors", ".onnx", ".plan.json")]
        check(all(not p.is_symlink() for p in targets), "Nie zapisuję przez dowiązanie.")
        write_outputs(targets, [*weights, encode(manifest)])
        print("Zapisano", *targets)
    return 0


def parser():
    top = argparse.ArgumentParser(prog="aim assistant", description="Projekty assistant w plikach .aim")
    sub = top.add_subparsers(dest="action", required=True)
    for name, help_text in (
        ("ask", "Zadaj jedno pytanie"), ("chat", "Prowadź rozmowę"),
        ("add-source", "Dodaj lub zastąp źródło CSV lub JSON"),
        ("migrate", "Przenieś projekt z 20.0 do nowego katalogu"),
        ("form", "Zapamiętaj odmianę dla pola"), ("learn", "Naucz zwrotu oznaczającego cel"),
        ("guard", "Rozpoznaj zwrot wymagający odmowy"), ("history", "Pokaż prywatne lekcje"),
        ("undo", "Cofnij ostatnią lekcję"), ("forget", "Usuń lekcję")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("project", type=Path, metavar="KATALOG" if name == "migrate" else "PROGRAM.aim")
        if name in ("ask", "form", "learn", "guard", "forget"):
            p.add_argument("text")
        if name in ("ask", "chat", "forget"):
            p.add_argument("--scope", help="Zakres, dla forget dotyczy pytań przeniesionych z 20.0")
        if name in ("ask", "chat"):
            p.add_argument("--day", help="Dzień rozmowy RRRR-MM-DD")
            p.add_argument("--shadow", action="store_true", help="Eksperymentalna sugestia po braku rozpoznania")
        if name == "form":
            p.add_argument("--field", required=True)
            p.add_argument("--value", required=True)
        if name == "learn":
            p.add_argument("--intent", required=True)
        if name == "add-source":
            p.add_argument("source")
            p.add_argument("--file", type=Path, required=True)
            p.add_argument("--scope", action="append")
            p.add_argument("--rank", type=int, default=1)
            p.add_argument("--days", type=int, default=7)
        if name == "migrate":
            p.add_argument("-o", "--output", type=Path)
        if name not in ("chat", "ask", "history"):
            p.add_argument("--confirm", metavar="KOD")
        if name != "chat":
            p.add_argument("--json", action="store_true")
    return top


def describe(row):
    state = row["state"]
    labels = [f"{k}={v}" + (" (z rozmowy)" if k in row["inherited"] else "")
              for k, v in state["fields"].items()]
    print(" • ".join([state["day"], state["goal"] or "bez celu", *labels]))
    if row["decision"] == "HIT":
        print(row["value"])
    elif row["decision"] == "CLARIFY":
        print("Wybierz", row["missing_field"], "•", " / ".join(row["options"]))
    elif row["reason"] == "YEAR_REQUIRED":
        print("Podaj rok dla 29 lutego i powtórz pytanie.")
    elif row["reason"] == "UNKNOWN":
        print("Nie rozpoznaję całego pytania. W czacie wpisz /naucz SŁOWO, aby dodać odmianę.")
    else:
        print(row["decision"], row["reason"])
    if row.get("suggestion"):
        print("Sugestia eksperymentalna • /cel", row["suggestion"], "lub /nowy, jeśli żaden cel nie pasuje.")
    for step in row["steps"]:
        for evidence in step["evidence"]:
            print(f"[{step['goal']} • {evidence['source_id']} • {evidence['claim_id']}] {evidence['quote']}")


def teach_form(path, plan, word):
    fields = list(dict.fromkeys(k for goal in plan["goals"].values() for k in goal["needs"]))

    def choose(label, options):
        print(label, " • ".join(f"{n}. {key}" for n, key in enumerate(options, 1)))
        selected = input("Numer lub Enter, aby anulować > ").strip()
        return next((key for n, key in enumerate(options, 1) if selected == str(n)), None)

    field = choose("Pole", fields)
    if not field:
        return
    value = choose("Wartość", plan["fields"][field])
    if not value:
        return
    args = (path, "form", word, field, value)
    preview = project.lesson(*args)
    print(f"„{word}” → {field} = {value}. Prywatna lekcja dla tego projektu.")
    if preview["ambiguous"]:
        print("Ta forma ma kilka znaczeń. Będę prosić o wybór.")
    if input("Aby zapisać, wpisz TAK > ").strip() == "TAK":
        project.lesson(*args, confirm=preview["token"])
        print("Zapisano. Powtórz pytanie.")


def run(args):
    path, action = args.project, args.action
    if action == "migrate":
        return facts.migrate(path, output=args.output, confirm=args.confirm)
    if action == "add-source":
        return facts.add_source(path, args.source, args.file, scopes=args.scope, rank=args.rank,
                                days=args.days, confirm=args.confirm)
    if action == "forget" and args.scope:
        return facts.forget_migrated(path, args.scope, args.text, confirm=args.confirm)
    if action not in ("ask", "chat"):
        return project.lesson(path, {"learn": "goal"}.get(action, action),
                              getattr(args, "text", ""), getattr(args, "field", ""),
                              getattr(args, "value", getattr(args, "intent", "")), getattr(args, "confirm", None))
    plan = facts.load(path)
    state = {}
    if args.scope:
        check(args.scope in plan["fields"][plan["scope"]], "Nieznany zakres.")
        state["fields"] = {plan["scope"]: args.scope}
    if args.day:
        project.dialog._day(args.day)
        state["day"] = args.day
    if action == "ask":
        return project.step(path, state, args.text, shadow=args.shadow)
    print(plan["name"], "• /cel NAZWA • /pole POLE WARTOŚĆ • /usun POLE • /dzien RRRR-MM-DD • /naucz SŁOWO • /nowy • /koniec")
    print("Cele", ", ".join(plan["goals"]))
    last = time.monotonic()
    while True:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            return
        if text.strip() == "/koniec":
            return
        if time.monotonic() - last >= 900:
            state = {}
            print("Po 15 minutach bezczynności zaczynamy nową rozmowę.")
        last = time.monotonic()
        if text.strip().startswith("/naucz "):
            state = {}
            try:
                teach_form(path, plan, text.strip().split(maxsplit=1)[1])
            except (OSError, ValueError) as error:
                print("Nie zapisano.", error)
            except (KeyboardInterrupt, EOFError):
                return
            continue
        result = project.step(path, state, text, shadow=args.shadow)
        state = result["state"]
        describe(result)


def main(argv):
    args = parser().parse_args(argv)
    try:
        result = run(args)
        if args.action == "ask" and not args.json:
            describe(result)
        elif result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2))
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False)
              if getattr(args, "json", False) else f"aim: {error}")
        return 1
