"""Local multi-source conversation and supervised lessons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from aim_assistant20 import Project, initialize, start, check, locked, normalize
from aim_sources_cli import describe


def mentor(text, device):
    """Send only the chosen sample to the local teacher. Proposals are never applied."""
    if (Path(__file__).parent / "demos/biblioteka18/__init__.py").is_file():
        from demos.biblioteka18 import qwen_local, zrodla
    else:
        from aim_library import qwen_local, zrodla
    normalize(text)
    prompt = ('Rewrite the supplied Polish question in Polish in two different ways. '
              'Preserve the exact subject, question type and all conditions. Return ONLY a JSON array '
              'of two strings. No objects, no explanation. Example input: "Gdzie jest dworzec?" '
              'Example output: ["W którym miejscu znajduje się dworzec?", "Gdzie znajdę dworzec?"] '
              'Actual input: ' + json.dumps(text, ensure_ascii=False))
    with qwen_local.local_qwen(device, qwen_local.MODEL) as model:
        result = zrodla.local_cli(zrodla.lms_binary(), [
            "chat", model, "-p", prompt, "--reasoning", "off", "--dont-fetch-catalog", "--ttl", "300"],
            zrodla.MAX_REPLY, 90)
    import re
    clean = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", result).strip()
    if clean.startswith("```json") and clean.endswith("```"):
        clean = clean[7:-3]
    try:
        replies = json.loads(clean)
        check(isinstance(replies, list) and len(replies) == 2 and
              len({normalize(text), *map(normalize, replies)}) == 3, "Niepoprawna lista.")
    except (ValueError, RecursionError):
        raise ValueError("Nauczyciel nie zwrócił dwóch różnych pytań. Nic nie zapisano.") from None
    return {"suggestions": replies, "saved": False, "device": device}


def _input(prompt):
    text = input(prompt).strip()
    if text == "/koniec":
        raise EOFError
    return text


def _choose(options, question, labels=None):
    labels = labels or {}
    print(question)
    indices = {str(i): key for i, key in enumerate(options, 1)}
    for number, key in indices.items():
        label = labels.get(key, key)
        display = f"{label} ({key})" if label != key else key
        print(f"  #{number}  {display}")
    while True:
        selected = _input("> ")
        if not selected:
            return None
        if selected.startswith("#") and selected[1:] in indices:
            return indices[selected[1:]]
        if not labels and selected in options:
            return selected
        matches = {k for k in options if selected.casefold() in
                   (k.casefold(), labels.get(k, k).casefold())}
        if selected in indices and (labels or not matches):
            matches.add(indices[selected])
        if len(matches) == 1:
            return matches.pop()
        if matches:
            print("Ten wybór pasuje do kilku pozycji. Wpisz numer z #.")
            continue
        print("Wybierz nazwę lub numer z #, np. #1. Enter pomija.")


class _ProjectError(ValueError):
    """Stop a conversation that no longer has a readable project."""


def _open_chat(path):
    try:
        return Project(path)
    except ValueError as exc:
        raise _ProjectError(str(exc)) from exc


def _condition(project, answer, route, scope, day):
    if answer.get("missing_field") == "condition":
        condition = _choose(answer["options"], "Jaki warunek ma zastosowanie? none oznacza brak wyjątku.")
        if condition:
            current = _open_chat(project.root)
            check(current.revision == project.revision, "Projekt się zmienił. Powtórz pytanie.")
            return current.fact(route, scope, day, condition), condition
    return answer, "?"


def _offer_lesson(project, text, route, scope, day, condition, answer):
    if _input("Wpisać to pytanie do podglądu lekcji? [t/N] ").lower() != "t":
        return
    params = dict(scope=scope, texts=[text], intent=route, day=day, condition=condition)
    current = _open_chat(project.root)
    check(current.revision == project.revision, "Projekt się zmienił. Powtórz pytanie.")
    preview = current.update("learn", **params)
    check(preview["answer"] == answer, "Źródło się zmieniło. Powtórz pytanie.")
    print(f"Zapamiętać „{text}” jako {current.routes[route]['label']} ({route})?")
    print(f"Teraz · {preview['preview']}")
    for proof in answer["evidence"]:
        print(f"  {proof['source_id']} / {proof['claim_id']} · sprawdzono {proof['checked']}")
    print(f"confirm = {preview['confirm']}")
    code = _input("Aby zapamiętać, przepisz kod confirm. Enter anuluje. > ")
    if code:
        with locked(project.root):
            _open_chat(project.root).update("learn", **params, confirm=code)
        print("Zapisano lekcję.")


def chat(path, scope, day, shadow):
    if sys.stdin is not None and not sys.stdin.isatty() and hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8-sig", errors="strict")
    initial = _open_chat(path)
    check(not scope or scope in initial.scopes, "Nieznany zakres rozmowy.")
    print("Zakończ przez /koniec. Zmień zakres przez /zakres. Rozmowa nie jest zapisywana.")
    while True:
        try:
            text = _input("Ty > ")
            if text == "/zakres":
                scope = None
                continue
            if not text:
                continue
            project = _open_chat(path)
            if not scope:
                first = project.ask(text)
                if first["decision"] == "ASK":
                    print(describe(first))
                    continue
                scope = _choose(project.scopes, "Który zakres lub grupa?")
                if not scope:
                    continue
                project = _open_chat(path)
            answer = project.ask(text, scope, day=day, shadow=shadow)
            if answer["reason"] == "UNKNOWN_QUESTION":
                labels = {key: route["label"] for key, route in project.routes.items()}
                if answer.get("suggestion"):
                    print("Podpowiedź eksperymentalna · " + labels[answer["suggestion"]])
                route = _choose(list(labels), "Czego dotyczy pytanie? Enter pomija.", labels)
                if route is None:
                    print("Brak rozpoznanego celu.")
                    continue
                current = _open_chat(path)
                if current.revision != project.revision:
                    print("Projekt się zmienił. Powtórz pytanie.")
                    continue
                answer, condition = _condition(current, current.fact(route, scope, day), route, scope, day)
                print(describe(answer))
                if answer["decision"] == "HIT":
                    _offer_lesson(current, text, route, scope, day, condition, answer)
            else:
                answer, _ = _condition(project, answer, answer.get("intent_id"), scope, day)
                print(describe(answer))
        except (EOFError, KeyboardInterrupt):
            return 0
        except (_ProjectError, UnicodeDecodeError):
            raise
        except ValueError as exc:
            print(f"AIM · {exc}")


def parser():
    top = argparse.ArgumentParser(prog="aim assistant", description="Asystent z dowodami i cofaniem lekcji.",
                                  epilog="Dla plików .aim także add-source, migrate, form, guard. Zobacz aim assistant project --help.")
    sub = top.add_subparsers(dest="action", required=True)
    for name, help_text in (
        ("start", "Zbuduj pierwsze wagi z własnego projektu"),
        ("init", "Utwórz projekt kursu z trzema źródłami"), ("ask", "Zadaj pytanie"),
        ("chat", "Rozmowa z doprecyzowaniem"), ("learn", "Podgląd i zapis 1–5 pytań"),
        ("undo", "Cofnij ostatnią grupę lekcji"), ("forget", "Usuń pytanie z historii i wag"),
        ("history", "Zobacz przyjęte lekcje"), ("note", "Dodaj nierozpoznane pytanie do lokalnej kolejki"),
        ("suggest", "Pokaż propozycje dla nierozpoznanych pytań"),
        ("mentor", "Lokalny Qwen proponuje parafrazy jednej przyjętej lekcji"),
        ("export", "Eksportuj same wagi i metadane do nowego katalogu"),
        ("refresh", "Podgląd skutków aktualizacji źródła JSON")):
        p = sub.add_parser(name, help=help_text, allow_abbrev=False)
        p.add_argument("project", type=Path)
        if name in ("ask","chat","learn","forget","note","suggest","export","mentor"):
            p.add_argument("--scope", required=name not in ("ask","chat"))
        if name in ("ask", "chat", "learn"):
            p.add_argument("--day", help="Dzień odniesienia RRRR-MM-DD")
        if name in ("ask", "learn"):
            p.add_argument("--condition", default="?")
        if name in ("ask", "chat"):
            p.add_argument("--shadow", action="store_true", help="Pokaż eksperymentalną sugestię celu")
        if name in ("ask", "forget", "note", "mentor"):
            p.add_argument("text")
        if name in ("learn","undo","forget","note","refresh"):
            p.add_argument("--confirm", metavar="KOD", help="Ponów po sprawdzeniu podglądu")
        if name == "learn":
            p.add_argument("texts", nargs="+")
            p.add_argument("--intent", required=True)
            p.add_argument("--replace", action="store_true")
            p.add_argument("--omit", type=int, action="append", default=[], metavar="NUMER")
        elif name == "export":
            p.add_argument("destination", type=Path)
        elif name == "ask":
            p.add_argument("--json", action="store_true")
        elif name == "mentor":
            p.add_argument("--device", choices=["cpu","gpu"], required=True)
        elif name == "refresh":
            p.add_argument("source")
            g = p.add_mutually_exclusive_group(required=True)
            g.add_argument("--file", type=Path)
            g.add_argument("--online", action="store_true")
            p.add_argument("--days", type=int, default=7)
            p.add_argument("--also", action="append", default=[], metavar="ID=PLIK.json")
    return top


def run(args):
    action = args.action
    if action == "init":
        return initialize(args.project)
    if action == "start":
        return start(args.project)
    project = Project(args.project)
    if action == "ask":
        return project.ask(args.text, args.scope, day=args.day, condition=args.condition, shadow=args.shadow)
    if action == "export":
        return project.export(args.scope, args.destination)
    if action == "history":
        return project.history()
    if action == "suggest":
        return project.suggestions(args.scope)
    if action == "mentor":
        check(project.student(args.scope).exact(args.text), "Nauczyciel wymaga zatwierdzonego pytania.")
        return mentor(args.text, args.device)
    if action == "refresh":
        from aim_refresh20 import refresh
        return refresh(project, args.source, online=args.online, file=args.file, days=args.days, confirm=args.confirm, also=args.also)
    params = {}
    if action == "learn":
        params.update(scope=args.scope, texts=args.texts, intent=args.intent, omitted=args.omit, replace=args.replace,
                      day=args.day, condition=args.condition)
    if action in ("note", "forget"):
        params.update(scope=args.scope, texts=[args.text])
    return project.update(action, **params, confirm=args.confirm)


def main(argv):
    if (argv and argv[0] in ("project", "add-source", "migrate", "form", "guard")
            or len(argv) > 1 and argv[1].lower().endswith(".aim") and not Path(argv[1]).is_dir()):
        from aim_project_cli import main as project_main
        return project_main(argv[1:] if argv[0] == "project" else argv)
    args = parser().parse_args(argv)
    try:
        if args.action == "chat":
            return chat(args.project, args.scope, args.day, args.shadow)
        if getattr(args, "confirm", None) is not None:
            with locked(args.project):
                result = run(args)
        else:
            result = run(args)
        if args.action == "ask" and not args.json:
            print(describe(result))
            if result.get("suggestion"):
                print("Podpowiedź eksperymentalna · " + result["suggestion"])
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError, RecursionError, AttributeError) as error:
        print(f"AIM assistant · {error}", file=sys.stderr)
        return 2
