"""Dodatkowe zestawy rozpoznawane podczas wyszukiwania testów jednostkowych."""

from io import StringIO
import os
from pathlib import Path
import re
import shlex
import sys


def _argument(path):
    # argparse nie może pomylić nazwy z opcją. Nie składaj ścieżki z fragmentów polecenia.
    name = path.as_posix()
    return "./" + name if name.startswith("-") else name


def _binding(path, cases):
    from aim_binding22 import read_config
    from aim_binding_tests221 import read_cases

    try:
        # Tylko zawartość obu plików. Nie otwieraj programu, manifestu ani źródeł.
        _, config, _ = read_config(path)
        if cases:
            read_cases(cases, config["fields"])
    except (OSError, ValueError, RecursionError) as exc:
        return f"Sprawdź pliki wiązania. {exc}", None
    if cases:
        return "Testy wiązania uruchamia się osobno.", ["aim", "test", _argument(path), _argument(cases)]
    return "Brak przypadki.json. Możesz sprawdzić konfigurację.", ["aim", "bind", _argument(path), "--check"]


def _entry(path, kind, reason, args=None):
    return dict(path=path.as_posix(), kind=kind, reason=reason, args=args)


def additional_tests(paths):
    """Opisz tylko zwykłe pliki znalezione w przeszukanych katalogach."""
    from aim_project21 import assistant_declaration
    from aim_sources19 import _read

    skipped, hints = [], []
    assistants, unreadable, paired = set(), {}, set()
    ordered = sorted(paths, key=Path.as_posix)
    for path in ordered:
        if path.suffix.lower() != ".aim" or path.name.lower().endswith(".test.aim"):
            continue
        try:
            # _read ogranicza odczyt do 1 MiB nawet przy jednym wielkim wierszu.
            raw = _read(path)
            assistant = assistant_declaration(StringIO(raw.decode("utf-8-sig"), newline=None))
        except OSError as exc:
            unreadable[path] = f"Nie można odczytać {path.name}. {exc.strerror or exc}"
        except ValueError as exc:
            unreadable[path] = str(exc)
        else:
            if assistant:
                assistants.add(path)
                hints.append(_entry(path, "assistant", "Wskaż plik rozmów zamiast ROZMOWY.json."))

    for path in ordered:
        if path.name.lower() == "binding.json":
            cases = path.with_name("przypadki.json")
            cases = paths.get(cases)
            reason, args = _binding(path, cases)
            (skipped if cases else hints).append(_entry(path, "binding", reason, args))
        elif path.name.lower().endswith(".test.csv"):
            program = path.with_name(path.name[:-len(".test.csv")] + ".aim")
            args = None
            if program not in paths:
                reason = f"Brak zwykłego pliku {program.name} obok zestawu."
            elif program.name.lower().endswith(".test.aim"):
                reason = f"{program.name} jest plikiem testów jednostkowych. Wskaż program dla CSV."
            elif program in unreadable:
                reason = unreadable[program]
                paired.add(program)
            elif program in assistants:
                reason = "Program assistant wymaga rozmów w JSON. Nie przyjmuje CSV."
            else:
                reason = "Testy CSV uruchamia się osobno."
                args = ["aim", "test", _argument(paths[program]), _argument(path)]
            skipped.append(_entry(path, "csv", reason, args))
    hints.extend(_entry(path, "source", error) for path, error in unreadable.items() if path not in paired)
    return skipped, sorted(hints, key=lambda item: item["path"])


def _quote(arg):
    if os.name != "nt":
        return shlex.quote(arg)
    if re.fullmatch(r"[a-zA-Z0-9_./:=+-]+", arg):
        return arg
    # PowerShell rozpoznaje także apostrofy typograficzne. Znak @ może rozpocząć wyrażenie.
    return "'" + re.sub(r"['\u2018-\u201b]", lambda m: m[0] * 2, arg) + "'"


def print_suggestions(skipped, hints):
    """Zostaw samo podsumowanie na stdout. W JSON nie wypisuj nic na stderr."""
    for title, entries in (("Pominięte zestawy", skipped), ("Wskazówki", hints)):
        if entries:
            print(f"\n{title}", file=sys.stderr)
        for item in entries:
            args = item["args"]
            if item["kind"] == "assistant":
                args = ["aim", "test", _argument(Path(item["path"])), "ROZMOWY.json"]
            reason = item["reason"]
            if args and not all(arg.isprintable() for arg in args):
                reason = "Nazwa zawiera znaki niedrukowalne. Zmień ją przed uruchomieniem."
            elif args and os.name == "nt" and any(re.search(r"[&|<>^%!()]", arg) for arg in args):
                # PowerShell może przekazać argument do aim.cmd bez otaczających go cudzysłowów.
                reason = "Nazwa zawiera znaki specjalne dla aim.cmd. Zmień ją lub użyj args z --json bez powłoki."
            elif args:
                print("  " + " ".join(map(_quote, args)), file=sys.stderr)
                continue
            safe = "".join(c if c.isprintable() else ascii(c)[1:-1] for c in reason)
            print(f"  {item['path']!r} · {safe}", file=sys.stderr)
