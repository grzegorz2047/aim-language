"""Dostęp do laboratorium edycji z CLI AIM i z modułu Pythona."""
import argparse
import csv
import json
from pathlib import Path
import re
import sqlite3
import sys

from aim_text import Editor, METHODS
from aim_text_model import encode
from aim_text_profile import apply_edits, edits, verify
from aim_text_queue import pending, process
from aim_text_train import build, train_model
from aim_text_tune import activate, audit, examples, forget, record, rollback, tune


def _text(path):
    if path.stat().st_size > 400_000:
        raise ValueError("Tekst przekracza rozmiar pojedynczej notatki.")
    text = path.read_bytes().decode("utf-8")
    verify(text)
    return text


def markdown(rows):
    groups = {"task": "Do zrobienia", "review": "Do sprawdzenia",
              "question": "Pytania", "decision": "Decyzje", "background": "Pozostałe"}
    lines = ["# Zatwierdzona notatka"]
    for name, title in groups.items():
        subset = [r for r in rows if r["category"] == name]
        if subset:
            lines.extend(["", f"## {title}", ""])
        for row in subset:
            value = re.sub(r"([\\\[\]<>*_~\x60&])", r"\\\1", row["text"])
            tick = "[ ] " if name == "task" else ""
            lines.append(f"- {tick}{value} · bajty [{row['start']},{row['end']})")
    return "\n".join(lines)+"\n"


def _write(path, value):
    with path.open("xb") as file:
        file.write(value)


class TextParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **{"allow_abbrev": False, **kwargs})


def parser():
    p = TextParser(prog="aim text", description="Lokalne propozycje pisowni i weryfikacja. "
                   "Domyślnie n-gramy. Sieć i Notatnik są eksperymentalne.")
    sub = p.add_subparsers(dest="command", required=True)
    studio = sub.add_parser("studio", help="Eksperymentalny Notatnik w oknie Tk")
    studio.add_argument("--model", type=Path)
    for name in ("scan", "tasks", "queue"):
        item = sub.add_parser(name)
        item.add_argument("source", type=Path)
        item.add_argument("--model", type=Path)
        item.add_argument("--json", action="store_true")
        if name != "tasks":
            item.add_argument("--method", choices=METHODS, default="ngram", help="Domyślnie ngram. Wariant network jest eksperymentalny.")
        if name == "scan":
            item.add_argument("--backend", choices=("safetensors", "onnx"), default="safetensors")
        if name == "queue":
            item.add_argument("--work", type=Path, required=True)
            item.add_argument("--limit", type=int)
        else:
            item.add_argument("-o", "--out", type=Path)
    item = sub.add_parser("pending")
    item.add_argument("work", type=Path)
    item.add_argument("--review-only", action="store_true")
    item.add_argument("-o", "--out", type=Path, required=True)
    item = sub.add_parser("accept")
    item.add_argument("source", type=Path)
    item.add_argument("edits", type=Path)
    item.add_argument("--manual", action="store_true")
    item.add_argument("-o", "--out", type=Path, required=True)
    for name in ("build", "train"):
        item = sub.add_parser(name)
        item.add_argument("source", type=Path)
        item.add_argument("-o", "--out", type=Path, required=True)
        item.add_argument("--assets", type=Path)
        if name == "train":
            item.add_argument("--valid", type=Path, required=True)
            item.add_argument("--seed", type=int, default=901)
    item = sub.add_parser("audit")
    item.add_argument("model", type=Path)
    item.add_argument("--previous", type=Path)
    item = sub.add_parser("examples")
    item.add_argument("journal", type=Path)
    mode = item.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--forget", type=int)
    mode.add_argument("--add", type=Path, nargs=2, metavar=("ORIGINAL", "ACCEPTED"))
    item.add_argument("--consent", action="store_true")
    item = sub.add_parser("tune")
    item.add_argument("model", type=Path)
    item.add_argument("journal", type=Path)
    item.add_argument("--seed", type=int, default=901)
    item.add_argument("--valid", type=Path, required=True)
    item.add_argument("-o", "--out", type=Path, required=True)
    item = sub.add_parser("activate")
    item.add_argument("registry", type=Path)
    item.add_argument("model", type=Path)
    item.add_argument("--confirm", action="store_true")
    item.add_argument("--valid", type=Path)
    item = sub.add_parser("rollback")
    item.add_argument("registry", type=Path)
    return p


def execute(args):
    name = args.command
    if name == "studio":
        try:
            from aim_studio import main as launch
            launch(["--model", str(args.model)] if args.model else [])
        except ImportError as exc:
            raise ValueError(f"Sprawdź instalację Tk i bibliotek AIM. {exc}") from exc
        return
    if name in ("scan", "tasks"):
        text = _text(args.source)
        if name == "scan":
            rows = Editor(args.model, backend=args.backend).scan(text, method=args.method)
            lines = [f"[{r['start']},{r['end']}) {r['state']} {r['original']} → "
                     f"{r['suggestion']}   ({', '.join(r['choices'])})"
                     for r in rows if r["state"] != "KEEP"]
            output = "\n".join(lines or ["Brak zmian do sprawdzenia."]) + "\n"
        else:
            rows = Editor(args.model).tasks(text)
            output = markdown(rows)
        if args.json:
            output = json.dumps(rows, ensure_ascii=False, indent=2)+"\n"
        if args.out:
            _write(args.out, output.encode())
        else:
            print(output, end="")
        return
    if name == "accept":
        selected = json.loads(args.edits.read_bytes())
        if not isinstance(selected, list):
            raise ValueError("Przekaż tablicę jawnie wybranych zmian.")
        function = edits if args.manual else apply_edits
        value = function(_text(args.source), selected)
        _write(args.out, value.encode())
        return {"selected": len(selected)}
    if name == "build":
        return build(_text(args.source), args.source.parent, args.out, assets=args.assets)["report"]
    if name == "train":
        return train_model(args.source, args.valid, args.out, seed=args.seed, assets=args.assets)["report"]
    if name == "queue":
        def progress(n):
            print(f"Zapisano wierszy: {n}", file=sys.stderr)
        return process(args.source, args.work, model_dir=args.model, method=args.method,
                       limit=args.limit, progress=progress)
    if name == "pending":
        with args.out.open("xb") as file:
            for row in pending(args.work, review_only=args.review_only):
                file.write(encode(row)+b"\n")
        return
    if name == "examples":
        if args.list:
            return examples(args.journal)
        if args.forget is not None:
            return {"remaining": forget(args.journal, args.forget)}
        return {"examples": record(args.journal, *map(_text, args.add), consent=args.consent)}
    if name == "tune":
        return tune(args.model, args.journal, args.valid, args.out, seed=args.seed)
    if name == "audit":
        return audit(args.model, args.previous)
    if name == "activate":
        return activate(args.registry, args.model, confirm=args.confirm, valid_path=args.valid)
    if name == "rollback":
        return rollback(args.registry)
    raise ValueError("Nieobsługiwane polecenie.")


def main(argv=None):
    cmd = parser()
    args = cmd.parse_args(argv)
    try:
        result = execute(args)
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2 if isinstance(result, dict) and result.get("published") is False else 0
    except (OSError, ValueError, sqlite3.Error, csv.Error, RuntimeError, KeyError) as error:
        print(f"aim text — {error}", file=sys.stderr)
        return 2
