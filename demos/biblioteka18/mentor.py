"""Wybór cytatu z prywatnego zestawu, potem decyzja własnego modelu AIM."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from aim_lang.records.values import read_json, record_layout
from aim_lang.frames.program import FrameProgram, metadata
if __package__:
    from .qwen_local import local_qwen, MODEL
    from .zrodla import choose
else:
    from qwen_local import local_qwen, MODEL
    from zrodla import choose


def valid(text, limit):
    return isinstance(text, str) and text.isprintable() and 0 < len(text.strip()) <= len(text) <= limit


def run(path, question, passages, device=None, *, identifier=None):
    if (device is None) == (identifier is None):
        raise ValueError("Wybierz --device lub --lms --model IDENTYFIKATOR.")
    if not valid(question, 180) or not isinstance(passages, list) or not 2 <= len(passages) <= 8:
        raise ValueError("Podaj pytanie do 180 znaków i listę od 2 do 8 cytatów.")
    if (not all(valid(text, 300) for text in passages)
            or len({text.strip().casefold() for text in passages}) != len(passages)
            or sum(len(s.encode("utf8")) for s in passages) > 2000):
        raise ValueError("Cytaty muszą być różne i jednowierszowe, do 300 znaków każdy i 2000 B łącznie.")
    raw, suffix = path.read_bytes(), path.suffix.lower()
    meta = metadata(raw, suffix)
    if meta.get("aim.teacher") != MODEL or meta.get("aim.format") != "18":
        raise ValueError('Program wymaga import "model:qwen3.5-2b" i pola choice z zakresem.')
    model = FrameProgram(raw, suffix)
    layout = record_layout(meta)
    if (model.width != 1 or json.loads(meta["aim.measures"]) != {"choice": {"low": 0, "high": len(passages)}}):
        raise ValueError(f"Wymagany jeden numer cytatu, choice: u8 in 0..={len(passages)}.")
    choices = [{"id": i, "quote": text} for i, text in enumerate(passages, 1)]
    if identifier is not None:
        selected = choose(question, choices, model=identifier, lms=True, book=False)
    else:
        with local_qwen(device, meta["aim.teacher"]) as handle:
            selected = choose(question, choices, model=handle, lms=True, book=False)
    data = bytes(layout.encode({"choice": selected}))
    out, length, status = model.run(np.frombuffer(data, np.uint8).reshape((1, 1)))
    if status[0]:
        raise ValueError(f"Program AIM zwrócił status {status[0]}.")
    answer = out[0, :length[0]].tobytes().decode("utf8")
    return {"status": "HIT" if selected else "ASK", "choice": selected,
            "quote": passages[selected-1] if selected else None, "answer": answer}


def main(argv=None):
    cli = argparse.ArgumentParser(prog="aim mentor", description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("question")
    cli.add_argument("--sources", type=Path, required=True, help="Plik JSON z listą cytatów")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--device", choices=("cpu", "gpu"), help="Uruchom i zwolnij własną instancję")
    mode.add_argument("--lms", action="store_true", help="Użyj działającej instancji z lms ps --json")
    cli.add_argument("--model", dest="identifier", help="Identyfikator aktywnego Qwen3.5-2B Q4_K_M")
    args = cli.parse_args(argv)
    if args.lms != (args.identifier is not None):
        cli.error("Opcje --lms i --model IDENTYFIKATOR wymagają siebie nawzajem.")
    try:
        result = run(args.model, args.question, read_json(args.sources), args.device,
                     identifier=args.identifier)
    except (OSError, RuntimeError, ValueError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
