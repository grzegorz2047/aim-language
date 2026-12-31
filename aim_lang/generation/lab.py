"""Narzędzia aim writer. Uczenie, audyt, ślad wyborów i odtwarzanie szkicu."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import SafetensorError

from aim_lang.frames.program import metadata
from .program import (PARAMS, _fields, assemble, check_weights, compile_generation,
                        decode_generation, execute, parse_generation, read_weights)
from .model import quality, split, train_writer


def _program(path):
    raw = Path(path).read_bytes()
    if Path(path).suffix == ".safetensors":
        g, weights = decode_generation(raw)
        check_weights(g, weights)
        return g, weights
    if Path(path).suffix != ".onnx":
        raise ValueError("Podaj gotowy generator .onnx lub .safetensors.")
    import onnx
    from aim_lang.core.replacement import _require_inline_tensors
    meta = metadata(raw, ".onnx")
    g, _ = parse_generation(meta.get("aim.grammar", ""))
    model = onnx.load_model_from_string(raw)
    _require_inline_tensors(model)
    weights = {p.name: onnx.numpy_helper.to_array(p) for p in model.graph.initializer if p.name in PARAMS}
    canonical = onnx.load_model_from_string(assemble(g, weights)[1])
    if model != canonical:
        raise ValueError("Graf zawiera zmianę poza wagami writer.")
    return g, weights


def audit_generation(reference, candidate, *, require_change=False):
    a, w = _program(reference)
    b, v = _program(candidate)
    if a != b:
        raise ValueError("Zmieniono immutable grammar lub kontrakt generatora.")
    changed = [key for key in PARAMS if not np.array_equal(w[key], v[key])]
    if require_change and not changed:
        raise ValueError("Wagi generatora nie zmieniły się.")
    return {"ok": True, "grammar_sha256": a.meta()["aim.grammar_sha256"], "changed": changed}


def _row(g, data):
    if (not isinstance(data, list) or len(data) != g.width or
            not all(type(v) is int and 0 <= v <= 255 for v in data)):
        raise ValueError(f"Oczekiwano {g.width} bajtów 0…255.")
    return np.array([data], np.uint8)


def trace_generation(source, row):
    path = Path(source)
    raw = compile_generation(path.read_text("utf-8"), path.parent)[0]
    g, weights = decode_generation(raw)
    events = []
    output, length, status, route = execute(g, weights, _row(g, row), trace=events)
    return {"steps": events, "text": bytes(output[0, :length[0]]).decode(),
            "status": int(status[0]), "path": int(route[0]), "length": int(length[0])}


def _digest(path):
    digest = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def request(g, model, row, *, attempts=3, timeout_ms=1000):
    """Opis wejścia dla lokalnego adaptera. Wagi są tylko identyfikowane."""
    if (type(attempts) is not int or not 1 <= attempts <= 8 or
            type(timeout_ms) is not int or not 1 <= timeout_ms <= 60000):
        raise ValueError("Podaj 1…8 prób i limit 1…60000 ms.")
    fields, _ = _fields(g, _row(g, row)[0])
    if fields is None:
        raise ValueError("Pole digits zawiera bajty spoza cyfr ASCII.")
    seed = next((row[offset] for _, kind, offset, _ in g.offsets() if kind == "u8"), 0)
    # Szkic może przyjąć tylko całe przejścia, z dokładnym zapisem kopiowanych pól.
    transitions = [[fields[args[0]].decode()] if op == "copy" else args for op, *args in g.rules]
    return {"schema": "aim.local.v1", "model_sha256": _digest(model),
            "grammar_sha256": g.meta()["aim.grammar_sha256"], "row": row, "seed": seed,
            "max_bytes": g.limit, "attempts": attempts, "timeout_ms": timeout_ms,
            "alternatives": transitions}


def matches(alternatives, text):
    """Zachowaj wszystkie zgodne prefiksy, również dla choose("A", "AB")."""
    positions = {0}
    for options in alternatives:
        positions = {pos + len(word) for pos in positions for word in options
                     if text.startswith(word, pos)}
        if not positions:
            return False
    return len(text) in positions


def replay(g, model, row, log, *, attempts=3, timeout_ms=1000):
    contract = request(g, model, row, attempts=attempts, timeout_ms=timeout_ms)
    if (not isinstance(log, dict) or set(log) != {"request", "drafts"} or
            json.dumps(log["request"], sort_keys=True) != json.dumps(contract, sort_keys=True)):
        raise ValueError("Inny model, reguła, limity, ziarno lub rekord lokalnej próby.")
    drafts = log["drafts"]
    if not isinstance(drafts, list) or len(drafts) > attempts:
        raise ValueError("Przekroczony limit prób lub błędna lista szkiców.")
    result = {"decision": "EXHAUSTED", "text": "", "steps": [], "elapsed_ms": 0}
    for draft in drafts:
        if (not isinstance(draft, dict) or set(draft) != {"elapsed_ms", "text"}
                or type(draft["elapsed_ms"]) is not int or draft["elapsed_ms"] < 0
                or not isinstance(draft["text"], str)):
            raise ValueError("Szkic wymaga tekstu i nieujemnego czasu w ms.")
        result["elapsed_ms"] += draft["elapsed_ms"]
        text = draft["text"]
        if result["elapsed_ms"] > timeout_ms:
            code = "TIMEOUT"
        elif len(text.encode("utf-8")) > g.limit:
            code = "TOO_LONG"
        elif not matches(contract["alternatives"], text):
            code = "GRAMMAR"
        else:
            code = "ACCEPTED"
            result["text"] = text
        result["steps"].append(code)
        if code in ("TIMEOUT", "ACCEPTED"):
            result["decision"] = code
            break
    return result


def run_adapter(g, weights, row, adapter, destination, *, attempts, timeout_ms):
    """Call an explicitly selected local adapter. Keep the log compatible with replay."""
    import math
    import subprocess
    import tempfile
    from time import monotonic

    if destination.exists() or destination.suffix.lower() != ".json":
        raise ValueError("Wybierz nowy plik .json do zapisu prób.")
    if adapter.suffix.lower() != ".py" or not adapter.is_file():
        raise ValueError("Wybierz lokalny adapter .py.")
    contract = request(g, weights, row, attempts=attempts, timeout_ms=timeout_ms)
    log = {"request": contract, "drafts": []}
    remaining = timeout_ms
    for attempt in range(1, attempts+1):
        payload = json.dumps({"request": contract, "attempt": attempt}, ensure_ascii=False).encode("utf8")
        with tempfile.TemporaryFile() as output:
            start = monotonic()
            try:
                result = subprocess.run([sys.executable, "-I", "-X", "utf8", adapter, weights.resolve()],
                                        input=payload, stdout=output, timeout=remaining/1000)
            except subprocess.TimeoutExpired:
                text, elapsed = "", remaining + 1
            else:
                elapsed = math.ceil((monotonic() - start)*1000)
                if result.returncode or output.tell() > 4096:
                    raise ValueError("Adapter zakończył się błędem lub zwrócił ponad 4096 bajtów.")
                output.seek(0)
                text = json.loads(output.read().decode("utf8"))
                if not isinstance(text, str):
                    raise ValueError("Adapter musi zwrócić napis JSON.")
        log["drafts"].append({"elapsed_ms": elapsed, "text": text})
        remaining -= elapsed
        if remaining <= 0 or (len(text.encode("utf8")) <= g.limit and matches(contract["alternatives"], text)):
            break
    outcome = replay(g, weights, row, log, attempts=attempts, timeout_ms=timeout_ms)
    raw = json.dumps(log, ensure_ascii=False, indent=2).encode("utf8")
    if len(raw) > 65536:
        raise ValueError("Za duży zapis próby. Limit wynosi 64 KiB.")
    with destination.open("xb") as f:
        f.write(raw)
    return outcome


def _command(args):
    if args.cmd == "audit":
        return audit_generation(args.reference, args.candidate, require_change=args.require_change)
    if args.cmd == "trace":
        return trace_generation(args.source, args.row)
    g, filename = parse_generation(args.source.read_text("utf-8"))
    if args.cmd == "train":
        if args.output.suffix != ".safetensors" or args.output.exists():
            raise ValueError("Wybierz nowy plik .safetensors dla wag.")
        data, report = train_writer(g, args.train, args.validate, seed=args.seed, epochs=args.epochs)
        with args.output.open("xb") as f:
            f.write(data)
        return {"output": str(args.output), **report}
    if args.cmd == "evaluate":
        if filename is None:
            raise ValueError("Wskaż w using plik wytrenowanych wag.")
        weights = read_weights(g, (args.source.parent / filename).read_bytes())
        return quality(g, weights, *split(g, args.train, args.validate))
    limits = {"attempts": args.attempts, "timeout_ms": args.timeout_ms}
    if args.cmd == "local":
        return run_adapter(g, args.weights, args.row, args.adapter, args.log, **limits)
    if args.cmd == "request":
        return {"request": request(g, args.weights, args.row, **limits), "drafts": []}
    if args.log.stat().st_size > 65536:
        raise ValueError("Za duży zapis próby. Limit wynosi 64 KiB.")
    log = json.loads(args.log.read_text("utf-8-sig"))
    return replay(g, args.weights, args.row, log, **limits)


def main(argv):
    parser = argparse.ArgumentParser(prog="aim writer", description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("train", "evaluate", "trace", "request", "replay", "local", "audit"):
        p = sub.add_parser(name, allow_abbrev=False)
        if name == "audit":
            p.add_argument("reference", type=Path)
            p.add_argument("candidate", type=Path)
            p.add_argument("--require-change", action="store_true")
        else:
            p.add_argument("source", type=Path)
        if name in ("train", "evaluate"):
            p.add_argument("--train", type=Path, required=True)
            p.add_argument("--validate", type=Path, required=True)
        if name == "train":
            p.add_argument("--seed", type=int, default=7)
            p.add_argument("--epochs", type=int, default=160)
            p.add_argument("-o", "--output", type=Path, required=True)
        if name in ("trace", "request", "replay", "local"):
            p.add_argument("--row", type=int, nargs="+", required=True)
        if name in ("request", "replay", "local"):
            if name == "local":
                p.add_argument("--adapter", type=Path, required=True)
            if name in ("local", "replay"):
                p.add_argument("log", type=Path)
            p.add_argument("--weights", type=Path, required=True)
            p.add_argument("--attempts", type=int, default=3)
            p.add_argument("--timeout-ms", type=int, default=1000)
        p.add_argument("--json", action="store_true", help="Wynik jest zawsze w JSON.")
    args = parser.parse_args(argv)
    try:
        result = _command(args)
    except (ValueError, OSError, SafetensorError, RecursionError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
