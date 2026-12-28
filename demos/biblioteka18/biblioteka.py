"""Biblioteka AIM Lab. Wyłącznie lokalne lekcje z przypisanym cytatem."""
import argparse
from hashlib import sha256
import hmac
import http.client
import json
from pathlib import Path
import secrets
import sys
import tempfile

if __package__:
    from . import uczen, zrodla
else:
    import uczen
    import zrodla

NEGATIVES = (
    "W którym miejscu w Krakowie mieszkał pan Tomasz?",
    "Ile kosztowała katarynka?",
    "Kim był Wokulski?",
    "Którędy nie spacerował pan Tomasz?",
    "Jaka jest jutro pogoda?",
)
MAX_HISTORY = 32


def encoded(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def revision(state):
    return sha256(encoded(state)).hexdigest()


def read(root):
    path = root / "notes.json"
    with path.open("rb") as f:
        raw = f.read(131073)
    if len(raw) > 131072:
        raise ValueError("Za duży notes.")
    state = zrodla.decode(raw.decode("utf-8"))
    try:
        if state["version"] != 1 or not isinstance(state["body"], str):
            raise ValueError("Niepoprawna wersja notesu.")
        zrodla.excerpts(state["body"])
        if not isinstance(state["lessons"], list) or len(state["lessons"]) > MAX_HISTORY:
            raise ValueError("Niepoprawna historia.")
        for item in state["lessons"] + ([] if state["candidate"] is None else [state["candidate"]]):
            check_question(item["question"])
            if (not isinstance(item["teacher"], str)
                    or evidence(state, item["id"]) != item["evidence"]):
                raise ValueError("Lekcja nie odpowiada źródłu.")
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("Niepoprawna zawartość notesu.") from error
    return state


def save(root, before, state):
    # Odpowiedź nauczyciela może trwać. Blokada obejmuje tylko porównanie i zapis.
    lock = root / ".lock"
    try:
        with lock.open("xb"):
            pass
    except FileExistsError:
        raise ValueError("Notes jest zablokowany (.lock). Poczekaj na zakończenie zapisu. "
                         "Jeśli po awarii żaden proces nie używa notesu, przenieś .lock poza "
                         "katalog projektu i ponów próbę.") from None
    try:
        if before is not None and revision(read(root)) != before:
            raise ValueError("Notes zmienił się w trakcie pracy. Powtórz porównanie.")
        state["nonce"] = secrets.token_hex(16)
        with tempfile.TemporaryDirectory(dir=root) as work:
            scratch = Path(work) / "notes.json"
            scratch.write_bytes(encoded(state))
            scratch.replace(root / "notes.json")
    finally:
        lock.unlink()


def source(state):
    return {"slug": zrodla.SLUG, "url": zrodla.SOURCE, "credit": zrodla.CREDIT,
            "body_sha256": zrodla.digest(state["body"]),
            "mode": "sample" if state["body"] == zrodla.SAMPLE else "katarynka"}


def evidence(state, number):
    quotes = zrodla.excerpts(state["body"])
    if type(number) is not int or not 1 <= number <= len(quotes):
        raise ValueError("Wybierz numer cytatu z listy quotes.")
    return {**source(state), **quotes[number-1]}


def check_question(question):
    if uczen.words(question) in {uczen.words(q) for q in NEGATIVES}:
        raise ValueError("Pytanie jest zarezerwowaną kontrolą odmowy.")


def student(state, candidate=False):
    items = state["lessons"] + ([state["candidate"]] if candidate else [])
    model = uczen.Student(items, len(zrodla.excerpts(state["body"])))
    count = model.check(uczen.memory(items))
    extra = list(NEGATIVES)
    if items:
        # Kontrast ma inną kolejność i negację. Nigdy nie wymagamy odmowy dla
        # innych wcześniej zatwierdzonych pytań.
        for item in items:
            text = uczen.words(item["question"])
            if len(text) < 16:
                changed = "nie " + " ".join(text)
                if len(changed) <= 180 and uczen.words(changed) not in uczen.memory(items):
                    extra.append(changed)
    if any(model.infer([model.features(uczen.words(q)) for q in extra])):
        raise ValueError("Regresja na kontrolnym pytaniu.")
    return model, {"checks": count + len(extra),
                   "safetensors": sha256(model.pair[0]).hexdigest(),
                   "onnx": sha256(model.pair[1]).hexdigest(),
                   "encoder": sha256(uczen.ENCODER).hexdigest()}


def answer(state, number):
    if not number:
        return {"status": "ASK", "id": 0}
    return {"status": "HIT", **evidence(state, number)}


def token(state, command, report):
    return revision([state, command, report])[:16]


def compare(state):
    active, report = student(state)
    result = {"status": "ACTIVE", "count": len(state["lessons"]), "active": report}
    item = state["candidate"]
    if item is not None:
        proposed, after = student(state, candidate=True)
        old_id = active.ask(item["question"])
        new_id = proposed.ask(item["question"])
        if (old_id == new_id or new_id != item["id"]
                or any(report[k] == after[k] for k in ("onnx", "safetensors"))):
            raise ValueError("Brak potwierdzonej zmiany w obu formatach.")
        result.update(status="PROPOSAL", teacher=item["teacher"], question=item["question"],
                      before=answer(state, old_id), after=answer(state, new_id), proposed=after,
                      confirm=token(state, "activate", [report, after]),
                      reject_code=token(state, "reject", report))
    elif state["lessons"]:
        result.update(rollback_code=token(state, "rollback", report), last=state["lessons"][-1])
    return result


def ask_teacher(args, quotes, state):
    if args.device:
        if args.model or args.lms or args.port is not None:
            raise ValueError("Opcja --device samodzielnie wybiera lokalny model.")
        if __package__:
            from .qwen_local import local_qwen
        else:
            from qwen_local import local_qwen
        active, _ = student(state)
        declared = active.teacher()
        if not zrodla.valid_model(declared):
            raise ValueError("Oczekiwano deklaracji lokalnego nauczyciela Qwen.")
        with local_qwen(args.device, declared) as model:
            return zrodla.choose(args.question, quotes, model=model, lms=True), declared
    if not args.model or (args.lms and args.port is not None):
        raise ValueError("Podaj --model oraz --lms albo port HTTP.")
    active, _ = student(state)
    declared = active.teacher()
    if declared != zrodla.MODEL or (not args.lms and args.model != declared):
        raise ValueError("Wymagany nauczyciel Qwen zgodny z importem ucznia.")
    return zrodla.choose(args.question, quotes, model=args.model, lms=args.lms,
                         port=1234 if args.port is None else args.port), args.model


def run(args):
    command, root = args.command, args.folder
    if command == "init":
        if root.exists():
            raise ValueError("Użyj nowego katalogu projektu.")
        body = zrodla.fetch(args.refresh) if args.refresh else zrodla.SAMPLE
        state = dict(version=1, body=body, lessons=[], candidate=None)
        root.mkdir(parents=True)
        save(root, None, state)
        return {"status": "READY", **source(state), "quotes": zrodla.excerpts(body)}
    state = read(root)
    before = revision(state)
    quotes = zrodla.excerpts(state["body"])
    if command == "quotes":
        return {**source(state), "quotes": quotes}
    if command == "ask":
        try:
            uczen.words(args.question)
        except ValueError as exc:
            return {**answer(state, 0), "reason": str(exc)}
        active, _ = student(state)
        return answer(state, active.ask(args.question))
    if command == "export":
        active, report = student(state)
        args.out.mkdir(parents=True)
        files = {"uczen.aim": uczen.SOURCE.encode(), "lekcje.safetensors": active.classifier,
                 "uczen.safetensors": active.pair[0], "uczen.onnx": active.pair[1],
                 "slownik.json": encoded({"features": active.vocab, "source": source(state),
                                           "quotes": quotes})}
        for name, data in files.items():
            (args.out / name).write_bytes(data)
        return {"status": "EXPORTED", "active": report, "files": list(files)}
    if command == "compare":
        return compare(state)
    if command in ("teach", "correct"):
        if state["candidate"] is not None:
            raise ValueError("Najpierw aktywuj lub odrzuć oczekującą lekcję.")
        if len(state["lessons"]) >= MAX_HISTORY:
            raise ValueError("Osiągnięto limit 32 wpisów. Zacznij nowy projekt.")
        check_question(args.question)
        if command == "teach":
            number, teacher = ask_teacher(args, quotes, state)
            if not number:
                return {**answer(state, 0), "reason": "Brak stabilnego wyboru nauczyciela."}
        else:
            number, teacher = args.id, "user"
        state["candidate"] = dict(question=args.question, id=number, teacher=teacher,
                                  evidence=evidence(state, number))
        compare(state)
        save(root, before, state)
        return compare(state)

    current = compare(state)
    key = {"activate": "confirm", "rollback": "rollback_code", "reject": "reject_code"}[command]
    if (key not in current or not args.confirm.isascii()
            or not hmac.compare_digest(current[key], args.confirm)):
        raise ValueError("Brak zgodnej operacji lub nieaktualny kod. Użyj compare.")
    if command == "rollback":
        state["lessons"].pop()
    elif command == "activate":
        state["lessons"].append(state["candidate"])
    state["candidate"] = None
    compare(state)
    save(root, before, state)
    return compare(state)


def main(argv=None):
    cli = argparse.ArgumentParser(description="Biblioteka AIM Lab. Nauka doboru cytatów z Katarynki.")
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("init", "quotes", "ask", "teach", "correct", "compare",
                 "activate", "reject", "rollback", "export"):
        sub = commands.add_parser(name)
        sub.add_argument("folder", type=Path)
        if name == "init":
            sub.add_argument("--refresh", choices=[zrodla.SLUG])
        if name in ("ask", "teach", "correct"):
            sub.add_argument("question")
        if name == "teach":
            sub.add_argument("--model")
            sub.add_argument("--lms", action="store_true")
            sub.add_argument("--port", type=int)
            sub.add_argument("--device", choices=["cpu", "gpu"])
        if name == "correct":
            sub.add_argument("--id", type=int, required=True)
        if name in ("activate", "rollback", "reject"):
            sub.add_argument("--confirm", required=True)
        if name == "export":
            sub.add_argument("out", type=Path)
    try:
        result = run(cli.parse_args(argv))
    except (ValueError, RuntimeError, OSError, http.client.HTTPException) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
