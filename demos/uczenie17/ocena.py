"""Porównanie zamrożonej obserwacji z AIM 15.0. Żaden wynik nie zostaje lekcją."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from aim_lang.learn.notes import Observer, skeleton
from demos.lekcje.ocena import HERE as OLD, frozen
from demos.uczenie17.reader import Book, LABELS

LOCK = HERE / "freeze.json"


def verify():
    hashes = json.loads(LOCK.read_text(encoding="utf-8"))
    for rel, value in hashes.items():
        data = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != value:
            raise ValueError(f"{rel} odbiega od zamrożonej wersji.")
    return sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def train_demo(*, confirm=False):
    if confirm is not True:
        raise ValueError("Potwierdź zgodę na 20 demonstracyjnych cytatów.")
    book = Book("Próba 20 fikcyjnych notatek")
    train = frozen(OLD / "train.jsonl")
    quotes = {"ALFA": "Alfa Druk", "BETA": "Beta Papier"}
    for row in train:
        lesson = row["text"], quotes[row["expected"]], row["expected"]
        book.grant(*lesson, confirm=book.preview(*lesson)["token"])
    if len(train) != 20:
        raise ValueError("Potrzeba 20 odrębnych korekt.")
    return train, book


def score(rows):
    results = dict(count=len(rows), traps=sum(r["expected"] == "ASK" for r in rows))
    for model in ("N0", "dictionary", "N1", "candidate"):
        asks = sum(r[model] == "ASK" for r in rows)
        justified = sum(r[model] == r["expected"] == "ASK" for r in rows)
        errors = sum(r[model] not in ("ASK", r["expected"]) for r in rows)
        results[model] = dict(correct=len(rows)-asks-errors, wrong=errors, refused=asks,
                              expected_asks=justified, extra_asks=asks-justified)
    for name, changes in (("changed", True), ("unchanged", False)):
        group = [r for r in rows if (r["N0"] != r["candidate"]) == changes]
        results[name] = dict(checked=len(group), harms=sum(
            r["candidate"] not in ("ASK", r["expected"], r["N0"]) for r in group))
    base, now = results["N0"]["refused"], results["candidate"]["refused"]
    results["passes_numeric_check"] = bool(base and now*4 <= base*3
        and now < results["dictionary"]["refused"] and not results["changed"]["harms"])
    return results


def run_trial(book, observer, files, seen, details):
    raw, fresh, excluded, manifests = [], [], [], []
    for source, path in enumerate(files, 1):
        content = path.read_bytes().replace(b"\r\n", b"\n")
        rows = [json.loads(line) for line in content.decode("utf-8-sig").splitlines()]
        if not rows or any(not isinstance(r, dict) or r.get("expected") not in LABELS or
                not isinstance(r.get("text"), str) or not r["text"].strip() or
                not isinstance(r.get("group"), str) or not r["group"].strip() for r in rows):
            raise ValueError(f"Zła struktura JSONL w zestawie {source}.")
        manifests.append(dict(source=source, count=len(rows), sha256=sha256(content).hexdigest()))
        # Oba czytniki widzą tylko treść, bez etykiety, grupy i nazwy pliku.
        texts = [row["text"] for row in rows]
        predictions = book.observe(texts)
        for number, (row, pred) in enumerate(zip(rows, predictions, strict=True), 1):
            text = row["text"]
            base = observer.observe(text)
            key = skeleton(text)
            record = dict(source=source, number=number, group=row["group"], text=text,
                          expected=row["expected"], duplicate=key in seen, N0=base["N0"],
                          dictionary=base["dictionary"], N1=base["N1"], **pred)
            raw.append(record)
            if key in seen:
                excluded.append([source, number])
            else:
                seen.add(key)
                fresh.append(record)
    result = dict(inputs=manifests, raw=score(raw), unique=score(fresh), excluded=excluded,
                  groups={g: score([r for r in fresh if r["group"] == g])
                          for g in sorted({r["group"] for r in fresh})},
                  by_source=[score([r for r in fresh if r["source"] == i])
                             for i in range(1, len(files)+1)])
    if details:
        result["rows"] = raw
    return result


def assess(*, confirm=False, inputs=(), details=False, export=None):
    lock = verify()
    train, book = train_demo(confirm=confirm)
    observer = Observer(train)
    seen = {skeleton(row["text"]) for row in train}
    program = book.verify()
    old = run_trial(book, observer, [OLD / "antigravity.jsonl", OLD / "claude.jsonl"], seen, details)
    if old["unique"]["count"] != 95:
        raise ValueError("Niepełna próba kontrolna.")
    result = dict(freeze=lock, program=program, regression=old)
    if inputs:
        result["evaluation"] = run_trial(book, observer, inputs, seen, details)
    if export is not None:
        book.export(export)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-demo", action="store_true", required=True,
                        help="Zatwierdzam 20 cytatów z publicznego ćwiczenia.")
    parser.add_argument("--input", type=Path, nargs="+", action="extend", default=[], metavar="JSONL")
    parser.add_argument("--details", action="store_true", help="Dołącz oryginalne teksty i cytaty.")
    parser.add_argument("--out", type=Path, help="Utwórz nowy raport JSON.")
    parser.add_argument("--export", type=Path, help="Utwórz nowy katalog z programem i wagami.")
    args = parser.parse_args()
    try:
        result = assess(confirm=args.confirm_demo, inputs=args.input, details=args.details, export=args.export)
        if args.out:
            with args.out.open("x", encoding="utf-8") as handle:
                json.dump(result, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
        print("SHA-256", result["freeze"])
        for name in ("regression", "evaluation"):
            if name in result:
                block = result[name]
                print(name, json.dumps(block["unique"]))
                if block["excluded"]:
                    print("Pominięte powtórki", block["excluded"])
                if args.details and not args.out:
                    for row in block["rows"]:
                        print(json.dumps(row, ensure_ascii=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
