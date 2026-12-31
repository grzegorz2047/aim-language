"""Podgląd CSV bez zapisu, dopasowanie po dokładnym kluczu tekstowym."""
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path


MAX_FILE = 8 * 1024**2
MAX_ROWS = 100_000


def load(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_FILE + 1)
    if len(raw) > MAX_FILE:
        raise ValueError("CSV przekracza 8 MiB.")
    return raw.decode("utf8")


def table(text, delimiter=","):
    """Każdy wiersz ma wszystkie komórki. Pusty ciąg nie jest zerem."""
    if delimiter not in (",", ";", "\t"):
        raise ValueError("Wybierz separator przecinek, średnik albo tabulator.")
    if not isinstance(text, str) or "\0" in text or len(text.encode("utf8")) > MAX_FILE:
        raise ValueError("Oczekiwano CSV UTF-8 bez bajtu NUL, do 8 MiB.")
    parser = csv.reader(StringIO(text.removeprefix("\ufeff"), newline=""), delimiter=delimiter, strict=True)
    try:
        labels = next(parser, [])
        if (not labels or len(labels) > 256 or len(set(labels)) != len(labels)
                or any(not k.strip() or not k.isprintable() for k in labels)):
            raise ValueError("Potrzebne jest 1–256 czytelnych i unikalnych nazw kolumn CSV.")
        result = []
        for i, row in enumerate(parser, 1):
            if len(row) != len(labels):
                raise ValueError(f"Wiersz {parser.line_num}. Sprawdź separator i liczbę kolumn.")
            if i > MAX_ROWS or i * len(labels) > 1_000_000:
                raise ValueError("Limit CSV to 100 000 danych i milion komórek.")
            result.append(dict(zip(labels, row)))
    except csv.Error as exc:
        raise ValueError(f"Niepoprawny CSV, wiersz {parser.line_num}.") from exc
    if not result:
        raise ValueError("CSV wymaga co najmniej jednego wiersza danych.")
    return labels, result


def _index(rows, key):
    indexed = {}
    for number, row in enumerate(rows, 1):
        identity = row[key]
        if not identity.strip() or not identity.isprintable() or identity in indexed:
            raise ValueError(f"Rekord {number}. Pusty, nieczytelny lub powtórzony klucz w kolumnie {key}.")
        indexed[identity] = row
    return indexed


def inspect_csv(before, after, *, key, read, write, delimiter=","):
    """Kontrola zmian wartości tekstowych. Zmienione pole odczytu nie daje prawa do zapisu."""
    if (not isinstance(key, str) or not key or not isinstance(read, (list, tuple))
            or not isinstance(write, (list, tuple)) or not write):
        raise ValueError("Podaj klucz i przynajmniej jedną kolumnę do zmiany.")
    selected = [key, *read, *write]
    if not all(isinstance(k, str) and k for k in selected) or len(set(selected)) != len(selected):
        raise ValueError("Klucz i role kolumn muszą być rozłączne i jednoznaczne.")
    keys, first = table(before, delimiter)
    labels, second = table(after, delimiter)
    if set(keys) != set(labels):
        raise ValueError("Różne nagłówki. Sprawdź nazwy kolumn i separator.")
    missing = [k for k in selected if k not in keys]
    if missing:
        raise ValueError("Brak kolumn " + ", ".join(missing) + ". Dostępne kolumny: " + ", ".join(keys))
    left, right = _index(first, key), _index(second, key)
    if left.keys() != right.keys():
        raise ValueError("Klucze różnią się. Sprawdź wiodące zera, brakujące i dodane wiersze.")
    changes, ignored = [], []
    writable = set(write)
    for code, old in left.items():
        new = right[code]
        for name in keys:
            if old[name] == new[name]:
                continue
            if len(changes) + len(ignored) >= MAX_ROWS:
                raise ValueError("Ponad 100 000 różnic. Zawęź porównanie.")
            if name in writable and new[name].strip():
                changes.append(dict(key=code, column=name, before=old[name], after=new[name]))
            else:
                role = "empty" if name in writable else "read" if name in read else "other"
                ignored.append(dict(key=code, column=name, reason=role))
    message = (f"Zmiany w dozwolonych kolumnach: {len(changes)}." if changes else "Zero zmian.")
    if ignored or not changes:
        message += f" Pominięte pola: {len(ignored)}. Nową wartość wpisz w kolumnie " + ", ".join(write) + "."
    payload = json.dumps([before, after, key, read, write, delimiter], ensure_ascii=False).encode()
    return dict(rows=len(left), key=key, read=list(read), write=list(write), changed=len(changes),
                changed_rows=len({r["key"] for r in changes}), changes=changes, ignored=ignored,
                revision=sha256(payload).hexdigest(), message=message)


def register(subparsers):
    p = subparsers.add_parser("csv-check", help="Sprawdź, które komórki CSV można zmienić")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--key", required=True, help="Nazwa kolumny z jednoznacznym kluczem tekstowym")
    p.add_argument("--read", action="append", default=[], help="Kolumna tylko do odczytu, można powtarzać")
    p.add_argument("--write", required=True, action="append", help="Dozwolona kolumna, można powtarzać")
    p.add_argument("--delimiter", choices=(",", ";", "tab"), default=",")
    p.add_argument("--json", action="store_true")


def run(args):
    result = inspect_csv(load(args.before), load(args.after), key=args.key, read=args.read,
                         write=args.write, delimiter="\t" if args.delimiter == "tab" else args.delimiter)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(result["message"])
        for c in result["changes"]:
            print(f"{c['key']} · {c['column']} · {c['before']!r} → {c['after']!r}")
        for c in result["ignored"][:20]:
            print(f"Pominięto {c['key']} · {c['column']} · {c['reason']}")
    return 0
