"""Trzy przykłady użytkowe AIM z nazwami zamiast numerów. Pliki wejściowe są tylko czytane.

python examples/use10/uzyj.py gdzie examples/use10/regulamin.txt "zwrot towaru"
python examples/use10/uzyj.py forma examples/use10/ciasto.tsv --z 8 --na 6 --cale
python examples/use10/uzyj.py zapasy examples/use10/kuchnia.tsv --osoby 2 --czas 40 --piekarnik
"""
import argparse
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys
import unicodedata

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[1]))

from aim_lang.records.extensions import Artifact

QUOTE = 48
PLACE = struct.Struct("<HHBB8s8s48s48s")
CARD = "To nie jest karta źródła zapisana przez to polecenie."
INVISIBLE = "\u00ad\u200b\u2060\ufeff"
CAKE = struct.Struct("<HHBB8H")


def ask(program, rows):
    """Odpowiedzi tekstowe programu, po jednej na wiersz."""
    answers = []
    for start in range(0, len(rows), program.limit):
        out, length, status = program.run(rows[start:start + program.limit])
        if status.any():
            raise ValueError("Model zgłosił błąd obliczeń.")
        answers += [bytes(row[:n]).decode("utf-8") for row, n in zip(out, length)]
    return answers


def decode(data):
    """Tekst UTF-8 albo UTF-16 z oznaczeniem kolejności bajtów."""
    try:
        text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError:
        text = "\0"
    if "\0" in text:
        raise ValueError("Nie mogę odczytać pliku. Zapisz go jako tekst UTF-8.")
    return text


def tidy(text):
    """Małe litery i pojedyncze odstępy. Druga lista wskazuje znak źródła dla każdego bajtu."""
    raw, origin, space = bytearray(), [], True
    for i, char in enumerate(text):
        if char in INVISIBLE:
            continue
        blank = char.isspace()
        if not (blank and space):
            part = b" " if blank else char.casefold().encode("utf-8")
            raw += part
            origin += [i] * len(part)
        space = blank
    return bytes(raw), origin


def in_word(char):
    return char.isalnum() or unicodedata.category(char).startswith("M")


def pages_of(data):
    text = decode(data).replace("\r\n", "\n").replace("\r", "\n")
    pages = [unicodedata.normalize("NFC", page) for page in text.split("\f")]
    # pdftotext kończy znakiem nowej strony także ostatnią stronę.
    return pages[:-1] if len(pages) > 1 and not pages[-1] else pages


def places(pages, quote, saved, current):
    """Wszystkie możliwe początki cytatu. Zwraca wiersze modelu i miejsca w źródle."""
    rows, spots = [], []
    for number, page in enumerate(pages, 1):
        raw, origin = tidy(page)
        lines = np.cumsum([0] + [char == "\n" for char in page])
        if number > 65535 or len(lines) and lines[-1] >= 65535:
            raise ValueError("Limit to 65 535 stron i wierszy na stronie.")
        starts = [i for i in range(len(raw) - len(quote) + 1) if raw[i] == quote[0]]
        for i in starts:
            end = min(i + len(quote), len(raw))
            first, last = origin[i], origin[end - 1]
            before = i > 0 and in_word(page[first]) and in_word(page[origin[i - 1]])
            after = end < len(raw) and in_word(page[last]) and in_word(page[origin[end]])
            rows.append(PLACE.pack(number, int(lines[first]) + 1, before, after,
                                   saved, current, quote, raw[i:i + QUOTE]))
            spots.append((number, first, last + 1))
    return np.frombuffer(b"".join(rows), np.uint8).reshape(-1, PLACE.size), spots


def search(data, quote, saved=bytes(8), program=None):
    """Lista trafień: odpowiedź modelu, numer strony i zakres znaków tej strony."""
    wanted = tidy(unicodedata.normalize("NFC", quote))[0].rstrip()
    if not wanted or len(wanted) > QUOTE:
        raise ValueError("Podaj cytat od 1 do 48 bajtów UTF-8, czyli zwykle do 40 znaków.")
    rows, spots = places(pages_of(data), wanted, saved, sha256(data).digest()[:8])
    program = program or Artifact.open(HERE / "gdzie.onnx")
    return [(answer, *spot) for answer, spot in zip(ask(program, rows), spots) if answer]


def highlight(page, start, end, context=80):
    left, right = page[:start].rsplit("\n", 1)[-1], page[end:].split("\n", 1)[0]
    line = (("…" + left[-context:] if len(left) > context else left) + "«" + page[start:end] + "»" +
            (right[:context] + "…" if len(right) > context else right))
    return "\n".join("    " + part for part in line.split("\n"))


def read_card(path):
    try:
        card = json.loads(path.read_text("utf-8"))
        if not (re.fullmatch("[0-9a-f]{64}", card["sha256"]) and set(card["sha256"]) != {"0"}
                and all(isinstance(x, str) and x for x in (card["plik"], card["cytat"], *card["miejsca"]))
                and isinstance(card["miejsca"], list)):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise ValueError(CARD) from None
    return card


def where(args):
    if bool(args.sprawdz) == bool(args.cytat):
        raise ValueError("Podaj cytat albo --sprawdz KARTA, jedno z dwóch.")
    data = args.plik.read_bytes()
    saved, quote, old = bytes(8), args.cytat, None
    if args.sprawdz:
        old = read_card(args.sprawdz)
        saved, quote = bytes.fromhex(old["sha256"])[:8], old["cytat"]
    hits = search(data, quote, saved)
    pages = pages_of(data)
    whole = [h for h in hits if not h[0].startswith("CZĘŚĆ")]
    if not hits:
        print(f"BRAK „{quote}”. Sprawdzone strony: {len(pages)}.")
    elif len(whole) > 1:
        print(f"ASK Znalazłem {len(whole)} miejsca. Które masz na myśli?" if len(whole) < 5 else
              f"ASK Znalazłem {len(whole)} miejsc. Które masz na myśli?")
    for answer, page, start, end in (whole + [h for h in hits if h not in whole] if len(hits) > 20 else hits)[:20]:
        print(answer)
        print(highlight(pages[page - 1], start, end))
    if len(hits) > 20:
        print(f"Pokazano 20 z {len(hits)} miejsc. Wpisz dłuższy cytat.")
    if old and old["plik"] != args.plik.name:
        print(f"Ta karta dotyczy pliku {old['plik']}.")
    elif old and sha256(data).hexdigest() != old["sha256"]:
        print("Plik zmienił się od zapisania karty. Poprzednio: " + "; ".join(old["miejsca"]) + ".")
    if args.zapisz and not whole:
        print("Nie zapisano karty, bo nie ma pełnego cytatu.")
    elif args.zapisz:
        card = dict(plik=args.plik.name, sha256=sha256(data).hexdigest(), cytat=quote,
                    miejsca=[f"strona {p}, wiersz {pages[p-1].count(chr(10), 0, s) + 1}" for _, p, s, _ in whole])
        with args.zapisz.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(card, file, ensure_ascii=False, indent=2)
        print("Zapisano kartę źródła.")
    return 0 if whole else 1


def tenths(text):
    try:
        value = Decimal(text.replace(",", ".")) * 10
    except InvalidOperation:
        value = Decimal("NaN")
    if value.is_finite() and not 50 <= value <= 600:
        raise ValueError("Średnica od 5 do 60.")
    if not value.is_finite() or value != int(value):
        raise ValueError("Podaj średnicę z najwyżej jednym miejscem po przecinku.")
    return int(value)


def rescale(names, amounts, old, new, units=(0, 0), program=None):
    """Zwraca mnożnik i nowe ilości jako napisy z modelu."""
    if any(type(a) is not int or not 1 <= a <= 65535 for a in amounts) or len(names) != len(amounts):
        raise ValueError("Ilość to liczba całkowita od 1 do 65 535. Zamiast 0,5 kg wpisz 500 g.")
    rows = b"".join(CAKE.pack(old, new, *units, *(amounts[i:i+8] + [0]*8)[:8])
                    for i in range(0, max(1, len(amounts)), 8))
    answers = ask(program or Artifact.open(HERE / "tortownica.onnx"),
                  np.frombuffer(rows, np.uint8).reshape(-1, CAKE.size))
    if answers[0].startswith("REFUSE"):
        raise ValueError(answers[0][7:])
    return answers[0].split("\n")[0], [line.split(" → ")[1] for a in answers for line in a.split("\n")[1:]]


def cake(args):
    table = read_table(args.plik)
    if table[0] != ["składnik", "ilość", "jednostka"]:
        raise ValueError("Nagłówek pliku to składnik, ilość i jednostka, rozdzielone tabulatorem.")
    names, amounts, units = map(list, zip(*table[1:])) if len(table) > 1 else ([], [], [])
    if not names or not all(names):
        raise ValueError("Wpisz nazwę każdego składnika.")
    if not all(re.fullmatch("[0-9]{1,5}", a) for a in amounts):
        raise ValueError("Ilość to liczba całkowita od 1 do 65 535. Zamiast 0,5 kg wpisz 500 g.")
    unit = int(args.cale)
    factor, result = rescale(names, list(map(int, amounts)), tenths(args.z), tenths(args.na), (unit, unit))
    print(factor)
    for name, before, after, kind in zip(names, amounts, result, units):
        print(f"{name}: {before} → {after} {kind}")
    return 0


def read_table(path):
    lines = decode(path.read_bytes()).splitlines()
    rows = [[cell.strip() for cell in line.split("\t")] for line in lines if line.strip()]
    while rows and len(rows[0]) > 1 and all(len(row) == len(rows[0]) and not row[-1] for row in rows):
        rows = [row[:-1] for row in rows]
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Każdy wiersz pliku musi mieć tyle samo kolumn, rozdzielonych tabulatorem.")
    return rows


def kitchen(table, people, minutes, oven):
    """Tabela z pliku na 63 bajty rekordu Kitchen oraz nazwy dań i produktów."""
    head, *body = table
    products = head[3:]
    if (head[:3] != ["danie", "minuty", "piekarnik"] or not 1 <= len(products) <= 6 or len(body) < 3
            or [row[0] for row in body[:2]] != ["mam", "pilne"] or len(body) > 8):
        raise ValueError("Plik to nagłówek, wiersze „mam” i „pilne”, potem od 1 do 6 dań i do 6 produktów.")
    cells = [value for row in body[:2] for value in row[3:]] + [value for row in body[2:] for value in row[1:]]
    if any(not re.fullmatch("[0-9]{1,3}", value) or int(value) > 255 for value in cells):
        raise ValueError("Ilości i czasy to liczby całkowite od 0 do 255.")
    if not all(products) or not all(row[0] for row in body):
        raise ValueError("Wpisz nazwę każdego dania i produktu.")
    for name, time, needs, *_ in body[2:]:
        if int(time) == 0 or int(needs) > 1:
            raise ValueError(f"Danie „{name}”: podaj czas od 1 do 255 minut, a w kolumnie piekarnik 0 albo 1.")
    fill = lambda values, size: ([int(v) for v in values] + [0] * size)[:size]
    dishes = body[2:]
    raw = [people, minutes, oven, *fill(body[0][3:], 6), *fill(body[1][3:], 6),
           *fill([d[1] for d in dishes], 6), *fill([d[2] for d in dishes], 6)]
    for i in range(6):
        raw += fill(dishes[i][3:], 6) if i < len(dishes) else [0] * 6
    return np.array([raw], np.uint8), [d[0] for d in dishes], products


def leftovers(args):
    if not 1 <= args.osoby <= 255 or not 1 <= args.czas <= 255:
        raise ValueError("Liczba osób i czas w minutach to liczby od 1 do 255.")
    row, dishes, products = kitchen(read_table(args.plik), args.osoby, args.czas, int(args.piekarnik))
    answer, = ask(Artifact.open(HERE / "zapasy.onnx"), row)
    # Jedno przejście, żeby nazwa „Nowy produkt 1” nie została podmieniona drugi raz.
    def name(match):
        kind, number = match[1], int(match[2]) - 1
        return products[number] if kind == "produkt" else f"{kind} „{dishes[number]}”"
    print(re.sub(r"\b([Dd]anie|produkt) ([1-6])\b", name, answer))
    return 1 if answer.startswith("BRAK") else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Trzy przykłady użytkowe AIM.")
    commands = parser.add_subparsers(required=True, metavar="zadanie")
    p = commands.add_parser("gdzie", help="Znajdź cytat i jego stronę w pliku tekstowym")
    p.add_argument("plik", type=Path)
    p.add_argument("cytat", nargs="?")
    card = p.add_mutually_exclusive_group()
    card.add_argument("--zapisz", type=Path, metavar="KARTA", help="Zapisz nową kartę źródła")
    card.add_argument("--sprawdz", type=Path, metavar="KARTA", help="Sprawdź, czy karta jest aktualna")
    p.set_defaults(run=where)
    p = commands.add_parser("forma", help="Przelicz przepis na inną okrągłą formę")
    p.add_argument("plik", type=Path)
    p.add_argument("--z", required=True, help="Średnica z przepisu")
    p.add_argument("--na", required=True, help="Średnica Twojej formy")
    p.add_argument("--cale", action="store_true", help="Obie średnice w calach zamiast w cm")
    p.set_defaults(run=cake)
    p = commands.add_parser("zapasy", help="Wybierz danie ze swojej listy")
    p.add_argument("plik", type=Path)
    p.add_argument("--osoby", type=int, required=True)
    p.add_argument("--czas", type=int, required=True, help="Czas w minutach")
    p.add_argument("--piekarnik", action="store_true", help="Piekarnik jest dostępny")
    p.set_defaults(run=leftovers)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, KeyError, OSError) as error:
        print(f"Błąd: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
