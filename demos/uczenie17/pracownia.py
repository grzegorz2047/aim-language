"""Lokalny notes z jawną zgodą na każdą własną lekcję."""
import argparse
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from demos.uczenie17.ocena import verify
from demos.uczenie17.reader import Book

EXAMPLES = (
    "Faktura od Alfy Druk za kalendarze.",
    "Dokument dla Alfa Druk.",
    "To nie jest faktura od Alfa Druk.",
    "Wystawca: Alfa Druk albo Beta Papier.",
)
LESSONS = (
    ("Fakturę za koperty przysłała Alfa Druk", "Alfa Druk", "ALFA"),
    ("Dokument wystawiła Alfa Druk", "Alfa Druk", "ALFA"),
    ("Dostawca to Alfa Druk", "Alfa Druk", "ALFA"),
    ("Wystawca faktury to Alfa Druk", "Alfa Druk", "BETA"),
)


def display(result):
    quote = result["evidence"]
    if quote:
        a, b = quote["span"]
        print(f'  „{quote["quote"]}” zajmuje bajty UTF-8 [{a}, {b}).')
    if result["candidate"] == "ASK":
        print(f'  Dopytaj o wystawcę ({result["reason"]}).')
    else:
        print(f'  Propozycja {result["candidate"]} ({result["reason"]}).')


def teach(book, lesson, *, fixed=False):
    preview = book.preview(*lesson)
    print(f'W projekcie „{preview["project"]}” nazwa „{preview["quote"]}” ma oznaczać {preview["label"]}.')
    if not fixed and input("Wpisz TAK, aby dodać tę lekcję > ").strip() != "TAK":
        print("Pominięto lekcję.")
        return None
    return book.grant(*lesson, confirm=preview["token"])


def demo(*, confirm=False):
    if confirm is not True:
        raise ValueError("Potwierdź fikcyjne ćwiczenie.")
    book = Book("Wydruki")
    print("Zaczynamy od pustego notesu.")
    display(book.observe(EXAMPLES[:1])[0])
    ids = []
    for lesson in LESSONS[:3]:
        ids.append(teach(book, lesson, fixed=True))
        display(book.observe(EXAMPLES[:1])[0])
    for text, result in zip(EXAMPLES, book.observe(EXAMPLES), strict=True):
        print(text)
        display(result)
    print("Czwarta zgoda celowo oznacza tę samą nazwę jako BETA.")
    conflict = teach(book, LESSONS[3], fixed=True)
    display(book.observe(EXAMPLES[:1])[0])
    print("Cofamy sprzeczną lekcję.")
    book.revoke(conflict, confirm=True)
    display(book.observe(EXAMPLES[:1])[0])
    print("Cofamy również trzecią zgodę. Pozostały tylko dwie.")
    book.revoke(ids[2], confirm=True)
    display(book.observe(EXAMPLES[:1])[0])
    return book


def interactive():
    book = Book(input("Nazwa projektu > ").strip())
    ids = {}
    number = 0
    print("Pracujesz w pamięci. Po zakończeniu wszystkie lekcje znikną.")
    while True:
        choice = input("1. Zapytaj   2. Dodaj lekcję   3. Cofnij zgodę   0. Koniec > ").strip()
        try:
            if choice == "0":
                return book
            if choice == "1":
                display(book.observe([input("Tekst dokumentu > ")])[0])
            elif choice == "2":
                lesson = (input("Notatka > "), input("Cytat złożony z dwóch słów > "),
                          input("ALFA albo BETA > ").strip().upper())
                token = teach(book, lesson)
                if token:
                    number += 1
                    ids[str(number)] = (token, lesson[1], lesson[2])
                    print(f"Dodano lekcję nr {number}.")
            elif choice == "3":
                if not ids:
                    print("Nie masz jeszcze lekcji.")
                    continue
                for num, (_, quote, label) in ids.items():
                    print(f"{num}. „{quote}” → {label}")
                num = input("Numer lekcji > ").strip()
                if num not in ids:
                    print("Nie ma takiej lekcji.")
                    continue
                if input("Wpisz TAK, aby cofnąć zgodę > ").strip() == "TAK":
                    book.revoke(ids[num][0], confirm=True)
                    del ids[num]
                    print("Wycofano lekcję.")
            else:
                print("Wybierz 0, 1, 2 lub 3.")
        except ValueError as exc:
            print(exc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-demo", action="store_true",
                        help="Zatwierdzam cztery fikcyjne lekcje, w tym konflikt, i dwa ich wycofania.")
    args = parser.parse_args()
    try:
        verify()
        if args.confirm_demo:
            demo(confirm=True)
        else:
            interactive()
    except (KeyboardInterrupt, EOFError):
        print("\nZamknięto notes.")
    except ValueError as exc:
        parser.error(str(exc))
