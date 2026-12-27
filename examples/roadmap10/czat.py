"""Czat z planem podróży. Kontrolowany polski, dane TSV, zmiany modelu na czas sesji."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.roadmap10.learner import HERE, SLOTS, WIDTH, WORDS, Version, build, initial, predict

FILLER = set("a i kiedy ile ktorej o ktora godzinie gdzie moj nasz nasza jest to w we do z ze na dla tam mamy prosze podaj mi sie bedzie jaki jaka".split())
BLOCKED = {"nie", "bez", "anuluj", "zmien", "usun", "zapisz", "zamiast", "czy", "albo", "lub"}
HEADER = ("temat", "odmiany", *SLOTS)
DISPLAY = ("wyjazd", "powrót", "nocleg", "miejsce zbiórki")
HELP = """Zapytaj np. „Kiedy wyjazd do Gdańska?”, a potem „A skąd?”.
Rozpoznaję jedno określenie na pytanie. Możesz połączyć nazwę wyjazdu z hasłem, np. „Toruń nocleg”.
/ucz wyjazd | powrot | nocleg | miejsce   zaproponuj znaczenie nowego słowa
/przyjmij   zastosuj propozycję do końca sesji
/cofnij   przywróć poprzednie wagi i słownik
/zapomnij słowo   usuń jedną naukę, zachowując pozostałe
/nowa   usuń temat i niezatwierdzone zmiany
/stan   pokaż wersję i poznane słowa
/koniec   zakończ w konsoli. Zamknięcie okna usuwa naukę."""


def key(s):
    s = unicodedata.normalize("NFD", s.casefold().replace("ł", "l"))
    return "".join(c for c in s if not unicodedata.combining(c))


@dataclass(frozen=True)
class Trip:
    line: int
    title: str
    values: tuple


def read_trips(path):
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("Plan może mieć do 64 KiB.")
    lines = raw.decode("utf-8-sig").splitlines()
    if not lines or tuple(lines[0].split("\t")) != HEADER or not 2 <= len(lines) <= 33:
        raise ValueError("Użyj nagłówka z wyjazdy.tsv i podaj od 1 do 32 wyjazdów.")
    trips, aliases = [], {}
    for number, line in enumerate(lines[1:], 2):
        fields = line.split("\t")
        if len(fields) != len(HEADER) or any(
            not cell.strip() or cell != cell.strip() or not cell.isprintable() or len(cell) > 160
            for cell in fields
        ):
            raise ValueError(f"Wiersz {number} wymaga sześciu pól. Wpisz - zamiast brakującej informacji.")
        name, forms, *values = fields
        trip = Trip(number, name, tuple(values))
        trips.append(trip)
        for form in [name] + ([] if forms == "-" else forms.split("|")):
            alias = key(form)
            if (not re.fullmatch("[a-z]{2,40}", alias) or alias in aliases or alias in WORDS
                    or alias in FILLER or alias in BLOCKED):
                raise ValueError(f"Wiersz {number}. Każda nazwa i odmiana musi być pojedynczym unikalnym słowem.")
            aliases[alias] = trip
    return trips, aliases


class Chat:
    def __init__(self, source=HERE / "wyjazdy.tsv"):
        self.source = Path(source)
        self.trips, self.aliases = read_trips(self.source)
        self.history = [Version.base()]
        self.topic = self.unknown = self.pending = None

    @property
    def model(self):
        return self.history[-1]

    def _state(self):
        topics = ", ".join(t.title for t in self.trips)
        learned = ", ".join(f"{word} → {DISPLAY[n-1]}" for word, n in
                            zip(self.model.names[len(WORDS):], self.model.labels[len(WORDS):]))
        return (f"Plan: {self.source.name} · {topics}\nTemat: {self.topic.title if self.topic else 'wybierz wyjazd'}\n"
                f"Wagi {self.model.key} · runda {len(self.history)-1} · tylko w tej sesji\n"
                f"Nowe słowa: {learned or 'brak'}")

    def _command(self, question):
        if question == "/pomoc":
            return HELP
        if question == "/stan":
            return self._state()
        word, pending = self.unknown, self.pending
        self.unknown = self.pending = None
        if question == "/nowa":
            self.topic = None
            return "Temat i propozycje usunięte. Zatwierdzone wagi nadal działają.\n" + self._state()
        if question.startswith("/zapomnij "):
            name = question.split(maxsplit=1)[1]
            if name not in self.model.names[len(WORDS):]:
                return "To nie jest słowo dodane w tej sesji."
            # Rebuild the remaining history so rollback cannot reintroduce a deleted mapping.
            kept = [self.history[0]]
            for term, label in zip(self.model.names[len(WORDS):], self.model.labels[len(WORDS):]):
                if term != name:
                    kept.append(kept[-1].teach(term, label))
            self.history = kept
            return "Usunięto skojarzenie z modelu. Historia rozmowy nadal jest widoczna.\n" + self._state()
        if question == "/cofnij":
            if len(self.history) == 1:
                return "Brak wcześniejszej wersji. Niezatwierdzona propozycja została anulowana."
            self.history.pop()
            return "Przywrócono wagi i słownik.\n" + self._state()
        if question == "/przyjmij":
            if pending is None:
                return "Brak propozycji do przyjęcia."
            self.history.append(pending)
            return "Zmieniono wagi. Zadaj pytanie ponownie.\n" + self._state()
        if question.startswith("/ucz "):
            if not word:
                return "Najpierw zapytaj o jeden nowy zwrot, np. „Kiedy zawijamy z Torunia?”."
            slot = question[5:].strip()
            if slot not in SLOTS:
                self.unknown = word
                return "Podaj jedną etykietę: " + ", ".join(SLOTS)
            if len(self.model.names) == WIDTH:
                return "Brak wolnej cechy w demonstratorze. Wybierz /cofnij."
            label = SLOTS.index(slot) + 1
            self.pending = self.model.teach(word, label)
            return (f"Propozycja dla wszystkich wyjazdów: „{word}” → {DISPLAY[label-1]}.\n"
                    f"Wagi {self.model.key} → {self.pending.key}. Oba formaty przeszły kontrolę.\n"
                    "Wpisz /przyjmij lub zadaj kolejne pytanie, aby odrzucić propozycję.")
        return "Nieznane polecenie. Wpisz /pomoc."

    def send(self, text):
        text = text.strip()
        if len(text) > 300 or not text.isprintable():
            self.unknown = self.pending = self.topic = None
            return "Wpisz jedno krótkie pytanie."
        query = key(text)
        if query.startswith("/"):
            return self._command(query)
        self.unknown = self.pending = None
        if not query or re.search(r"[^a-z ,?!.]", query):
            self.topic = None
            return "Podaj jedno pytanie po polsku, bez liczb i dodatkowych poleceń."
        tokens = re.findall("[a-z]+", query)
        # Like the browser, accept an initial question marker without allowing alternatives.
        if len(tokens) > 1 and tokens[0] == "czy":
            tokens.pop(0)
        if "domu" in tokens and "domu" not in self.aliases and "domu" not in self.model.names:
            home = tokens.index("domu")
            if home >= 2 and tokens[home-1] == "do" and tokens[home-2] in {"wracamy", "wracam", "powracamy"}:
                del tokens[home-1:home+1]
        topics = {self.aliases[t] for t in tokens if t in self.aliases}
        if len(topics) > 1 or BLOCKED.intersection(tokens):
            self.topic = None
            return "Nie rozstrzygam porównań, poleceń ani zaprzeczeń. Wskaż jeden wyjazd i jedno pytanie."
        if topics:
            self.topic = next(iter(topics))
        terms = {t for t in tokens if t not in self.aliases and t not in FILLER}
        extra = terms.difference(self.model.names)
        row = np.zeros((1, WIDTH + 2), np.uint8)
        row[0, :2] = (self.topic is not None, bool(extra))
        for t in terms - extra:
            row[0, 2 + self.model.names.index(t)] = 1
        label = int(predict(self.model.model, row)[0])
        if not self.topic:
            return "O który wyjazd chodzi? Powtórz pytanie z nazwą: " + ", ".join(t.title for t in self.trips)
        if not label:
            if len(terms) == len(extra) == 1 and not re.search(r"\b(?:do|z|ze|w|we)\s+" + next(iter(extra)) + r"\b", query):
                word = next(iter(extra))
                if 2 <= len(word) <= 32:
                    self.unknown = word
                    return (f"Nie znam słowa „{word}”. Jeśli to określenie rodzaju pytania, wybierz /ucz "
                            "i jedną etykietę: wyjazd, powrot, nocleg, miejsce.")
            if extra:
                self.topic = None
                return "Nie rozpoznaję całego pytania. Powtórz je z nazwą wyjazdu i jednym znanym określeniem."
            return f"{self.topic.title}. Wybierz jedną rzecz: wyjazd, powrót, nocleg lub miejsce zbiórki."
        trip = self.topic
        directions = {before for before, after in zip(tokens, tokens[1:]) if after in self.aliases}
        if (label == 1 and directions.intersection({"z", "ze"})) or (label == 2 and "do" in directions):
            return (f"{trip.title}. Chodzi o podróż do tego miasta czy z niego? "
                    "Odpowiedz „wyjazd” albo „powrót”.")
        value = trip.values[label-1]
        answer = "brak danych w planie" if value == "-" else value
        return (f"{trip.title} · {DISPLAY[label-1]}: {answer}\n"
                f"Źródło: {self.source.name} · wiersz {trip.line} · {SLOTS[label-1]}")


DEMO = ("Kiedy wyjazd do Gdańska?", "A skąd?", "Kiedy zawijamy?", "/ucz powrot",
        "/przyjmij", "Kiedy zawijamy z Torunia?", "A kima?", "/ucz nocleg",
        "/przyjmij", "Kima w Gdańsku?", "/cofnij", "Kima w Gdańsku?", "Kiedy zawijamy?")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("plan", nargs="?", type=Path, default=HERE / "wyjazdy.tsv")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--build", action="store_true", help="Odtwórz trzy pliki demonstracyjne obok skryptu")
    args = parser.parse_args()
    if args.build:
        raw = initial()
        pair = build(raw)
        for path, data in zip(("intencje.safetensors", "pytanie.safetensors", "pytanie.onnx"), (raw, *pair)):
            (HERE / path).write_bytes(data)
        return
    try:
        chat = Chat(args.plan)
        if args.demo:
            for question in DEMO:
                print(f"> {question}\n{chat.send(question)}")
            return
        print(HELP, chat.send("/stan"), sep="\n")
        while True:
            try:
                line = input("> ")
            except (EOFError, KeyboardInterrupt):
                break
            if line.strip() == "/koniec":
                break
            print(chat.send(line))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Nie można uruchomić czatu. {error}\n")


if __name__ == "__main__":
    main()
