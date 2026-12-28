"""Lokalny czat z jednym planem podróży. Kontrolowany polski i jawne zgody."""
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import re
import secrets
import sys
import time

from aim_chat_model import (BLOCKED, ENGINES, FILLER, SLOTS, WIDTH, WORDS, Version,
                            key)
from aim_chat_reader import read
from aim_evidence import Document
from aim_memory import ACTIONS, KINDS, REMOVED_VERSION, ClockReversed, Profile, utc
from aim_memory_bundle import open_bundle, preview, write_preview
from aim_memory_candidate import Limits, describe, train_candidate

DEMO = """temat\todmiany\twyjazd\tpowrot\tnocleg\tmiejsce
Gdańsk\tGdańska|Gdańsku\t12 czerwca o 08:15\t15 czerwca o 17:20\tPensjonat Fala\tPeron 3, przy zegarze
Toruń\tTorunia|Toruniu\t3 lipca o 07:40\t6 lipca o 18:05\tHostel Nad Wisłą\tWejście główne, stanowisko 4
Kraków\tKrakowa|Krakowie\t9 sierpnia o 10:00\t11 sierpnia o 14:30\t-\tPlac przy dworcu
"""
HEADER = ("temat", "odmiany", *SLOTS)
DISPLAY = ("wyjazd", "powrót", "nocleg", "miejsce zbiórki")
HELP = """Zapytaj np. „Kiedy wyjazd do Gdańska?”, a potem „A skąd?”.
/stan   pokaż plan i aktywną wersję
/zrodlo   sprawdź cytat, numer wiersza i zakres bajtów ostatniej odpowiedzi
/nowa   usuń temat i niezatwierdzone propozycje
/popraw powrot Toruń   popraw tylko bieżący wybór
/pamiec   co pamięta AIM? Źródła, zakres i ważność
/domyslny Gdańsk   zaproponuj domyślny wyjazd
/dlaczego   sprawdź role słów i powód podpowiedzi
/tylko powrot   odpowiedz raz na pytanie o nowy zwrot, bez zapisu
/ucz powrot   zaproponuj lekcję po pytaniu z nowym zwrotem (1–3 słowa)
/przyjmij   potwierdź domyślny wyjazd albo lekcję
/zapomnij słowo   usuń lekcję, przykład albo wartość „domyslny”
/cofnij   usuń ostatnią lekcję i odtwórz poprzednie wagi
/przyklad powrot   pokaż fragment do próby N+1, odrębnej od lekcji
/zgoda   pozwól na wykorzystanie wskazanego fragmentu w próbie
/zgody   pokaż historię zgód bez treści rozmów
/wycofaj ID   usuń konkretny wpis i unieważnij kandydata
/kandydat   wykonaj jedną próbę na zatwierdzonych fragmentach
/raport   pokaż porównanie N i N+1
/porownaj 3   włącz porównanie pytań operatora w sesji z limitem ocen 0–20
/porownaj   liczniki ocen, /porownaj stop wyłącza i usuwa liczniki
/ocen powrot   oceń pole w próbie, /pomin pomija ocenę
/proba PYTANIE   sprawdź zachowanie N+1 bez zmiany tematu
/wyczysc   poproś o usunięcie całego profilu, także historii
/koniec   zakończ rozmowę
Pola do wyboru · wyjazd, powrot, nocleg, miejsce."""


@dataclass(frozen=True)
class Trip:
    line: int
    title: str
    values: tuple


@dataclass
class _Context:
    topic: Trip | None = None
    require_name: bool = False
    last: str | None = None

    def reject(self):
        # Odmowa nie może niejawnie przełączyć rozmowy na inny, domyślny wyjazd.
        self.topic = None
        self.require_name = True
        self.last = None


def _read_plan(path):
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("Plan może mieć do 64 KiB.")
    return raw


def _source_key(raw):
    return sha256(raw.decode("utf-8-sig").replace("\r\n", "\n").encode("utf-8")).hexdigest()


def read_trips(raw):
    if len(raw) > 65536:
        raise ValueError("Plan może mieć do 64 KiB.")
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.removesuffix("\n").split("\n")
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
    """Polecenia operatora przez send(). Niezaufane pytania wyłącznie przez ask()."""

    def __init__(self, source=None, *, profile=None, project=None, ttl_days=30, engine="dictionary",
                 bundle=None, clock=time.time):
        if engine not in ENGINES:
            raise ValueError("Nieznany wykonawca pytania.")
        if profile is not None and bundle is not None:
            raise ValueError("Pakiet otwiera się osobno, bez profilu.")
        self.engine = engine
        self._file = Path(source).absolute() if source is not None else None
        self.source = self._file or Path("wyjazdy.tsv")
        raw = _read_plan(self._file) if self._file else DEMO.encode("utf-8")
        self.trips, self.aliases = read_trips(raw)
        self._document = Document(self.source.name, raw)
        self.profile = Profile(profile, project, _source_key(raw), self.aliases, ttl_days, clock)
        self.read_only = bundle is not None
        self._active = (open_bundle(bundle).version if self.read_only
                        else Version.restore(self.profile.lessons))
        if any(not self.aliases.keys().isdisjoint(phrase.split()) for phrase in self._active.names):
            raise ValueError("Kolizja nazwy wyjazdu ze słownikiem.")
        self._reset()

    def _new_topic(self):
        self._operator, self._questions = _Context(), _Context()
        self._evidence = self._reading = None
        self._stop_comparison()
        self._trial = False

    @property
    def topic(self):
        return self._operator.topic

    def _reset(self):
        self._new_topic()
        self.unknown = self.pending = None
        self._candidate = self._report = None

    def _sync(self):
        if self._file and _read_plan(self._file) != self._document.raw:
            self._reset()
            raise ValueError("Plan zmienił się w czasie rozmowy. Otwórz aktualne źródło.")
        try:
            expired = self.profile.refresh()
        except (ValueError, OSError):
            self._reset()
            raise
        if not self.read_only and (expired or self.profile.lessons != self._active.lessons):
            self._reset()
            self._active = Version.restore(self.profile.lessons)

    @property
    def model(self):
        self._sync()
        return self._active

    @property
    def evidence(self):
        self._sync()
        return self._evidence

    @property
    def evidence_is_trial(self):
        self._sync()
        return self._trial

    @property
    def candidate(self):
        self._sync()
        return self._candidate

    @property
    def report(self):
        self._sync()
        return self._report

    def build_candidate(self, limits=Limits(), *, cancelled=lambda: False):
        self._sync()
        if self.read_only:
            raise ValueError("Pakiet jest tylko do odczytu.")
        if self._candidate is not None:
            raise ValueError("Brak nowych zgód. Zobacz /raport.")
        self._candidate, self._report = train_candidate(
            self._active, self.profile, limits, cancelled=cancelled)
        self._sync()
        if self._report is None:
            raise ValueError("Zgoda wygasła podczas próby.")
        return self._report

    def _stop_comparison(self):
        self._comparison = None
        self._rating = None

    @property
    def reading(self):
        self._sync()
        return self._reading

    @property
    def comparison(self):
        self._sync()
        return self._comparison.copy() if self._comparison else None

    def _watch(self, reading, trip, active):
        """Tylko jawnie włączona próba, bez drugiego odczytu dokumentu i bez zapisu."""
        stats = self._comparison
        if not stats or self._candidate is None:
            return ""
        label = self._candidate.classify({reading.phrase}, True, self.engine)
        if not reading.accepts(label):
            label = 0
        changed = active != label
        stats["seen"] += 1
        stats["differences"] += int(changed)
        reserve = int(stats["random"] == 0)
        sample = stats["left"] > reserve if changed else stats["left"] > 0 and secrets.randbelow(10) == 0
        names = ("dopytaj", *DISPLAY)
        note = f"\nPorównanie pól · {trip.title} · N {names[active]} · N+1 {names[label]}"
        if sample:
            stats["left"] -= 1
            stats["random"] += int(not changed)
            self._rating = (active, label)
            note += ("\nKtóre pole było potrzebne? /ocen wyjazd|powrot|nocleg|miejsce|brak lub /pomin"
                     f" · pozostało {stats['left']}")
        return note

    def _compare_command(self, command, argument):
        if command == "/porownaj" and argument == "stop":
            self._stop_comparison()
            return "Wyłączono porównanie i usunięto liczniki."
        if command == "/porownaj" and argument:
            if self._candidate is None:
                return "Brak kandydata. Sprawdź /kandydat."
            if not re.fullmatch(r"(?:[0-9]|1[0-9]|20)", argument):
                return "Podaj limit pytań kontrolnych od 0 do 20 albo stop."
            self._comparison = dict(limit=int(argument), left=int(argument), seen=0, differences=0,
                                    random=0, rated=0, current=0, candidate=0)
            self._rating = None
        stats = self._comparison
        if not stats:
            return "Porównanie wyłączone. Po /kandydat użyj /porownaj 3, aby porównać pytania tej sesji."
        if command in ("/ocen", "/pomin"):
            if not self._rating:
                return "Brak pytania kontrolnego do oceny."
            if command == "/ocen":
                options = ("brak", *SLOTS)
                if argument not in options:
                    return "Wybierz wyjazd, powrot, nocleg, miejsce lub brak."
                expected = options.index(argument)
                stats["rated"] += 1
                stats["current"] += int(self._rating[0] == expected)
                stats["candidate"] += int(self._rating[1] == expected)
            self._rating = None
        return (f"Porównano {stats['seen']} · różnic {stats['differences']} · "
                f"pozostało {stats['left']}/{stats['limit']} pytań kontrolnych.\n"
                f"Losowe pytania przy zgodzie (szansa 1/10) · {stats['random']} · oceniono {stats['rated']} "
                f"· trafienia N {stats['current']} · N+1 {stats['candidate']}. "
                "Bez zapisu pytań i bez zmiany modelu. Zakończ przez /porownaj stop.")

    def form(self, topic, field):
        """Odczytaj jawnie wybrane pole z formularza. Bez wpływu na rozmowę."""
        self._sync()
        if not isinstance(topic, str) or key(topic) not in self.aliases or field not in SLOTS:
            raise ValueError("Wybierz wyjazd z planu i nazwę pola.")
        return self._answer(f"{topic} {field}", self._active, False, _Context())

    def _state(self):
        topics = ", ".join(t.title for t in self.trips)
        learned = ", ".join(f"{word} → {DISPLAY[n-1]}" for word, n, _ in self._active.lessons)
        mode = "pakiet tylko do odczytu" if self.read_only else self.profile.scope
        return (f"Plan: {self.source.name} · {topics}\n"
                f"Temat: {self.topic.title if self.topic else 'wybierz wyjazd'}\n"
                f"Wagi {self._active.key[:12]} · {self.engine} · {mode}\n"
                f"Nowe słowa: {learned or 'brak'}")

    def _panel(self):
        lines = [f"Co pamięta AIM? · {self.profile.scope}",
                 f"Plan {self.source.name} · {self.profile.header['source'][:12]}"]
        for row in self.profile.rows():
            kind = row["kind"]
            if kind == "default":
                value = f"{self.aliases[row['topic']].title} · wiersz {row['line']}"
            else:
                value = f"{row['word']} → {DISPLAY[row['label']-1]}"
                if kind == "lesson":
                    value += f" · kolumna {row['column']}"
            origin = "usunięta" if row["version"] == REMOVED_VERSION else row["version"][:12]
            if kind == "grant" and row["version"] != self._active.key:
                value += " · zgoda nie dotyczy bieżącej wersji"
            lines.append(f"{row['id']} · {KINDS[kind]} · {value}\n"
                         f"  Operator · wersja źródłowa {origin} · do {utc(row['until'])}")
        if len(lines) == 2:
            lines.append("Brak lokalnych wpisów.")
        return "\n".join(lines)

    def _history(self):
        lines = [f"Historia zgód · {self.profile.scope}"]
        for event in self.profile.history:
            lines.append(f"{event['id']} · {utc(event['at'])} · {KINDS[event['kind']]} · "
                         f"{ACTIONS[event['action']]}")
        return "\n".join(lines) if len(lines) > 1 else "Brak historii zgód."

    def _remove(self, rows, action="withdrawn"):
        rows = tuple(rows)
        ids = {row["id"] for row in rows}
        if not ids:
            return "Nie znaleziono takiego wpisu."
        lessons = [(r["word"], r["label"], r["column"]) for r in self.profile.rows("lesson")
                   if r["id"] not in ids]
        # Odbudowa przed zapisem. Nie ma stosu wersji, który mógłby przywrócić usunięte słowo.
        after = Version.restore(lessons)
        self.profile.change(remove=ids, action=action)
        self._reset()
        self._active = after
        message = f"Usunięto lekcję „{rows[0]['word']}”." if action == "undo" else "Usunięto wpis."
        return message + " Odtworzono wagi i słownik.\n" + self._state()

    def _approve(self, pending, command):
        if not pending or pending[0] == "erase":
            return "Brak propozycji do przyjęcia."
        kind, data, version = pending
        if (kind == "grant") != (command == "/zgoda"):
            return "Inny rodzaj zgody. Niczego nie zapisano."
        previous = [r["id"] for r in self.profile.rows("default")] if kind == "default" else []
        entry = self.profile.proposal(kind, self._active.key, **data)
        self.profile.change(add=entry, remove=previous, action="replaced")
        self._active = version
        self._stop_comparison()
        if kind == "default":
            self._new_topic()
        else:
            self._candidate = self._report = None
        message = {"lesson": "Zmieniono wagi i słownik.", "default": "Przyjęto domyślny wyjazd.",
                   "grant": "Dodano przykład. Uruchom /kandydat. Aktywne wagi bez zmian."}[kind]
        return f"{message} ID {entry['id']} · do {utc(entry['until'])}.\n" + self._state()

    def _proposal(self, command, argument, word):
        scope = f"Zakres · {self.profile.scope} · maksymalnie {self.profile.ttl_days} dni."
        if command == "/domyslny":
            trip = self.aliases.get(argument)
            if not trip:
                return "Podaj jeden wyjazd z planu."
            self.pending = ("default", dict(topic=key(trip.title), line=trip.line), self._active)
            return (f"Domyślny wyjazd · {trip.title} · {self.source.name} · wiersz {trip.line}.\n"
                    f"{scope}\n/przyjmij zastąpi poprzedni wpis. Bez treningu.")
        if not word:
            return "Najpierw zapytaj o jeden nowy zwrot, np. „Kiedy zawijamy z Torunia?”."
        if argument not in SLOTS:
            return "Podaj jedną etykietę z listy " + ", ".join(SLOTS)
        label = SLOTS.index(argument) + 1
        if not self._reading or self._reading.phrase != word or not self._reading.accepts(label):
            return "To pole nie odpowiada pytaniu lub kierunkowi podróży. Wpisz pytanie ponownie."
        if command == "/tylko":
            return "Tylko tym razem · " + self._answer(argument, self._active, False)
        if any(r.get("word") == word or " " + word + " " in " " + r.get("word", "") + " "
               for r in self.profile.rows()):
            return "To słowo ma już znaczenie lub zgodę w tym projekcie. Sprawdź /pamiec."
        if len(self._active.names) >= WIDTH:
            return "Brak wolnej cechy. Użyj /zapomnij słowo."
        data = dict(word=word, label=label)
        if command == "/przyklad":
            self.pending = ("grant", data, self._active)
            return (f"Fragment po normalizacji „{word}” → pole {argument} · N {self._active.key[:12]}.\n"
                    f"{scope}\n/zgoda pozwala na lokalne próby N+1. Bez reszty pytania i danych planu.")
        proposed = self._active.with_words([(word, label)])
        self.pending = ("lesson", dict(**data, column=proposed.columns[-1]), proposed)
        changes = " · ".join(f"{trip.title} → {argument}" for trip in self.trips[:3])
        return (f"Propozycja dla wszystkich wyjazdów · „{word}” → {DISPLAY[label-1]}.\n"
                f"{scope}\nBrak kolizji. Zamiast pytania o pole · {changes}.\nWagi {self._active.key[:12]} → {proposed.key[:12]}. Oba formaty sprawdzone.\n"
                "Wpisz /przyjmij albo zadaj kolejne pytanie, aby odrzucić propozycję.")

    def _command(self, query):
        word, pending = self.unknown, self.pending
        self.unknown = self.pending = None
        if query.partition(" ")[0] not in ("/ocen", "/pomin", "/porownaj"):
            self._rating = None
        if query == "/pomoc":
            return "Pakiet tylko do odczytu. Użyj /stan, /zrodlo, /nowa lub /koniec." if self.read_only else HELP
        if query == "/stan":
            return self._state()
        if query == "/dlaczego":
            self.unknown = word
            return self._reading.explain() if self._reading else "Brak pytania do objaśnienia."
        if query == "/zrodlo":
            proof = self._evidence
            prefix = "Próba N+1 · " if self._trial else ""
            if not proof:
                return prefix + "Brak pola do sprawdzenia. Najpierw zadaj pytanie o wyjazd."
            return (f"{prefix}{proof.field} = {proof.quote}\n{proof.document} · wiersz {proof.line} · "
                    f"kolumna {proof.column} · bajty UTF-8 [{proof.start},{proof.end}) · "
                    f"wersja pliku {proof.revision[:12]}")
        if query == "/nowa":
            self._new_topic()
            return "Temat i propozycje usunięte. Zatwierdzone wpisy nadal działają."
        if self.read_only:
            return "Pakiet tylko do odczytu. Możesz pytać, użyć /stan albo /nowa."
        if query == "/pamiec":
            return self._panel()
        if query == "/zgody":
            return self._history()
        if query == "/wyczysc":
            self.pending = ("erase",)
            return f"Usunąć cały profil ({self.profile.scope}) wraz ze zgodami? Wpisz /usun profil."
        if query == "/usun profil" and pending == ("erase",):
            base = Version.restore()
            self.profile.erase()
            self._active = base
            self._reset()
            return "Usunięto profil i historię zgód. Oddzielne kopie pozostały bez zmian."
        if query == "/cofnij":
            return self._remove(self.profile.rows("lesson")[-1:], "undo")
        if query in ("/przyjmij", "/zgoda"):
            return self._approve(pending, query)
        if query == "/kandydat":
            try:
                return describe(self.build_candidate())
            except ValueError as exc:
                return f"Bez zmiany wersji N. {exc}"
        if query == "/raport":
            return describe(self._report)
        if query == "/awans":
            return "Awans ogólny zablokowany. Brak badania uczestników i zgody na awans."
        command, _, argument = query.partition(" ")
        argument = argument.strip()
        if command in ("/porownaj", "/ocen", "/pomin"):
            return self._compare_command(command, argument)
        if command in ("/tylko", "/ucz", "/przyklad", "/domyslny"):
            return self._proposal(command, argument, word)
        if command == "/zapomnij":
            return self._remove(r for r in self.profile.rows() if
                                r.get("word") == argument or argument == "domyslny" and r["kind"] == "default")
        if command == "/wycofaj":
            return self._remove(r for r in self.profile.rows() if r["id"] == argument)
        if command == "/popraw":
            slot, _, topic = argument.partition(" ")
            if slot in SLOTS and topic in self.aliases:
                return self._answer(argument, self._active, False)
            return "Podaj pole i nazwę wyjazdu, np. /popraw powrot Toruń."
        if command == "/proba":
            if self._candidate is None:
                self._evidence, self._trial = None, False
                return "Brak kandydata. Sprawdź /kandydat."
            return "Próba N+1 · " + self._answer(argument, self._candidate, False, replace(self._operator))
        return "Nieznane polecenie. Wpisz /pomoc."

    def send(self, text):
        """Wyłącznie polecenie lub pytanie wpisane bezpośrednio przez operatora."""
        return self._receive(text, True)

    def ask(self, text):
        """Osobny temat pytań. Nigdy nie tworzy ani nie potwierdza propozycji."""
        return self._receive(text, False)

    def _receive(self, text, trusted):
        valid = isinstance(text, str) and len(text) <= 300 and text.isprintable()
        query = key(text.strip()) if valid else ""
        erase = self.pending == ("erase",)
        try:
            self._sync()
        except ClockReversed as exc:
            # _sync clears topics, drafts and the candidate. Keep only the explicit
            # second step of a deletion. Never interpret questions as commands.
            if not trusted or self.read_only:
                return str(exc)
            if query == "/usun profil" and erase:
                self.pending = ("erase",)
            elif (query not in ("/pamiec", "/zgody", "/cofnij", "/wyczysc", "/pomoc")
                  and query.partition(" ")[0] not in ("/zapomnij", "/wycofaj")):
                return str(exc)
            return self._command(query)
        context = self._operator if trusted else self._questions
        if not valid:
            self.unknown = self.pending = None
            self._evidence, self._trial = None, False
            self._reading = self._rating = None
            context.reject()
            return "Wpisz jedno krótkie pytanie."
        if trusted and query.startswith("/"):
            return self._command(query)
        self.unknown = self.pending = None
        return self._answer(text, self._active, trusted and not self.read_only, context)

    def _answer(self, text, model, trusted, context=None):
        context = context or self._operator
        self._trial = model.provisional
        self._evidence = self._reading = None
        self._rating = None
        query = key(text.strip())
        if not query or re.search(r"[^a-z ,?!.]", query):
            context.reject()
            return "Podaj jedno pytanie po polsku, bez liczb i dodatkowych poleceń."
        follow = re.fullmatch(r"to samo,? ale o ([a-z]+)[?.!]?", query)
        previous = context.last if follow and follow[1] in self.aliases else None
        reading = read(text, self.aliases, model.names, model.labels, self.engine, previous=previous)
        self._reading = reading
        context.last = None
        if reading.issue:
            context.reject()
            return reading.issue
        if reading.topic:
            context.topic, context.require_name = reading.topic, False
        default = self.profile.rows("default") if not context.topic and not context.require_name else ()
        trip = self.aliases[default[0]["topic"]] if default else context.topic
        if not trip:
            return "O który wyjazd chodzi? Powtórz pytanie z nazwą: " + ", ".join(t.title for t in self.trips)
        if not reading.fragment:
            return f"{trip.title}. Wybierz jedną rzecz: wyjazd, powrót, nocleg lub miejsce zbiórki."
        label = model.classify({reading.phrase}, True, self.engine)
        if label != reading.exact_slot:
            raise ValueError("Słownik i model nie zgadzają się co do pola.")
        if label and not reading.accepts(label):
            return (f"{trip.title}. Chodzi o podróż do tego miasta czy z niego? "
                    "Odpowiedz „wyjazd” albo „powrót”.")
        comparison = self._watch(reading, trip, label) if trusted else ""
        if not label:
            if trusted:
                self.unknown = reading.phrase
            suggestion = (f" Czy chodzi o {DISPLAY[reading.suggestion-1]}?"
                          if reading.suggestion else "")
            hint = (" Użyj /tylko, /ucz lub /przyklad i pola wyjazd, powrot, nocleg albo miejsce."
                    if trusted else " Wybierz jedno znane pole.")
            return f"Nie znam zwrotu „{reading.fragment.quote}”." + suggestion + hint + comparison
        context.last = reading.phrase
        value = trip.values[label-1]
        field = SLOTS[label-1]
        proof = self._document.tsv(field, trip.line)
        proof.verify(self._document, field=field, value=value)
        self._evidence = proof
        answer = "brak danych w planie" if value == "-" else value
        reason = ""
        if reading.phrase not in WORDS:
            match = previous or reading.fragment.quote
            origin = "poprzednia fraza" if previous else "fraza"
            column = model.columns[model.names.index(reading.phrase)]
            reason = f"\nRozpoznanie · {origin} „{match}” → {field} · kolumna wag {column}"
        return (f"{trip.title} · {DISPLAY[label-1]}: {answer}\n"
                f"Źródło: {self.source.name} · wiersz {trip.line} · {SLOTS[label-1]}"
                + (" · domyślny wyjazd z profilu" if default else "") + reason + comparison)


def add_chat_parser(subparsers):
    parser = subparsers.add_parser("chat", help="Lokalny czat z planem podróży", allow_abbrev=False)
    parser.add_argument("plan", nargs="?", type=Path, help="Plan TSV, domyślnie fikcyjne wyjazdy")
    parser.add_argument("--profile", type=Path, help="Plik lokalnego profilu, tylko z --project")
    parser.add_argument("--project", help="Identyfikator projektu, tylko z --profile")
    parser.add_argument("--ttl-days", type=int, default=30, help="Ważność nowych wpisów, 1–365 dni")
    parser.add_argument("--engine", choices=ENGINES, default="dictionary", help="Wybór pola, domyślnie dictionary")
    parser.add_argument("--bundle", type=Path, help="Otwórz pakiet tylko do odczytu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ask", action="append", metavar="PYTANIE", help="Pytanie bez wykonywania poleceń")
    mode.add_argument("--send", action="append", metavar="TEKST",
                      help="Bezpośrednie pytanie lub polecenie operatora, można powtarzać")
    mode.add_argument("--inspect", type=Path, help="Sprawdź pakiet ZIP bez rozpakowania")
    mode.add_argument("--preview", action="store_true", help="Pokaż zawartość przed eksportem")
    mode.add_argument("--export", type=Path, help="Zapisz nowy ZIP po potwierdzeniu podglądu")
    parser.add_argument("--include-words", action="store_true",
                        help="Udostępnij prywatne słowa i ich wagi w pakiecie")
    parser.add_argument("--confirm-export", metavar="KOD", help="Kod z --preview dla tych samych opcji")
    return parser


def _interactive(chat):
    print(chat.send("/stan"), "Pomoc · /pomoc   Zakończ · /koniec", sep="\n")
    protected = {"/przyjmij", "/zgoda", "/wycofaj", "/zapomnij", "/cofnij", "/usun", "/kandydat", "/porownaj"}
    while True:
        try:
            line = input("> ")
            command = key(line.strip()).partition(" ")[0]
            if command == "/koniec":
                break
            # Wielowierszowe wklejenie do terminala może stać się szeregiem odrębnych input().
            if command in protected and not chat.read_only:
                token = secrets.token_hex(2)
                if input(f"Potwierdź {command}, wpisując {token} > ").strip() != token:
                    chat.pending = chat.unknown = None
                    print("Anulowano polecenie.")
                    continue
        except (EOFError, KeyboardInterrupt):
            break
        print(chat.send(line))


def run_chat(args):
    exporting = args.export is not None or args.preview
    if args.include_words and not exporting or args.confirm_export is not None and not args.export:
        raise ValueError("Opcje eksportu wymagają --preview lub --export, kod podaj przy zapisie.")
    if args.inspect:
        if args.profile or args.plan or args.project or args.bundle:
            raise ValueError("--inspect działa bez projektu, planu i profilu.")
        print(open_bundle(args.inspect).describe())
        return 0
    if exporting and args.bundle:
        raise ValueError("Pakiet tylko do odczytu. Do eksportu użyj aktywnego profilu.")
    if args.export and args.profile and args.export.resolve() == args.profile.resolve():
        raise ValueError("Cel eksportu musi być inny niż profil.")
    chat = Chat(args.plan, profile=args.profile, project=args.project, ttl_days=args.ttl_days,
                engine=args.engine, bundle=args.bundle)
    if exporting:
        if args.include_words:
            print("Uwaga! Prywatne słowa i ich znaczenia będą jawne dla każdego odbiorcy.")
        view = preview(chat.model, include_words=args.include_words)
        print(view.describe())
        if args.export:
            if args.include_words and view.version.key != chat.model.key:
                raise ValueError("Wersja zmieniona. Powtórz podgląd.")
            write_preview(args.export, view, args.confirm_export)
            print(f"Zapisano {args.export}.")
    elif args.ask or args.send:
        for line in args.ask or args.send:
            print(chat.ask(line) if args.ask else chat.send(line))
    elif not sys.stdin.isatty():
        # Nigdy nie interpretuj przekierowanego dokumentu jako poleceń operatora.
        for line in sys.stdin:
            print(chat.ask(line.rstrip("\r\n")))
    else:
        _interactive(chat)
    return 0
