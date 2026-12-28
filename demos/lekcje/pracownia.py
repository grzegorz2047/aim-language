"""Small runnable exercises. No device, document or dictation service is connected."""
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import tempfile


@dataclass
class Blind:
    position: int = 0
    paused: bool = False
    pending: str | None = None

    def event(self, origin, value=None, *, command=None, consent=False):
        if origin == "resume":
            if not consent:
                raise ValueError("Potwierdź wznowienie.")
            self.paused = False
            return "wznowiono"
        if type(value) is not int or not 0 <= value <= 100:
            raise ValueError("Pozycja 0–100.")
        if origin == "remote":
            self.position, self.pending, self.paused = value, None, True
            return "ręcznie"
        if origin == "ack":
            if not command or command != self.pending or value != self.position:
                return "pominięto stare potwierdzenie"
            self.pending = None
            return "potwierdzono bez nauki"
        if origin != "rule" or not command:
            raise ValueError("Nieznany sygnał.")
        if self.paused:
            return "wstrzymano"
        self.position, self.pending = value, command
        return "reguła"


class Phrases:
    """Closed dictation vocabulary. Each session is a cursor, never a copy of authority."""

    def __init__(self, path):
        self.path = Path(path)
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS lessons(id INTEGER PRIMARY KEY AUTOINCREMENT,"
                       "phrase TEXT UNIQUE, replacement TEXT, revoked INTEGER DEFAULT 0)")

    def add(self, phrase, replacement, *, consent=False):
        if not consent or (phrase, replacement) not in (
                ("mail chimp", "Mailchimp"), ("open office", "OpenOffice")):
            raise ValueError("Wybrano niezatwierdzoną parę lub brak zgody.")
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute("INSERT INTO lessons(phrase,replacement) VALUES(?,?)",
                              (phrase, replacement)).lastrowid

    def revoke(self, version, *, confirm=False):
        if not confirm or type(version) is not int or version < 1:
            raise ValueError("Wskaż wersję i potwierdź.")
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute("UPDATE lessons SET revoked=1 WHERE id>=? AND revoked=0", (version,)).rowcount

    def suggest(self, phrase, *, session=None):
        # The whole field has to match. Never replace a substring inside free text.
        with closing(sqlite3.connect(self.path)) as db:
            match = db.execute("SELECT replacement FROM lessons WHERE revoked=0 AND phrase=? "
                               "AND (? IS NULL OR id<=?)", (phrase, session, session)).fetchone()
        return match[0] if match else phrase


def demo():
    blind = Blind()
    for origin, value, token in [("rule", 80, "r1"), ("remote", 30, None),
                                  ("ack", 80, "r1"), ("rule", 100, "r2")]:
        print(origin, blind.event(origin, value, command=token), blind.position)
    print(blind.event("resume", consent=True))
    print(blind.event("rule", 95, command="r3"), blind.position)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/"dict.sqlite"
        book = Phrases(path)
        first = book.add("mail chimp", "Mailchimp", consent=True)
        session = book.add("open office", "OpenOffice", consent=True)
        samples = ["mail chimp", "open office", "quand tu", "qui ont", "„mail chimp”"]
        print("N2", [book.suggest(s) for s in samples])
        print("Wyłączone wersje", book.revoke(first, confirm=True))
        print("Stara sesja", [Phrases(path).suggest(s, session=session) for s in samples])


if __name__ == "__main__":
    demo()
