"""Kolejka lokalna. Postęp jest stanem zatwierdzonych, kolejnych wierszy."""
from contextlib import closing
import csv
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import perf_counter_ns

from aim_text import Editor, METHODS
from aim_text_model import encode


def _fingerprint(path):
    if path.stat().st_size > 64*1024*1024:
        raise ValueError("Podziel materiał na pliki do 64 MiB.")
    h = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024*1024):
            h.update(chunk)
    return h.hexdigest()


def _lines(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".txt":
            for line in stream:
                yield line.rstrip("\r\n")
        elif path.suffix.lower() == ".csv":
            data = csv.reader(stream, strict=True)
            if next(data, None) != ["text"]:
                raise ValueError("W CSV użyj jednej kolumny z nagłówkiem text.")
            for row in data:
                if len(row) != 1:
                    raise ValueError("Oczekiwano dokładnie jednej kolumny tekstu w CSV.")
                yield row[0]
        else:
            raise ValueError("Kolejka przyjmuje TXT lub CSV.")


def _summary(db):
    n, accepted, review = db.execute(
        "SELECT count(*), coalesce(sum(suggest),0), coalesce(sum(review),0) FROM notes"
    ).fetchone()
    p95 = 0
    if n:
        p95 = db.execute("SELECT duration FROM notes ORDER BY duration LIMIT 1 OFFSET ?",
                         ((95*n-1)//100,)).fetchone()[0]
    return {"rows": n, "suggestions": accepted, "review": review, "p95_ms": round(p95/1e6, 4)}


def process(source, work, *, model_dir=None, method="ngram", limit=None,
            cancelled=None, progress=None):
    if method not in METHODS or limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Sprawdź metodę i dodatni limit.")
    editor = Editor(model_dir)
    source, work = Path(source), Path(work)
    version = {"content": _fingerprint(source), "type": source.suffix.lower(),
               "model": editor.version, "method": method}
    work.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(work / "queue.sqlite")) as db:
        db.execute("PRAGMA cache_size=-2048")
        db.execute("CREATE TABLE IF NOT EXISTS job (id INTEGER PRIMARY KEY, version BLOB NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS notes (
                        id INTEGER PRIMARY KEY, content TEXT NOT NULL, result BLOB NOT NULL,
                        suggest INTEGER, review INTEGER, duration INTEGER)""")
        db.execute("INSERT OR IGNORE INTO job VALUES(1, ?)", (encode(version),))
        db.commit()
        if db.execute("SELECT version FROM job WHERE id=1").fetchone()[0] != encode(version):
            raise ValueError("Zmieniono źródło, metodę lub model. Wybierz nowy katalog pracy.")
        count, last = db.execute("SELECT count(*),coalesce(max(id),0) FROM notes").fetchone()
        if count != last:
            raise ValueError("Brak wcześniejszego wiersza w kolejce.")
        processed = 0
        complete = True
        try:
            lines = _lines(source)
            for _ in range(last):
                if next(lines, None) is None:
                    raise ValueError("Kolejka jest dłuższa od pliku źródłowego.")
            while True:
                if (limit is not None and processed >= limit) or (cancelled and cancelled()):
                    complete = False
                    break
                line = next(lines, None)
                if line is None:
                    break
                i = last + processed + 1
                if i > 100_000:
                    raise ValueError("Podziel materiał na części do 100 000 wierszy.")
                start = perf_counter_ns()
                rows = [r for r in editor.scan(line, method=method) if r["state"] != "KEEP"]
                result = encode(rows)
                review = sum(r["state"] == "REVIEW" for r in rows)
                db.execute("INSERT INTO notes VALUES(?,?,?,?,?,?)",
                           (i, line, result, len(rows)-review, review, perf_counter_ns()-start))
                processed += 1
                if processed % 32 == 0:
                    db.commit()
                    if progress:
                        progress(i)
        except KeyboardInterrupt:
            complete = False
        if _fingerprint(source) != version["content"]:
            # Aktywna edycja wejścia mogła zmienić także wcześniej zatwierdzone bloki.
            db.execute("UPDATE job SET version=? WHERE id=1", (b"source changed",))
            db.commit()
            raise ValueError("Zmieniono wejście podczas pracy. Użyj nowego katalogu.")
        db.commit()
        report = _summary(db)
        if progress:
            progress(report["rows"])
        return dict(report, processed=processed, complete=complete)


def pending(work, *, review_only=False):
    """Zwróć w kolejności wejścia. Dane lokalne obejmują oryginalne teksty."""
    path = Path(work) / "queue.sqlite"
    if not path.is_file():
        raise ValueError("Brak zapisanej kolejki.")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("SELECT version FROM job WHERE id=1").fetchone()[0] == b"source changed":
            raise ValueError("Niespójna kolejka. Utwórz nową kopię.")
        for i, line, data in db.execute("SELECT id, content, result FROM notes ORDER BY id"):
            rows = json.loads(data)
            if review_only:
                rows = [r for r in rows if r["state"] == "REVIEW"]
                if not rows:
                    continue
            yield {"id": i, "text": line, "changes": rows}
