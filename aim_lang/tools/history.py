"""Rate limits and opt-in receipts. Keep the query values out of the log."""
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import sys
import time
from urllib.parse import urlsplit, parse_qsl


def reserve(url, limit, now=None):
    """Count attempts across CLI processes. Store just the host digest and time."""
    host = urlsplit(url).hostname
    key = sha256(host.encode("ascii")).hexdigest()
    now = time.time() if now is None else now
    base = Path(os.environ.get("AIM_STATE_DIR") or Path.home()/".aim")
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    file = base / "requests.sqlite3"
    if file.is_symlink():
        raise ValueError("Niepoprawna ścieżka licznika odczytów.")
    try:
        with closing(sqlite3.connect(file, timeout=3)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS reads (host TEXT, stamp REAL)")
            # Keep recent reservations after minor clock corrections, but do
            # not block a host for years after a device date was fixed.
            db.execute("DELETE FROM reads WHERE stamp <= ? OR stamp > ?", (now-60, now+60))
            n = db.execute("SELECT COUNT(*) FROM reads WHERE host=?", (key,)).fetchone()[0]
            if n >= limit:
                raise ValueError("Limit odczytów dla tego hosta. Odczekaj minutę.")
            db.execute("INSERT INTO reads VALUES (?,?)", (key,now))
    except sqlite3.Error:
        raise ValueError("Nie można sprawdzić lokalnego limitu odczytów.") from None


def start(folder, plan):
    """Record the attempt before sending. Do not retain URL parameters or response."""
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Wybierz katalog historii.")
    url = urlsplit(plan["url"])
    receipt = dict(format="aim.receipt/1", id=secrets.token_hex(12),
                   attempted_at=datetime.now(timezone.utc).isoformat(), tool=plan["tool"],
                   host=url.hostname, keys=sorted(k for k,_ in parse_qsl(url.query,keep_blank_values=True)),
                   binding=plan["binding"], status="ATTEMPT")
    path = folder / ("read-"+receipt["id"]+".json")
    with path.open("x", encoding="utf8") as out:
        json.dump(receipt, out)
    return path, receipt


def finish(ticket, result):
    path, receipt = ticket
    receipt.update(status="OK", read_at=result["read_at"], data_at=result.get("data_at"),
                   response_sha256=result["response_sha256"], output=result["output_bytes"])
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf8") as stream:
        json.dump(receipt, stream)
    tmp.replace(path)


def history(folder, *, delete=None, confirm=False):
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Nie można odczytać katalogu historii.")
    if delete is not None and (not confirm or not re.fullmatch("[0-9a-f]{24}", delete)):
        raise ValueError("Podaj dokładny identyfikator wpisu i --confirm.")
    if confirm and delete is None:
        raise ValueError("Potwierdzenie wymaga --delete ID.")
    rows = []
    for path in folder.glob("read-*.json"):
        if not re.fullmatch(r"read-[0-9a-f]{24}\.json",path.name) or path.is_symlink() or not path.is_file():
            continue
        if delete is not None and path.stem != "read-"+delete:
            continue
        with path.open("rb") as stream:
            raw = stream.read(16385)
        try:
            record = json.loads(raw.decode("utf8")) if len(raw) <= 16384 else None
        except (ValueError, RecursionError):
            record = None
        if (not isinstance(record,dict) or record.get("format") != "aim.receipt/1"
                or record.get("id") != path.stem[5:] or not isinstance(record.get("attempted_at"),str)):
            message = f"Nieprawidłowy wpis historii {path.name}. Sprawdź plik ręcznie."
            if delete is not None:
                raise ValueError(message)
            print(message, file=sys.stderr)
            continue
        if delete is not None:
            path.unlink()
            return dict(deleted=delete)
        rows.append(record)
    if delete is not None:
        raise ValueError("Brak wpisu o tym identyfikatorze.")
    return sorted(rows, key=lambda x:x["attempted_at"], reverse=True)


def register(commands):
    p = commands.add_parser("history", help="Pokaż lokalne potwierdzenia odczytów lub usuń wybrany wpis")
    p.add_argument("directory",type=Path)
    p.add_argument("--delete")
    p.add_argument("--confirm",action="store_true")


def command(args):
    print(json.dumps(history(args.directory,delete=args.delete,confirm=args.confirm),indent=2))
    return 0
