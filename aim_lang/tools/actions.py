"""Jednorazowa zgoda na dokładny lokalny wpis. Żadnych wywołań zewnętrznych."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import secrets
import sqlite3

import numpy as np

from aim_lang.records.extensions import compile_pair
from aim_lang.records.schema import Question
from aim_lang.frames.program import FrameProgram


def _json(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class Action:
    """AIM przesądza o kodzie. Host niezależnie weryfikuje powiązanie ze źródłem i zakresem."""
    def __init__(self, schema):
        self.schema = schema
        self.spec = schema.action
        if not self.spec:
            raise ValueError("Program nie deklaruje action.")
        pair = compile_pair(schema.source, schema.base_dir)
        self.models = [FrameProgram(data, ext) for data, ext in zip(pair, (".safetensors", ".onnx"))]
        self.revision = sha256(_json([schema.source, schema.layout, self.spec,
                                     [m.digest for m in self.models]]).encode()).hexdigest()

    def preview(self, values):
        try:
            raw = self.schema.encode(values)
        except Question as exc:
            return dict(status="ASK", field=exc.field, question=str(exc))
        batch = np.frombuffer(raw, np.uint8)[None]
        first, second = [m.run(batch) for m in self.models]
        if any(not np.array_equal(a, b) for a, b in zip(first, second, strict=True)):
            raise ValueError("Niezgodna propozycja ONNX i SafeTensors.")
        output, length, status = first
        if status[0] or length[0] != 1:
            return dict(status="REFUSE", reason="Program nie wystawił propozycji.")
        code = int(output[0, 0])
        params = self.spec["params"]
        if 2 <= code < 2+len(params):
            name = list(params)[code-2]
            low, high = params[name]
            return dict(status="ASK", field=name, question=f"Podaj {name} w zakresie {low}–{high}.")
        if code != 1:
            return dict(status="REFUSE", reason="Nieznany kod programu.")
        args, units = {}, {}
        for name, (low, high) in params.items():
            f = self.schema.fields[name]
            n = int.from_bytes(raw[f.offset:f.offset+f.size], "little")
            if not low <= n <= high:
                raise ValueError(f"Parametr {name} poza dozwolonym zakresem.")
            args[name] = n
            if name in self.schema.units:
                units[name] = next(iter(self.schema.units[name]))
        return dict(status="PROPOSE", action=self.spec["name"], args=args, units=units, bytes=list(raw))

    def submit(self, state, values, *, confirm=None):
        """Jeden plik = jedna kolejka operatora. Potwierdzenie i wpis w tej samej transakcji."""
        if self.spec.get("effect") == "reads":
            raise ValueError("Odczyt reads nie jest wpisem do dziennika. Użyj aim tool.")
        if confirm is not None and (not isinstance(confirm, str) or not confirm):
            raise ValueError("Podaj identyfikator próby.")
        path = Path(state)
        if path.is_symlink() or path.exists() and not path.is_file():
            raise ValueError("Wybierz osobny zwykły plik dziennika.")
        try:
            with closing(sqlite3.connect(path, timeout=5)) as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("""CREATE TABLE IF NOT EXISTS actions (
                    id TEXT PRIMARY KEY, digest TEXT NOT NULL, state TEXT NOT NULL, result TEXT)""")
                if confirm is None:
                    db.execute("UPDATE actions SET state='cancelled' WHERE state='pending'")
                try:
                    proposal = self.preview(values)
                    digest = sha256(_json([self.revision, values, proposal]).encode()).hexdigest()
                except ValueError:
                    db.execute("UPDATE actions SET state='cancelled' WHERE state='pending' AND id=?", (confirm,))
                    db.commit()
                    raise
                if confirm is None:
                    if proposal["status"] == "PROPOSE":
                        attempt = secrets.token_hex(12)
                        db.execute("INSERT INTO actions VALUES (?, ?, 'pending', NULL)", (attempt, digest))
                        proposal["id"] = attempt
                    db.commit()
                    return proposal
                found = db.execute("SELECT digest, state, result FROM actions WHERE id=?", (confirm,)).fetchone()
                if not found or found[1] == "cancelled":
                    raise ValueError("Brak aktualnej propozycji o tym identyfikatorze.")
                if found[0] != digest or proposal["status"] != "PROPOSE":
                    db.execute("UPDATE actions SET state='cancelled' WHERE state='pending' AND id=?", (confirm,))
                    db.commit()
                    raise ValueError("Zmieniono dane, program lub jednostki. Przygotuj nową propozycję.")
                if found[1] == "done":
                    return dict(json.loads(found[2]), replayed=True)
                if found[1] != "pending":
                    raise ValueError("Niespójny stan dziennika.")
                # Skutkiem w tej wersji jest wyłącznie lokalny wpis z typowanymi parametrami.
                result = dict(status="RECORDED", id=confirm, action=proposal["action"],
                              args=proposal["args"], units=proposal["units"])
                db.execute("UPDATE actions SET state='done', result=? WHERE id=?", (_json(result), confirm))
                db.commit()
                return dict(result, replayed=False)
        except sqlite3.Error as exc:
            raise ValueError(f"Nie można użyć lokalnego dziennika: {exc}") from exc


def register(commands):
    p = commands.add_parser("action", help="Sprawdź lub potwierdź dokładnie jeden wpis w lokalnym dzienniku")
    p.add_argument("source", type=Path)
    p.add_argument("--values", required=True, help="Obiekt JSON albo @plik.json")
    p.add_argument("--units", type=Path)
    p.add_argument("--state", type=Path, required=True, help="Prywatny dziennik SQLite")
    p.add_argument("--confirm", metavar="ID", help="Identyfikator z propozycji")
    p.add_argument("--json", action="store_true")


def run_action(schema, args, values):
    result = Action(schema).submit(args.state, values, confirm=args.confirm)
    print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2))
    return 0
