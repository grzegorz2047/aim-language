"""Paired, pre-registered evaluation of chat outcomes. Never modifies an AIM profile."""
import json
import math
from pathlib import Path
import re
from statistics import median

BASES = ("active", "frozen", "simple", "best")
ERRORS = ("wrong", "unnecessary", "missed", "refused", "repeated")
# One-sided bounds on paired differences in [-1, 1], up to three disclosures.
LOG = math.log(3 * len(BASES) * (1 + len(ERRORS)) / .05)
MIN_DELTA = .20
MAX_HARM = .10
REQUIRED = max(200, math.ceil(2 * (math.sqrt(LOG) + math.sqrt(math.log(5)))**2 / MIN_DELTA**2))


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def keys(value, names):
    need(type(value) is dict and set(value) == set(names), "Brak pola lub nadmiarowe dane.")


def unique(pairs):
    out = dict(pairs)
    need(len(out) == len(pairs), "Powtórzony klucz.")
    return out


def read(path):
    path = Path(path)
    need(path.stat().st_size <= 16 * 1024**2, "Limit pliku to 16 MiB.")
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def check_plan(plan):
    keys(plan, ("train", "comparison", "final", "models", "candidates"))
    keys(plan["models"], BASES)
    parts = [plan[k] for k in ("train", "comparison", "final", "candidates")]
    need(all(type(p) is list for p in parts), "Użyj list identyfikatorów.")
    groups = parts[0] + parts[1] + parts[2]
    models = list(plan["models"].values()) + parts[3]
    need(all(isinstance(x, str) and re.fullmatch("[0-9a-f]{32}", x) for x in groups + models),
         "Identyfikator wymaga 32 małych cyfr szesnastkowych.")
    need(len(set(groups)) == len(groups), "Grupa występuje wielokrotnie lub w różnych próbach.")
    need(parts[1] and parts[2] and 1 <= len(parts[3]) <= 2 and
         len(set(parts[3])) == len(parts[3]) and not set(parts[3]).intersection(plan["models"].values()),
         "Podaj obie próby i jednego lub dwóch różnych kandydatów.")


def prepare(ledger, path):
    import sqlite3
    plan = read(path)
    check_plan(plan)
    with Path(ledger).open("xb"):
        pass
    db = sqlite3.connect(ledger)
    try:
        with db:
            db.execute("create table plan (data text not null)")
            db.execute("insert into plan values (?)", (json.dumps(plan),))
            db.execute("create table views (stage text, candidate text, primary key(stage, candidate))")
    finally:
        db.close()
    return {"minimum": REQUIRED, "max_harm": MAX_HARM, "effect_for_power": MIN_DELTA}


def score(rows, ids):
    need(type(rows) is list and len(rows) == len(ids), "Wymagana jest cała zaplanowana próba.")
    remaining = set(ids)
    for row in rows:
        keys(row, ("group", "consent", "human", "chat_ms", "form_ms", "chat_edits", "form_edits",
                   "form_ok", "candidate", *BASES))
        need(row["consent"] is True and row["human"] is True, "Brak potwierdzenia próby z ludźmi lub zgody.")
        need(type(row["group"]) is str and row["group"] in remaining, "Nieznana lub powtórzona grupa.")
        remaining.remove(row["group"])
        for k in ("chat_ms", "form_ms", "chat_edits", "form_edits", "form_ok"):
            v = row[k]
            need(type(v) is int and int(k.endswith("_ms")) <= v <= (1 if k == "form_ok" else 10**9),
                 "Nieprawidłowy pomiar formularza lub rozmowy.")
        for model in (*BASES, "candidate"):
            keys(row[model], ("ok", *ERRORS))
            need(all(type(v) is int and v in (0, 1) for v in row[model].values()), "Oczekiwano 0 lub 1.")
            need(not (row[model]["ok"] and row[model]["wrong"]), "Sukces i błędne rozwiązanie są sprzeczne.")
    n = len(rows)
    radius = math.sqrt(2 * LOG / n)
    result = {"conversations": n, "minimum": REQUIRED, "sufficient": n >= REQUIRED,
              "promotion": False, "comparisons": {}, "totals": {}, "form_ok": sum(r["form_ok"] for r in rows)}
    for k in ("ms", "edits"):
        result["median_chat_minus_form_" + k] = median(r["chat_"+k] - r["form_"+k] for r in rows)
    for model in (*BASES, "candidate"):
        result["totals"][model] = {k: sum(r[model][k] for r in rows) for k in ("ok", *ERRORS)}
    for base in BASES:
        delta = [r["candidate"]["ok"] - r[base]["ok"] for r in rows]
        low = sum(delta) / n - radius
        harm = {k: min(1., (result["totals"]["candidate"][k] - result["totals"][base][k]) / n + radius)
                for k in ERRORS}
        result["comparisons"][base] = {"fixed": delta.count(1), "broken": delta.count(-1),
                                       "lower_gain": max(-1., low), "upper_harm": harm}
        result["sufficient"] &= low > 0 and max(harm.values()) <= MAX_HARM
    return result


def evaluate(ledger, stage, path):
    import sqlite3
    data = read(path)
    keys(data, ("candidate", "models", "rows"))
    need(stage in ("comparison", "final"), "Nieznany etap.")
    db = sqlite3.connect(Path(ledger).resolve(strict=True).as_uri() + "?mode=rw", uri=True)
    try:
        with db:
            db.execute("begin immediate")
            record = db.execute("select data from plan").fetchone()
            need(record, "Brak planu.")
            plan = json.loads(record[0])
            check_plan(plan)
            views = db.execute("select stage,candidate from views").fetchall()
            need(not any(s == "final" for s, _ in views), "Test końcowy został już odczytany.")
            candidate = data["candidate"]
            need(data["models"] == plan["models"] and candidate in plan["candidates"], "Model poza planem.")
            if stage == "comparison":
                need(candidate == plan["candidates"][len(views)] if len(views) < len(plan["candidates"])
                     else False, "Wyczerpany limit lub inna kolejność.")
            else:
                need(("comparison", candidate) in views, "Najpierw porównaj tego kandydata.")
            report = score(data["rows"], plan[stage])
            db.execute("insert into views values (?, ?)", (stage, candidate))
            report.update(stage=stage, candidate=candidate, models=plan["models"], disclosures=len(views)+1)
    finally:
        db.close()
    return report


def register(commands):
    parser = commands.add_parser("study", help="Ocena rozmów według zarejestrowanego planu")
    parser.add_argument("stage", choices=("plan", "comparison", "final"))
    parser.add_argument("data", help="JSON z podziałem grup lub wynikami")
    parser.add_argument("--ledger", required=True, help="Lokalny rejestr odczytów SQLite")


def command(args):
    import sqlite3
    try:
        report = (prepare(args.ledger, args.data) if args.stage == "plan"
                  else evaluate(args.ledger, args.stage, args.data))
    except sqlite3.Error as exc:
        raise ValueError(f"Błąd rejestru badań. {exc}") from exc
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0
