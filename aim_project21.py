"""AIM assistant projects. Keep dialog state separate from answers and personal lessons."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import re

import aim_dialog21 as dialog
import aim_facts21 as facts
from aim_assistant20 import check, encode, digest, read, decode, atomic, locked


def current_day():
    return datetime.now(ZoneInfo("Europe/Warsaw")).date().isoformat()


def is_assistant(path):
    if not path or path.suffix.lower() != ".aim" or not path.is_file():
        return False
    with path.open(encoding="utf-8-sig") as file:
        return assistant_declaration(file)


def assistant_declaration(lines):
    """Rozpoznaj deklarację w pierwszym wierszu kodu, po komentarzach."""
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#"):
            return re.match(r"assistant\b", line) is not None
    return False


def public(path):
    path = Path(path)
    plan = facts.load(path)
    lex = path.with_name("lexicon.json")
    data = decode(read(lex)) if lex.exists() or lex.is_symlink() else {}
    inputs = {k for g in plan["goals"].values() for k in g["needs"]}
    check(isinstance(data, dict) and data.keys() <=
          {"forms", "goals", "guards", "volatile", "candidates", "unknown_goals",
           "labels", "examples", "description"}, "Błąd lexicon.json.")

    def phrases(items):
        check(isinstance(items, list) and all(isinstance(t, str) and t.strip()
              and t.isprintable() and len(t) <= 256 for t in items), "Oczekiwano listy zwrotów.")

    labels = data.get("labels", {})
    check(isinstance(labels, dict) and labels.keys() <= inputs, "Nieznane pole w labels.")
    for key, spec in labels.items():
        check(isinstance(spec, dict) and spec.keys() <= {"question", "values"}
              and isinstance(spec.get("values", {}), dict)
              and spec.get("values", {}).keys() <= set(plan["fields"][key]), f"Błędne etykiety {key}.")
        phrases([spec.get("question", key), *spec.get("values", {}).values()])
    phrases([data.get("description", plan["name"])])
    for key in ("guards", "volatile", "unknown_goals", "examples"):
        phrases(data.get(key, []))
    check(set(data.get("volatile", [])) <= inputs, "Nieznane pole volatile.")
    for key in ("forms", "candidates", "goals"):
        group = data.get(key, {})
        check(isinstance(group, dict), f"Błąd słownika {key}.")
        for name, items in group.items():
            if key == "goals":
                check(name in plan["goals"], f"Nieznany cel {name}.")
                phrases(items)
            else:
                check(name in inputs and isinstance(items, dict)
                      and items.keys() <= set(plan["fields"][name]), f"Błędne wartości pola {name}.")
                for values in items.values():
                    phrases(values)
    return plan, data


def contract(plan, lexicon):
    return digest(encode([plan, lexicon]))


def warnings(plan, lex):
    """Report unreachable author phrases without running facts or persisting state."""
    for kind in ("goals", "forms", "candidates"):
        for field, group in lex.get(kind, {}).items():
            for value, items in ({field: group} if kind == "goals" else group).items():
                for text in items:
                    row = dialog.turn(plan, lex, {}, text, "2027-01-11")
                    state = row["state"]
                    actual = (state["goal"] if kind == "goals" else
                              (row.get("candidate") or {}).get("value") if kind == "candidates" else
                              state["fields"].get(field))
                    if actual != value:
                        yield f"{kind}.{field} • „{text}” nie wybiera {value} ({row['reason']})."


def _memory(path, plan, lex):
    file = path.with_suffix(".lessons.json")
    signature = contract(plan, lex)
    state = dict(version=1, contract=signature, revision=0, lessons=[])
    if file.exists() or file.is_symlink():
        obj = decode(read(file))
        check(isinstance(obj, dict) and obj.keys() == state.keys() and obj["version"] == 1
              and obj["contract"] == signature and type(obj["revision"]) is int
              and isinstance(obj["lessons"], list) and len(obj["lessons"]) <= 100,
              "Zmieniono projekt lub uszkodzono lekcje. Zweryfikuj prywatny plik .lessons.json.")
        state = obj
    return file, state


def _normal(text):
    return " ".join(dialog._words(text))


def _apply(plan, base, lessons):
    from copy import deepcopy
    lex = deepcopy(base)
    inputs = {k for g in plan["goals"].values() for k in g["needs"]}
    reserved = {w for name in ("person", "negative", "months", "relative")
                for w in dialog._VOCAB[name]}
    single = {w for p in dialog._VOCAB["prefixes"] for w in p.split()} | set(dialog._VOCAB["joins"])
    single.update(s.lower() for s in (*plan["fields"], *plan["goals"]))
    forbidden = [_normal(p) for k in ("guards", "unknown_goals") for p in base.get(k, [])]
    seen = set()
    for item in lessons:
        check(isinstance(item, dict) and set(item) == {"kind", "text", "field", "value"}
              and all(isinstance(v, str) for v in item.values()), "Niepoprawna lekcja.")
        kind, text, key, value = (item[k] for k in ("kind", "text", "field", "value"))
        word = _normal(text)
        check(text.isprintable() and 0 < len(text) <= 128 and word and not text.startswith("/")
              and word not in single and not reserved.intersection(word.split())
              and not any(" " + phrase + " " in " " + word + " " for phrase in forbidden)
              and not any(c.isdigit() for c in text),
              "Lekcja zawiera zastrzeżone słowo, pole, polecenie lub datę.")
        check((kind, key, word, value) not in seen, "Taka lekcja już istnieje.")
        seen.add((kind, key, word, value))
        phrases = dialog._phrases(plan, lex, inputs)
        if kind == "form":
            check(key in inputs and value in plan["fields"][key] and word.isalpha()
                  and all(word != _normal(v) for f in inputs for v in plan["fields"][f])
                  and all(word != _normal(alias) for names in base.get("forms", {}).values()
                          for group in names.values() for alias in group)
                  and all(k == key for k, _ in phrases.get((word,), {})),
                  "Podaj jedną odmianę dla istniejącego pola. Nie zmieniaj nazw kontrolnych.")
            forms = lex.setdefault("forms", {}).setdefault(key, {}).setdefault(value, [])
            check(not any(_normal(v) == word for v in forms), "Forma jest już znana.")
            forms.append(text)
        else:
            check(kind in ("goal", "guard") and not key and
                  ((kind == "goal" and value in plan["goals"]) or (kind == "guard" and not value)),
                  "Nieznany cel lub typ korekty.")
            check(not any(" " + " ".join(p) + " " in " " + word + " "
                          and (tuple(word.split()) == p or kind == "goal" and
                               any(k != "goal" or v != value for k, v in pairs))
                          for p, pairs in phrases.items()),
                  "Ta fraza zawiera już znany cel lub wartość. Oddziel cel od danych.")
            if kind == "guard":
                lex.setdefault("guards", []).append(text)
                forbidden.append(word)
            else:
                lex.setdefault("goals", {}).setdefault(value, []).append(text)
    return lex


def lesson(path, kind, text="", field="", value="", confirm=None):
    """Preview a single correction. Revision changes on deletion, even after undo."""
    from contextlib import nullcontext
    path = Path(path)
    with locked(path.parent) if confirm is not None else nullcontext():
        plan, lex = public(path)
        file, old = _memory(path, plan, lex)
        rows = old["lessons"].copy()
        _apply(plan, lex, rows)
        if kind == "history":
            return old
        if kind == "undo":
            check(rows, "Brak lekcji do cofnięcia.")
            changed = [rows.pop()]
        elif kind == "forget":
            changed = [r for r in rows if _normal(r["text"]) == _normal(text)
                       and (not field or r["field"] == field)]
            check(changed, "Nie znaleziono takiej lekcji.")
            rows = [r for r in rows if r not in changed]
        else:
            changed = [dict(kind=kind, text=text.strip(), field=field, value=value)]
            rows.extend(changed)
        check(len(rows) <= 100, "Limit 100 prywatnych lekcji.")
        learned = _apply(plan, lex, rows)
        proposed = dict(old, revision=old["revision"] + 1, lessons=rows)
        result = dict(action=kind, changes=changed, count=len(rows), saved=False,
                      token=digest(encode([old, proposed, kind, str(path.absolute())]))[:20])
        if kind == "form":
            sample = dialog.turn(plan, learned, {}, text, current_day())
            result["ambiguous"] = sample["reason"] == "AMBIGUOUS_FIELD"
            check(result["ambiguous"] or sample["state"]["fields"].get(field) == value,
                  "Forma nie wskazuje wybranej wartości.")
        if confirm is not None:
            check(confirm == result["token"] and public(path) == (plan, lex),
                  "Nieaktualne potwierdzenie. Sprawdź podgląd ponownie.")
            atomic(file, encode(proposed))
            result["saved"] = True
        return result


def trace(result):
    fields = result["state"]["fields"]
    return {**result["state"], **{k: result.get(k) for k in
            ("decision", "reason", "missing_field", "options", "candidate", "inherited", "value")},
            "explicit": sorted(set(fields) - set(result["inherited"])),
            "claims": [e["claim_id"] for s in result["steps"] for e in s["evidence"]],
            "evidence": [[s["goal"], e["source_id"], e["source_sha256"], e["claim_id"], e["quote"]]
                         for s in result["steps"] for e in s["evidence"]]}


def step(path, state, text, today=None, *, personal=True, shadow=False):
    path = Path(path)
    today = today or current_day()
    plan, lex = public(path)
    signature = contract(plan, lex)
    if personal:
        _, memory = _memory(path, plan, lex)
        lex = _apply(plan, lex, memory["lessons"])
        group = state.get("fields", {}).get(plan["scope"])
        if group and (path.parent / ".aim-migrated.json").exists():
            legacy = facts.private_lexicon(path, group)
            lex.setdefault("guards", []).extend(legacy.get("guards", []))
            for goal, phrases in legacy.get("goals", {}).items():
                if _normal(text) in map(_normal, phrases):
                    lex.setdefault("goals", {}).setdefault(goal, []).append(text)
    out = dialog.turn(plan, lex, state, text, today)
    ctx = out["state"]
    out.update(steps=[], value=None, contract=signature)
    if out["decision"] == "READY":
        out.update(facts.resolve(path, ctx["goal"], ctx["fields"], day=ctx["day"], today=today))
        if signature != contract(*public(path)):
            out.update(decision="ASK", reason="SOURCE_CHANGED", value=None, steps=[], unit=None)
    elif shadow and out["reason"] == "UNKNOWN":
        from aim_semantic20 import SemanticStudent
        examples = [dict(text=t, intent=g) for g, items in lex.get("goals", {}).items() for t in items]
        examples.extend(dict(text=t, intent=None) for t in lex.get("guards", []))
        if examples:
            model = SemanticStudent(examples)
            out.update(suggestion=model.predict(text), student_sha256=model.fingerprint)
    return out


def scenarios(path, cases, match=None):
    spec = decode(read(Path(cases), 4 * 2**20))
    check(isinstance(spec, dict) and set(spec) == {"today", "conversations"}
          and isinstance(spec["conversations"], list), "Wymagane today i conversations.")
    dialog._day(spec["today"])
    errors, names, count, turns = [], set(), 0, 0
    for case in spec["conversations"]:
        check(isinstance(case, dict) and set(case) == {"name", "turns"}
              and isinstance(case["name"], str) and case["name"].strip() and case["name"] not in names
              and isinstance(case["turns"], list) and case["turns"], "Pusta, powtórzona lub błędna rozmowa.")
        name = case["name"]
        names.add(name)
        if match and match.casefold() not in name.casefold():
            continue
        count += 1
        state = {}
        for n, item in enumerate(case["turns"], 1):
            check(isinstance(item, dict) and set(item) == {"say", "expect"} and isinstance(item["say"], str)
                  and isinstance(item["expect"], dict) and "decision" in item["expect"],
                  f"{name}, tura {n}. Wymagane say oraz expect z decision.")
            result = step(path, state, item["say"], spec["today"], personal=False)
            state = result["state"]
            actual = trace(result)
            turns += 1
            if any(k not in actual or encode(v) != encode(actual[k]) for k, v in item["expect"].items()):
                errors.append(dict(name=name, turn=n, say=item["say"], expected=item["expect"], actual=actual))
                break
    check(count, "Nie znaleziono rozmów.")
    return dict(ok=not errors, total=count, passed=count-len(errors), failed=len(errors),
                turns=turns, errors=errors)
