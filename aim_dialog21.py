"""AIM 20.3. Parse a complete turn without reading facts or changing project data."""
from __future__ import annotations

from datetime import date, timedelta
import re
import unicodedata


# The JS implementation imports this vocabulary when building the offline page.
_VOCAB = {
    "months": "stycznia lutego marca kwietnia maja czerwca lipca sierpnia września października listopada grudnia".split(),
    "relative": {"dzisiaj": 0, "dziś": 0, "dzis": 0, "jutro": 1, "pojutrze": 2, "wczoraj": -1},
    "negative": "nie nigdy żaden żadna żadne żadnego żadnej żadną ani zamiast bez oprócz".split(),
    "person": "brata siostry mamy taty ojca matki żony męża córki syna dziecka kolegi koleżanki rodziców kogoś".split(),
    "joins": "i lub oraz albo a".split(),
    "prefixes": {"w filii": "filia", "w dniu": "@day", "z filii": "filia", "dla grupy": "grupa",
                 "w": None, "we": None, "dla": None, "na": None, "do": None, "o": None},
}


def _words(text):
    text = unicodedata.normalize("NFKC", text.replace("\ufeff", " ")).lower()
    return re.sub(r'[?!,.:;()„”"…]+', ' ', text).split()


def _day(text):
    if not isinstance(text, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text):
        raise ValueError("Wymagana data RRRR-MM-DD.")
    return date.fromisoformat(text)


class _YearRequired(ValueError):
    """Leap day without an explicit year, except on leap day itself."""


def _dates(tokens, today, active):
    """Return consumed token count and alternatives in user-visible order."""
    first = tokens[0]
    if first in _VOCAB["relative"]:
        delta = _VOCAB["relative"][first]
        bases = [today, active] if delta and active != today else [today]
        return 1, [(base + timedelta(days=delta)).isoformat() for base in bases]
    if re.fullmatch("[0-9]{4}-[0-9]{2}-[0-9]{2}", first):
        return 1, [_day(first).isoformat()]
    if (len(tokens) >= 2 and re.fullmatch("[0-9]{1,2}", first)
            and tokens[1] in _VOCAB["months"]):
        month = _VOCAB["months"].index(tokens[1]) + 1
        year = len(tokens) >= 3 and re.fullmatch("[0-9]{4}", tokens[2])
        if not year and (month, int(first)) == (2, 29) and (today.month, today.day) != (2, 29):
            raise _YearRequired()
        parsed = date(int(tokens[2]) if year else today.year, month, int(first))
        if not year and parsed < today:
            following = parsed.replace(year=today.year + 1)
            return 2, [parsed.isoformat(), following.isoformat()]
        return (3 if year else 2), [parsed.isoformat()]
    return 0, []


def _phrases(plan, lexicon, inputs):
    phrases = {}

    def add(phrase, key, value, candidate=False):
        words = tuple(_words(phrase))
        if words:
            matches = phrases.setdefault(words, {})
            # An approved form supersedes its own proposal, never a competing value.
            matches[key, value] = candidate and matches.get((key, value), True)

    for goal, spec in plan["goals"].items():
        add(spec["label"], "goal", goal)
        for phrase in lexicon.get("goals", {}).get(goal, []):
            add(phrase, "goal", goal)
    for phrase in lexicon.get("unknown_goals", []):
        add(phrase, "goal", None)
    for field in inputs:
        for value in plan["fields"][field]:
            add(value, field, value)
            for name in ("forms", "candidates"):
                for phrase in lexicon.get(name, {}).get(field, {}).get(value, []):
                    add(phrase, field, value, name == "candidates")
    return phrases


def _scan(words, phrases, inputs, today, active):
    """Consume the entire question. No substring search or fallback to a partial hit."""
    prefixes = [([], None)] + [(p.split(), k) for p, k in _VOCAB["prefixes"].items()]
    prefixes.extend(([key.lower()], key) for key in inputs)
    lengths = sorted({len(p) for p in phrases}, reverse=True)
    changes, suggestions, collisions, days = {}, {}, set(), []
    if len(words) > 1 and words[0] == "a":
        words = words[1:]
    while words:
        if (changes or days) and words[0] in _VOCAB["joins"]:
            words = words[1:]
            if not words:
                return None
        # A connective can precede one complete expression, never trail it.
        for prefix, required in prefixes:
            if words[:len(prefix)] != prefix or len(words) <= len(prefix) or "bez" in prefix:
                continue
            rest = words[len(prefix):]
            date_allowed = prefix in ([], ["w", "dniu"], ["na"])
            consumed, parsed = _dates(rest, today, active) if date_allowed else (0, [])
            if consumed:
                days.extend(day for day in parsed if day not in days)
                words = rest[consumed:]
                break
            phrase = next((tuple(rest[:n]) for n in lengths if n <= len(rest)
                           and tuple(rest[:n]) in phrases), None)
            if not phrase:
                continue
            matches = phrases[phrase]
            if required and any(key != required for key, _ in matches):
                continue
            # Only the complete expression actually consumed by the parser can
            # authorize "bez". A matching substring elsewhere is insufficient.
            if "bez" in phrase and (phrase[-1] == "bez" or any(
                    key == "goal" or maybe for (key, _), maybe in matches.items())):
                return None
            for (key, value), tentative in matches.items():
                changes.setdefault(key, set()).add(value)
                if tentative:
                    suggestions[key] = dict(field=key, value=value, form=" ".join(phrase))
                if len(matches) > 1:
                    collisions.add(key)
            words = rest[len(phrase):]
            break
        else:
            return None
    return changes, suggestions, collisions, days


def turn(plan, lexicon, state, text, today):
    """Take a single turn. READY only authorizes the caller to re-read the facts."""
    current = _day(today)
    day_explicit = state.get("day_explicit", "day" in state)
    active = _day(state["day"]) if day_explicit else current
    goals, schema = plan["goals"], plan["fields"]
    inputs = sorted({field for spec in goals.values() for field in spec["needs"]})
    goal = state.get("goal")
    previous = state.get("fields", {})
    fields = {k: previous[k] for k in inputs if previous.get(k) in schema[k]}
    pending = list(state.get("pending_days", []))
    explicit = set()

    def answer(decision, reason, missing=None, options=(), candidate=None):
        result = dict(goal=goal, fields=fields, day=active.isoformat(), day_explicit=day_explicit)
        if pending:
            result["pending_days"] = pending
        return dict(state=result, decision=decision, reason=reason, missing_field=missing,
                    options=list(options), inherited=sorted(set(fields) - explicit), candidate=candidate)

    def stop(reason):
        # A rejected request must never leave the old answer one short reply away.
        nonlocal goal, active, day_explicit
        goal, active, day_explicit = None, current, False
        fields.clear()
        pending.clear()
        return answer("RESET" if reason == "RESET" else "ASK", reason)

    def ready():
        if pending:
            return answer("CLARIFY", "AMBIGUOUS_DAY", "day", pending)
        if goal not in goals:
            return answer("CLARIFY", "MISSING_GOAL", "goal", goals)
        for key in goals[goal]["needs"]:
            if key not in fields:
                return answer("CLARIFY", "MISSING_FIELD", key, schema[key])
        return answer("READY", "READY")

    if not isinstance(text, str) or len(text) > 1024:
        return stop("INVALID_INPUT")
    text = text.replace("\ufeff", " ").strip()
    if text.startswith("/"):
        command = text.split()
        if command == ["/nowy"]:
            return stop("RESET")
        if len(command) == 2 and command[0] == "/cel" and command[1] in goals:
            goal = command[1]
        elif len(command) == 2 and command[0] == "/dzien":
            try:
                active = _day(command[1])
            except ValueError:
                return answer("ASK", "INVALID_DAY", "day")
            day_explicit = True
            pending.clear()
        elif len(command) == 2 and command[0] == "/usun" and command[1] in inputs:
            fields.pop(command[1], None)
        elif (len(command) == 3 and command[0] == "/pole" and command[1] in inputs
              and command[2] in schema[command[1]]):
            key, value = command[1:]
            if key in lexicon.get("volatile", []) and key in fields and fields[key] != value:
                return stop("PERSON_CHANGE")
            fields[key] = value
            explicit.add(key)
        else:
            return answer("ASK", "INVALID_COMMAND")
        return ready()

    words = _words(text)
    if not words or len(words) > 96:
        return stop("INVALID_INPUT")
    if any(w in _VOCAB["negative"] and w != "bez" for w in words):
        return stop("NEGATION")
    if any(w in _VOCAB["person"] for w in words) or "dla innej osoby" in " ".join(words):
        return stop("PERSON_CHANGE")
    for guard in lexicon.get("guards", []):
        pattern = _words(guard)
        if pattern and any(words[i:i + len(pattern)] == pattern for i in range(len(words))):
            return stop("GUARD")
    phrases = _phrases(plan, lexicon, inputs)
    try:
        scan = _scan(words, phrases, inputs, current, active)
    except _YearRequired:
        return stop("YEAR_REQUIRED")
    except (ValueError, OverflowError):
        return stop("INVALID_DAY")
    if scan is None:
        return stop("NEGATION" if "bez" in words else "UNKNOWN")
    changes, suggestions, collisions, days = scan
    for key in lexicon.get("volatile", []):
        if key in changes and key in fields and changes[key] != {fields[key]}:
            return stop("PERSON_CHANGE")

    if days:
        if len(days) == 1:
            active = _day(days[0])
            day_explicit = True
            pending.clear()
        else:
            pending = days
    conflicts = collisions | {k for k, values in changes.items() if len(values) > 1}
    for key, values in changes.items():
        if key == "goal":
            goal = None if key in conflicts else next(iter(values))
        elif key in conflicts or key in suggestions:
            fields.pop(key, None)
        else:
            fields[key] = next(iter(values))
            explicit.add(key)

    if "goal" in conflicts:
        return answer("CLARIFY", "MULTIPLE_GOALS", "goal", goals)
    if conflicts:
        key = sorted(conflicts)[0]
        return answer("CLARIFY", "AMBIGUOUS_FIELD", key, schema[key])
    if suggestions:
        key = sorted(suggestions)[0]
        return answer("CLARIFY", "CONFIRM_FORM", key, schema[key], suggestions[key])
    return ready()
