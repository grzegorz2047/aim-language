"""Read-only tools. The host owns transport, consent and the JSON boundary."""
from base64 import b64decode, b64encode
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from . import history as receipts
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unicodedata
from urllib.parse import urlencode

import numpy as np

from .actions import Action
from aim_lang.records.extensions import compile_pair
from .transport import fetch, validate_url
from aim_lang.records.schema import Schema
from aim_lang.frames.program import FrameProgram

VERSION = "aim.read/1"
LIMIT = 1024 * 1024
UTC = timezone.utc


def require(condition, message):
    if not condition:
        raise ValueError(message)


def raw_file(path, limit):
    path = Path(path)
    require(path.is_file(), f"Nie znaleziono pliku {path}.")
    with path.open("rb") as stream:
        raw = stream.read(limit+1)
    require(len(raw) <= limit, f"Plik przekracza limit {limit} B.")
    return raw.removeprefix(b"\xef\xbb\xbf")


def save_target(path):
    """Check the destination before asking for a single-use network consent."""
    target = Path(path)
    name = target.name
    require(name and len(name.encode()) <= 240 and str(target).isprintable()
            and not re.search(r'[<>:"|?*]', str(target)[len(target.drive):])
            and name == name.rstrip(" .")
            and not re.match(r"^(?:con|nul|prn|aux|com[0-9]|lpt[0-9])(?:\.|$)", name, re.I)
            and target.parent.is_dir() and not target.exists() and not target.is_symlink(),
            "Wskaż nowy plik zapisu w istniejącym katalogu, z prostą nazwą bez znaków specjalnych.")
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".aim-"):
        pass
    return target


def store_record(target, record):
    # Publish only a complete file. On Windows rename fails for an existing target.
    out = tempfile.NamedTemporaryFile(dir=target.parent, prefix=".aim-", delete=False,
                                      mode="w", encoding="utf8", newline="\n")
    temp = Path(out.name)
    try:
        with out:
            json.dump(record, out, separators=(",", ":"))
        if os.name == "nt":
            temp.rename(target)
        else:
            os.link(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def decode(raw, *, exact=False):
    def pairs(items):
        data = {}
        for k, v in items:
            require(k not in data, "Powtórzony klucz w JSON.")
            data[k] = v
        return data

    def integer(token):
        require(len(token) <= 128, "Liczba całkowita poza zakresem JSON.")
        return int(token)

    def finite(token):
        require(len(token) <= 128, "Liczba dziesiętna poza zakresem.")
        if exact:
            try:
                value = Decimal(token)
            except InvalidOperation:
                raise ValueError("Niepoprawna liczba dziesiętna.") from None
            require(value.is_finite() and abs(value.as_tuple().exponent) <= 128,
                    "Liczba dziesiętna poza zakresem.")
            return value
        value = float(token)
        require(math.isfinite(value), "Liczba poza zakresem JSON.")
        return value

    try:
        return json.loads(raw.decode("utf8"), object_pairs_hook=pairs, parse_int=integer,
                          parse_float=finite, parse_constant=finite)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError("Oczekiwano prawidłowego JSON w UTF-8.") from error


def fingerprint(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def keys(data, required, optional=()):
    require(isinstance(data, dict) and set(required) <= data.keys() <= set(required) | set(optional),
            "Sprawdź wymagane i nieznane pola konfiguracji lub zapisu.")


def printable(s, n=180):
    return isinstance(s, str) and 0 < len(s) <= n and s == s.strip() and s.isprintable()


def phrase(text):
    require(printable(text), "Podaj jedno z jawnych pytań narzędzia.")
    return unicodedata.normalize("NFC", text).casefold()


def query(data):
    require(isinstance(data, dict) and len(data) <= 32 and
            all(re.fullmatch(r"[a-zA-Z][a-zA-Z0-9._-]{0,62}", k) and printable(v, 300) for k,v in data.items()),
            "Parametry query muszą mieć jawne nazwy i wartości tekstowe.")
    return data


def pointer(path):
    require(isinstance(path, str) and re.fullmatch(r"(?:/[a-zA-Z0-9_.-]{1,96}){1,12}", path),
            "Podaj ścieżkę JSON, np. /hourly/rain.")


def select(body, path):
    for key in path.split("/")[1:]:
        if isinstance(body, list) and re.fullmatch(r"0|[1-9][0-9]{0,6}", key) and int(key) < len(body):
            body = body[int(key)]
        elif isinstance(body, dict) and key in body:
            body = body[key]
        else:
            raise ValueError(f"W odpowiedzi nie ma pola {path}.")
    return body


def program(folder, name):
    require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_-]+\.aim", name),
            "Podaj nazwę programu .aim obok ustawień.")
    path = folder / name
    require(path.resolve().parent == folder and not path.is_symlink(), "Program musi leżeć obok ustawień.")
    source = raw_file(path, 65536).decode("utf-8-sig")
    # Settings are not a loader for additional local files or model dependencies.
    from aim_lang.records.source import tokens
    # Deklaracje importu poprzedzają record. Starsze rekordy mogą mieć pole "import".
    words = (word for word, _ in tokens(source))
    require(next(words, None) == "record" and all(word not in ("model", "adapter") for word in words),
            "Użyj samodzielnego programu bez importów i bez deklaracji model ani adapter.")
    return Schema(source, folder)


def checks(spec):
    require(isinstance(spec, dict), "expect wymaga mapy ścieżek do wartości.")
    for path, target in spec.items():
        pointer(path)
        if isinstance(target, dict):
            keys(target, ("min", "max"))
            require(all(type(x) in (float, int) for x in target.values()) and target["min"] <= target["max"],
                    "Nieprawidłowy przedział kontrolny.")
        else:
            require(type(target) in (str,int,bool), "Nieprawidłowa wartość expect.")
    return spec


def values_for(spec, field, value, depth=0):
    shape = field["shape"]
    if depth < len(shape):
        require(isinstance(value, list) and len(value) == shape[depth],
                f"Sprawdź wymiary tablicy {field['name']}.")
        return [values_for(spec, field, x, depth+1) for x in value]
    if "scale" in spec:
        require(type(value) in (int, Decimal), "Oczekiwano liczby bez cudzysłowów.")
        numerator, denominator = value.as_integer_ratio()
        value, remainder = divmod(numerator * spec["scale"], denominator)
        require(not remainder, f"Pole {field['name']} utraciłoby precyzję. Zwiększ scale.")
    require(type(value) is int and spec["min"] <= value <= spec["max"],
            f"Pole {field['name']} wymaga liczby całkowitej {spec['min']}–{spec['max']}.")
    return value


def validate_hours(times, points, at, live):
    require(isinstance(times, list) and len(times) == points, "Niewłaściwa liczba godzin.")
    for s in times:
        require(isinstance(s, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:00", s),
                "Oczekiwano równych godzin UTC w formacie RRRR-MM-DDTgg:00.")
    try:
        hours = [datetime.fromisoformat(x).replace(tzinfo=UTC) for x in times]
    except (ValueError, OverflowError):
        raise ValueError("Niepoprawna data w API.") from None
    require(all(b-a == timedelta(hours=1) for a,b in zip(hours, hours[1:])), "Nieciągłe godziny UTC.")
    if live:
        require(hours[0] == at.replace(minute=0, second=0, microsecond=0),
                "Odpowiedź nie zaczyna się w bieżącej godzinie UTC. Sprawdź zegar i ponów odczyt.")
    return times


def validate_freshness(c):
    rule = c.get("freshness")
    limit = c.get("requests_per_minute", 30)
    require(type(limit) is int and 1 <= limit <= 60, "Limit wymaga 1–60 odczytów na minutę.")
    if c["version"] == 1:
        require("freshness" not in c and "requests_per_minute" not in c, "Dla świeżości użyj wersji 2.")
        return
    require(isinstance(rule,dict), "Wersja 2 wymaga warunku świeżości freshness.")
    if rule.get("format") == "timeline":
        keys(rule, ("format",))
        require("timeline" in c, "Brak wymaganej osi czasu.")
        return
    keys(rule, ("path", "format", "max_age_s", "offset_minutes"), ("match_clock", "max_future_s"))
    pointer(rule["path"])
    require(rule["format"] in ("iso", "date") and type(rule["max_age_s"]) is int and
            1 <= rule["max_age_s"] <= 31*86400, "Sprawdź format i ważność danych.")
    future = rule.get("max_future_s", 0)
    require(type(future) is int and 0 <= future <= 60, "max_future_s wymaga 0–60 pełnych sekund.")
    offset = rule["offset_minutes"]
    if offset == "source":
        require(rule["format"] == "iso" and "match_clock" not in rule,
                "Strefa source wymaga formatu iso bez match_clock.")
    else:
        require(type(offset) is int and -840 <= offset <= 840, "Sprawdź strefę czasu.")
    if "match_clock" in rule:
        require(rule["format"] == "iso", "Porównanie zegara wymaga formatu iso.")
        keys(rule["match_clock"], ("hour", "minute"))
        for path in rule["match_clock"].values():
            pointer(path)


def source_time(rule, body, at):
    value = select(body, rule["path"])
    pattern = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
    if rule["format"] == "iso":
        pattern += r"T[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.([0-9]{1,9}))?)?(?:Z|[+-][0-9]{2}:[0-5][0-9])?"
    match = re.fullmatch(pattern, value) if isinstance(value, str) else None
    require(match, "Niepoprawna data w API.")
    # Python 3.10 accepts only three or six fractional digits. Keep the rest
    # for the age check so a timestamp 1 ns past the limit still fails.
    extra_ns = 0
    if rule["format"] == "iso" and match[1]:
        fraction = match[1].ljust(9, "0")
        value = value[:match.start(1)] + fraction[:6] + value[match.end(1):]
        extra_ns = int(fraction[6:])
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, OverflowError):
        raise ValueError("Niepoprawna data w API.") from None
    offset = rule["offset_minutes"]
    if offset == "source":
        require(rule["format"] == "iso" and "match_clock" not in rule and
                stamp.tzinfo is not None and abs(stamp.utcoffset()) <= timedelta(hours=14),
                "Wymagana jawna strefa czasu źródła od −14:00 do +14:00 lub Z.")
    else:
        zone = timezone(timedelta(minutes=offset))
        require(stamp.tzinfo in (None, zone), "Niezgodna strefa czasu źródła.")
        stamp = stamp.replace(tzinfo=zone)
        for part,path in rule.get("match_clock",{}).items():
            actual = select(body, path)
            require(type(actual) is int and actual == getattr(stamp,part), "Godzina nie zgadza się z datą źródła.")
    try:
        stamp = stamp.astimezone(UTC)
    except OverflowError:
        raise ValueError("Niepoprawna data w API. Data poza zakresem UTC.") from None
    if at is not None:
        require(at.utcoffset() is not None, "Wymagany czas odczytu ze strefą.")
        age_ns = (at - stamp) // timedelta(microseconds=1) * 1000 - extra_ns
        require(age_ns >= -rule.get("max_future_s", 0) * 1_000_000_000,
                "Czas źródła jest w przyszłości. Sprawdź zegar urządzenia.")
        require(age_ns <= rule["max_age_s"] * 1_000_000_000, "Dane po terminie ważności.")
    return stamp.isoformat()


class Tool:
    def __init__(self, path):
        path = Path(path).resolve()
        c = self.config = decode(raw_file(path, 65536))
        keys(c, ("version","tool","method","endpoint","request","response","source","timeout",
                 "max_bytes","query","variants","fields","expect"), ("timeline","output","freshness","requests_per_minute"))
        require(type(c["version"]) is int and c["version"] in (1,2) and c["method"] == "GET",
                "Wymagany format 1 lub 2 oraz metoda GET.")
        validate_freshness(c)
        require(printable(c["source"]) and printable(c["tool"]), "Podaj źródło i nazwę narzędzia.")
        require(type(c["timeout"]) is int and 1 <= c["timeout"] <= 60 and
                type(c["max_bytes"]) is int and 1 <= c["max_bytes"] <= LIMIT, "Niepoprawne limity narzędzia.")
        validate_url(c["endpoint"])
        require("?" not in c["endpoint"], "Parametry umieść w query, poza adresem endpoint.")
        base = query(c["query"])
        self.router = Action(program(path.parent, c["request"]))
        spec = self.router.spec
        require(spec.get("effect") == "reads" and spec["name"] == c["tool"],
                "Oczekiwano pasującej deklaracji action … reads.")
        self.schema = program(path.parent, c["response"])
        require(not self.schema.action, "Odpowiedź nie może uruchomić kolejnego narzędzia.")
        pair = compile_pair(self.schema.source, path.parent)
        from aim_lang.frames.program import metadata
        if "aim.measures" in metadata(pair[0], ".safetensors"):
            raise ValueError("Mapowanie REST wymaga zwykłego rekordu bez skali i zakresu pola. "
                             "Przelicznik określa plik ustawień REST.")
        self.models = [FrameProgram(raw, ext) for raw,ext in zip(pair, (".safetensors", ".onnx"))]
        self.binding = fingerprint([c, self.router.revision, [m.digest for m in self.models]])
        require(isinstance(c["variants"], list) and 1 <= len(c["variants"]) <= 64,
                "Podaj 1–64 warianty parametrów.")
        self.variants, self.questions, self.expected = {}, {}, {}
        common = checks(c["expect"])
        for item in c["variants"]:
            keys(item, ("args","label","query","phrases"), ("expect",))
            args = item["args"]
            keys(args, spec["params"])
            require(printable(item["label"]) and isinstance(item["phrases"], list),
                    "Podaj etykietę oraz listę pytań.")
            for key, (lo, hi) in spec["params"].items():
                require(type(args[key]) is int and lo <= args[key] <= hi, "Wariant poza zakresem action.")
            key = fingerprint(args)
            require(key not in self.variants, "Powtórzony wariant.")
            trial = self.router.preview(args)
            require(trial["status"] == "PROPOSE" and trial["args"] == args, "Program nie proponuje tego wariantu.")
            local = checks(item.get("expect", {}))
            require(not (common.keys() & local.keys()), "Wariant nadpisuje wspólne expect.")
            self.expected[key] = {**common, **local}
            extra = query(item["query"])
            require(not (base.keys() & extra.keys()), "Wariant nadpisuje stały parametr.")
            params = urlencode(sorted({**base, **extra}.items()))
            url = c["endpoint"] + ("?" + params if params else "")
            validate_url(url)
            self.variants[key] = (item["label"], url)
            for s in item["phrases"]:
                normalized = phrase(s)
                require(normalized not in self.questions, "Niejednoznaczne pytanie w ustawieniach.")
                self.questions[normalized] = args
        output = c.get("output")
        if isinstance(output, list):
            require(output and all(printable(label) for label in output), "Podaj opisy bajtów.")
        else:
            require(output in (None, "utf8") and ("output" not in c or output), "Nieznany format wyniku.")
        keys(c["fields"], self.schema.fields)
        for f in self.schema.layout:
            entry = c["fields"][f["name"]]
            keys(entry, ("path","min","max"), ("scale",) if c["version"] == 2 else ())
            if "scale" in entry:
                require(type(entry["scale"]) is int and 1 <= entry["scale"] <= 10**9, "Scale wymaga liczby 1…10⁹.")
            pointer(entry["path"])
            require(type(entry["min"]) is int and type(entry["max"]) is int and
                    f["low"] <= entry["min"] <= entry["max"] <= f["high"], "Niezgodny zakres pola modelu.")
        if "timeline" in c:
            t = c["timeline"]
            keys(t, ("path", "points", "window_hours", "field", "utc_offset_path"))
            pointer(t["path"])
            pointer(t["utc_offset_path"])
            require(type(t["points"]) is int and type(t["window_hours"]) is int and
                    1 <= t["window_hours"] < t["points"]-1 <= 255 and
                    any(f["name"] == t["field"] and f["shape"] == [t["points"]] for f in self.schema.layout)
                    and c["expect"].get(t["utc_offset_path"]) == 0
                    and type(c["expect"][t["utc_offset_path"]]) is int,
                    "Oś czasu wymaga godzin UTC i tablic zgodnych z liczbą punktów.")

    def propose(self, *, values=None, ask=None):
        require((values is None) != (ask is None), "Podaj dokładnie jedno z --ask lub --values.")
        if ask is not None:
            values = self.questions.get(phrase(ask))
            if values is None:
                return dict(status="ASK", question="Wybierz jedno z pytań w ustawieniach narzędzia.")
        proposal = self.router.preview(values)
        if proposal["status"] != "PROPOSE":
            return proposal
        variant = self.variants.get(fingerprint(proposal["args"]))
        if variant is None:
            return dict(status="ASK", question="Brak jawnego wariantu w ustawieniach.")
        label, url = variant
        return dict(status="PROPOSE", tool=proposal["action"], args=proposal["args"], label=label,
                    method="GET", url=url, source=self.config["source"], binding=self.binding)

    def evaluate(self, raw, *, at, mode, args=None):
        c = self.config
        require(len(raw) <= c["max_bytes"], "Odpowiedź przekracza limit.")
        data = decode(raw, exact=c["version"] == 2)
        variant = fingerprint(c["variants"][0]["args"] if args is None else args)
        require(variant in self.expected, "Nieznany wariant.")
        for path, expected in self.expected[variant].items():
            actual = select(data, path)
            if isinstance(expected, dict):
                require(type(actual) in (int,float,Decimal) and Decimal(str(expected["min"])) <= Decimal(str(actual)) <= Decimal(str(expected["max"])),
                        f"Wartość poza oczekiwanym przedziałem {path}.")
            else:
                require(type(actual) is type(expected) and actual == expected,
                        f"Niezgodny format, jednostka lub wartość kontrolna {path}.")
        fields = {}
        for f in self.schema.layout:
            name = f["name"]
            entry = c["fields"][name]
            fields[name] = values_for(entry, f, select(data, entry["path"]))
        times = None
        if "timeline" in c:
            t = c["timeline"]
            times = validate_hours(select(data, t["path"]), t["points"], at, mode != "fixture")
        data_at = None
        if c["version"] == 2:
            fresh = c["freshness"]
            data_at = (times[0]+":00+00:00" if fresh["format"] == "timeline" else
                       source_time(fresh, data, None if mode == "fixture" else at))
        inputs = self.schema.encode(fields)
        batch = np.frombuffer(inputs, np.uint8)[None]
        first, second = [m.run(batch) for m in self.models]
        require(all(np.array_equal(a,b) for a,b in zip(first,second,strict=True)),
                "Modele ONNX i SafeTensors dały różne wyniki.")
        output, length, status = first
        require(not status[0] and length[0], "Program nie zwrócił odpowiedzi dla tych danych.")
        answer = output[0, :int(length[0])].tolist()
        result = dict(status="OK", mode=mode, read_at=at.isoformat() if mode != "fixture" else None,
                      response_sha256=sha256(raw).hexdigest(), fields=fields,
                      input_bytes=list(inputs), output_bytes=answer)
        if data_at is not None:
            result["data_at"] = data_at
        if c.get("output") == "utf8":
            text = bytes(answer).decode("utf8")
            require(text.isprintable(), "Wynik musi być drukowalnym tekstem UTF-8.")
            result["output_text"] = text
        elif "output" in c:
            require(len(c["output"]) == len(answer), "Liczba opisów i bajtów wyniku musi się zgadzać.")
            result["output_text"] = " · ".join(f"{label} = {n}" for label,n in zip(c["output"], answer))
        if times:
            k = answer[0]
            stop = k + t["window_hours"]
            require(1 <= k and stop < len(times), "Model zwrócił przedział poza osią czasu.")
            result.update(times_utc=times, start_utc=times[k], end_utc=times[stop])
        return result

    def execute(self, *, ask=None, values=None, confirm=None, fixture=None, replay=None, save=None, history=None):
        """One proposal, at most one read. No saved consent and no tool calls from JSON."""
        require(sum(x is not None for x in (confirm, fixture, replay)) <= 1, "Wybierz jeden tryb odczytu.")
        require((save is None and history is None) or confirm is not None, "Zapis wymaga --live.")
        ticket = None
        plan = self.propose(ask=ask, values=values)
        if plan["status"] != "PROPOSE":
            return plan
        if fixture is not None:
            raw = raw_file(fixture, self.config["max_bytes"])
            at, mode = None, "fixture"
        elif replay is not None:
            record = decode(raw_file(replay, LIMIT*2))
            keys(record, ("format","request","read_at","body","result"))
            require(record["format"] == VERSION and record["request"] == fingerprint(plan),
                    "Zmieniony model, ustawienia lub wariant. Nie można odtworzyć.")
            require(isinstance(record["body"], str) and isinstance(record["read_at"], str), "Błędny zapis odczytu.")
            at = datetime.fromisoformat(record["read_at"])
            require(at.tzinfo == UTC, "Zapis wymaga strefy UTC.")
            raw, mode = b64decode(record["body"], validate=True), "replay"
        elif confirm is not None:
            if save is not None:
                target = save_target(save)
            if confirm(deepcopy(plan)) is not True:
                return dict(plan, status="CANCELLED")
            receipts.reserve(plan["url"], self.config.get("requests_per_minute", 30))
            if history is not None:
                ticket = receipts.start(history, plan)
            raw = fetch(plan["url"], timeout=self.config["timeout"], max_bytes=self.config["max_bytes"])
            at, mode = datetime.now(UTC), "live"
        else:
            return plan
        result = self.evaluate(raw, at=at, mode=mode, args=plan["args"])
        digest = fingerprint({k:v for k,v in result.items() if k != "mode"})
        if replay is not None:
            require(record["result"] == digest, "Odpowiedź lub wynik różnią się od zapisu.")
        if save is not None:
            record = dict(format=VERSION, request=fingerprint(plan), read_at=at.isoformat(),
                          body=b64encode(raw).decode(), result=digest)
            try:
                store_record(target, record)
            except OSError:
                result["save_error"] = "Nie udało się zapisać odczytu. Wynik obliczenia pozostaje dostępny."
        if ticket:
            try:
                receipts.finish(ticket, result)
                result["receipt_id"] = ticket[1]["id"]
            except OSError:
                result["save_error"] = "Nie udało się dokończyć historii odczytu."
        return {**plan, **result}


def register(commands):
    p = commands.add_parser("tool", help="Zaproponuj odczyt REST i przetwórz JSON w modelu AIM")
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--settings", type=Path, help="Lokalny plik JSON narzędzia")
    sources.add_argument("--catalog", type=Path, help="Lokalny katalog dozwolonych narzędzi")
    p.add_argument("--project", type=Path, help="Projekt nauki dla osobistych zwrotów z katalogu")
    p.add_argument("--history", type=Path, help="Zapisuj potwierdzenia odczytów w tym katalogu")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check-config", action="store_true", help="Sprawdź programy i ustawienia offline")
    g.add_argument("--ask", help="Jedno z pytań wpisanych w ustawieniach")
    g.add_argument("--values", help="Pola pierwszego programu jako JSON lub @plik.json")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--live", action="store_true", help="Pokaż żądanie i poproś o zgodę przed połączeniem")
    g.add_argument("--fixture", type=Path, help="Lokalny przykład odpowiedzi, bez sieci")
    g.add_argument("--replay", type=Path, help="Odtwórz poprzedni odczyt bez połączenia")
    p.add_argument("--save", type=Path, help="Zapisz pełną odpowiedź i dane do odtworzenia")
    p.add_argument("--json", action="store_true")


def command(args):
    import sys
    def summary(plan):
        ev = plan.get("routing", {})
        topic = f"{plan['tool']} · {plan['label']}"
        if ev.get("lesson"):
            note = f"Lekcja {ev['lesson']} · „{ev['lesson_evidence']['quote']}” → {ev['value']}"
            if ev["method"] == "override":
                note += f", tym razem {ev['selected']}"
            topic = note + "\n" + topic
        return f"{topic} · GET {plan['url']}"

    def approve(plan):
        if args.history:
            print(f"Potwierdzenie odczytu w {args.history}", file=sys.stderr)
        print(summary(plan), file=sys.stderr)
        if args.save:
            print(f"Zapis całej odpowiedzi lokalnie w {args.save}", file=sys.stderr)
        print("Wysłać to jedno zapytanie? Wpisz tak > ", file=sys.stderr, end="", flush=True)
        try:
            return sys.stdin.readline(32).strip().lower() == "tak"
        except KeyboardInterrupt:
            return False

    values = None
    if args.values is not None:
        values = decode(raw_file(args.values[1:], 65536) if args.values.startswith("@") else args.values.encode())
    require(not args.project or args.catalog and args.ask, "Projekt wymaga --catalog i --ask.")
    if args.catalog:
        from aim_lang.learn.route import Catalog
        catalog = Catalog(args.catalog)
        tools = list(catalog.tools.values())
    else:
        tools = [Tool(args.settings)]
    if args.check_config:
        require(not any((args.fixture,args.replay,args.live,args.save,args.history)), "Kontrola jest wyłącznie lokalna.")
        report = [dict(tool=t.config["tool"], version=t.config["version"], binding=t.binding,
                       variants=len(t.variants), requests_per_minute=t.config.get("requests_per_minute",30),
                       freshness=t.config.get("freshness"), warnings=[] if t.config["version"] == 2 else
                       ["Wersja 1 bez jawnej reguły freshness. Przejdź do wersji 2."]) for t in tools]
        print(json.dumps(dict(status="OK",tools=report), ensure_ascii=False, indent=None if args.json else 2))
        return 0
    opts = dict(fixture=args.fixture,replay=args.replay,confirm=approve if args.live else None,
                save=args.save,history=args.history)
    if args.catalog:
        require(args.ask is not None, "Katalog wymaga --ask.")
        result = catalog.execute(text=args.ask, project=args.project, **opts)
    else:
        require(args.values is None or isinstance(values,dict), "Podaj obiekt JSON.")
        result = tools[0].execute(values=values, ask=args.ask, **opts)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    elif result["status"] == "PROPOSE":
        print(summary(result)+"\nPodgląd bez sieci. Dodaj --live, aby potwierdzić.")
    elif result["status"] == "OK":
        mode = {"fixture":"Przykład offline", "live":"Pobrano", "replay":"Zapis historyczny"}[result["mode"]]
        print(mode, result["label"], result["read_at"] or "", "·", result["source"])
        if "data_at" in result:
            print("Czas danych UTC", result["data_at"])
        if "start_utc" in result:
            print(f"Wybrano {result['start_utc']} – {result['end_utc']} UTC")
        if "output_text" in result:
            print(result["output_text"])
        else:
            print("Wejście AIM", result["input_bytes"], "→ wynik", result["output_bytes"])
    else:
        print(result.get("question", result.get("reason", "Anulowano odczyt.")))
    if "save_error" in result:
        if not args.json:
            print(result["save_error"], file=sys.stderr)
        return 1
    return 0 if result["status"] in ("OK","PROPOSE") else 2
