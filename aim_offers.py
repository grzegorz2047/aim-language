"""Lokalny formularz i kontrolowana rozmowa o dwóch ofertach. Kwoty w groszach."""
import json
from pathlib import Path
import re
import struct

import numpy as np

from aim_evidence import Document
from aim_resolve import BACKENDS, Resolver, _unique

SOURCE = """record Offers { current: u16le, proposed: u16le, months: u8, activation: u16le, router: u16le? in 0..16384, monthly: u8? in 0..2 }
decide b: Offers {
    propose x from 0..2
    require b.months > 0
    check x < 2
    minimize (1 - bit(x,0)) * b.current * b.months +
         bit(x,0) * (b.proposed * b.months + b.activation +
                     b.router * (1 - bit(b.monthly,0) + bit(b.monthly,0) * b.months))
    else infeasible
}
"""

LIMITS = {"current": (0, 65535), "proposed": (0, 65535), "months": (1, 255),
          "activation": (0, 65535), "router": (0, 16383), "monthly": (0, 1)}
QUESTIONS = {
    "current": "Ile płacisz miesięcznie w obecnej ofercie?",
    "proposed": "Ile miesięcznie kosztuje nowa oferta?",
    "months": "Ile miesięcy porównujemy?",
    "activation": "Ile wynosi jednorazowa opłata za aktywację?",
    "router": "Ile kosztuje router?",
    "monthly": "Czy router jest płatny miesięcznie, czy jednorazowo?",
}
MONEY = r"[0-9]{1,5}(?:[.,][0-9]{1,2})?\s*(?:zł|pln|gr)\b"
PERIOD = r"miesięcznie|co\s+miesiąc|jednorazowo"
CLAUSES = tuple(re.compile(pattern, re.I) for pattern in (
    rf"(?:dzisiaj\s+|obecnie\s+|teraz\s+)?(?:płacę|obecna(?: oferta)?(?: kosztuje)?)"
    rf"[\s:=]+(?P<current>{MONEY})(?:\s+miesięcznie)?",
    rf"(?:w nowej(?: ofercie)?(?: jest| płacę)?|nowa(?: oferta)?(?: kosztuje)?)"
    rf"[\s:=]+(?P<proposed>{MONEY})(?:\s+miesięcznie)?",
    r"(?:(?:przez|okres|na)[\s:=]+)?(?P<months>[0-9]{1,3})\s*(?:miesięcy|miesiące|miesiąc|mies)\b",
    rf"(?:aktywacja|opłata aktywacyjna)[\s:=]+(?P<activation>{MONEY})",
    rf"(?P<activation>{MONEY})\s+(?:aktywacji|za aktywację)\b",
    rf"(?:za )?router(?: kosztuje| za)?[\s:=]+(?P<router>{MONEY})(?:\s+(?P<monthly>{PERIOD}))?",
    rf"(?P<router>{MONEY})\s+za router(?:\s+(?P<monthly>{PERIOD}))?",
    rf"router(?: płatny)?[\s:=]+(?P<monthly>{PERIOD})",
    r"(?P<free>bez opłaty za router|router bezpłatny)",
    r"(?P<waived>bez opłaty aktywacyjnej|bez aktywacji)",
    r"(?P<unknown>nie wiem,?\s+ile za router|nie znam ceny routera)",
))
SEPARATOR = re.compile(r"(?:\s*[,.;]\s*(?:(?:a|i|oraz)\s+)?|\s+(?:i|a|oraz)\s+|\s+(?=przez\b)|\s*\n\s*)", re.I)


def _money(raw):
    text = re.sub(r"\s+", "", raw.lower()).replace(",", ".")
    if text.endswith("gr"):
        if "." in text:
            raise ValueError("Grosze muszą być liczbą całkowitą.")
        return int(text[:-2])
    whole, _, fraction = re.sub(r"(zł|pln)$", "", text).partition(".")
    return int(whole)*100 + int(fraction.ljust(2, "0"))


def _validate(name, value):
    if name not in LIMITS:
        raise ValueError(f"Nieznane pole {name!r}.")
    lo, hi = LIMITS[name]
    if value is not None and (type(value) is not int or not lo <= value <= hi):
        raise ValueError(f"Pole {name} wymaga liczby całkowitej {lo}…{hi}.")


class Conflict(ValueError):
    pass


def _parse(document):
    """Każdy znak wypowiedzi musi należeć do rozpoznanej konstrukcji."""
    text = document.text
    prefix = re.match(r"\s*(?:(poprawka|korekta)\s*[,:]?\s*)?", text, re.I)
    pos = prefix.end()
    result = {}
    while pos < len(text):
        for clause in CLAUSES:
            match = clause.match(text, pos)
            if match:
                break
        if not match:
            raise ValueError("Nie rozumiem tej wypowiedzi. Użyj formularza lub podaj pojedyncze pole z jednostką.")
        for group, raw in match.groupdict().items():
            if raw is None:
                continue
            field = {"free": "router", "waived": "activation", "unknown": "router"}.get(group, group)
            if group in ("free", "waived"):
                value = 0
            elif group == "unknown":
                value = None
            elif group == "monthly":
                value = int(raw.lower() != "jednorazowo")
            elif group == "months":
                value = int(raw)
            else:
                value = _money(raw)
            _validate(field, value)
            if field in result:
                if result[field][0] != value:
                    raise Conflict(field)
                raise ValueError(f"Powtórzone pole {field}. Podaj jedną wartość.")
            result[field] = value, document.capture(field, *match.span(group))
        pos = match.end()
        if not text[pos:].strip(" \r\n\t."):
            break
        separator = SEPARATOR.match(text, pos)
        if not separator or separator.end() == len(text):
            raise ValueError("Nie rozpoznano fragmentu wypowiedzi. Sprawdź wartości i jednostki.")
        pos = separator.end()
    if not result:
        raise ValueError("Wpisz wartości ofert.")
    return result, bool(prefix[1])


def _labels(doc):
    facts = {}
    for field in LIMITS:
        if not re.search(r"(?:^|[\n\r\f])[ \t\ufeff]*" + field + r"\s*[:=]", doc.text):
            continue
        evidence = doc.label(field)
        if not re.fullmatch(r"[0-9]{1,5}", evidence.quote):
            raise ValueError(f"Pole {field} wymaga liczby całkowitej.")
        value = int(evidence.quote)
        _validate(field, value)
        evidence.verify(doc, field=field, value=evidence.quote)
        facts[field] = value, evidence
    if not facts:
        raise ValueError("Brak pól liczbowych w formacie nazwa: wartość.")
    return facts


def verify_fact(proof, text, *, field, value, origin, document):
    """Odtwórz rolę, przeliczenie na grosze i zakres. Pochodzenie podaje aplikacja."""
    doc = Document(document, text, origin=origin)
    if proof.get("format") == "span" and origin == "user":
        facts, _ = _parse(doc)
    else:
        facts = _labels(doc)
    _validate(field, value)
    if field not in facts or facts[field][0] != value or facts[field][1].export() != proof:
        raise ValueError("Pole, wartość lub źródło uległy zmianie.")
    return True


def _price(cents):
    return f"{cents // 100},{cents % 100:02d} zł" if cents % 100 else f"{cents // 100} zł"


def _winner(part):
    return "remis" if part["choices"] == [0, 1] else ("obecna" if part["choice"] == 0 else "nowa")


def _summary(report, monthly=None):
    if report["status"] == "SURE":
        selection = _winner(report)
        return "Obie oferty są równorzędne." if selection == "remis" else f"Optymalny wybór to {selection} oferta."
    if report["status"] == "ASK":
        return QUESTIONS[report["field"]]
    if report["status"] == "SPLIT":
        first, second = report["intervals"]
        if report["field"] == "monthly":
            return f"Router jednorazowy — {_winner(first)}. Router miesięczny — {_winner(second)}."
        unit = {0: " jednorazowo", 1: " miesięcznie"}.get(monthly, "")
        return (f"Do {_price(first['high'])}{unit} za router — {_winner(first)} oferta, "
                f"od {_price(second['low'])} — {_winner(second)} oferta.")
    return "Brak rozwiązania."


class Offers:
    """Jedna lokalna sesja. Żadne dane użytkownika nie są zapisywane do plików."""

    def __init__(self, backend="both"):
        self.engine = Resolver(SOURCE, backend=backend)
        # Zawężenie check do jednej oferty ujawnia również koszt przegrywającej.
        self.costs = [Resolver(SOURCE.replace("check x < 2", f"check x == {i}"), backend=backend)
                      for i in range(2)]
        self.clear()

    def clear(self):
        self._facts = {}
        self._pending = None
        self._number = 0

    def _document(self, text, origin, name=None):
        if not isinstance(text, str) or not text.strip() or len(text.encode()) > 65536:
            raise ValueError("Tekst musi mieć od 1 do 65 536 bajtów UTF-8.")
        self._number += 1
        return Document(name if name is not None else f"{origin}-{self._number}", text, origin=origin)

    def _base(self, status, message):
        return dict(status=status, message=message, report=None, why=None, alternatives=[],
                    values={k: v for k, (v, _) in self._facts.items()},
                    evidence={k: e.export() for k, (_, e) in self._facts.items()})

    def form(self, values):
        """Zastąp formularz. Zera są danymi, null oznacza brak."""
        if not isinstance(values, dict):
            raise ValueError("Formularz wymaga obiektu JSON.")
        for k, value in values.items():
            _validate(k, value)
        text = "\n".join(f"{k}: {v}" for k, v in values.items() if v is not None)
        facts = _labels(self._document(text, "user")) if text else {}
        self._pending = None
        self._facts = facts
        return self._answer()

    def document(self, text, *, name=None):
        """Wklejone dane zewnętrzne zawsze czekają na osobne potwierdzenie."""
        self._pending = None
        try:
            self._pending = _labels(self._document(text, "external", name))
        except ValueError as exc:
            return self._base("REFUSE", str(exc))
        return dict(self._base("REVIEW", "Sprawdź wartości w groszach i potwierdź import."),
                    pending={k: v for k, (v, _) in self._pending.items()},
                    pending_evidence={k: e.export() for k, (_, e) in self._pending.items()})

    def _update(self, facts, correction):
        conflicts = [k for k, (value, _) in facts.items() if k in self._facts
                     and self._facts[k][0] not in (None, value) and value is not None]
        if conflicts and not correction:
            return dict(self._base("CONFLICT", f"Sprzeczne pola {', '.join(conflicts)}. "
                                  "Jeżeli chcesz zmienić dane, zacznij zdanie od „Poprawka”."), conflicts=conflicts)
        self._facts.update(facts)
        return self._answer()

    def ask(self, text, *, origin="user"):
        if origin == "external":
            return self.document(text)
        if origin != "user":
            raise ValueError("Nieznane pochodzenie wypowiedzi.")
        try:
            doc = self._document(text, origin)
            cmd = text.strip().lower().rstrip(".!")
            if cmd in ("wyczyść", "reset"):
                self.clear()
                return self._base("CLEARED", "Wyczyszczono tę rozmowę.")
            if cmd in ("potwierdzam", "potwierdź"):
                if not self._pending:
                    return self._base("REFUSE", "Brak danych do potwierdzenia.")
                facts, self._pending = self._pending, None
                return self._update(facts, False)
            if cmd in ("nie wiem", "nie wiem, zostaw oba warianty", "zostaw oba warianty", "warianty"):
                return self._answer(skip=True)
            if cmd.rstrip("?") in ("dlaczego", "why", "pokaż źródło", "pokaż źródła"):
                result = self._answer()
                if cmd.startswith("pokaż"):
                    result["message"] += " " + " · ".join(
                        f"{k} = {e.quote} ({e.document}, wiersz {e.line})"
                        for k, (_, e) in self._facts.items())
                elif result["why"]:
                    v, w = result["values"], result["why"]
                    result["message"] += (f" Porównuję {_price(v['current'])} × {v['months']} "
                                          f"z {_price(v['proposed'])} × {v['months']} "
                                          f"+ {_price(v['activation'])} aktywacji i opłatą za router "
                                          f"łącznie {_price(w['router_min'])}–{_price(w['router_max'])}.")
                return result
            facts, correction = _parse(doc)
        except Conflict as exc:
            return dict(self._base("CONFLICT", f"Dwie różne wartości pola {exc}. Wpisz jedną."),
                        conflicts=[str(exc)])
        except ValueError as exc:
            return self._base("REFUSE", str(exc))
        self._pending = None
        return self._update(facts, correction)

    def _answer(self, skip=False):
        result = self._base(None, "")
        values = result["values"]
        for field in ("current", "proposed", "months", "activation"):
            if values.get(field) is None:
                return dict(result, status="INCOMPLETE" if skip else "ASK", field=field,
                            message=("Brakuje wymaganych danych do porównania." if skip else QUESTIONS[field]))
        report = self.engine.resolve(values)
        current, proposed = [model.resolve(values) for model in self.costs]
        old = current["cost_min"]
        lo, hi = proposed["cost_min"], proposed["cost_max"]
        months = values["months"]
        basic = values["proposed"]*months + values["activation"]
        why = dict(months=months, current=old, proposed_base=basic,
                   proposed_min=lo, proposed_max=hi, router_min=lo-basic, router_max=hi-basic,
                   difference_min=lo-old, difference_max=hi-old)
        # Równość może wypaść dokładnie na granicy przedziału wspólnego wyboru.
        ties = []
        for cycle in (0, 1):
            price, rest = divmod(old-basic, months if cycle else 1)
            if (not rest and 0 <= price <= LIMITS["router"][1]
                    and values.get("router") in (None, price) and values.get("monthly") in (None, cycle)):
                ties.append({"router": price, "monthly": cycle})
        why["ties"] = ties
        if values.get("router") is not None and values.get("monthly") is not None:
            from aim_why import explain
            packed = struct.pack("<HHBHHB", *(values[k] for k in LIMITS))
            why["decide"] = explain(SOURCE, np.frombuffer(packed, np.uint8)[None])[0]
        status = report["status"]
        alternatives = []
        if status == "ASK":
            for cycle in (0, 1):
                variant = self.engine.resolve(dict(values, monthly=cycle))
                alternatives.append(dict(monthly=cycle, message=_summary(variant, cycle), report=variant))
        elif status == "SPLIT":
            alternatives = report["intervals"]
        message = f"Przez {months} mies. obecna oferta kosztuje {_price(old)}. "
        if lo == hi:
            message += f"Nowa kosztuje {_price(lo)}. "
        else:
            message += f"Nowa kosztuje {_price(basic)} przed doliczeniem routera. "
        if lo > old:
            message += f"Nowa jest droższa o {'co najmniej ' if lo != hi else ''}{_price(lo-old)}. "
        elif hi < old:
            message += f"Nowa jest tańsza o {'co najmniej ' if lo != hi else ''}{_price(old-hi)}. "
        if skip and alternatives:
            message += "Zachowuję oba warianty w tej rozmowie. "
            if status == "ASK":
                message += " ".join(f"{'Miesięcznie' if a['monthly'] else 'Jednorazowo'} — {a['message']}"
                                    for a in alternatives)
                status = "VARIANTS"
            else:
                message += _summary(report, values.get("monthly"))
        else:
            message += _summary(report, values.get("monthly"))
        if ties and lo != hi:
            message += " Remis przy opłacie za router " + " lub ".join(
                f"{_price(t['router'])} {'miesięcznie' if t['monthly'] else 'jednorazowo'}"
                for t in ties) + "."
        return dict(result, status=status, report=report, why=why, message=message,
                    alternatives=alternatives, field=report["field"])


def register(commands):
    p = commands.add_parser("offers", help="Porównaj dwie oferty w formularzu lub lokalnej rozmowie")
    p.add_argument("--values", help="Formularz JSON lub @plik.json. Kwoty w groszach.")
    p.add_argument("--ask", action="append", help="Kolejna wypowiedź, można powtarzać")
    p.add_argument("--document", type=Path, help="Zewnętrzne dane opisane etykietami")
    p.add_argument("--why", action="store_true", help="Pokaż wyliczenia i źródła pól")
    p.add_argument("--json", action="store_true")
    p.add_argument("--backend", choices=BACKENDS, default="both")


def command(args):
    session = Offers(backend=args.backend)
    history = []
    if args.values is not None:
        raw = args.values
        if raw.startswith("@"):
            raw = Path(raw[1:]).read_text("utf-8-sig")
        history.append(session.form(json.loads(raw, object_pairs_hook=_unique)))
    if args.document:
        # Zachowaj oryginalne bajty CRLF i ewentualny BOM w dowodzie.
        history.append(session.document(args.document.read_bytes().decode("utf-8"), name=args.document.name))
    for text in args.ask or []:
        response = session.ask(text)
        if response["status"] == "CLEARED":
            history.clear()
        history.append(response)
    if not history:
        raise ValueError("Podaj --values, --document lub jedną albo więcej wypowiedzi --ask.")
    last = history[-1]
    if args.json:
        print(json.dumps(dict(last, turns=history[:-1]), ensure_ascii=False))
    else:
        for response in history:
            print(response["status"], response["message"])
            if "pending" in response:
                print(json.dumps(response["pending"], ensure_ascii=False))
        if args.why:
            print(json.dumps(dict(why=last["why"], evidence=last["evidence"]), ensure_ascii=False, indent=2))
    return int(last["status"] in ("CONFLICT", "REFUSE"))
