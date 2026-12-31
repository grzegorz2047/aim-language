"""Kontrolowana polszczyzna, jawne role słów i osobny klasyfikator podpowiedzi."""
from dataclasses import dataclass
from functools import lru_cache
import re
from pathlib import Path
import tempfile

import numpy as np

from aim_lang.records.extensions import compile_pair
from aim_lang.core.contracts import save_tensors
from aim_lang.frames.program import FrameProgram

from .model import BLOCKED, FILLER, LABELS, SLOTS, WORDS, key, valid_phrase
from aim_lang.records.evidence import Document, Evidence

# Kod 0 nie wybiera pola. Kod 1...4 jest pozycją w SLOTS.
TYPES = {
    "pole": (1, 2, 3, 4), "czas": (1, 2), "gdzie": (3, 4), "nazwa": (3, 4),
    "ile": (), "cena": (), "inne": (), "konflikt": (),
}
TIME = set("kiedy ktorej ktora godzinie".split())
PLACE = {"gdzie"}
NAME = {"jaki", "jaka", "jakie"}
QUANTITY = set("ile ilu dlugo trwa minut godzin dni dwa trzy cztery".split())
PRICE = set("cena cene ceny koszt kosztow kosztuje kosztuja drogi droga drogie platny oplata".split())
OTHER = set(("numer telefon adres parking psy psa paszport warunki rezerwacji opoznienie "
             "odwolano odwolany opozniony akceptuje odwoluja bilet biletow "
             "odleglosc dystans trasa pieniedzy przenies zarezerwuj").split())
KINDS = {w: name for name, words in (("czas", TIME), ("gdzie", PLACE), ("nazwa", NAME),
                                     ("ile", QUANTITY), ("cena", PRICE), ("inne", OTHER))
         for w in words}
EXPLANATION = {
    "czas": "Pytasz o godzinę. Wybierz wyjazd lub powrót.",
    "gdzie": "Pytasz o miejsce. Wybierz nocleg lub miejsce zbiórki.",
    "nazwa": "Pytasz o nazwę. Wybierz nocleg lub miejsce zbiórki.",
    "ile": "W planie brakuje takiej liczby. Do obliczenia czasu podróży potrzebna jest godzina przyjazdu.",
    "cena": "Plan nie podaje ceny. Dodaj do źródła osobne dane o cenie.",
    "inne": "Plan nie zawiera takiej informacji. Wybierz jedno z czterech znanych pól.",
    "konflikt": "Wybierz jedno pytanie. Rozdziel różne pola lub rodzaje informacji.",
}


@dataclass(frozen=True)
class Probe:
    first: int
    second: int
    margin: int
    top_feat: int
    gram: str
    quote: Evidence | None


@dataclass(frozen=True)
class Reading:
    requested_kind: str
    phrase: str
    exact_slot: int
    roles: tuple[Evidence, ...]
    fragment: Evidence | None
    directions: frozenset
    topic: object | None
    issue: str
    probe: Probe | None

    def accepts(self, label):
        return (not self.issue and label in TYPES[self.requested_kind]
                and not (label == 1 and self.directions & {"z", "ze"})
                and not (label == 2 and "do" in self.directions))

    @property
    def suggestion(self):
        if self.probe and self.probe.margin > 0 and self.accepts(self.probe.first):
            return self.probe.first
        return 0

    def explain(self):
        text = f"Rodzaj pytania · {self.requested_kind}"
        if self.roles:
            text += f" · pytanie UTF-8 {self.roles[0].revision[:12]}"
        text += "".join(f"\n{r.field} · „{r.quote}” [{r.start},{r.end})" for r in self.roles)
        if self.probe:
            p = self.probe
            reason = f"„{p.quote.quote}” [{p.quote.start},{p.quote.end})" if p.quote else "brak jednoznacznego zakresu"
            text += (f"\nPodpowiedź · {SLOTS[p.first-1]} / {SLOTS[p.second-1]} · różnica {p.margin} "
                     f"· cecha {p.top_feat} · {reason}")
        if self.issue:
            text += "\n" + self.issue
        return text


def _grams(phrase):
    value = " " + phrase + " "
    return (value[i:i+3] for i in range(len(phrase)))


@lru_cache(maxsize=1)
def _features():
    # Używamy wyłącznie jawnych przykładów. Lekcje prywatne zmieniają dokładne kolumny.
    seeds = ("wyruszamy startujemy ruszymy odjedziemy",
             "zwijamy oboz wracamy wracacie wrocimy",
             "pensjonat przenocujemy zakwaterowanie",
             "zbieramy czekamy punkt spotkamy")
    votes = {}
    for value, label in (*zip(WORDS, LABELS), *zip(seeds, range(1, 5))):
        for g in _grams(value):
            votes.setdefault(g, set()).add(label)
    return tuple((g, next(iter(ys))) for g, ys in sorted(votes.items()) if len(ys) == 1)


@lru_cache(maxsize=1)
def _programs():
    """Zamrożone cechy. Kompilator nigdy nie dostaje prywatnych pytań ani lekcji."""
    size = len(_features())
    source = f"""record Features {{ bits: [u8; {size}] }}
adapter intent from "grams.safetensors" policy suggest
frame q: Features output 5 {{
    let p = probe intent(q.bits)
    emit p.first
    emit p.second
    emit p.margin % 256
    emit p.top_feat % 256
    emit p.top_feat / 256
}}"""
    if size > 255:
        raise ValueError("Przekroczono zakres punktów podpowiedzi.")
    weights = np.zeros((4, size), np.float32)
    for i, (_, label) in enumerate(_features()):
        weights[label-1, i] = 1
    raw = save_tensors({"weight": weights, "bias": np.zeros(4, np.float32)})
    with tempfile.TemporaryDirectory() as work:
        (Path(work) / "grams.safetensors").write_bytes(raw)
        pair = compile_pair(source, work)
    return {name: FrameProgram(data, "." + name) for name, data in
            zip(("safetensors", "onnx"), pair, strict=True)}


def _verify_probe(engine, present, a, b, margin, top):
    values = np.array([[g in present for g, _ in _features()]], np.uint8)
    result, length, status = _programs()[engine].run(values)
    expected = [a-1, b-1, margin, top % 256, top // 256]
    if status[0] or length[0] != 5 or result[0].tolist() != expected:
        raise ValueError("Model podpowiedzi i kontrola cech zwróciły różne wyniki.")


def probe(phrase, doc, span, engine):
    present = set(_grams(phrase))
    scores, best = [0]*5, {}
    for i, (g, y) in enumerate(_features()):
        if g in present:
            scores[y] += 1
            best.setdefault(y, (i, g))
    a, b = sorted(range(1, 5), key=lambda y: (-scores[y], y))[:2]
    i, gram = best.get(a, (65535, ""))
    if engine != "dictionary":
        _verify_probe(engine, present, a, b, scores[a]-scores[b], i)
    if scores[a] < 3:
        return None
    # Tylko jednoznaczne mapowanie jednej cechy na rzeczywiste znaki.
    quote = None
    literal = key(span.quote)
    pos = (" " + literal + " ").find(gram)
    if (pos >= 0 and (" " + literal + " ").rfind(gram) == pos and
            len(literal) == len(span.quote) and all(len(key(ch)) == 1 for ch in span.quote)):
        begin, end = max(0, pos-1), min(len(literal), pos+2)
        quote = doc.capture("cecha", span.column-1 + begin, span.column-1 + end)
    return Probe(a, b, scores[a]-scores[b], i, gram, quote)


def read(text, aliases, names, labels, engine, *, previous=None):
    """Przypisz każdemu słowu rolę. Dokładna fraza to jeden spójny fragment."""
    doc = Document("pytanie", text, origin="user")
    matches = tuple(re.finditer(r"[^ ,?!.]+", text))
    tokens = [key(m[0]) for m in matches]
    topics = {aliases[t] for t in tokens if t in aliases}
    directions = frozenset(a for a, b in zip(tokens, tokens[1:]) if b in aliases)
    start = int(len(tokens) > 1 and tokens[0] == "czy")
    roles, positions, kinds = [], [], set()
    for i, (token, match) in enumerate(zip(tokens, matches)):
        if previous and i < 4:
            role = "poprzedni wybór"
        elif token in aliases:
            role = "wyjazd w planie"
        elif token in KINDS:
            role = "rodzaj"
            kinds.add(KINDS[token])
        elif i < start or token in FILLER or (
            token == "domu" and token not in names and i >= 2
            and tokens[i-1] == "do" and tokens[i-2] in {"wracamy", "wracam", "powracamy"}
        ):
            role = "pomocnicze"
        elif token in BLOCKED:
            role = "blokada"
        else:
            role = "określenie"
            positions.append(i)
        roles.append(doc.capture(role, match.start(), match.end()))
    # „Ile kosztuje” dotyczy ceny. „Jaka cena” ma tę samą rolę.
    if "cena" in kinds:
        kinds -= {"ile", "nazwa"}
    kind = "konflikt" if len(kinds) > 1 else next(iter(kinds), "pole")
    phrase = " ".join(tokens[i] for i in positions)
    fragment = None
    exact, hint, issue = 0, None, ""
    if previous:
        phrase = previous
        exact = labels[names.index(phrase)]
        fragment = doc.capture("poprzedni wybór", matches[0].start(), matches[1].end())
    elif len(topics) > 1 or BLOCKED.intersection(tokens[start:]):
        issue = "Nie rozstrzygam porównań, poleceń ani zaprzeczeń. Wskaż jeden wyjazd i jedno pytanie."
    elif "i" in tokens or not TYPES[kind]:
        issue = EXPLANATION["konflikt" if "i" in tokens else kind]
        if kind == "ile" and "i" not in tokens:
            if "za" in tokens:
                issue = "Do obliczenia czasu do odjazdu potrzebna jest też aktualna data i godzina."
            elif phrase in names and labels[names.index(phrase)] not in (1, 2):
                issue = "W planie brakuje takiej liczby. Wybierz dostępne pole."
    elif positions:
        first, last = positions[0], positions[-1]
        span = doc.capture("fraza", matches[first].start(), matches[last].end())
        continuous = key(span.quote) == phrase
        if continuous and phrase in names:
            exact = labels[names.index(phrase)]
            fragment = span
            if exact not in TYPES[kind]:
                issue = EXPLANATION[kind]
        elif (continuous and valid_phrase(phrase) and not any(f" {name} " in f" {phrase} " for name in names)
              and not (first and tokens[first-1] in {"do", "z", "ze", "w", "we"})):
            fragment = span
            hint = probe(phrase, doc, span, engine)
        else:
            issue = "Nie rozpoznaję całego pytania. Wybierz jedno pole i jeden wyjazd."
    return Reading(kind, phrase, exact, tuple(roles), fragment, directions,
                   next(iter(topics)) if len(topics) == 1 else None, issue, hint)
