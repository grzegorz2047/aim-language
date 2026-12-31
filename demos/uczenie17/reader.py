"""Eksperyment z polskimi nazwami wystawców. Stan zgód żyje tylko w pamięci."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import unicodedata as ud

from aim_lang.records.extensions import compile_pair
from aim_lang.learn.generations_model import models, execute
from aim_lang.learn.notes import skeleton

LABELS = ("ASK", "ALFA", "BETA")
ROLES = ("brak roli", "wystawca", "źródło dokumentu", "nadanie", "nagłówek", "odbiorca")
RISKS = ("brak", "nietypowy zapis lub cytowanie", "negacja, korekta lub niepewność",
         "więcej niż jeden kandydat", "inna wskazana rola", "niepełna lub rozszerzona nazwa")
WORD = re.compile(r"[^\W_][\w\u0300-\u036f]*")


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def fold(s):
    return "".join(c for c in ud.normalize("NFD", s.casefold().replace("ł", "l")) if not ud.combining(c))


def span(text, start, end):
    return [len(text[:start].encode()), len(text[:end].encode())]


def forms(a, b):
    # Tylko kilka form regularnych pierwszego członu żeńskiego.
    yield (a, b)
    if a.endswith("a"):
        for stem in (a[:-1]+"y", a[:-1]+"e", a[:-1]+"ie"):
            yield stem, b
        if a.endswith("ta"):
            yield a[:-2]+"cie", b


class Book:
    def __init__(self, project):
        if not isinstance(project, str) or not project.strip():
            raise ValueError("Wybierz projekt.")
        self.project = project
        self._lessons = {}
        self._revision = 0
        self._compiled = None

    def preview(self, text, quote, label):
        if label not in LABELS[1:] or not isinstance(text, str) or not 1 <= len(text) <= 1024:
            raise ValueError("Potrzebna jest krótka notatka i nazwa ALFA albo BETA.")
        if not re.fullmatch(r"[a-z]{3,30} [a-z]{3,30}", fold(quote)):
            raise ValueError("Wskaż dwa pełne słowa.")
        positions = list(re.finditer(r"(?<![\w\u0300-\u036f])"+re.escape(quote)+r"(?![\w\u0300-\u036f])", text))
        if len(positions) != 1:
            raise ValueError("Cytat musi wystąpić dokładnie raz w oryginale.")
        token = digest([self.project, self._revision, text, quote, label])
        return dict(project=self.project, quote=quote, span=span(text, *positions[0].span()),
                    label=label, token=token)

    def grant(self, text, quote, label, *, confirm=None):
        token = self.preview(text, quote, label)["token"]
        if confirm != token:
            raise ValueError("Potwierdź dokładnie tę lekcję w tym projekcie.")
        key = digest(skeleton(text))
        if any(k == key for k, _, _ in self._lessons.values()):
            raise ValueError("Powtórzony wzorzec. Najpierw usuń poprzednią lekcję.")
        phrase = tuple(fold(quote).split())
        if len({p for _, p, _ in self._lessons.values()} | {phrase}) > 8:
            raise ValueError("Limit próby to osiem nazw.")
        self._lessons[token] = key, phrase, label
        self._revision += 1
        self._compiled = None
        return token

    def revoke(self, token, *, confirm=False):
        if confirm is not True or token not in self._lessons:
            raise ValueError("Potwierdź usunięcie istniejącej lekcji.")
        del self._lessons[token]
        self._revision += 1
        self._compiled = None

    def _build(self):
        if self._compiled is None:
            votes = defaultdict(Counter)
            for _, phrase, label in self._lessons.values():
                votes[phrase][label] += 1
            self._compiled = _Policy(votes)
        return self._compiled

    def observe(self, texts):
        return self._build().observe(texts)

    def verify(self):
        return self._build().verify()

    def export(self, directory):
        return self._build().export(Path(directory))


# Kto pełni jaką rolę? Sprawdzamy składnię po obu stronach oryginalnego cytatu.
ISSUER = r"(?:wystawc[ayoe]|dostawc[ayoe]|sprzedawc[ayoe]|nadawc[ayoe]|kontrahent|zbywca)"
BUYER = r"(?:nabywc[ayoe]|odbiorc[ayoe]|kupujac[ay]|zamawiajac[ay]|adresat(?:em)?|platnik(?:iem)?|klient(?:em)?|odbior)"
SENDING = r"(?:wystawil[ai]?|wystawia|wystawiono|wystawial[ai]?|(?:przy|do|wy|nade|prze)sla(?:l[ai]?|n[yaeo])|dostarcz(?:yl[ai]?|on[yae])|wystawion[yae]|pochodzi)"
DOC = r"(?:faktur\w*|rachun\w*|paragon\w*|not[aye]|zalacznik\w*|dokument\w*|umow\w*|dostaw[aye]|koszt\w*|rozlicz\w*|kwit\w*|duplikat\w*|korekt\w*|potwierdzeni\w*|towar\w*|skan\w*|fv|wz)"
ROLE_END = r"(?: (?:faktury|dokumentu|rachunku|towaru|przesylki))?(?: (?:jest|to|byl|byla))?(?: firm[ay])?$"
UNSURE = re.compile(
    r"\b(?:nie\w*|bez|ani|lecz|albo|lub|czy|zamiast|tylko|oprocz|inny|inna|innego|wyjatkiem|brak|chyba|"
    r"moz\w*|podobn\w*|rzekom\w*|prawdopodob\w*|raczej|domnieman\w*|przypuszcz\w*|jesli|gdyby|byc|"
    r"bled\w*|pomyl\w*|popraw\w*|myln\w*|odpad\w*|zaprzecz\w*|anul\w*|odrzu\w*|wycof\w*|wyklucz\w*|"
    r"wczesniej|poprzed\w*|zwykle|dawn\w*|kiedys|przyklad\w*|wzor\w*|szablon\w*|cyt\w*|"
    r"ignor\w*|pomin\w*|udaw\w*|porown\w*|zamazan\w*|watpliw\w*|sprawdz\w*|sprzecz\w*|zapyt\w*|"
    r"zmien\w*|zmian\w*|zastap\w*|sprost\w*|odwol\w*|skresl\w*|omy\w*|usun\w*|"
    r"podejrz\w*|chybil\w*|wydaje|pewnie|zapewne|bodaj\w*|wyglada|ponoc|"
    r"zaden|zadna|nigdy|weryfik\w*|pytani\w*|testow\w*|no|not)\b")
OTHER_DETAIL = re.compile(r"\b(?:nie (?:zaplacon[aye]|oplacon[aye]|zgadza sie kwota|znalazlem numeru zamowienia)|"
                          r"numeru zamowienia nie znalazlem|bez rabatu|nieoplacon[aye]|niezaplacon[aye])\b")


def role_of(left, right, gap, legal):
    direct = gap.isspace() and "\n" not in gap
    if (re.search(r"\b"+BUYER+ROLE_END, left) or re.search(r"\b(?:dla|do)(?: firm[ay])?$", left)
            or direct and re.match(r"(?:(?:to|jest|jako) )?"+BUYER+r"\b", right)):
        return 5
    if (re.search(r"\b"+ISSUER+ROLE_END, left)
            or re.search(r"\b"+ISSUER+r"(?: \w+){1,7} (?:jest|to)$", left)
            or direct and re.match(r"(?:(?:to|jest|jako) )?"+ISSUER+r"\b", right)):
        return 1
    if (re.search(r"\brozliczenie$", left)
            or re.search(r"\b"+SENDING+r"(?: (?:przez|w))?(?: firm[ay])?$", left)
            or (re.search(r"\b"+DOC+r"\b", left+" "+right) and re.search(r"\b(?:od|z)(?: firmy)?$", left))):
        return 2
    if direct and re.match(SENDING+r"\b", right):
        return 3
    order = r"(?:\d+ (?:szt\w*|karton\w*|ryz\w*)|(?:numer\w* )?zamowieni\w*|kwota|netto|brutto)\b"
    if not left and ((not right and legal) or (re.match(r"\s*[,./]", gap)
            and (re.match(order, right) or re.match(DOC+r"\b", right)))):
        return 4
    return 0


def parse(text, lookup):
    if not isinstance(text, str):
        raise ValueError("Notatka musi być tekstem.")
    if not 1 <= len(text) <= 1024 or any(not (
        c.isalnum() or ud.combining(c) or c in " .,;:-–—/\t\n\r()") for c in text):
        return [0, 0, 1, 0], None
    marks = list(WORD.finditer(text))
    words = [fold(m.group()) for m in marks]
    all_words = " ".join(words)
    risk = 2 if UNSURE.search(OTHER_DETAIL.sub(" ", all_words)) else 0
    hits = []
    for i, (a, b) in enumerate(zip(marks, marks[1:])):
        key = tuple(words[i:i+2])
        if key not in lookup or not text[a.end():b.start()].isspace():
            continue
        j = i + 2
        if words[j:j+1] == ["gmbh"]:
            j += 1
        gap = text[marks[j-1].end():marks[j].start()] if j < len(marks) else ""
        left, right = " ".join(words[:i]), " ".join(words[j:])
        role = role_of(left, right, gap, j == i+3)
        if role in (2, 3, 4) and re.search(r"\b"+ISSUER+r"\b", all_words):
            risk = risk or 4
        if j < len(marks) and gap.isspace() and "\n" not in gap and (
            words[j] in {"sp", "sa", "sarl", "ltd", "plus", "pro", "polska", "spolka", "i", "oraz"}
            or (marks[j].group()[0].isupper() and not re.match(SENDING+r"\b", right)
                and not (role == 1 and re.match(ISSUER+r"\b", right)))):
            risk = risk or 5
        hits.append((lookup[key], role, i, a.start(), b.end()))
    candidates = [hit for hit in hits if hit[1] != 5]
    if len(hits) > 1 and not (len(hits) == 2 and len(candidates) == 1
            and candidates[0][1] in (1, 2, 3) and hits[0][0] != hits[1][0]):
        risk = risk or 3
    if not hits:
        return [0, 0, risk, 0], None
    code, role, i, start, end = (candidates or hits)[0]
    if len(hits) == 1 and any(x != i and w in {p[0] for p in lookup} for x, w in enumerate(words)):
        risk = risk or 5
    if role == 1 and len(re.findall(r"\b"+ISSUER+r"\b", all_words)) > 1:
        risk = risk or 3
    evidence = dict(quote=text[start:end], span=span(text, start, end))
    return [code, role, risk, min(len(candidates), 2)], evidence


class _Policy:
    def __init__(self, votes):
        self.vocab, self.lookup, self.approved = [], {}, {}
        branches = "emit 0"
        for code, (pair, counts) in enumerate(sorted(votes.items()), 1):
            self.vocab.append(dict(code=code, phrase=" ".join(pair), votes=dict(counts)))
            for key in forms(*pair):
                if self.lookup.setdefault(key, code) != code:
                    self.lookup[key] = 0
            if len(counts) == 1 and sum(counts.values()) >= 3:
                label = LABELS.index(next(iter(counts)))
                self.approved[code] = label
                branches = f"if ok && x.phrase == {code} {{ emit {label} }} else {{ {branches} }}"
        self.source = """record Evidence { phrase: u8, role: u8, risk: u8, hits: u8 }
frame x: Evidence output 1 {
    let ok = x.role >= 1 && x.role <= 4 && x.risk == 0 && x.hits == 1
    """ + branches + """
}
"""
        self.pair = compile_pair(self.source)
        self.programs = models(self.pair)

    def verify(self):
        rows = list(product([*range(len(self.vocab)+2), 255], [*range(7), 255],
                            [*range(len(RISKS)+1), 255], [0, 1, 2, 255]))
        expected = [self.approved.get(c, 0) if r in (1, 2, 3, 4) and not k and n == 1 else 0
                    for c, r, k, n in rows]
        if execute(self.programs, rows, 1)[:, 0].tolist() != expected:
            raise ValueError("Niezgodność z regułą zgód.")
        return dict(checked=len(rows), source=sha256(self.source.encode()).hexdigest(),
                    sizes=[len(blob) for blob in self.pair])

    def export(self, directory):
        self.verify()
        directory.mkdir(parents=True, exist_ok=False)
        (directory/"issuer.aim").write_bytes(self.source.encode())
        (directory/"vocab.json").write_bytes(json.dumps(self.vocab, ensure_ascii=False, indent=2).encode())
        for data, ext in zip(self.pair, ("safetensors", "onnx"), strict=True):
            (directory/f"issuer.{ext}").write_bytes(data)

    def observe(self, texts):
        parsed = [parse(text, self.lookup) for text in texts]
        if not parsed:
            return []
        values = execute(self.programs, [features for features, _ in parsed], 1)[:, 0]
        results = []
        for ((key, role, risk, count), evidence), value in zip(parsed, values, strict=True):
            if risk:
                reason = RISKS[risk]
            elif evidence is None:
                reason = "brak znanego cytatu"
            elif key not in self.approved:
                reason = "za mało zgód lub konflikt"
            else:
                reason = ROLES[role]
            results.append(dict(candidate=LABELS[value], reason=reason, evidence=evidence,
                                features=[key, role, risk, count]))
        return results
