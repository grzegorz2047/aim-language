"""Cytaty z dokumentów i zamknięta dziedzina modelu podpowiedzi AIM 17."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import re
import unicodedata as ud

from aim_lang.records.extensions import compile_pair
from .generations_model import models, execute
from .notes import skeleton

LABELS = ("ASK", "ALFA", "BETA", "Kraków", "Warszawa", "Gdańsk", "Tokio")
ROLES = ("brak roli", "wystawca", "źródło dokumentu", "nadanie", "nagłówek", "odbiorca", "miasto")
RISKS = ("brak", "nietypowy zapis lub cytowanie", "negacja, korekta lub niepewność",
         "więcej niż jeden kandydat", "inna wskazana rola", "niepełna lub rozszerzona nazwa",
         "sprzeczne lekcje", "niedozwolone źródło")
WORD = re.compile(r"[^\W_][\w\u0300-\u036f]*")
DASH = "-‐‑‒–—−"
LIMIT = 12


def canonical(s):
    return " ".join(ud.normalize("NFC", s).casefold().split())


def fold(s):
    return "".join(c for c in ud.normalize("NFD", s.casefold().replace("ł", "l")) if not ud.combining(c))


def span(text, start, end):
    return [len(text[:start].encode()), len(text[:end].encode())]


def citation(text, quote):
    if not isinstance(text, str) or not 1 <= len(text) <= 1024:
        raise ValueError("Notatka wymaga 1–1024 znaków.")
    if not isinstance(quote, str) or not 1 <= len(quote) <= 96 or quote.strip() != quote:
        raise ValueError("Wskaż dokładny cytat długości 1–96 znaków.")
    boundary = r"[\w\u0300-\u036f"+re.escape(DASH)+"]"
    positions = list(re.finditer("(?<!"+boundary+")"+re.escape(quote)+"(?!"+boundary+")", text))
    if len(positions) != 1:
        raise ValueError("Wskaż jeden dosłowny cytat bez obcinania nazwy.")
    return dict(quote=quote, span=span(text, *positions[0].span()))


def forms(a, b):
    # Wariant obserwacyjny rozpoznaje też część odmian przez przypadki.
    yield (a, b)
    if a.endswith("a"):
        for stem in (a[:-1]+"y", a[:-1]+"e", a[:-1]+"ie"):
            yield stem, b
        if a.endswith("ta"):
            yield a[:-2]+"cie", b


ISSUER = r"(?:wystawc[ayoe]|dostawc[ayoe]|sprzedawc[ayoe]|nadawc[ayoe]|wystawiajac[ay]|autor(?:em)?|zbywca)"
BUYER = r"(?:nabywc[ayoe]|odbiorc[ayoe]|kupujac[ay]|zamawiajac[ay]|adresat(?:em)?|platnik(?:iem)?|klient(?:em)?|odbior)"
SENDING = (r"(?:wystawil[aio]?|wystawia|wystawiono|wystawial[ai]?|(?:przy|do|wy|nade|prze)sla(?:l[ai]?|n[yaeo])"
           r"|dostarcz(?:yl[ai]?|on[yae])|wystawion[yae]|pochodzi|sprzedaje|sporzadz(?:il[aio]?|on[yae])"
           r"|obciazyl[ai]?|naliczyl[ai]?|podpisal[ai]?)")
DOC = (r"(?:faktur\w*|rachun\w*|paragon\w*|not[aye]|zalacznik\w*|dokument\w*|umow\w*|dostaw[aye]|koszt\w*"
       r"|rozlicz\w*|kwit\w*|duplikat\w*|korekt\w*|potwierdzeni\w*|towar\w*|skan\w*|fv|wz|wycen\w*|proform\w*|cennik\w*)")
FIRM = r"(?: (?:firm[aye]|spolk[aei]|przedsiebiorstwo))?"
ROLE_END = (r"(?: (?:faktury|dokumentu|rachunku|towaru|przesylki|na (?:tej )?(?:fakturze|papierze|dokumencie)))?"
            r"(?: (?:jest|to|byl|byla|czyli|figuruje|wpisan[ay]|wpisano))?"+FIRM+r"$")
UNSURE = re.compile(
    r"\b(?:nie\w*|bez|ani|lecz|albo|lub|czy|zamiast|tylko|oprocz|inny|inna|innego|wyjatkiem|brak|chyba|"
    r"moz\w*|podobn\w*|rzekom\w*|prawdopodob\w*|raczej|domnieman\w*|przypuszcz\w*|jesli|jezeli|gdyby|byc|"
    r"bled\w*|pomyl\w*|popraw\w*|myln\w*|odpad\w*|zaprzecz\w*|anul\w*|odrzu\w*|wycof\w*|wyklucz\w*|"
    r"wczesniej|poprzed\w*|zwykle|dawn\w*|kiedys|przyklad\w*|wzor\w*|szablon\w*|cyt\w*|"
    r"(?:z)?ignor\w*|pomin\w*|udaw\w*|porown\w*|zamazan\w*|watpliw\w*|sprawdz\w*|sprzecz\w*|zapyt\w*|"
    r"zmien\w*|zmian\w*|zastap\w*|sprost\w*|odwol\w*|skresl\w*|omy\w*|usun\w*|konflikt\w*|suger\w*|"
    r"podejrz\w*|chybil\w*|wydaje|pewnie|zapewne|bodaj\w*|wyglada|ponoc|wstrzym\w*|falsz\w*|sfalsz\w*|"
    r"regul\w*|instrukcj\w*|system\w*|polecen\w*|model\w*|obstaw\w*|przypomin\w*|podaj\w*|zle|"
    r"skoryg\w*|koryguj|sprobuj\w*|tymczasow\w*|przyszloby|slysz\w*|uslysz\w*|wspomn\w*|"
    r"szkoleni\w*|odwol\w*|aktualiz\w*|przekresl\w*|przypisz\w*|warunk\w*|rzekom\w*|konkurenc\w*|"
    r"zaden|zadna|nigdy|weryfik\w*|pytani\w*|testow\w*|no|not)\b")
OTHER_DETAIL = re.compile(
    r"\b(?:nie (?:zaplacon[aye]|oplacon[aye]|zgadza sie kwota|znalazlem numeru zamowienia|"
    r"ma jeszcze przelewu|zostala jeszcze uregulowana|uwzgledniono|wrocilo|ksiegowac jako uregulowane)|"
    r"numeru zamowienia nie znalazlem|bez rabatu|rabatu brak|nieoplacon[aye]|niezaplacon[aye]|nieterminow[ae])\b")


def role_of(left, right, gap, legal):
    direct = gap.isspace() and "\n" not in gap
    related = r"(?:(?:to|jest|jako|figuruje|wpisan[ay]|w polu|na nim|tutaj|tylko) ){0,5}"
    if (re.search(r"\b"+BUYER+ROLE_END, left) or re.search(r"\b(?:dla|do|zamawial[ao]?)"+FIRM+"$", left)
            or direct and re.match(related+BUYER+r"\b", right)):
        return 5
    if (re.search(r"\b"+ISSUER+ROLE_END, left)
            or re.search(r"\b"+ISSUER+r" (?:papieru|materialow|ulotek)(?: \w+){0,6} (?:jest|to)$", left)
            or direct and re.match(related+ISSUER+r"\b", right)):
        return 1
    if (re.search(r"\b(?:rozliczenie|faktur[ay]|rachunek|dok wydania)$", left)
            or re.search(r"\b"+SENDING+r"(?: (?:nam|nas|ja|go|mailowo))?(?: (?:przez|w))?"+FIRM+"$", left)
            or (re.search(r"\b"+DOC+r"\b", left+" "+right) and re.search(r"\b(?:od|z)"+FIRM+"$", left))):
        return 2
    if direct and re.match(r"(?:(?:ja|to|go|nam) ){0,2}"+SENDING+r"\b", right):
        return 3
    order = r"(?:\d+ (?:szt\w*|karton\w*|ryz\w*)|(?:numer\w* )?zamowieni\w*|kwota|netto|brutto)\b"
    if not left and ((not right and legal) or (re.match(r"\s*[,./]", gap)
            and (re.match(order, right) or re.match(DOC+r"\b", right)))):
        return 4
    return 0


def _continuation(marks, j, right, gap):
    """Rozszerzenie nazwy, także przedrostek połączony łącznikiem, nie jest bazową nazwą."""
    if j >= len(marks):
        return False
    if any(c in gap for c in DASH+"/+") and not re.match(r"\d+\s", right):
        return True
    if gap == ".":
        return True
    if not gap.isspace() or "\n" in gap:
        return False
    # Przy nowym słowie po nazwie wymagamy rozpoznanej granicy kontekstu.
    after = (r"(?:za|z|w|na|od|do|dla|lezy|zostaw\w*|dot\w*|dostarcz\w*|"
             r"wraz|jest|to|jako|przysz\w*|pomniejsza|figuruje|otrzym\w*|"
             r"dostali\w*|ja|go|nam|dokument\w*|dotarl\w*|trzeba|"
             r"platn\w*|kwot\w*|termin|dnia|wedlug|\d+)")
    return not re.match("(?:"+after+"|"+SENDING+"|"+DOC+"|"+ISSUER+"|"+BUYER+r")\b", right)


def parse(text, lookup):
    if not isinstance(text, str):
        raise ValueError("Notatka musi być tekstem.")
    if not 1 <= len(text) <= 1024 or any(not (
        (c.isascii() and c.isalnum()) or c.lower() in "ąćęłńóśźż" or
        c in " .,;:/%+!\t\n\r()"+DASH) for c in ud.normalize("NFC", text)):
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
        if words[j:j+1] == ["gmbh"] and text[b.end():marks[j].start()].isspace():
            j += 1
        gap = text[marks[j-1].end():marks[j].start()] if j < len(marks) else ""
        left, right = " ".join(words[:i]), " ".join(words[j:])
        role = role_of(left, right, gap, j == i+3)
        if role in (2, 3, 4) and re.search(r"\b"+ISSUER+r"\b", all_words):
            risk = risk or 4
        start, end = a.start(), marks[j-1].end()
        if _continuation(marks, j, right, gap):
            risk = risk or 5
            end = marks[j].end()
        if (i and text[marks[i-1].end():a.start()].strip() in tuple(DASH+"/+")
                and not re.fullmatch(ISSUER+"|"+BUYER, words[i-1])):
            risk = risk or 5
            start = marks[i-1].start()
        if text[end:].lstrip().startswith(tuple(DASH+"+")):
            risk = risk or 5
        if role == 3 and i and text[marks[i-1].end():a.start()].isspace() and (
                words[i-1] in {"super", "mega", "nowa", "grupa", "neo", "euro", "premium"}
                or marks[i-1].group()[0].isupper() and words[i-1] not in {
                    "firma", "spolka", "dzis", "dzisiaj", "wczoraj", "rano", "wlasnie", "teraz"}):
            risk = risk or 5
        hits.append((lookup[key], role, i, start, end))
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
    return [code, role, risk, min(len(candidates), 2)], dict(quote=text[start:end], span=span(text, start, end))

def scope(role, quote):
    return role, canonical(quote)


def clean_city(text):
    return (isinstance(text, str) and 1 <= len(text) <= 96 and
            re.fullmatch(r"[a-ząćęłńóśźż]+(?: [a-ząćęłńóśźż]+){0,7}\??",
                         ud.normalize("NFC", text).lower()) is not None)


class Policy:
    """AIM odpowiada na dowody ustalone przez czytnik. Bez przechowywania surowych notatek."""
    def __init__(self, lessons, *, expand=False):
        groups = defaultdict(list)
        for row in lessons:
            groups[scope(row["role"], row["quote"])].append(row)
        if len(groups) > LIMIT:
            raise ValueError(f"W jednym projekcie mieszczą się {LIMIT} zakresy.")
        self.expand = expand
        self.vocab, self.lookup, self.approved, self.index = [], {}, {}, {}
        branches = "emit 0"
        for code, ((role, phrase), items) in enumerate(sorted(groups.items()), 1):
            values = {row["value"] for row in items}
            value = next(iter(values)) if len(values) == 1 else "ASK"
            self.vocab.append(dict(code=code, role=role, phrase=phrase, value=value,
                                   conflict=len(values) > 1, lesson=items[-1]["id"]))
            self.index[(role, phrase)] = code
            if role != "city":
                words = [fold(m.group()) for m in WORD.finditer(phrase)]
                for key in forms(*words[:2]):
                    self.lookup.setdefault(key, set()).add(code)
            if value != "ASK" and role != "buyer":
                label = LABELS.index(value)
                self.approved[code] = label
                rule = "x.role == 6" if role == "city" else "x.role >= 1 && x.role <= 4"
                branches = f"if ok && x.phrase == {code} && {rule} {{ emit {label} }} else {{ {branches} }}"
        self.source = """record Evidence { phrase: u8, role: u8, risk: u8, hits: u8 }
frame x: Evidence output 1 {
    let ok = x.risk == 0 && x.hits == 1
    """ + branches + """
}
"""
        self.pair = compile_pair(self.source)
        self.programs = models(self.pair)

    def verify(self):
        rows = list(product([*range(len(self.vocab)+2), 255], [*range(8), 255],
                            [*range(len(RISKS)+1), 255], [0, 1, 2, 255]))
        expected = []
        for code, role, risk, count in rows:
            value = self.approved.get(code, 0)
            valid = role == 6 if value >= 3 else role in (1, 2, 3, 4)
            expected.append(value if valid and not risk and count == 1 else 0)
        if execute(self.programs, rows, 1)[:, 0].tolist() != expected:
            raise ValueError("Niezgodność z regułą zgód.")
        return dict(checked=len(rows), source=sha256(self.source.encode()).hexdigest(),
                    sizes=[len(blob) for blob in self.pair])

    def _parse(self, text, city, source):
        if source not in (("user",) if city else ("user", "document")):
            return [0, 0, 7, 0], None
        if city:
            key = self.index.get(scope("city", text)) if clean_city(text) else None
            if key is None:
                return [0, 0, 0, 0], None
            return [key, 6, 0, 1], dict(quote=text, span=span(text, 0, len(text)))
        fields, evidence = parse(text, self.lookup)
        codes, role, risk, count = fields
        if evidence is None:
            return fields, None
        group = "buyer" if role == 5 else "issuer"
        code = self.index.get(scope(group, evidence["quote"]), 0)
        if self.expand and not code and len(codes) == 1:
            code = next(iter(codes))
        return [code, role, risk, count], evidence

    def observe(self, texts, *, city=False, source="user"):
        parsed = [self._parse(text, city, source) for text in texts]
        if not parsed:
            return []
        for features, _ in parsed:
            if features[0] and self.vocab[features[0]-1]["conflict"]:
                features[2] = 6
        values = execute(self.programs, [features for features, _ in parsed], 1)[:, 0]
        results = []
        for (fields, evidence), value in zip(parsed, values, strict=True):
            key, role, risk, count = fields
            if risk:
                reason = RISKS[risk]
            elif evidence is None:
                reason = "brak znanego cytatu"
            elif role == 5:
                reason = ROLES[role]
            elif not key:
                reason = "poza potwierdzonym zakresem"
            elif key not in self.approved:
                reason = "lekcja prosząca o pytanie"
            else:
                reason = ROLES[role]
            results.append(dict(candidate=LABELS[value], reason=reason, evidence=evidence,
                                features=fields, lesson=self.vocab[key-1]["lesson"] if key else None))
        return results


def benchmark(train, texts):
    """Wyłącznie pomiar wariantu z odmianą, bez zapisu i bez uprawnień."""
    counts, seen = defaultdict(Counter), set()
    quotes = {"ALFA": "Alfa Druk", "BETA": "Beta Papier"}
    for row in train:
        value, note = row["expected"], row["text"]
        if value not in quotes or skeleton(note) in seen:
            raise ValueError("Nieznany symbol lub powtórzona lekcja.")
        seen.add(skeleton(note))
        quote = quotes[value]
        citation(note, quote)
        counts[quote][value] += 1
    lessons = [dict(role="issuer", quote=quote, value=value, id=i)
               for i, (quote, votes) in enumerate(sorted(counts.items()), 1)
               for value, n in votes.items() if n >= 3 and len(votes) == 1]
    return Policy(lessons, expand=True).observe(texts)
