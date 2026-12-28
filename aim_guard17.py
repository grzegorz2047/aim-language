"""Ostrożna kontrola roli w projekcie. Nie zmienia zamrożonej obserwacji AIM 17."""
import re

from aim_reader17 import Policy as ObservedPolicy, fold

# A role is accepted only when the whole note matches a supported form.
# The firm name itself is checked independently by the frozen reader.
LABEL = r"(?:wystawc[ayoe]|sprzedawc[ayoe]|wystawiajac[ay])"
DOCUMENT = r"(?:faktura|rachunek|paragon|fv|wz)"
OBJECT = r"(?:fakture|rachunek|paragon|fv|wz)"
NUMBER = r"(?: vat)?(?: (?:nr )?\d{1,12}(?:[./-]\d{1,12}){0,3})?"
OTHER_FIELD = r"(?:[.,;] *| +)(?:nabywca|odbiorca|kupujacy|dzial) *:? *(?P<other>[a-z]{2,30}(?: [a-z]{2,30}){0,3})"
AMOUNT = r", *(?:kwota )?(?:(?:netto|brutto) )?\d{1,8}(?:[,.]\d\d)? (?:zl|pln)"
PURCHASE = r" za [a-z]{2,30}(?: [a-z]{2,30})?"
DETAILS = "(?:"+AMOUNT+")?(?:"+PURCHASE+")?"
SELLER = re.compile(r"(?:dzis )?"+LABEL+r"(?: faktury| dokumentu)?(?: jest| to)? *:? *@(?:"+OTHER_FIELD+r")?(?:"+AMOUNT+")?")
SOURCE = re.compile(r"(?:przyszla |otrzymano )?"+DOCUMENT+NUMBER+r" (?:od|wystawiona przez|wystawiony przez) (?:firmy )?@"+DETAILS)
ISSUED = re.compile(OBJECT+NUMBER+r" (?:wystawil[ai]?|wystawia|przyslal[ai]?) @"+DETAILS)
SENT = re.compile(r"@ (?:wystawil[ai]?|wystawia|przyslal[ai]?)(?: nam| mi)? "+OBJECT+NUMBER+DETAILS)
CORRECTION = re.compile(r"\b(?:przepraszam|korekt\w*|wlasciwie|ustalenia|jednak|sprost\w*)\b")
AMBIGUOUS_ITEM = re.compile(r"\b(?:faktur\w*|rachun\w*|paragon\w*|wz|fv|wystawc\w*|sprzedawc\w*|"
                            r"posredni\w*|odbiorc\w*|nabywc\w*|platnik\w*|klient\w*|firm\w*|"
                            r"przelew\w*|zwrot\w*|zalicz\w*|wplat\w*|zamiast|od|dla|jako|"
                            r"wystaw\w*|sprzeda\w*|przez|namow\w*|zgod\w*|imieni\w*|nas|nich|mnie|"
                            r"niego|nia|innych|kogos|zastepstw\w*|zlecen\w*|posrednictw\w*)\b")


def _appropriate(text, role, proof):
    start, end = proof["span"]
    raw = text.encode("utf-8")
    tail = raw[end:].decode()
    # In "za Deltę" the name may indicate substitution, not an item sold.
    item = re.split(r"\bza\s+", tail, maxsplit=1, flags=re.I)
    if len(item) == 2 and (role == 1 or any(c.isupper() for c in item[1])):
        return False
    note = fold(raw[:start].decode()) + "@" + fold(tail)
    note = " ".join(note.split()).removesuffix(".").rstrip()
    if CORRECTION.search(note) or AMBIGUOUS_ITEM.search(note.partition(" za ")[2]):
        return False
    if role == 1:
        match = SELLER.fullmatch(note)
        return bool(match and not AMBIGUOUS_ITEM.search(match["other"] or ""))
    if role == 2:
        return bool(SOURCE.fullmatch(note) or ISSUED.fullmatch(note))
    if role == 3:
        return bool(SENT.fullmatch(note))
    # A bare name or document header alone is not evidence of the issuer.
    return False


class Policy(ObservedPolicy):
    def _parse(self, text, city, source):
        fields, proof = super()._parse(text, city, source)
        if not city and proof and fields[1] in (1, 2, 3, 4) and not fields[2]:
            if not _appropriate(text, fields[1], proof):
                fields[2] = 4
        return fields, proof
