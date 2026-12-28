"""Ostrożna kontrola roli w projekcie. Nie zmienia zamrożonej obserwacji AIM 17."""
import re

from aim_reader17 import ISSUER, ROLE_END, Policy as ObservedPolicy, fold

FIELD = re.compile(r"(?<!\d)\.|\.(?!\d)|[,;!?\r\n]|\s[-–—]\s|\s+(?:i|a|ale|natomiast|oraz)\s+", re.I)
SALE = re.compile(r"\b(?:faktur\w*|rachun\w*|paragon\w*|not[aye]|fv|wz)\b")
OTHER = re.compile(r"\b(?:zamowien\w*|reklamacj\w*|projekt\w*|zlecen\w*|zgloszen\w*|"
                   r"zapytan\w*|wniosk\w*|wniosek|formularz\w*|podani\w*|ofer\w*|prosb\w*)\b")
CLAIM = re.compile(r"\b(?:"+ISSUER+r"|wystaw(?:il\w*|ion\w*|ia\w*)|sprzedaje|"
                   r"(?:przy|prze|wy|nade|do)sla\w*|sporzadz\w*|"
                   r"(?:faktur\w*|rachun\w*|paragon\w*|not[aye]|fv|wz) od)\b")
SUBJECT = re.compile(r"\b(?:nabywc\w*|platnik\w*|odbiorc\w*|klient\w*|adresat\w*|"
                     r"zaplac\w*|zamawiajac\w*|transport\w*)\b")


def _words(text):
    return " ".join(re.findall(r"[a-z0-9]+", fold(text)))


def _appropriate(text, role, proof):
    start, end = proof["span"]
    raw = text.encode("utf-8")
    before, after = raw[:start].decode(), raw[end:].decode()
    left = _words(FIELD.split(before)[-1])
    right = _words(FIELD.split(after)[0])
    clause = left+" "+right
    # Inne pole nie może dostarczyć brakującego związku roli ani przedmiotu.
    if len(CLAIM.findall(_words(before+" "+after))) > len(CLAIM.findall(clause)):
        return False
    if len(CLAIM.findall(clause)) > 1 or SUBJECT.search(clause):
        return False
    if role == 1:
        return bool(re.search(r"\b"+ISSUER+ROLE_END, left) or
                    re.match(r"(?:(?:to|jest|jako) )?"+ISSUER+r"\b", right))
    if role in (2, 3):
        return bool(SALE.search(clause) and not OTHER.search(clause))
    # Samodzielna pełna nazwa prawna lub nagłówek z dokumentem sprzedaży.
    return not left and (not right or bool(SALE.search(right)))


class Policy(ObservedPolicy):
    def _parse(self, text, city, source):
        fields, proof = super()._parse(text, city, source)
        if not city and proof and fields[1] in (1, 2, 3, 4) and not fields[2]:
            if not _appropriate(text, fields[1], proof):
                fields[2] = 4
        return fields, proof
