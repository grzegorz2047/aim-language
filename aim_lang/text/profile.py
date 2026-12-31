"""AIM 9. Profil polski, zakresy UTF-8 i granice danych uczących."""
from dataclasses import dataclass
from hashlib import sha256
import re
import unicodedata

POLISH = "ąćęłńóśżź"
ASCII = "acelnoszz"
ALPHABET = "abcdefghijklmnopqrstuvwxyz" + POLISH
STRIP = str.maketrans(POLISH + POLISH.upper(), ASCII + ASCII.upper())
LOWER = str.maketrans(ALPHABET.upper(), ALPHABET)
MAX_CHARS = 100_000
WORD = re.compile("[" + ALPHABET + ALPHABET.upper() + "]+")
# Kod, sieć, identyfikatory i wyrazy ze znakami łączonymi stanowią bariery okna.
PROTECTED = re.compile(
    r"\x60{3}[\s\S]*?(?:\x60{3}|\Z)|\x60[^\x60\n]*(?:\x60|(?=\n|\Z))"
    r"|(?:https?://|ftp://|www\.)\S+|\S+@\S+|(?:[\w-]+\.)+[a-z]{2,}(?:/\S*)?"
    r"|[#@][\w-]+|\w+[\u0300-\u036f][\w\u0300-\u036f]*|\w+", re.I)
END = re.compile(r"[.?!…\r\n]")
BOUND = "0-9_" + ALPHABET
TIME = re.compile(rf"(?<![{BOUND}])(?:(?:[01]?[0-9]|2[0-3]):[0-5][0-9]"
                  r"|(?:0?[1-9]|[12][0-9]|3[01])[./](?:0?[1-9]|1[0-2])(?:[./][0-9]{2,4})?)"
                  rf"(?![{BOUND}])")
FEATURE = re.compile("[" + ALPHABET + "]+")
FLAGS = ("question_mark", "interrogative", "task", "command", "promise", "necessary",
         "decision", "choice", "done", "negation", "time", "numeric_time",
         "infinitive", "request", "info", "cancelled")


def plain(word):
    return word.translate(STRIP)


def normalized(text):
    return unicodedata.normalize("NFC", text).translate(LOWER)


def verify(text):
    if not isinstance(text, str) or "\0" in text or len(text) > MAX_CHARS:
        raise ValueError(f"Wymagany tekst bez NUL do {MAX_CHARS} znaków.")
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("Tekst nie jest poprawnym UTF-8.") from None


def flags(sentence, lexicon):
    """16 flag Lab 06. Czas oznacza wzmiankę, nie datę sprawdzoną w kalendarzu."""
    sentence = normalized(sentence)
    words = FEATURE.findall(sentence)
    vocab = set(words)
    out = [0]*16
    out[0] = int("?" in sentence)
    out[1] = int(bool(words) and words[0] in lexicon["interrogative"])
    for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15):
        out[i] = int(not vocab.isdisjoint(lexicon[FLAGS[i]]))
    out[11] = int(bool(TIME.search(sentence)))
    out[12] = int(any(len(w) >= 4 and w.endswith("ć") for w in words))
    return out


@dataclass(frozen=True)
class Token:
    start: int
    end: int
    original: str
    key: str
    context: tuple[str, ...]


def words(text):
    """Okna dwóch sąsiadów po każdej stronie. Zakresy w bajtach oryginału."""
    verify(text)
    group = []
    previous = offset = 0

    def flush():
        keys = ["", ""] + [item[3] for item in group] + ["", ""]
        for i, item in enumerate(group):
            yield Token(*item, (keys[i], keys[i+1], keys[i+3], keys[i+4]))
        group.clear()

    for match in PROTECTED.finditer(text):
        gap = text[previous:match.start()]
        offset += len(gap.encode("utf-8"))
        value = match.group()
        stop = offset + len(value.encode("utf-8"))
        if len(value) > 80 or not WORD.fullmatch(value):
            yield from flush()
        else:
            if END.search(gap):
                yield from flush()
            group.append((offset, stop, value, plain(value).lower()))
        previous, offset = match.end(), stop
    yield from flush()


def editable(before, after):
    return (isinstance(after, str) and len(after) == len(before)
            and WORD.fullmatch(after) is not None and plain(after) == plain(before)
            and all(a == b or a == plain(a) for a, b in zip(before, after)))


def recase(before, variant):
    return "".join(b.upper() if a.isupper() else b for a, b in zip(before, variant))


def edits(text, selected):
    """Sprawdź niezależnie od rankingu, nawet gdy wejściowy JSON zmieniono ręcznie."""
    raw = verify(text)
    revision = sha256(raw).hexdigest()
    permitted = {(t.start, t.end): t.original for t in words(text)}
    checked = []
    for row in selected:
        if not isinstance(row, dict):
            raise ValueError("Niepoprawny zapis zmiany.")
        start, end = row.get("start"), row.get("end")
        if type(start) is not int or type(end) is not int or (start, end) not in permitted:
            raise ValueError("Zmiana nie obejmuje całego dozwolonego słowa w UTF-8.")
        original, value = permitted[start, end], row.get("replacement")
        if row.get("source_hash") != revision or row.get("original") != original:
            raise ValueError("Tekst zmienił się. Ponów analizę na aktualnym oryginale.")
        if not editable(original, value):
            raise ValueError("Możesz tylko dodać brakujące polskie znaki bez zmiany wielkości liter.")
        checked.append((start, end, value.encode("utf-8")))
    out, stop = bytearray(), 0
    for start, end, value in sorted(checked):
        if start < stop:
            raise ValueError("Nakładające się zmiany.")
        out.extend(raw[stop:start])
        out.extend(value)
        stop = end
    out.extend(raw[stop:])
    return out.decode("utf-8")


def apply_edits(text, selected):
    """Przyjmij tylko jawnie wybrane podpowiedzi. Ręczne korekty obsługuje edits()."""
    picked = list(selected)
    for row in picked:
        if (not isinstance(row, dict) or row.get("state") != "SUGGEST"
                or row.get("replacement") != row.get("suggestion")):
            raise ValueError("Wybierz SUGGEST lub zapisz własną korektę ręczną.")
    return edits(text, picked)


def key(text):
    return " ".join(re.sub(r"\d+", "0", w) for w in re.findall(
        r"[^\W_]+", plain(unicodedata.normalize("NFC", text)).casefold()))


def _fingerprints(text):
    parts = key(text).split()
    if not parts:
        return set()
    signatures = {sha256(" ".join(parts).encode()).digest()}
    if len(parts) >= 6:
        # Stały koszt dla długich wierszy. Pomijamy po jednym tokenie na dwóch
        # krańcach i w środku krótkich zdań.
        for i in range(len(parts)) if len(parts) <= 128 else (0, len(parts)-1):
            signatures.add(sha256(" ".join(parts[:i] + parts[i+1:]).encode()).digest())
    return signatures


def unique_lines(lines, *, exclude=()):
    seen = set()
    for text in exclude:
        seen.update(_fingerprints(text))
    result = []
    for text in lines:
        text = unicodedata.normalize("NFC", text).strip()
        signatures = _fingerprints(text)
        if signatures and seen.isdisjoint(signatures):
            result.append(text)
            seen.update(signatures)
    return result


def check_splits(train, valid):
    train, valid = list(train), list(valid)
    if not train or not valid:
        raise ValueError("Potrzebne są osobne, niepuste dane uczące i kontrolne.")
    seen = set()
    for group in (train, valid):
        for text in group:
            verify(text)
            sig = _fingerprints(text)
            if not sig or not sig.isdisjoint(seen):
                raise ValueError("Pusty, powtórzony lub zbyt podobny przykład. Rozdziel dane.")
            seen.update(sig)
