"""Observation only. Learn repeated supplier phrases from opt-in project corrections."""
from collections import Counter, defaultdict
from itertools import pairwise
import re
import unicodedata


def words(s):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", s).casefold())


def skeleton(s):
    return re.sub(r"\d+", "#", " ".join(words(s)))


def spans(text, phrase):
    """Report original UTF-8 byte offsets, including combining marks in the quote."""
    marks = list(re.finditer(r"[^\W_][\w\u0300-\u036f]*", text))
    for a, b in pairwise(marks):
        if words(text[a.start():b.end()]) == list(phrase):
            return [len(text[:a.start()].encode()), len(text[:b.end()].encode())]
    return None


def blocked(text):
    # Closed, conservative punctuation and vocabulary guard for a Polish experiment.
    if len(text) > 1024 or any(not (c.isalnum() or c in " .,:;-/()") for c in text):
        return True
    negatives = {"bez", "ani", "ale", "lub", "albo", "żadna", "mylnie", "inny", "inna",
                 "tylko", "zamiast", "pomyłka", "wyklucz", "błędnie", "odrzuć", "cytat",
                 "nigdy", "brak", "rzekomo", "chyba", "może", "podobne", "wątpliwe",
                 "odbiorca", "klient", "kupujący", "nabywca", "odwołaj", "anuluj", "no", "not"}
    return any(t in negatives or t.startswith(("nie", "błęd", "ignor", "wyklucz")) for t in words(text))


def baseline(text):
    # Prior directory requires a standalone exact legal name.
    return {"alfa druk gmbh": "ALFA", "beta papier gmbh": "BETA"}.get(text.strip().casefold(), "ASK")


class Observer:
    """No file I/O and no actions. The caller supplies only consented examples."""

    def __init__(self, examples):
        groups, lookup = defaultdict(Counter), defaultdict(set)
        for row in examples:
            name, text = row["expected"], row["text"]
            if name not in ("ALFA", "BETA") or not text.strip() or blocked(text):
                raise ValueError("Oczekiwano jednoznacznej korekty ALFA albo BETA.")
            key = " ".join(words(text))
            if key in lookup:
                raise ValueError("Powtórzona lub sprzeczna korekta.")
            lookup[key].add(name)
            groups[name].update(set(pairwise(words(text))))
        self.lookup = {k: next(iter(v)) for k, v in lookup.items()}
        self.rules = {}
        for label, counts in groups.items():
            for pair, n in counts.items():
                if n >= 3 and not any(pair in g for other, g in groups.items() if other != label):
                    self.rules[pair] = label

    def observe(self, text):
        base = baseline(text)
        result = dict(N0=base, dictionary=base, N1=base, reason="Katalog", span=None)
        if base != "ASK":
            return result
        if blocked(text):
            return dict(result, reason="Niepewny kontekst lub zapis")
        tokens = words(text)
        result["dictionary"] = self.lookup.get(" ".join(tokens), "ASK")
        hits = [pair for pair in pairwise(tokens) if pair in self.rules]
        if len(hits) != 1:
            return dict(result, reason="Brak jednej rozstrzygającej pary słów")
        hit = hits[0]
        if any(set(pair) & set(tokens) for pair, label in self.rules.items() if label != self.rules[hit]):
            return dict(result, reason="Fragment drugiej nazwy")
        where = spans(text, hit)
        if where is None:
            return dict(result, reason="Brak cytatu")
        return dict(result, N1=self.rules[hit], span=where, reason=" ".join(hit))
