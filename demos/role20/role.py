"""AIM Lab. Wariant 2. Rozdziel czynność i cel od nazw ulic oraz odpadów."""

from pathlib import Path
import hashlib
import json
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aim_lang.assistant.semantic import SemanticStudent, normalize
from demos.semantyka20.odbior_proba import SEEDS

LABELS = ("termin_odbioru", "termin_wystawienia", "ilosc")
TRAIN = [dict(text=text, intent=label) for label, rows in SEEDS.items() for text in rows]
ASK = "ASK"


def tokenize(text):
    s = unicodedata.normalize("NFD", normalize(text).replace("ł", "l"))
    return re.findall(r"[^\W_]+", "".join(c for c in s if not unicodedata.combining(c)))


def parts(text):
    words = tokenize(text)
    q = " ".join(words)
    def has(pattern):
        return any(re.fullmatch(pattern, word) for word in words)

    # Jawna konfiguracja zakresu. Brak wskazania dnia lub ulicy nie blokuje samego celu.
    bad = has("nie|nigdy|nic|bez|ani|zamiast|oprocz|poza|jezeli|jesli|gdyby|chyba|wyjatk.*|zalezy")
    bad |= has("lut(y|ego|ym)|mar(zec|cu|ca)|kwiet.*|maj(a|u)?|czerwc.*|lipiec|lipcu|lipca|sierp.*|wrze.*|pazdz.*|listop.*|grudz.*")
    bad |= any(re.fullmatch("20[0-9]{2}", w) and w != "2027" for w in words)
    bad |= has("plastik.*|metale?|zmieszan.*|bater.*|gabary.*|segreg.*|wrzuc.*|wyrzuc.*|oplata|koszt.*|cena|kolor.*|zaplac.*")
    bad |= has("lipow.*") and has("sosnow.*")
    bad |= any(w in ("ul", "ulicy", "ulica", "ulice") and not words[j+1].startswith(("lipow", "sosnow"))
               for j, w in enumerate(words[:-1]))
    bad |= has("brzozow.*|debowa|debowej|klonow.*|kwiatow.*|lesn.*|poln.*")
    timed = has("kiedy|termin.*|ktorego|godzin.*|ktorej|dnia|dzien|harmonogram.*|jakiego|date|data|dacie|daty|porze|pory")
    pickup = has("odbi.*|odbier.*|przyjad.*|przyje.*|wywoz.*|zab.*|zbior.*|zbier.*|podjad.*|oproz.*|smieciark.*|firma|ekipa|zgar.*|wpad.*|biora|wezm.*|podje.*")
    prepare = has("wystaw.*|wyloz.*|wynies.*|wynos.*|wyciag.*|wyprowadz.*|wyciagn.*|przygot.*|postawi.*|ustawi.*|podstaw.*|wytocz.*")
    amount = has("ile|ilos.*|limit.*|liczb.*|maks.*|kilogram.*|kg|litrow|pojemnosc.*|duzo|wiele|sztu.*|ton.*")
    amount |= has("jeden|dwa|trzy|cztery|piec|[1-9]") and has("worki|workow|pojemnik.*|kub.*|kosz.*")
    before = has("wczesniej|uprzedni.*") and prepare
    if before:
        timed, amount = True, False
    multi = (timed and amount) or (prepare and pickup and not has("przed|do|zanim"))
    # "ile mogę wystawić" dotyczy limitu. "kiedy wystawić przed odbiorem" dotyczy przygotowania.
    if prepare and pickup and has("przed|zanim"):
        pickup = False
    bad |= bool(multi or re.search(r" (oraz|i|a) (kiedy|ile|jaki limit|o ktorej|ktorego dnia) ", " "+q+" "))
    object_hint = has("papier.*|makul.*|szkl.*|bio.*|odpad.*|smiec.*|tektur.*|karton.*|butel.*|traw.*|organiczn.*|gazet.*|kub.*|work.*|pojemn.*|kosz.*|resztk.*")
    return bad, timed, pickup, prepare, amount, object_hint


def vector(text):
    bad, time, collect, prepare, limit, subject = parts(text)
    # Osobne osie mają różne znaczenie niezależnie od etykiet treningowych.
    return [12 * bad, 5 * time, (2 if limit else 7) * collect,
            (2 if limit else 8) * prepare, 10 * limit, 2 * subject, 1]


def rules(text):
    bad, time, collect, prepare, limit, subject = parts(text)
    if bad:
        return None
    if limit and (collect or prepare or subject):
        return LABELS[2]
    if time and prepare:
        return LABELS[1]
    if time and collect:
        return LABELS[0]
    return None


def options(text):
    """Przy jednym dopytaniu użytkownik może też odrzucić obie propozycje."""
    bad, time, collect, prepare, limit, _ = parts(text)
    if bad:
        return []
    scores = [2 * time + 3 * collect, 2 * time + 3 * prepare, 4 * limit]
    return sorted(LABELS, key=lambda x: -scores[LABELS.index(x)])[:2]


def models(questions):
    unique = {normalize(t): t for t in [*(r["text"] for r in TRAIN), *questions]}
    obj = SemanticStudent(TRAIN, vectors={t: vector(t) for t in unique.values()})
    return SemanticStudent(TRAIN), obj


def predict(questions):
    old, new = models(questions)
    outputs = []
    for q in questions:
        rule = rules(q)
        updated = None if parts(q)[0] else new.predict(q)
        agree = rule if rule == updated else None
        outputs.append(dict(text=q, frozen=old.predict(q), rules=rule, roles=updated,
                            agree=agree, choices=options(q) if not agree else []))
    return outputs


def score(rows):
    assert all(r["intent"] in LABELS+(ASK, None) for r in rows)
    texts = [row["text"] for row in rows]
    assert len(set(map(normalize, texts))) == len(texts)
    report = predict(texts)
    truth = [row["intent"] or ASK for row in rows]
    tests = ["frozen", "rules", "roles", "agree", "one_choice"]
    for row, y in zip(report, truth):
        # Symulacja po predykcji. Tylko ten krok używa etykiety, nigdy dobór opcji.
        row["one_choice"] = row["agree"] or (y if y in row["choices"] else None)
        row["truth"] = y
    summary = {}
    for test in tests:
        values = [row[test] or ASK for row in report]
        summary[test] = dict(correct=sum(y != ASK and v == y for y, v in zip(truth, values)),
                             wrong_intent=sum(y != ASK and v != ASK and v != y for y, v in zip(truth, values)),
                             false_positive=sum(y == ASK and v != ASK for y, v in zip(truth, values)),
                             missed=sum(y != ASK and v == ASK for y, v in zip(truth, values)))
    repeats = set(map(normalize, texts)) & {normalize(r["text"]) for r in TRAIN}
    return dict(total=len(rows), answerable=sum(y != ASK for y in truth), repeats=sorted(repeats),
                clarifications=sum(bool(r['choices']) for r in report), summary=summary, report=report)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for path in [Path(__file__), ROOT/"aim_lang/assistant/semantic.py", ROOT/"demos/semantyka20/odbior_proba.py"]:
            print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
        for s in models([]):
            print(hashlib.sha256(b"".join(v.tobytes() for p in s._layers for v in p)).hexdigest())
    else:
        samples = []
        for name in sys.argv[1:]:
            samples.extend(json.loads(Path(name).read_text("utf-8-sig")))
        print(json.dumps(score(samples), ensure_ascii=False))
