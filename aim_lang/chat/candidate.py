"""Jedna ograniczona próba N+1 obok aktywnego czatu, bez ścieżki samoczynnego awansu."""
from dataclasses import dataclass, replace
from hashlib import sha256
from math import ceil, isfinite
import re
from time import monotonic, perf_counter_ns

import numpy as np

from .model import (ENGINES, RULE_ID, RULES, WIDTH, cases, encoded, key,
                            predict, valid_phrase)
from .memory import MAX_GRANTS
from aim_lang.core.contracts import load_tensors


@dataclass(frozen=True)
class Limits:
    rounds: int = 1
    examples: int = MAX_GRANTS
    seconds: float = 5.0
    payload_bytes: int = 1024 * 1024

    def check(self, count):
        for value, maximum in ((self.rounds, 1), (self.examples, MAX_GRANTS),
                               (self.payload_bytes, 1024 * 1024)):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError("Przekroczony limit rund, danych lub pamięci.")
        if (type(self.seconds) not in (int, float) or not isfinite(self.seconds)
                or not 0 < self.seconds <= 10 or count > self.examples):
            raise ValueError("Przekroczony limit czasu lub danych.")


def separate_words(training, checks):
    """Jedna cecha może zawierać kilka słów. Trzymamy wszystkie jej użycia razem."""
    learned = set(training)
    for question in checks:
        text = " ".join(re.findall("[a-z]+", key(question)))
        if any(f" {phrase} " in f" {text} " for phrase in learned):
            raise ValueError("Przeciek grupy uczącej do kontroli, również w parafrazie.")


def payload(version):
    return sum(map(len, (version.raw, *version.pair, encoded(version.lessons))))


def check_update(before, after, pairs):
    """Niezależna kontrola całego tensora i słownika, nie tylko odczytanych odpowiedzi."""
    if (after.parent_key != before.key or after.lessons[:len(before.lessons)] != before.lessons
            or [(w, y) for w, y, _ in after.lessons[len(before.lessons):]] != pairs):
        raise ValueError("Zmieniona historia w kandydatach.")
    old, new = load_tensors(before.raw), load_tensors(after.raw)
    expected = old["weight"].copy()
    for _, label, column in after.lessons[len(before.lessons):]:
        if np.any(expected[:, column]):
            raise ValueError("Zajęta kolumna.")
        expected[0, column], expected[label, column] = -1, 1
    if (set(new) != {"weight", "bias"} or expected.tobytes() != new["weight"].tobytes() or
            old["bias"].tobytes() != new["bias"].tobytes()):
        raise ValueError("Niedozwolona zmiana wag.")
    # Wykonaj ponownie wszystkie stare, niezmienione i nowe przypadki w obu formatach.
    for version in (before, after):
        expected = np.zeros(WIDTH + 5, np.uint8)
        expected[list(version.columns)] = version.labels
        for model in (version.model, version.onnx):
            if not np.array_equal(predict(model, cases()), expected):
                raise ValueError("Program nie przeszedł kontroli.")


def _cost(model, trials, check):
    p95 = {}
    for engine in ENGINES:
        readings = []
        for _ in range(2):
            for terms, topic, _ in trials:
                check()
                start = perf_counter_ns()
                model.classify(terms, topic, engine)
                readings.append(perf_counter_ns() - start)
        p95[engine] = sorted(readings)[ceil(.95 * len(readings))-1]
    return {"bytes": payload(model), "p95_ns": p95}


def _difference(before, after, trials):
    fixed = broken = refused_n = refused_next = 0
    for terms, topic, wanted in trials:
        n, nxt = (v.classify(terms, topic, "onnx") for v in (before, after))
        for v, result in ((before, n), (after, nxt)):
            if (v.classify(terms, topic, "safetensors") != result or
                    v.classify(terms, topic, "dictionary") != result):
                raise ValueError("Słownik i oba formaty modelu zwróciły różne etykiety.")
        fixed += n != wanted and nxt == wanted
        broken += n == wanted and nxt != wanted
        refused_n += n == 0
        refused_next += nxt == 0
    return {"count": len(trials), "fixed": fixed, "broken": broken,
            "refused": [refused_n, refused_next]}


def train_candidate(active, profile, limits=Limits(), *, cancelled=lambda: False):
    """Trening tylko z potwierdzonych fragmentów. Nie przyjmuje danych ani kodu z plików."""
    start = monotonic()
    profile.refresh()
    grants = profile.rows("grant")
    if not grants:
        raise ValueError("Brak przykładów z odrębną zgodą na próbę N+1.")
    limits.check(len(grants))
    if profile.lessons != active.lessons or any(
        g["origin"] != "operator" or g["version"] != active.key
        or not valid_phrase(g["word"]) or not profile.aliases.keys().isdisjoint(g["word"].split()) for g in grants
    ):
        raise ValueError("Źródło lub wersja zgody nie odpowiada N. Wycofaj i potwierdź ponownie.")
    pairs = [(g["word"], g["label"]) for g in grants]
    # Koszt binarnych ładunków i buforów kontroli. Pamięć bibliotek jest poza tym budżetem.
    scratch = 2 * cases().nbytes + 3 * 5 * WIDTH * 4 + len(encoded(grants))
    # Oba grafy mają te same wymiary i surowe tablice stałej długości. Przed treningiem
    # rezerwujemy też miejsce na nazwy, etykiety, indeksy i separatory JSON nowych cech.
    size = 2 * payload(active) + scratch + sum(len(word) + 12 for word, _ in pairs)

    def check():
        if cancelled() or monotonic() - start >= limits.seconds:
            raise ValueError("Próba N+1 przerwana lub przekroczono limit czasu.")
        if size > limits.payload_bytes:
            raise ValueError("Przekroczony limit pamięci ładunków.")
        if (profile.header["rules"] != RULE_ID or sha256(encoded(RULES)).hexdigest() != RULE_ID):
            raise ValueError("Zmieniona stała reguła.")

    check()
    controls = [({word}, True, label) for word, label in zip(active.names, active.labels)]
    controls.extend([({w}, False, 0) for w in active.names])
    controls.extend([({active.names[0], w}, True, 0) for w in active.names[1:]])
    controls.append((set(), True, 0))
    separate_words((w for w, _ in pairs), (" ".join(terms) for terms, _, _ in controls))
    train = [({word}, True, label) for word, label in pairs]
    shadow = active.with_words(pairs)
    size = payload(active) + payload(shadow) + scratch
    check()
    check_update(active, shadow, pairs)
    replay = _difference(active, shadow, train)
    regressions = _difference(active, shadow, controls)
    if replay["fixed"] != len(train) or regressions["broken"]:
        raise ValueError("Kontrola zmian odrzuciła próbę.")
    report = {
        "parent": active.key, "version": shadow.key, "rules": RULE_ID,
        "rounds": 1, "training": replay, "controls": regressions,
        "active": _cost(active, controls, check), "candidate": _cost(shadow, controls, check),
        "counted_bytes": size, "participants": 0, "promotion": False,
    }
    check()
    if profile.refresh() or grants != profile.rows("grant"):
        raise ValueError("Stan zgód zmienił się podczas pracy. Zatrzymano próbę.")
    return replace(shadow, provisional=True), report


def describe(report):
    if not report:
        return "Brak raportu. Uruchom /kandydat po osobnej zgodzie."
    lines = [f"N {report['parent'][:12]} → N+1 {report['version'][:12]} · jedna runda, bez podmiany"]
    for title, name in (("Powtórka nauki", "training"), ("Kontrole słownika", "controls")):
        row = report[name]
        lines.append(f"{title} ({row['count']}) · naprawione {row['fixed']} · zepsute {row['broken']} · "
                     f"odmowy {row['refused'][0]} → {row['refused'][1]}")
    old, new = report["active"], report["candidate"]
    lines.append(f"Ładunki {old['bytes']} → {new['bytes']} B · z buforami {report['counted_bytes']} B")
    for engine in ENGINES:
        lines.append(f"p95 wyboru pola ({engine}) {old['p95_ns'][engine]/1000:.2f} → "
                     f"{new['p95_ns'][engine]/1000:.2f} µs")
    lines.append("Próba techniczna. Brak badania uczestników. Awans ogólny zablokowany.")
    return "\n".join(lines)
