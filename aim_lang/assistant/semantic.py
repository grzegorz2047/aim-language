"""AIM Lab 19.2. Uczeń rozpoznaje cel pytania. Źródła i decyzje pozostają poza nim."""

from hashlib import sha256
import json
from math import isfinite, isqrt
from pathlib import Path
import re
import unicodedata

import numpy as np

from aim_lang.core.contracts import Contract
from aim_lang.frames.ir import logits
from aim_lang.core.models import export_classifier, load_classifier

MAX_LESSONS = 128
MAX_INTENTS = 32
WIDTH = 256
# 192 składowe do porównania, 1 flaga ostrożności i 8 bitów numeru znanej lekcji.
# Pozostałe składowe obejmują słowa i krótkie sekwencje znaków.
_VECTOR = WIDTH - 9
_MIN_DOT = 1843  # 0,45 * 64²
_MARGIN = 320
_ENCODER = "aim.pl-en.1"
_TABLE = "aim.encoded.1"
_FILES = ("intencje.safetensors", "intencje.onnx")

# Mały, jawny słownik pojęć. Żaden numer pojęcia nie jest numerem odpowiedzi.
_GROUPS = (
    "kiedy termin data daty date dates when dzien dnia day time godzina godzinie",
    "gdzie gdziez miejsce miejscu sala sali where location room address adres",
    "koszt koszty kosztuje oplata oplaty oplat cena ceny zaplace price cost costs fee",
    "ile ilosc liczba many much count quantity",
    "pojemnik pojemnika kubel kosz bin container",
    "odbior odbioru odbiora zabiora zabieraja odbieraja przyjada pick pickup collection collect",
    "wystawic wystawienie wystawienia wystawiam wystawie put",
    "makulatura makulature makulatury papier papieru paper",
    "szklo szkla szklane glass",
    "bio bioodpady bioodpadow organic compost",
    "oddac zwrot zwrotu zwracam return refund",
    "wyslac wysylka wysylki wysylke dostawa dostawy delivery shipping",
    "zapisy zapisac zgloszenie rejestracja rejestracji registration enroll",
    "spotkanie spotkania spotykamy meeting",
    "zajecia zajeciach zajec zajeciami kurs kursu course classes class",
    "warsztat warsztaty warsztatow workshop workshops",
    "ksiazka ksiazke ksiazki book books",
    "otwarte otwieraja otwarcia otwarta otwarty open opens opening",
    "zamkniecia zamkniety zamknieta zamykaja close closed closes closing",
    "jak sposob how",
    "kto komu kogo who whom",
    "czy mozna moge can may",
    "godzin godziny godzine hours hour",
    "dni dniach dob days",
    "zlotych zl pln",
    "kilogramow kg kilogram kilograms",
    "od from",
    "do until",
    "przed before",
    "po after",
)
_CONCEPT = {word: i for i, group in enumerate(_GROUPS) for word in group.split()}
_RESTRICTED = set("nie nigdy bez oprocz poza jezeli jesli chyba not never no except if unless".split())


def normalize(text):
    """Ta sama normalizacja przed lekcją, wyszukaniem i eksportem."""
    if not isinstance(text, str) or not 1 <= len(text) <= 512 or not text.isprintable():
        raise ValueError("Pytanie wymaga 1…512 widocznych znaków.")
    result = " ".join(unicodedata.normalize("NFC", text).casefold().split())
    if not result:
        raise ValueError("Pytanie nie może być puste.")
    return result


def _digest(data):
    return sha256(data).hexdigest()


def _key(text):
    return _digest(normalize(text).encode("utf-8"))


def _json(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def _scaled(values):
    # Zaokrąglamy w dół na liczbach całkowitych. Norma kodu nigdy nie przekracza 64.
    total = sum(v * v for v in values) or 1
    return bytes(isqrt((v * 64) ** 2 // total) for v in values)


def _words(text):
    folded = unicodedata.normalize("NFD", normalize(text).replace("ł", "l"))
    return re.findall(r"[^\W_]+", "".join(c for c in folded if not unicodedata.combining(c)))


def _encode(words):
    # Liczby i pojedyncze wyrazy nie tworzą trwałych identyfikatorów źródeł.
    bins = [0] * _VECTOR
    for word in words:
        if word in _CONCEPT:
            bins[_CONCEPT[word]] = 10
        if len(word) >= 2:
            index = int(_digest(word.encode())[:8], 16)
            bins[32 + index % 120] = 4
        for i in range(len(word) - 2):
            index = int(_digest(word[i:i+3].encode())[:8], 16)
            bins[152 + index % (_VECTOR - 152)] = 1
    return _scaled(bins)


def _external(vectors):
    if not isinstance(vectors, dict) or not 1 <= len(vectors) <= 2048:
        raise ValueError("Tabela wektorów wymaga 1…2048 wpisów.")
    result = {}
    width = None
    for text, values in vectors.items():
        key = _key(text)
        if (key in result or not isinstance(values, (tuple, list)) or not 1 <= len(values) <= 96
                or len(values) != (width or len(values))
                or not all(type(v) in (float, int) and -1e6 <= v <= 1e6 and isfinite(v) for v in values)):
            raise ValueError("Każdy tekst wymaga jednego wektora tej samej długości 1…96.")
        width = len(values)
        scale = max(map(abs, values))
        if not scale:
            raise ValueError("Wektor zerowy nie określa kierunku.")
        ints = [round(v / scale * 65536) for v in values]
        # AIM dostaje bajty. Znak zachowujemy w osobnych kanałach + i −.
        bins = [max(0, v) for n in ints for v in (n, -n)]
        result[key] = _scaled(bins).ljust(_VECTOR, b"\0")
    return result


def _annotation(intent):
    if intent is not None and (not isinstance(intent, str) or not 1 <= len(intent) <= 96
                               or not intent.isprintable() or intent.strip() != intent):
        raise ValueError("Intencja wymaga 1…96 znaków lub null dla odmowy.")
    return intent


def _bits(i):
    return [(i >> bit) & 1 for bit in range(8)]


def _train(samples, targets, classes):
    """Ucz wagi głosów na pomyłkach, bez losowania i bez zapisywania treści rozmów."""
    n = len(samples)
    width = max(1, n * 2)
    w = np.zeros((width, WIDTH), np.float32)
    b = np.zeros(width, np.float32)
    out = np.zeros((max(2, classes), width), np.float32)
    bias = np.zeros(len(out), np.float32)
    bias[0] = _MARGIN
    if n:
        x = np.asarray([list(row) for row in samples], dtype=np.int32)
        # ReLU porównuje ze wszystkimi wzorcami, bliskie negatywy też mają głos.
        affinity = np.maximum(0, x @ x.T - _MIN_DOT)
        same = np.equal.outer(targets, targets)
        signed = np.where(same, affinity, -affinity)
        alpha = np.ones(n, dtype=np.int32)
        for _ in range(4):
            alpha += (signed @ alpha <= _MARGIN)
        w[:n, :_VECTOR] = x
        w[:n, _VECTOR] = -4096  # negacja/warunek w pytaniu wyłącza podobieństwo
        b[:n] = -_MIN_DOT
        for j, target in enumerate(targets):
            if target:
                out[target, j] = 2 * alpha[j]
            out[1:, j] -= alpha[j]
            # Oddzielna ścieżka zatwierdzona. ReLU(1 - odległość Hamminga).
            code = np.array(_bits(j + 1), np.int32)
            w[n+j, -8:] = 2 * code - 1
            b[n+j] = 1 - int(code.sum())
            # 128 * 5 * (4096 - 1843) < 2²¹. Zatwierdzony cel zawsze przeważa.
            out[target, n+j] = 2**22
    return ((w, b), (out, bias))


class SemanticStudent:
    """Klasyfikator celów z odmową None i osobnym sprawdzaniem dokładnych lekcji."""

    def __init__(self, lessons, *, vectors=None):
        self._vectors = _external(vectors) if vectors is not None else {}
        self._known = {}
        self._examples = {}
        for lesson in lessons:
            if not isinstance(lesson, dict) or not {"text", "intent"} <= lesson.keys():
                raise ValueError("Lekcja wymaga pól text i intent.")
            text = lesson["text"]
            key, label = _key(text), _annotation(lesson["intent"])
            if key in self._known and self._known[key] != label:
                raise ValueError("To samo pytanie ma sprzeczne lekcje.")
            if self._vectors and key not in self._vectors:
                raise ValueError("Brak wektora dla lekcji.")
            self._known[key] = label
            self._examples[key] = self._vector(text, key)
            if len(self._known) > MAX_LESSONS:
                raise ValueError("Maksymalnie 128 różnych lekcji.")
        self._build()

    def _vector(self, text, key):
        if self._vectors:
            return self._vectors.get(key, bytes(_VECTOR))
        return _encode(_words(text))

    def _build(self):
        ordered = sorted(self._known)
        self._ids = {key: i for i, key in enumerate(ordered, 1)}
        self.labels = [None] + sorted(set(self._known.values()) - {None})
        if len(self.labels) > MAX_INTENTS + 1:
            raise ValueError("Maksymalnie 32 różne intencje.")
        self._layers = _train([self._examples[k] for k in ordered],
                              [self.labels.index(self._known[k]) for k in ordered], len(self.labels))
        self._spec = {
            "version": 1, "encoder": _TABLE if self._vectors else _ENCODER,
            "labels": self.labels,
            "examples": [[k, self._known[k], self._examples[k].hex()] for k in ordered],
            "vectors": {k: v.hex() for k, v in self._vectors.items()},
        }
        self.fingerprint = _digest(_json(self._spec))
        self._contract = Contract(
            [f"v{i}_{self.fingerprint[:16]}" for i in range(WIDTH)],
            ["ASK"] + (["intent=" + label for label in self.labels[1:]] or ["unused"]),
        )

    def features(self, text):
        """Zwróć dokładnie 256 bajtów dla zaimportowanego klasyfikatora AIM."""
        key = _key(text)
        guarded = bool(_RESTRICTED.intersection(_words(text)))
        return self._vector(text, key) + bytes([guarded] + _bits(self._ids.get(key, 0)))

    def exact(self, text):
        return self._known.get(_key(text))

    def predict_many(self, texts):
        rows = [self.features(t) for t in texts]
        if not rows:
            return []
        values = np.frombuffer(b"".join(rows), np.uint8).reshape(-1, WIDTH)
        indices = logits(self._layers, values, "f32").argmax(axis=1)
        return [self.labels[i] for i in indices]

    def predict(self, text):
        return self.predict_many([text])[0]

    def export(self, directory):
        """Eksportuj do nowego lub pustego katalogu. Zwróć skróty wszystkich plików."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise ValueError("Katalog eksportu musi być pusty.")
        models = export_classifier(self._layers, self._contract)
        files = dict(zip(_FILES, models, strict=True))
        digests = {name: _digest(data) for name, data in files.items()}
        files["manifest.json"] = _json(dict(self._spec, fingerprint=self.fingerprint, files=digests))
        for name, data in files.items():
            with (directory / name).open("xb") as f:
                f.write(data)
        return {name: _digest(data) for name, data in files.items()}

    @classmethod
    def load(cls, directory):
        """Odtwórz i zweryfikuj obydwa formaty przed pierwszym zapytaniem."""
        directory = Path(directory)
        for name in (*_FILES, "manifest.json"):
            path = directory / name
            if (path.is_symlink() or not path.is_file() or path.stat().st_size > 2 * 1024**2):
                raise ValueError("Brak pliku ucznia lub przekroczony limit.")
        try:
            raw = (directory / "manifest.json").read_bytes()
            info = json.loads(raw)
            if raw != _json(info) or not isinstance(info, dict):
                raise ValueError
            samples, table = info["examples"], info["vectors"]
            if (not isinstance(samples, list) or len(samples) > MAX_LESSONS
                    or not isinstance(table, dict) or len(table) > 2048):
                raise ValueError
            def decode(key, value):
                if not re.fullmatch("[0-9a-f]{64}", key):
                    raise ValueError
                row = bytes.fromhex(value)
                if len(row) != _VECTOR or sum(v*v for v in row) > 4096:
                    raise ValueError
                return row
            obj = cls.__new__(cls)
            obj._known = {k: _annotation(label) for k, label, _ in samples}
            obj._examples = {k: decode(k, v) for k, _, v in samples}
            obj._vectors = {k: decode(k, v) for k, v in table.items()}
            if table and any(obj._vectors.get(k) != v for k, v in obj._examples.items()):
                raise ValueError
            obj._build()
            digests = {name: _digest((directory/name).read_bytes()) for name in _FILES}
            if raw != _json(dict(obj._spec, fingerprint=obj.fingerprint, files=digests)):
                raise ValueError
            for name in _FILES:
                layers, contract = load_classifier(directory / name)
                if contract != obj._contract or len(layers) != len(obj._layers) or any(
                        not np.array_equal(a, b)
                        for pair, expected in zip(layers, obj._layers)
                        for a, b in zip(pair, expected)):
                    raise ValueError
            return obj
        except (ValueError, KeyError, TypeError, RecursionError, OverflowError) as exc:
            raise ValueError("Niezgodne wagi, etykiety lub enkoder ucznia.") from exc
