"""Przygotuj plik wag dla programów AIM: tablice jednej warstwy SmolLM2 i stałe wynikające z budowy sieci.

    python research/debugger/wstrzykiwanie/wagi.py
    python research/debugger/wstrzykiwanie/wagi.py --przepisz-sumy    gdy inny procesor policzył ostatni bit inaczej

Pliki powstają obok programów i nie trafiają do repozytorium. Wyuczone liczby są dokładnie te same co w modelu.
Model zapisuje je na 16 bitach, a tu mają 32 bity. To niczego nie zaokrągla.
"""

import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import uruchom
from netdbg.model import FILES, Model, _digest, fetch, rope
from netdbg.runner import Runner

HERE = Path(__file__).resolve().parent
LAYER, WORDS = 15, 16
SIGNAL, LAST, ROWS = (27, 28), 29, 8192   # Krok 3: warstwy z sygnałem, ostatnia warstwa i liczba wierszy tabeli słów.
DIRECTION = ("The capital of Italy", "The capital of France")
LEARNED = {"waga1": "n1", "waga2": "n2", "Q": "q", "K": "k", "V": "v", "O": "o", "bramka": "gate", "wejscie": "up", "zapis": "down"}
FAR = np.float32(-1e30)   # AIM nie przyjmuje nieskończoności. Po softmax ta wartość też daje dokładne zero.


def tables(model, layer=LAYER, words=WORDS):
    c = model.cfg
    half = c.head // 2
    cos, sin = rope(c, words)
    out = {name: getattr(model.layers[layer], key) for name, key in LEARNED.items()}
    return out | {
        "eps": np.array([c.eps], np.float32), "kosinus": cos.astype(np.float32), "sinus": sin.astype(np.float32),
        "kolejnosc": np.r_[half:c.head, 0:half].astype(np.int64), "znak": np.repeat(np.float32([-1, 1]), half),
        "maska": np.where(np.tri(words, dtype=bool), np.float32(0), FAR), "skala": np.array([np.sqrt(c.head)], np.float32),
        "na9": np.array([words, c.heads, c.head]), "na3": np.array([words, c.groups, c.head]),
        "grupa": np.array([model.group(h) for h in range(c.heads)]), "razem": np.array([words, c.heads * c.head])}


def difference(model, layer=LAYER, sentences=None):
    """Kierunek: stan po warstwie przy ostatnim słowie pierwszego zdania minus to samo dla drugiego.

    Zaokrąglamy do 1/64, żeby ostatnie bity nie zależały od komputera.
    """
    runner = Runner(model)

    def state(ids):
        return uruchom.layer(runner, layer, uruchom.before(runner, ids, layer, WORDS))[len(ids) - 1]
    a, b = (state(ids) for ids in (sentences or [model.encode(t) for t in DIRECTION]))
    return (np.round((a - b) * 64) / 64).astype(np.float32)


def added(heads, direction, words=WORDS):
    """Małe dane dodane w kroku 2, według pliku wag."""
    rule = {"numery": np.arange(words, dtype=np.float32)[None], "glowice": np.arange(heads, dtype=np.float32)[:, None, None]}
    direction = {"kierunek": np.asarray(direction, np.float32)}
    return {"warstwa": {}, "regula": rule, "kierunek": direction, "oba": rule | direction}


def parts(model, layers=SIGNAL + (LAST,), words=WORDS):
    """Tablice programów kroku 3, według pliku wag. Do sygnału dochodzi początek tabeli słów."""
    reading = {"waga_odczytu": model.norm, "tabela": model.emb[:ROWS]}
    return {("warstwa" if l == layers[-1] else "sygnal", l): tables(model, l, words) | ({} if l == layers[-1] else reading) for l in layers}


PATCHES = {"poprawka": "poprawka", "poprawka-srednie": "srednie", "bez-progu": "bezprogu", "bez-warunku": "bezwarunku", "krok-2": "krok2"}   # Krok 4: wersja i plik wag.


def patch_data(config):
    """Dodane dane jednej wersji z kroku 4: odpowiedź i, jeśli jest, klucz."""
    return {k: np.float32(config[k])[None] for k in ("klucz", "odpowiedz") if config[k] is not None}


def original():
    """Model z dysku, ale tylko gdy jego pliki mają oczekiwane sumy SHA-256."""
    folder = fetch()
    wrong = [f for f, digest in FILES.items() if _digest(folder / f) != digest]
    if wrong:
        sys.exit(f"Plik modelu ma inną sumę niż oczekiwana: {', '.join(wrong)}.")
    return Model.load(folder)


def pack(arrays):
    from safetensors.numpy import save
    return save({k: np.ascontiguousarray(v) for k, v in arrays.items()})


def main():
    if sys.argv[1:] not in ([], ["--przepisz-sumy"]):
        sys.exit(__doc__)
    model, wrong = original(), []
    learned = tables(model)
    saved = json.loads((HERE / "regula" / "kierunek.json").read_text("utf-8"))["liczby"]
    files = [("petla", "warstwa", LAYER, learned)]
    files += [("regula", k, LAYER, learned | v) for k, v in added(model.cfg.heads, saved).items()]
    files += [("wyjscie", k, l, v) for (k, l), v in parts(model).items()]
    settings = json.loads((HERE / "poprawka" / "ustawienia.json").read_text("utf-8"))
    files += [("poprawka", PATCHES[v], c["warstwa"], tables(model, c["warstwa"]) | patch_data(c)) for v, c in settings.items()]
    files += [("poprawka", "warstwa", settings["poprawka"]["warstwa"], tables(model, settings["poprawka"]["warstwa"]))]
    for folder, name, layer, arrays in files:
        data = pack(arrays)
        path, digest = HERE / folder / f"{name}-{layer}.safetensors", hashlib.sha256(data).hexdigest()
        path.write_bytes(data)
        print(f"{folder}/{path.name}  {len(data) / 1e6:.1f} MB  SHA-256 {digest}")
        for program in sorted((HERE / folder).glob("*.aim")):
            text = program.read_text("utf-8")
            new = re.sub(rf'(weights "{path.name}" sha256 ")\w+"', rf'\g<1>{digest}"', text)
            if new != text and sys.argv[1:]:
                program.write_text(new, "utf-8", newline="\n")
            elif new != text:
                wrong.append(program.relative_to(HERE).as_posix())
    if wrong:
        sys.exit(f"Inna suma niż w programach: {', '.join(wrong)}. Wyuczone tablice są sprawdzone, więc różnią się ostatnie bity "
                 "kosinusów albo sinusów policzonych na tym komputerze. Dodaj --przepisz-sumy, żeby wpisać nową sumę do programów.")


if __name__ == "__main__":
    uruchom.guard(main)
