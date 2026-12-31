"""Przygotuj plik wag dla programów AIM: tablice jednej warstwy SmolLM2 i stałe wynikające z budowy sieci.

    python research/debugger/wstrzykiwanie/wagi.py

Plik powstaje obok programów i nie trafia do repozytorium. Wyuczone tablice są te same bajt w bajt co w modelu.
"""

import hashlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from netdbg.model import FILES, Model, _digest, fetch, rope

HERE = Path(__file__).resolve().parent
LAYER, WORDS = 15, 16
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
    data = pack(tables(original()))
    path = HERE / "petla" / f"warstwa-{LAYER}.safetensors"
    path.write_bytes(data)
    print(f"Zapisano {path.name}, {len(data) / 1e6:.1f} MB")
    print("SHA-256", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
