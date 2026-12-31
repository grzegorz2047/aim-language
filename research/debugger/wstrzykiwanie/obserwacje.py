"""Dwie jednorazowe obserwacje, na które powołuje się README kroku 2. To nie są kontrole i niczego nie rozstrzygają.

    python research/debugger/wstrzykiwanie/obserwacje.py

1. Co się dzieje, gdy do stanu po warstwie dodać różnicę wierszy „Rome” i „Paris” z tabeli słów, z rosnącą siłą.
2. Jak mocno głowica 0 patrzy z ostatniego słowa na pierwsze.
Wszystko liczy debugger, bez programów AIM. Wynik trafia do regula/obserwacje.json.
"""

import json

import numpy as np

import uruchom
import wagi
from netdbg.runner import Runner

STRENGTHS = (0, 1, 2, 4, 8, 16, 32, 48, 64)
MORE = ("The capital of Germany is", "Water freezes at zero degrees", "The sun rises in the", "She opened the door and", "Once upon a time, there was a")


def main():
    model = wagi.original()
    runner, layer = Runner(model), wagi.LAYER
    direction = model.emb[model.find_word("␣Rome")] - model.emb[model.find_word("␣Paris")]
    table = {}
    for text in uruchom.SENTENCES:
        ids = model.encode(text)
        x = uruchom.layer(runner, layer, uruchom.before(runner, ids, layer, wagi.WORDS))
        table[text] = {str(s): uruchom.top(model, uruchom.after(runner, x + np.float32(s) * direction, layer, len(ids) - 1)) for s in STRENGTHS}
    look = {}
    for text in uruchom.SENTENCES + MORE:
        ids = model.encode(text)
        look[text] = round(float(runner.attention(layer, uruchom.before(runner, ids, layer, wagi.WORDS))[0][0, len(ids) - 1, 0]), 2)
    out = {"opis": "Jednorazowe obserwacje, nie kontrole.", "warstwa": layer,
           "rome_minus_paris": {"dlugosc_wektora": round(float(np.linalg.norm(direction)), 2), "odpowiedz_wedlug_sily": table},
           "uwaga_glowicy_0_ostatnie_slowo_na_pierwsze": look}
    (wagi.HERE / "regula" / "obserwacje.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    uruchom.guard(main)
