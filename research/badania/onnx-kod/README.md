# ONNX → czytelny opis i z powrotem (próba, 28.12.2026)

Osobne narzędzie, bez zmian w AIM. Opis nie jest składnią AIM.

| Polecenie | Wynik |
|---|---|
| `python graf.py zapisz MODEL.onnx KATALOG/nazwa` | opis `.graf` i wagi `.safetensors` |
| `python graf.py odbuduj KATALOG/nazwa NOWY.onnx` | ten sam model albo odmowa |
| `python graf.py widok MODEL.onnx` | krótki opis do czytania, bez odbudowy |
| `python graf.py porownaj STARY.onnx NOWY.onnx [--json]` | co się zmieniło |

Wyniki na prawdziwych modelach: `WYNIKI-MODELE.md`. Ustalenia trzech modeli i dalsze kroki: `PLAN.md`.

Próby: `proby_graf.py`, `proby_recenzji.py`, `proby_lekkie.py`, `losowe_graf.py`. Wyszukiwanie powtórzeń: `prawidlowosci.py`.

**Zamiana małej sieci na prawdziwy kod AIM:** `na_aim.py`, opis i wyniki w `NA-AIM.md`.

## Starsze pliki
- `struktura.py`: **nie używać.** Przy wejściu o nazwie `t1` może po cichu dać inny model.
- `reguly.py`, `cyfry.py`: przybliżenie sieci zwykłymi `if`. Kolory: 60 reguł, 96,1% zgodności. Cyfry 8×8: 1000 reguł, 89,1%.
- `wagi_jako_liczby.py`: rachunek zapisany liczbami, 99,7% zgodności, kod nieczytelny.
