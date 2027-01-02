# Kod próby z podpowiadaniem powtórzeń (#19)

Zasady są w [PLAN.md](PLAN.md). Kod sprawdzono tylko na sztucznych danych.

| Plik | Co robi |
|---|---|
| `regula.aim` | reguła podpowiadania w AIM |
| `regula.py` | ta sama reguła w Pythonie oraz kontrole K1 i K2 |
| `model.py` | SmolLM2-135M-Instruct w NumPy, ten sam plik co w próbie uszkodzeń |
| `zapis.py` | jeden przebieg modelu i zapis liczb przy każdym tokenie |
| `tabela.py` | wybór T i μ, tabela zaufania, reguła zatrzymania, decyzja |
| `koncowe.py` | losowanie końcowych tekstów, dopiero po zamrożeniu i za zgodą |
| `sprawdz_narzedzie.py` | porównanie modelu z ONNX Runtime na losowych słowach |

## Próba robocza

Wejście to plik, w którym każdy wiersz ma `id`, `zrodlo`, `rola` i `tekst`. Potrzebne są dwa źródła i co najmniej 50 tekstów z rolą `lambda`, każdy po 1024 tokeny lub dłuższy. Osobne teksty z rolą `czestosc` służą do liczenia tokenów.

```powershell
python zapis.py wagi model.onnx wagi
python zapis.py robocze teksty.jsonl wagi tokenizer.json robocze
python tabela.py dobierz robocze tabela.json
```

Przerwany przebieg wznawia to samo polecenie. Program odmawia pracy, gdy zmienił się kod, model, tokenizer albo teksty.

## Testy

`AIM_REPO` wskazuje katalog AIM w wersji 26 lub nowszej. Potrzebne są `numpy`, `onnx`, `onnxruntime` i `tokenizers`.

```powershell
cd testy
python -m unittest test_regula test_tabela test_zapis
```
