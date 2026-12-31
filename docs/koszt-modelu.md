# Pakiet oceny, koszt modelu i obliczenia całkowite (etapy 7.5 i 7.6)

Ten dokument opisuje dwa narzędzia przygotowane w ramach planu [AIM 8.0](plan-8.0.md):

- **Etap 7.5** (`aim_lang/tools/cost_eval.py`, `aim cost pack` / `check`) — powtarzalny pakiet danych kontrolnych ze skrótami SHA-256 źródeł, wag, modeli i zbiorów danych oraz ręcznie wpisanymi oczekiwaniami, który wykrywa także **błąd wspólny dla obu wykonawców** (`SafeTensors` i `ONNX`).
- **Etap 7.6** (`aim_lang/tools/cost_int.py`, `aim cost report` / `integer`) — raport kosztu modelu, dowód zakresów sum dla każdej warstwy oraz opcjonalne obniżenie klasyfikatora do arytmetyki całkowitej ONNX z bramką pomiarową. Jeśli brak dowodu albo nie ma przyspieszenia, zostaje oryginalny model.

Po instalacji wykonaj `aim cost --help`. W katalogu źródłowym możesz też uruchomić `python aim_lang/tools/cost.py --help`.

## Etap 7.5 — Pakiet oceny i ręczne dane kontrolne

Przykładowy pakiet dla [Ogonka](../examples/lab7/marks.aim) znajduje się w [`examples/cost/ogonek_pack.json`](../examples/cost/ogonek_pack.json). Zapisuje:

- skróty SHA-256 i rozmiary 6 artefaktów (`marks.aim`, `weights.safetensors`, `marks.safetensors`, `marks.onnx`, `audit.txt`, `marks.test.csv`),
- jawny opis przygotowania danych (`preparation`) i ziarno (`seed = 707`),
- **12 ręcznie wpisanych przypadków regresji** (`origin = "manual"`) obejmujących wszystkie trzy klasy wyjścia (`0` pozostawienie, `1` typowy znak diakrytyczny, `2` `ź`).

### Uruchomienie i porada po błędzie

```sh
python aim_lang/tools/cost.py check examples/cost/ogonek_pack.json
python aim_lang/tools/cost.py check examples/cost/ogonek_pack.json --json
```

Aby zbudować własny pakiet (wymaga nowej nazwy pliku, istniejące nie są nadpisywane):

```sh
python aim_lang/tools/cost.py pack --name moj-pakiet --seed 707 --source model.aim --safetensors model.safetensors --onnx model.onnx --prep-json prep.json --cases-json cases.json -o moj_pack.json
```

Co oznacza błąd podczas `check` (kod wyjścia `1`):

- **`BRAK [rola]`** — brakuje wskazanego pliku źródła, wag, słownika lub danych. Przywróć plik albo utwórz nową wersję pakietu.
- **`ZMIANA WERSJI [rola]`** — plik istnieje, ale jego skrót SHA-256 różni się od zapisanego w manifeście. Nie porównuj wyników jako tej samej wersji; utwórz nowy pakiet po świadomej zmianie.
- **`WSPÓLNY BŁĄD [id]`** — zarówno `SafeTensors`, jak i `ONNX` zwróciły identyczny wynik, lecz **inny** niż wpisany ręcznie w pakiecie. Sam test `verify` (porównujący oba formaty) nie wykryłby tego błędu.
- **`ROZBIEŻNOŚĆ [id]`** — wykonawcy zwrócili różne wyniki na tym samym wejściu.

## Etap 7.6 — Raport kosztu i opcjonalny graf całkowity

### Zasada bezpieczeństwa i granica precyzji `2²⁴`

Przed zamianą wag na liczby całkowite moduł `prove_classifier` sprawdza:

1. czy wszystkie wagi i przesunięcia są skończonymi liczbami całkowitymi,
2. czy wagi pierwszej warstwy mieszczą się w `int8` (`-128…127`),
3. ścisłe przedziały najgorszego przypadku `[min_sum, max_sum]` dla każdej warstwy przy wejściu `0…input_max` (z uwzględnieniem ReLU na warstwach ukrytych).

Dostępne tryby obniżenia:

- **`exact_i8_f32`** — gdy wszystkie warstwy mieszczą się w dokładnym zakresie `float32` (`|s| ≤ 2²⁴`). Pierwsza warstwa używa `MatMulInteger(uint8, int8)`, kolejne `Gemm(float32)`. Wynik jest identyczny zarówno z rachunkiem `int64`, jak i semantyką AIM.
- **`exact_i32`** — gdy suma warstwy wyjściowej przekracza `2²⁴`, lecz mieści się w `int32` (`|s| ≤ 2³¹ − 1`).
  - W domyślnej semantyce `--semantics aim` wyjście otrzymuje `Cast(→ float32)`, co zachowuje zgodność bitową z AIM (`f64 → f32`) także na remisach powyżej `2²⁴`.
  - W trybie `--semantics exact-int` klasyfikator przekazuje `int32` prosto do `ArgMax`, dzięki czemu rozróżnia przewagę 1 punktu powyżej `2²⁴` (niedozwolone, gdy wynik zasila `score`).

### Bramka pomiarowa

Polecenie `integer` mierzy parę `oryginalny ONNX` vs `całkowity ONNX` na co najmniej dwóch rozmiarach partii (domyślnie `128` i `2048`) z losowaną kolejnością metod, rozgrzewką i sprawdzeniem pełnej zgodności portów. Nowy plik powstaje wyłącznie wtedy, gdy:

- dowód zakresów i kontrola zgodności przeszły bez błędów,
- `speedup_p50 ≥ min_speedup` (domyślnie `1,05`) na każdej partii oraz `speedup_p95 ≥ 1,0` na największej partii.

### Wyniki na przykładzie Ogonka (i negatywne dowody dla `notes` i `mosaic`)

Środowisko z [`examples/cost/ogonek_report.json`](../examples/cost/ogonek_report.json): Windows 11 (`10.0.26300`), CPU `Intel64 Family 6 Model 189 Stepping 1, GenuineIntel`, 1 wątek, Python `3.14.6`, NumPy `2.5.5`, ONNX Runtime `1.32.0`, 790 okien z `audit.txt`, `trials = 25`, `warmup = 5`, ziarno `707`.

| Model | Zakres wejścia | Wynik dowodu | Powód / tryb |
|---|---:|---|---|
| `marks.safetensors` (`accent`) | `0…255` | TAK | `exact_i32` (`L0: [-933 291, 1 108 261]`, `L1: [-1 321 561 538, 1 035 460 452]`) |
| `marks.safetensors` (`accent`) | `0…1` | TAK | `exact_i8_f32` (`L0: [-3 651, 4 377]`, `L1: [-5 178 090, 4 058 400]`) |
| `notes.safetensors` (`intent`) | `0…255` | NIE | Wagi lub przesunięcia w warstwie 0 zawierają wartości ułamkowe |
| `mosaic.safetensors` (`swatch`) | `0…255` | NIE | Wagi pierwszej warstwy `[-81 780, 1 000 000]` wykraczają poza zakres `int8` |

Pomiar `marks.onnx` po przejściu bramki (czasy `p50 / p95 [µs]` na całą partię):

| Wariant | Rozmiar ONNX | `B = 128` oryg → int | `B = 2048` oryg → int | Przyspieszenie `p50` (`B=128` / `B=2048`) |
|---|---:|---:|---:|---:|
| `unconstrained_u8` (`exact_i32`) | `68 320 B → 22 041 B` | `151,4 / 165,7 → 55,8 / 145,4` | `3 372,3 / 5 321,0 → 1 099,3 / 2 230,6` | `×2,71` / `×3,07` |
| `bounded_binary_0_1` (`exact_i8_f32`) | `68 320 B → 21 998 B` | `237,2 / 339,3 → 100,3 / 132,8` | `3 416,1 / 4 476,9 → 948,7 / 1 863,7` | `×2,37` / `×3,60` |

Czasy przygotowania: budowa grafu `22,61 ms` (`exact_i32`) / `3,42 ms` (`exact_i8_f32`), otwarcie `SafeTensors` `0,91–1,18 ms`, otwarcie oryginalnego ONNX `2,83–5,29 ms`, całkowitego ONNX `1,62–2,62 ms`. Szczyt RAM procesu pomiarowego: `118,3–119,1 MB` (`118 325 248–119 078 912 B`).

> Uwaga: obniżenie `exact_i8_f32` jest dowiedzione wyłącznie przy wejściach binarnych (`0…1`) — wartość `input_max` stanowi **warunek użycia** wygenerowanego grafu całkowitego (wyższe wartości bajtowe wejścia należy wykluczyć lub użyć `input_max = 255` / `exact_i32`). Zoptymalizowane C z [Laboratorium 07](laboratorium-7-pomiar.md) nadal pozostaje znacznie szybsze od obu grafów ONNX.

### Polecenia i odtworzenie

```sh
python aim_lang/tools/cost.py report examples/lab7/marks.safetensors --input-max 255
python aim_lang/tools/cost.py integer examples/lab7/marks.safetensors examples/lab7/marks.onnx --input-max 255 -o dist/marks.int.onnx
python examples/cost/ogonek_cost.py --output dist/ogonek_report.json
python -m unittest tests.test_cost -v
```

Gdy `integer` wypisze `ZOSTAWIONO ORYGINAŁ`, sprawdź pole `Powód`: najczęściej oznacza to wagi ułamkowe, przekroczenie zakresu `int8`/`int32` albo brak wystarczającego przyspieszenia na bieżącym sprzęcie. Plik wyjściowy nie jest wtedy tworzony.
