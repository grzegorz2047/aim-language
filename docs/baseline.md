# Punkt odniesienia AIM 3.0 (etap 3.1 planu 4.0)

Ten dokument opisuje powtarzalny zestaw pomiaru czasu i poprawności dotychczasowego [AIM 3.0](aim-3.0.md) przed wprowadzeniem deklaracji `frame` z [planu 4.0](plan-4.0.md). Skrypt [`examples/benchmarks/baseline.py`](../examples/benchmarks/baseline.py) zapisuje surowe czasy, metadane środowiska, ziarna, rozmiary modeli i wyniki weryfikacji do formatu JSON.

Porównanie obejmuje **jedną maszynę, jeden wątek obliczeń, te same dane wejściowe i ten sam zakres pracy**. Wyniki nie obejmują kodu w C — jest on badany osobno w eksperymentach AIM Lab.

## Trzy mierzone przykłady

| Klucz | Źródło AIM 3.0 | Ramka | Klasyfikator | Odniesienia Python/NumPy | Tablica przeglądowa |
|---|---|---:|---|---|---|
| `press` | [`examples/lab/press.aim`](../examples/lab/press.aim) | 2 B | `2 → 16 → 5` ([`capacity.safetensors`](../examples/lab/capacity.safetensors)) | tablica `bytes`, tablica NumPy, 64 limity + `bisect_left`, wektorowe NumPy na tych samych wagach | tak: 65 536 par (`131 072 B`) |
| `signal` | [`examples/tuning/read.aim`](../examples/tuning/read.aim) + sieć z [`signal.aim`](../examples/tuning/signal.aim) | 1 B | `1 → 4 → 2` (wybrana przez `aim tune`, bez `learn`) | `bytes.translate`, tablica NumPy, wektorowe NumPy na tych samych wagach | tak: 256 bajtów (`256 B`) |
| `digits` | [`examples/digits/reader.aim`](../examples/digits/reader.aim) | 64 B | `64 → 64 → 10` (200 epok, próg 90%, `seed 42`) | pętla Python + NumPy, wektorowe NumPy z `float64` softmax | nie: domena $17^{64}$ |

Dla każdego przykładu mierzone są **dwa oddzielne zakresy**:

1. **`program`** — cały program od surowych bajtów wejściowych (z regułami `INVALID`, `BLANK`, `risk > 15`, `jobs == 0`, progiem 90%, znakiem końca linii `\n` i niepełną końcówką `!/INCOMPLETE`) do gotowych bajtów wyjścia.
2. **`classifier`** — sam klasyfikator od macierzy `float32[B, F]` do wektora klas `argmax` (ONNX Runtime z `io_binding` kontra cztery warianty NumPy z prealokacją: `bias_rows`, `bias_cols`, `fold_rows`, `fold_cols`, plus tablica dla `press` i `signal`).

Zysk samej warstwy klasyfikatora nie jest przypisywany całemu programowi.

## Jak odtworzyć pomiar

Wszystkie polecenia wykonuj z katalogu repozytorium. Skrypt ustawia limity `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `OMP_NUM_THREADS`, `BLIS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` i `NUMEXPR_NUM_THREADS` na `1` przed importem NumPy i ONNX Runtime oraz wymusza `intra_op_num_threads = inter_op_num_threads = 1`.

### 1. Szybki test offline i kontrola instalacji

Tryb `--quick --digits-source synthetic` nie wymaga pobierania zbioru UCI ani połączenia z siecią. Przykłady `signal` i `digits` trenują się w katalogach tymczasowych, nie zmieniając plików w repozytorium.

PowerShell (Windows):

```powershell
.\.venv\Scripts\python.exe examples/benchmarks/baseline.py --quick --digits-source synthetic
.\.venv\Scripts\python.exe -m unittest tests.test_baseline -v
```

Linux / macOS (aktywne środowisko):

```sh
python examples/benchmarks/baseline.py --quick --digits-source synthetic
python -m unittest tests.test_baseline -v
```

### 2. Pełny pomiar 5-seryjny z danymi UCI

Przygotuj lokalny katalog z plikami `train.csv` i `test.csv` zgodnie z [instrukcją czytnika cyfr](cyfry.md#1-przygotuj-dane-lokalnie). Bez flagi `--quick` skrypt wymaga co najmniej 5 serii (`--series >= 5`).

PowerShell (Windows):

```powershell
.\.venv\Scripts\python.exe examples/benchmarks/baseline.py `
  --digits-dir dist/digits `
  --batches 1 4 32 1024 `
  --series 5 `
  --max-aim3-single-call-s 15 `
  --output dist/baseline-3.0.json `
  --save-artifacts dist/baseline-3.0-artifacts
```

Linux / macOS:

```sh
python examples/benchmarks/baseline.py \
  --digits-dir dist/digits \
  --batches 1 4 32 1024 \
  --series 5 \
  --max-aim3-single-call-s 15 \
  --output dist/baseline-3.0.json \
  --save-artifacts dist/baseline-3.0-artifacts
```

Opcja `--save-artifacts` zapisuje zamrożone pliki AIM 3.0 (`*.opt.onnx`, `*.opt.safetensors`, `*.classifier.onnx`, `*.classifier.safetensors`) wraz z `manifest.json` i sumami SHA-256. Katalog docelowy musi być nowy lub pusty.

### 3. Osobny pomiar pamięci i pełny przebieg bez limitu czasu

- W jednym procesie pole `peak_process_bytes` mierzy wspólny szczyt RAM dla wszystkich przykładów uruchomionych w tym wywołaniu. Aby uzyskać niezależny szczyt pamięci dla jednego zadania, uruchom je osobno przez `--cases press`, `--cases signal` albo `--cases digits`.
- Flaga `--max-aim3-single-call-s 0` wyłącza bezpiecznik budżetu dla bardzo wolnych wywołań AIM 3.0 (np. `digits` przy `B = 1024`, które na pojedynczym CPU trwa kilka minut na jedno wywołanie).

## Metodologia i zasady porównania

1. **Poprawność przed pomiarem.** Przed każdą serią pomiarową skrypt sprawdza dokładną zgodność bajtów, kolejności i statusu wykonania (`status == 0` dla ONNX). W przypadku `press` sprawdza pełną domenę 65 536 par dla metod szybkich, 128 punktów granicznych bezpośrednio przez `planner.solve_with_dist`, sondę brzegową (w tym `""`, odwróconą kolejność, duplikaty i niepełną parę `!\n`) oraz wszystkie 4080 poprawnych par klasyfikatora. Dla `signal` sprawdza wszystkie 256 bajtów w każdej metodzie (łącznie z `aim3_onnx` i `aim3_safetensors`) oraz 8/8 próbek z `test.csv`. Dla `digits` sprawdza sondę obejmującą poprawną cyfrę, `INVALID`, `BLANK`, próbkę poniżej 90% (`?`), duplikat, odwróconą kolejność, `""` i `INCOMPLETE`, a dla klasyfikatora także pełny zbiór testowy i zgodność decyzji w sąsiedztwie progu 90% (`88…92%`).
2. **Sonda i bezpiecznik budżetu.** Każda aktywna metoda wykonuje najpierw jedną sondę na `payloads[0]` z natychmiastową kontrolą zgodności. Jeśli szacowany czas pojedynczego wywołania chronionej metody AIM 3.0 (`aim3_onnx`, `aim3_safetensors`) przekracza `--max-aim3-single-call-s`, wynik jest oznaczany jako `skipped_budget` z podstawą szacunku (`basis_batch`, `basis_single_call_s`) — **bez ekstrapolowanego `p50` ani przepustowości**.
3. **Rozgrzewka i zmienna kolejność serii.** Po weryfikacji wszystkich używanych partii (`verified_payloads`) i rozgrzewce skrypt wykonuje co najmniej 5 niezależnych serii. W każdej serii losuje kolejność aktywnych metod deterministycznym ziarnem (`series_seeds`, `method_order`).
4. **Oddzielne raportowanie kosztów.** W raporcie JSON osobno zapisane są czasy przygotowania (`setup_ms`: kompilacja/trening/strojenie, eksport, wczytanie), rozmiary plików (`sizes_bytes`), opóźnienie pojedynczego wywołania (`B = 1`), wyniki dla partii (`B = 4, 32, 1024`), `p50_us`, `p95_us`, `us_per_record`, `records_per_sec` oraz surowe próbki (`raw_samples_us`).

## Wyniki lokalne AIM 3.0

Pomiar wykonano jednowątkowo w czystym procesie poleceniem z kroku 2 (zapis surowy: `baseline-3.0.json`):

- **Środowisko:** Windows 11 (`10.0.26300`), CPU `Intel64 Family 6 Model 189 Stepping 1, GenuineIntel`
- **Oprogramowanie:** Python `3.14.6`, NumPy `2.5.5`, ONNX `1.24.0`, ONNX Runtime `1.32.0`, SafeTensors `0.8.0`, BLAS `scipy-openblas 0.3.34.237.2`, wątki `1`
- **Parametry:** commit `f33fa34`, `series = 5`, `seed = 42`, `batches = [1, 4, 32, 1024]`, limit `max_aim3_single_call_s = 15.0`
- **Wspólny szczyt RAM procesu:** `158 314 496 B` (~151 MiB)

### Rozmiary i czasy przygotowania

| Przypadek | Program SafeTensors | Program ONNX | Klasyfikator ST / ONNX | Tablica | Kompilacja / trening [ms] | Ładowanie ST / ONNX [ms] |
|---|---:|---:|---:|---:|---:|---:|
| `press` | 4 828 B | 7 535 B | 1 014 B / 1 044 B | 131 072 B (64 limity ≈ 256 B) | 25,38 (limity 207,67; rozkłady 33,12) | 0,16 / 15,70 |
| `signal` | 1 840 B | 4 490 B | 527 B / 568 B | 256 B | 7,89 (strojenie `tune` 90,09) | 0,12 / 8,68 |
| `digits` (UCI) | 97 978 B | 104 518 B | 20 178 B / 20 198 B | brak ($17^{64}$) | 2 641,83 (z treningiem) | 0,10 / 14,24 |

Kontrola poprawności we wszystkich trzech przykładach zakończyła się zerem rozbieżności:

- `press`: `4080/4080` par klasyfikatora, minimalny margines logitu `1,0`, `max_abs_logit_diff = 0,0`, sprawdzone 65 536 par i 128 punktów granicznych.
- `signal`: `8/8` na `test.csv`, 256/256 bajtów w pełnym programie, progi przejścia `[76, 181]`, `max_abs_logit_diff = 7,1e-7`.
- `digits` (UCI `3823`/`1797`): `1720/1797` (`95,72%`) przed odrzuceniem, próg 90%: `1565/1574` zaakceptowanych poprawnych, `223` odrzucone, `69` próbek w sąsiedztwie `88…92%` (`0` rozbieżności), `max_abs_logit_diff = 5,67e-6`.

### Drukarnia (`press`, cały program — `p50 / p95 [µs]`)

| Metoda | `B = 1` | `B = 4` | `B = 32` | `B = 1024` | `B = 1024` [rec/s] |
|---|---:|---:|---:|---:|---:|
| `aim3_onnx` | 1 844,85 / 3 548,49 | 7 020,75 / 11 058,23 | 61 700,50 / 91 872,62 | 1 818 681,10 / 1 978 691,46 | 563,1 |
| `aim3_safetensors` | 1 054,45 / 3 314,39 | 4 062,95 / 6 579,11 | 30 869,70 / 41 599,15 | 902 765,30 / 909 308,32 | 1 134,3 |
| `python_table` | **0,35** / 0,80 | 1,45 / 2,51 | 5,45 / 8,92 | 117,15 / 573,50 | 8 740 930,4 |
| `numpy_table` | 2,10 / 8,03 | 1,90 / 6,30 | **2,40** / 6,66 | **14,55** / 38,20 | **70 378 006,9** |
| `python_limits` | 0,70 / 1,30 | **1,00** / 2,02 | 5,45 / 6,90 | 148,35 / 343,13 | 6 902 595,2 |
| `numpy_mlp_program` | 16,10 / 67,45 | 18,05 / 84,57 | 42,05 / 122,50 | 137,75 / 495,59 | 7 433 756,8 |

Sam klasyfikator `press` dla `B = 1024`: `classifier_numpy_table` **7,65 µs**, `classifier_onnx` **47,30 µs** (szybciej niż cztery warianty NumPy: `54,90–66,40 µs`).

### Sygnał w trybie odczytu (`signal`, cały program — `p50 / p95 [µs]`)

| Metoda | `B = 1` | `B = 4` | `B = 32` | `B = 1024` | `B = 1024` [rec/s] |
|---|---:|---:|---:|---:|---:|
| `aim3_onnx` | 328,95 / 1 530,77 | 1 196,35 / 2 444,17 | 8 838,50 / 12 060,22 | 277 565,60 / 326 088,22 | 3 689,2 |
| `aim3_safetensors` | 409,05 / 1 958,12 | 982,90 / 2 148,27 | 4 859,05 / 7 684,86 | 152 593,80 / 174 777,03 | 6 710,6 |
| `python_translate_table` | **0,10** / 0,40 | **0,10** / 0,40 | **0,20** / 0,50 | **0,60** / 1,11 | **1 706 666 666,7** |
| `numpy_table` | 1,40 / 3,91 | 2,30 / 3,85 | 1,60 / 4,44 | 4,45 / 7,60 | 230 112 359,6 |
| `numpy_mlp_program` | 6,70 / 23,64 | 7,25 / 21,26 | 8,05 / 12,44 | 49,65 / 85,20 | 20 624 370,6 |

Sam klasyfikator `signal` dla `B = 1024`: `classifier_numpy_table` **2,70 µs**, najszybszy NumPy `classifier_numpy_fold_cols` `27,25 µs`, `classifier_onnx` `37,60 µs`.

### Czytnik cyfr (`digits`, UCI, cały program — `p50 / p95 [µs]`)

| Metoda | `B = 1` | `B = 4` | `B = 32` | `B = 1024` | `B = 1024` [rec/s] |
|---|---:|---:|---:|---:|---:|
| `aim3_onnx` | 519 556,00 / 595 767,70 | 2 946 450,10 / 3 506 307,70 | `skipped_budget` (szac. 16,43 s) | `skipped_budget` (szac. 525,73 s) | — |
| `aim3_safetensors` | 232 305,40 / 264 907,10 | 1 311 177,70 / 1 495 245,28 | 6 280 284,60 / 9 945 861,32 | `skipped_budget` (szac. 382,58 s) | — |
| `python_loop_numpy` | **19,60** / 62,16 | **51,15** / 273,77 | 617,75 / 2 967,20 | 14 519,00 / 20 190,01 | 70 528,3 |
| `numpy_vectorized` | 40,25 / 162,37 | 52,90 / 169,49 | **75,95** / 185,29 | **494,80** / 946,21 | **2 069 523,0** |

Sam klasyfikator `digits` dla `B = 1024`: `classifier_numpy_bias_rows` **165,10 µs**, `classifier_onnx` `225,90 µs`, `classifier_numpy_fold_rows` `222,80 µs`, `classifier_numpy_fold_cols` `241,20 µs`, `classifier_numpy_bias_cols` `246,10 µs`.

## Wnioski do dalszych etapów planu 4.0

- **Małe domeny (`press`, `signal`).** Prosta tablica przeglądowa (`bytes.translate` albo NumPy) jest o **kilka rzędów wielkości szybsza** od sekwencyjnego AIM 3.0 i nie należy jej ukrywać w porównaniach. Na 256 bajtach `signal` czy 65 536 parach `press` tablica pozostaje najmocniejszym punktem odniesienia dla dowolnego kompilatora.
- **Narastający koszt pętli bajtowej w AIM 3.0.** Czas `aim3_onnx` i `aim3_safetensors` rośnie praktycznie liniowo z liczbą bajtów wejścia (`steps_per_token` × macierze sterujące `W`/`V`). Dla `digits` przy `B = 1024` przekracza to setki sekund, mimo że sama sieć `64 → 64 → 10` w `classifier_onnx` wykonuje partię 1024 pól w **0,23 ms**.
- **Cel `10×` w etapie 3.9.** Ten raport zamraża rzeczywisty stan AIM 3.0 na tym CPU. Kolejne etapy (3.2–3.9) będą porównywane na tych samych rozmiarach partii, z tą samą metodologią 5 serii i z jawnym sprawdzeniem, czy graf `frame` wygrywa także z wektorowym NumPy lub tablicami tam, gdzie tablica jest możliwa.
