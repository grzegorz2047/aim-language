# Pomiar skrzyni `crate.aim` (AIM 6, etap 5.9)

Ten dokument opisuje porównanie deklaratywnego programu [`examples/decisions/crate.aim`](../examples/decisions/crate.aim) w formatach **AIM 6 ONNX** i **SafeTensors** z wektorowym NumPy, czystym Pythonem oraz zoptymalizowanym **C (`gcc 16.2.0 -O3 -march=native -std=c11`)**.

## Środowisko i dane

- **CPU / OS:** `Intel64 Family 6 Model 189 Stepping 1, GenuineIntel`, Windows 11 (`10.0.26300`), **1 wątek obliczeń** (`OPENBLAS/MKL/OMP/BLIS/VECLIB/NUMEXPR = 1`, ORT `intra/inter = 1`)
- **Oprogramowanie:** Python `3.14.6`, NumPy `2.5.5`, ONNX `1.24.0`, ONNX Runtime `1.32.0`, SafeTensors `0.8.0`, BLAS `scipy-openblas 0.3.34.237.2`
- **Kompilator C:** `gcc.EXE (MinGW-W64 x86_64-ucrt-posix-seh, built by Brecht Sanders, r3) 16.2.0`, flagi: `-O3 -march=native -std=c11 -shared`
- **Zbiór danych (niezależny od `crate.csv`):** `1024` rekordy `uint8[28]`, ziarno `202606`:
  - `629` rekordów `OPTIMAL` (`status = 0`), `395` rekordów `INFEASIBLE` (`status = 0`),
  - w tym przypadki brzegowe: pusta skrzynia (`minimum = 0` i `1`), nieobecne pozycje (`mass = 0` mimo wysokich `points`/`size`), remisy z wyborem najmniejszej maski, maksymalna suma `8 × 255 = 2040` i niewykonalne `minimum = 2041`.
- **Poprawność przed pomiarem:** wszystkie ścieżki obliczeń (`aim_onnx`, `aim_safetensors`, `numpy_exact`, `python_exact`, `reference.c`) zwróciły **identyczne** `[verdict, mask, points]` i `status = 0` na wszystkich **1024** rekordach (**`0` rozbieżności**).
- **Metodologia (po poprawce `rev#441 / 441.1`):**
  - rozgrzewka, **5 niezależnych serii** z losowaną kolejnością wszystkich 6 metod,
  - **identyczny harmonogram paczek (`chunk_indices`)** dla każdej metody w danej serii — funkcja `solve_schedule_timed` w `reference.c` iteruje dokładnie po tej samej rotującej liście paczek co pozostałe metody (`1024` paczki dla `B = 1`, `32` dla `B = 32`, `4` dla `B = 256`, `1` dla `B = 1024`),
  - **automatyczna kalibracja `inner_repeats`** dla `c_native_internal` (`512` przy `B = 1`, `11` przy `B = 32`, `1` przy `B = 256` i `B = 1024`), dzięki czemu we wszystkich seriach uzyskano **`0` zerowych próbek QPC**,
  - raportujemy zarówno `p50` (medianę z median 5 serii), jak i `p50_all` (medianę ze wszystkich zebranych próbek `n`), `p95`, przepustowość `rec/s` (liczoną od `p50`) oraz parowane różnice seriami `paired_ctypes_minus_native_us`,
  - wspólny szczyt RAM procesu: `325 271 552 B` (~310 MiB). Pełne surowe czasy i ziarna znajdują się w [`results.json`](../examples/decisions/results.json).

## Rozmiary i czasy przygotowania

| Element | Rozmiar | Czas przygotowania [ms] | Uwagi |
|---|---:|---:|---|
| `crate.aim` → SafeTensors | `3 968 B` | kompilacja `25,62`, wczytanie `0,83` | `max_batch = 256` (dla `B = 1024` dzielone na 4 paczki) |
| `crate.aim` → ONNX | `12 367 B` | wczytanie `40,54` | wejście dynamiczne `uint8[B, 28]` |
| `reference.c` → DLL | `46 883 B` | kompilacja GCC `1 158,56` | bez alokacji dynamicznych wewnątrz `solve_batch` / `solve_schedule_timed` |

## Wyniki (`p50 / p50_all / p95 [µs]` na partię, `rec/s` i liczba próbek `n`)

### `B = 1` (`1024` paczki, `inner_repeats = 512`, `zero_samples = 0`)

| Metoda | `p50` [µs] | `p50_all` [µs] | `p95` [µs] | Przepustowość [rec/s] | `n` |
|---|---:|---:|---:|---:|---:|
| `aim_onnx` | 541,35 | 516,85 | 898,36 | 1 847,2 | 120 |
| `aim_safetensors` | 603,45 | 578,75 | 1 213,07 | 1 657,1 | 120 |
| `python_exact` | 160,15 | 160,10 | 232,10 | 6 244,2 | 120 |
| `numpy_exact` | 49,55 | 48,75 | 198,58 | 20 181,6 | 120 |
| `c_ctypes` | 3,65 | 3,20 | 8,63 | 273 972,6 | 120 |
| `c_native_internal` | **0,72** | **0,80** | **1,14** | **1 379 881,3** | 120 |

### `B = 32` (`32` paczki, `inner_repeats = 11`, `zero_samples = 0`)

| Metoda | `p50` [µs] | `p50_all` [µs] | `p95` [µs] | Przepustowość [rec/s] | `n` |
|---|---:|---:|---:|---:|---:|
| `aim_onnx` | 5 557,65 | 5 464,55 | 7 046,22 | 5 757,8 | 120 |
| `aim_safetensors` | 9 022,35 | 9 300,40 | 14 464,98 | 3 546,8 | 120 |
| `python_exact` | 4 499,30 | 4 479,50 | 5 731,43 | 7 112,2 | 120 |
| `numpy_exact` | 202,70 | 242,40 | 542,63 | 157 868,8 | 120 |
| `c_ctypes` | 39,80 | 39,80 | 66,97 | 804 020,1 | 120 |
| `c_native_internal` | **26,44** | **25,87** | **35,38** | **1 210 241,7** | 120 |

### `B = 256` (`4` paczki, `inner_repeats = 1`, `zero_samples = 0`)

| Metoda | `p50` [µs] | `p50_all` [µs] | `p95` [µs] | Przepustowość [rec/s] | `n` |
|---|---:|---:|---:|---:|---:|
| `aim_onnx` | 43 070,00 | 44 856,90 | 68 495,52 | 5 943,8 | 95 |
| `aim_safetensors` | 69 301,60 | 69 728,30 | 159 687,62 | 3 694,0 | 55 |
| `python_exact` | 38 892,80 | 39 709,00 | 64 089,18 | 6 582,2 | 115 |
| `numpy_exact` | 2 592,60 | 2 468,95 | 5 525,45 | 98 742,6 | 120 |
| `c_ctypes` | 286,55 | 286,55 | 938,71 | 893 386,8 | 120 |
| `c_native_internal` | **286,05** | **282,05** | **590,85** | **894 948,4** | 120 |

### `B = 1024` (`1` paczka, `inner_repeats = 1`, `zero_samples = 0`)

| Metoda | `p50` [µs] | `p50_all` [µs] | `p95` [µs] | Przepustowość [rec/s] | `n` |
|---|---:|---:|---:|---:|---:|
| `aim_onnx` | 239 769,20 | 239 769,20 | 296 150,84 | 4 270,8 | 5\* |
| `aim_safetensors` | 370 491,80 | 370 491,80 | 486 768,26 | 2 763,9 | 5\* |
| `python_exact` | 181 877,90 | 181 877,90 | 225 215,41 | 5 630,2 | 15 |
| `numpy_exact` | 11 009,00 | 10 238,45 | 15 495,05 | 93 014,8 | 120 |
| `c_ctypes` | **1 324,60** | **1 186,00** | 3 921,88 | **773 063,6** | 120 |
| `c_native_internal` | 1 615,20 | 1 277,95 | **3 634,88** | 633 977,2 | 120 |

\* Przy `B = 1024` budżet czasu serii ogranicza liczbę powtórzeń najwolniejszych metod do 1 wywołania na serię (`n = 5` dla `aim_onnx` i `aim_safetensors`, `n = 15` dla `python_exact`).

## Parowany koszt przejścia przez `ctypes` (`c_ctypes − c_native_internal`)

Różnice są liczone parami **wewnątrz każdej z 5 serii** na tym samym harmonogramie paczek (`median_us` = mediana z 5 różnic):

| Partia | Różnice per seria [µs] | Mediana [µs] | Interpretacja |
|---:|---|---:|---|
| `B = 1` | `+2,27; +1,68; +3,26; +3,03; +2,76` | **`+2,76`** | Czysty koszt wywołania FFI widoczny stabilnie we wszystkich seriach |
| `B = 32` | `+16,01; +8,74; +14,40; +4,02; +18,23` | **`+14,40`** | Narzut FFI i przejścia Python → DLL zauważalny, choć malejący względnie |
| `B = 256` | `+0,10; +34,65; +23,15; -1,75; +5,15` | **`+5,15`** | Koszt FFI zaczyna ginąć w szumie planisty OS |
| `B = 1024` | `-82,55; -261,45; -504,30; +594,80; -971,30` | **`-261,45`** | Szum planisty OS i alokacji pamięci wyraźnie dominuje nad kosztem FFI |

## Uczciwy wniosek

- Dla dokładnego przeglądu wszystkich `256` masek 8-elementowej skrzyni natywne **C wygrywa zdecydowanie** — przy `B = 1024` (`p50` dla `c_ctypes = 1 324,60 µs`) jest ok. **8,3×** szybsze niż wektorowe NumPy, ok. **137×** szybsze niż czysty Python, ok. **181×** szybsze niż `aim_onnx` i ok. **280×** szybsze niż `aim_safetensors`.
- Przy `B = 1` i `B = 32` kalibracja `inner_repeats` pozwala zmierzyć rzeczywisty koszt samego jądra C bez zerowych próbek QPC (`0,72 µs` dla `B = 1`, `26,44 µs` dla `B = 32`). Przy `B = 1024` różnica między `c_ctypes` i `c_native_internal` jest zdominowana przez szum systemowy, a nie narzut `ctypes`.
- Zaletą AIM 6 nie jest przewaga surowej szybkości nad C w małym przeglądzie całkowitoliczbowym, lecz **przenośny, audytowalny plik z otwartymi wagami** (`3,9 KiB` SafeTensors / `12,1 KiB` ONNX), który uruchamia ten sam niezmienny weryfikator bez kompilatora C i bez kodu źródłowego.

## Odtworzenie

PowerShell (Windows):

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_bench6 -v
.\.venv\Scripts\python.exe examples/decisions/bench.py --records 1024 --batches 1 32 256 1024 --series 5 --output examples/decisions/results.json
```

Linux / macOS (wymagane `gcc` lub `clang` w `PATH`):

```sh
python -m unittest tests.test_bench6 -v
python examples/decisions/bench.py --records 1024 --batches 1 32 256 1024 --series 5 --output examples/decisions/results.json
```

Dla szybkiego przebiegu kontrolnego użyj flagi `--quick`.
