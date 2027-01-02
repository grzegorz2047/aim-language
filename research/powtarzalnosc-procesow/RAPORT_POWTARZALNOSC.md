# Raport z badania powtarzalności międzyprocesowej i lokalizacji pierwszej rozbieżnej warstwy (Track 4)

**Protokół źródłowy:** [PLAN_POWTARZALNOSC.md](PLAN_POWTARZALNOSC.md)  
**Dane surowe (generowane lokalnie przez `python -I -B research/powtarzalnosc-procesow/badaj_powtarzalnosc.py`):** `WYNIKI_POWTARZALNOSC.json` (`1 945 079` B, `SHA-256 = 4f2fbf78952cce0d0f91634a619206716293b1edbb31de1023886682fc362b3e`)  
**Kod narzędzia i testy:** [badaj_powtarzalnosc.py](badaj_powtarzalnosc.py), [test_powtarzalnosc.py](test_powtarzalnosc.py)

---

## 1. Werdykt końcowy (zgodny z regułami zamrożonymi przed pomiarem)

| Obszar oceny | Werdykt | Uzasadnienie ilościowe |
|---|---|---|
| **Syntetyczny potok AIM `.multi.aim` + ORT CPU** | **`POTWIERDZONO_BIT_EXACT`** | `0 ULP` i `bitwise_identical = True` w **12/12** świeżych procesach `python -I -B` (48 wywołań), w **12/12** świeżych procesach `python -s -P -B` (`PYTHONHASHSEED = 0..11`, 48 wywołań) oraz wewnątrz i pomiędzy **4/4** konfiguracjami wątków i optymalizacji ORT (`intra_op ∈ {1, 4}`, `DISABLE_ALL` vs `ENABLE_ALL`, weryfikowane bezpośrednio w `evaluate_protocol_verdict` przez ścisły schemat `EXPECTED_ORT_CONFIG_KEYS` / `EXPECTED_CROSS_CONFIG_PAIRS`, `_require_bool` oraz `ort_per_config_internal_bit_exact`, podnosząc `ValueError` na niekompletnych lub nie-boolowskich danych). |
| **Przyczyna historycznego incydentu z `ROADMAP.pl.md:77`** | **`nierozstrzygnięte`** | Czysta syntetyczna ścieżka AIM+ORT nie odtworzyła samoistnie żadnej rozbieżności w ustalonym z góry budżecie `K = 12` procesów × `M = 4` wywołania. Zgodnie z protokołem bieg zatrzymano bez przedłużania. |
| **Skuteczność narzędzia lokalizacyjnego (`3` wstrzykiwacze usterek)** | **`3 / 3 (100%) PASS`** | Każda z 3 kontrolowanych klas usterek (`unseeded_set_tiebreak`, `stateful_first_call_drift`, `reordered_reduction_ulp_drift`) została wykryta i zlokalizowana co do dokładnej zaszczepionej warstwy/etapu. |

---

## 2. Środowisko pomiarowe i skróty SHA-256 artefaktów

- **System i sprzęt:** `Windows-11-10.0.26300-SP0` (`AMD64`, `8` rdzeni logicznych)
- **Python / biblioteki:** Python `3.14.6`, NumPy `2.5.5`, ONNX `1.24.0`, ONNX Runtime `1.32.0` (`CPUExecutionProvider`)
- **Całkowity czas pełnego biegu diagnostycznego (`7` zestawów, `85` świeżych podprocesów OS):** `67 763,8 ms` (`67,8 s`)
- **Ważna obserwacja o fladze `-I` w CPython:** Flaga `python -I` implikuje `-E`, więc ignoruje zmienną środowiskową `PYTHONHASHSEED` i losuje kryptograficznie niezależne ziarno haszowania dla każdego procesu z entropii systemu OS. W obu reżimach (`-I -B` oraz `-s -P -B` z deterministycznym `PYTHONHASHSEED = 0..11`) odnotowano `12 / 12` unikalnych `PID` i `12 / 12` unikalnych wartości `hash("L0_block")`.

| Artefakt | Rozmiar / Węzły | SHA-256 |
|---|---:|---|
| `assets/synth4_net.aimdata` (wagi wspólne dla kanonicznego i przestawionego grafu) | `204 100` B | `d977c30bab40c7f9df2bc56af8d49ff3ba0aed1d0efa7d2b06788eeb1d9d81c6` |
| `assets/synth4_net.multi.aim` (kanoniczny, 4 warstwy SwiGLU + selektor) | `76` węzłów ONNX | `abb2488ef12d29849b4c8baf959ce07260e87259c560d39ae0491872ba2d0283` |
| Skompilowany ONNX z `read_multi` (kanoniczny) | `76` węzłów ONNX | `5dd28ada89998704bbd09d31663c1219a2ae687b9c32e1dea7513ee7db6319db` |
| `assets/synth4_net_reordered_l1.multi.aim` (przestawione sumowanie w `L = 1`) | `76` węzłów ONNX | `15d57f38f1dfa3aa825c63bc9d6ccc604d168caae9a5db74783ba116ab0bf1f6` |
| Skompilowany ONNX z `read_multi` (wariant `reordered_l1`) | `76` węzłów ONNX | `454177a4841977b433bffa6a218b18639225262eea0de58e0f2a23e05e659f19` |
| `assets/synth4_input_x.npy` (`[3, 8, 32]`, `f32`, 3 syntetyczne teksty) | `3 072` B danych | `f443bb8826b8b7e754097ad20edcc6c69f53f0ff2c6c6306c176db12dae1b700` |
| `WYNIKI_POWTARZALNOSC.json` | `1 945 079` B | `4f2fbf78952cce0d0f91634a619206716293b1edbb31de1023886682fc362b3e` |

### Kanoniczne skróty SHA-256 tensorów (identyczne we wszystkich `12/12` czystych procesach i `4/4` wywołaniach)

| Etap (`layer_idx`) | Nazwa tensora | Kształt i typ | SHA-256 (surowe bajty little-endian) |
|---:|---|---|---|
| `-1` | `block_precision_mask` | `[4]`, `i64` (`[1, 0, 0, 1]`) | `33679eedd86f9637ab73892a064cdab3d82365cf5063b145affb2272327a6ddc` |
| `0` | `layer_0` | `[3, 8, 32]`, `f32` | `b984d4d98fda11e9890994668e964666f97f3a50774e718f6c9df7789ecf46ef` |
| `1` | `layer_1` | `[3, 8, 32]`, `f32` | `305bee4371d8af5da07c03f519507ff986b1cabbd6f4426af95eeb474b714661` |
| `2` | `layer_2` | `[3, 8, 32]`, `f32` | `ca272f71245e1110d3b60591cb1fc7667782a447415a039dce96732d1ddd89c6` |
| `3` | `layer_3` | `[3, 8, 32]`, `f32` | `9bcb2030d585288bd58e706c334d50c9bfd3b4eb55edadc22c3fe73950e4b496` |
| `4` | `logits` | `[3, 8, 48]`, `f32` | `39e34e04eb489a5cdb5ea47370648cf9f4cc4b2d02c64542f21b7dcfee2490f4` |

---

## 3. Wyniki czystej ścieżki kanonicznej i macierzy konfiguracji ORT

### 3.1. Zbiorcze porównanie zestawów (`K = 12`, `M = 4`)

| Zestaw | Flagi Pythona | Konfiguracja ORT | Unikalne PID / hasze | Rozbieżne procesy (`#1`) | Rozbieżne `#1 vs #2..#4` | `max_ulp_f32` | Śr. czas procesu (`ms`) | Śr. czas 1 wywołania ORT (`ms`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `clean_isolated_12proc` | `-I -B` | `1t/1t`, `DISABLE_ALL` | `12 / 12` | `0 / 11` | `0 / 12` | **`0`** | `693,0` | `0,178` (`0,083–0,495`) |
| `clean_hashseed_12proc` | `-s -P -B` (`0..11`) | `1t/1t`, `ENABLE_ALL` | `12 / 12` | `0 / 11` | `0 / 12` | **`0`** | `797,2` | `0,213` (`0,097–0,593`) |
| `fault_a` (`hashseed`) | `-s -P -B` (`0..11`) | `1t/1t`, `DISABLE_ALL` | `12 / 12` | **`7 / 12`** | `0 / 12` | `2 002 276 819` | `874,3` | `0,238` (`0,082–0,713`) |
| `fault_a` (`strict_I`) | `-I -B` | `1t/1t`, `DISABLE_ALL` | `12 / 12` | **`3 / 12`** | `0 / 12` | `2 002 276 819` | `788,6` | `0,328` (`0,113–0,816`) |
| `fault_b` (`L = 2`) | `-I -B` | `1t/1t`, `DISABLE_ALL` | `12 / 12` | `0 / 11` | **`12 / 12`** (`#2=#3=#4: 0/12`) | `0` (między proc.), `980 608` (`#1 vs #2`) | `796,0` | `0,215` (`0,080–0,613`) |
| `fault_c` (`L = 1`) | `-I -B` | `1t/1t`, `DISABLE_ALL` | `12 / 12` | **`12 / 12`** (vs ref.) | `0 / 12` | `1` w `L1` → `2 048` w `logits` | `786,5` | `0,181` (`0,081–0,569`) |

### 3.2. Macierz konfiguracji ORT (`CPUExecutionProvider`, świeże procesy `python -I -B`)

| Konfiguracja | Wątki (`intra/inter`) | Optymalizacja grafu | Zgodność wewnątrz i między proc. | Skrót `logits` (prefiks 16 hex) | Śr. czas wywołania ORT (`ms`) |
|---|---|---|---|---|---:|
| `C1_1t_noopt` | `1 / 1` | `ORT_DISABLE_ALL` | `0 ULP` (bit-exact, 3/3 proc., 4/4 wyw.) | `39e34e04eb489a5c` | `0,197` |
| `C2_1t_opt` | `1 / 1` | `ORT_ENABLE_ALL` | `0 ULP` (bit-exact, 3/3 proc., 4/4 wyw.) | `39e34e04eb489a5c` | `0,264` |
| `C3_4t_noopt` | `4 / 1` | `ORT_DISABLE_ALL` | `0 ULP` (bit-exact, 3/3 proc., 4/4 wyw.) | `39e34e04eb489a5c` | `0,201` |
| `C4_4t_opt` | `4 / 1` | `ORT_ENABLE_ALL` | `0 ULP` (bit-exact, 3/3 proc., 4/4 wyw.) | `39e34e04eb489a5c` | `0,264` |

Wszystkie 5 porównań międzykonfiguracyjnych (`C1 vs C2`, `C1 vs C3`, `C2 vs C4`, `C3 vs C4`, `C1 vs C4`) zwróciły `(None, None, 0, 0.0, None, True)` — pełna zgodność bitowa `0 ULP`.  
*Uwaga metodologiczna:* Na małych macierzach (`[24, 32] @ [32, 64]`) wielowątkowość CPU (`intra_op=4`) dzieli pracę po niezależnych wierszach/kolumnach bez zmiany porządku redukcji wewnętrznej, stąd `0 ULP`. Na większych warstwach LLM (duże `K`, fuzje GEMM/split-K) zmiana `intra_op` może wywołać dryf rzędu kilku ULP — właśnie tę klasę zjawisk przetestowano kontrolowanie w usterce `(c)`.

---

## 4. Weryfikacja lokalizacji dla 3 kontrolowanych wstrzykiwaczy usterek (`3 / 3`)

### 4.1. Usterka `(a)`: `unseeded_set_tiebreak` (model `ROADMAP.pl.md:77`)

- **Mechanizm:** Remis wyników wrażliwości (`L0_block = 0.50`, `L1_block = 0.50`) przy sortowaniu po zbiorze `set(BLOCK_NAMES)` zależnym od ziarna haszowania.
- **Rozkład w 12 deterministycznych procesach (`PYTHONHASHSEED = 0..11`, `-s -P -B`):**
  - Ziarna `{1, 2, 6, 7, 8}` (`5/12`): wybrały `['L3_block', 'L0_block']` (`mask = [1, 0, 0, 1]`, `logits = 39e34e04eb489a5c...`)
  - Ziarna `{0, 3, 4, 5, 9, 10, 11}` (`7/12`): wybrały `['L3_block', 'L1_block']` (`mask = [0, 1, 0, 1]`, `logits = 80ce3f05f314727e...`)
  - Również w ścisłym trybie `python -I -B` (losowe ziarno OS) rozbieżność wystąpiła w `3 / 12` procesach.
- **Wynik `locate_first_divergent_layer`:**
  - Pełny ślad: **`(-1, 'block_precision_mask', None, 1.0, 0, False)`** (dokładny etap selektora!)
  - Ślad 5-tensorowy sieci: **`(0, 'layer_0', 635828, 0.03800249, 0, False)`** (pierwsza dotknięta warstwa)
- **Wpływ na 3 teksty (`logits`):** Rozbieżne **`3 / 3` teksty** (`max_abs`: tekst 0 = `0,02899`, tekst 1 = `0,03094`, tekst 2 = `0,03071`) — bezpośrednie syntetyczne odtworzenie objawu *„dwa procesy dały różne wyniki dla pierwszej trójki tekstów”*.

### 4.2. Usterka `(b)`: `stateful_first_call_drift` (zimny start `#1` vs `#2..#4` w `L = 2`)

- **Mechanizm:** Stanowy dryf zimnego wywołania `#1` (`+1,25e-3` w elemencie 0 wektora stanu warstwy `L = 2`), wygasający do zera w wywołaniach `#2, #3, #4`.
- **Obserwacja w `12/12` świeżych procesach `python -I -B`:** Wywołanie `#1` różniło się od `#2, #3, #4` w `12/12` procesów, podczas gdy `#2 == #3 == #4` zachowały `0 ULP` w `12/12` procesów.
- **Wynik `locate_first_divergent_layer(call_1, call_2)`:** **`(2, 'layer_2', 5243, 0.0012500286, 0, False)`** — dokładna lokalizacja zaszczepionej warstwy `L = 2`.

### 4.3. Usterka `(c)`: `reordered_reduction_ulp_drift` (przestawienie sumowania FP32 w `L = 1`)

- **Mechanizm:** Ten sam plik wag `.aimdata` (`SHA-256 = d977c30b...`), czysta zmiana nawiasowania w `layer_1`: `(layer_0 + ffn_1) + bias_1` vs `layer_0 + (ffn_1 + bias_1)`.
- **Wynik `locate_first_divergent_layer`:** **`(1, 'layer_1', 1, 2.38418579e-07, 3, False)`** — identyczny zarówno przy `ORT_DISABLE_ALL`, jak i `ORT_ENABLE_ALL` (`max_ulp_f32 = 1 ∈ [1, 4]` w `layer_1`).

### 4.4. Zbiorcza tabela propagacji ULP po warstwach

| Etap (`idx`) | Tensor | Czysty kanoniczny (`12/12`) | Usterka `(a)` `unseeded_set_tiebreak` | Usterka `(b)` `stateful_first_call_drift` (`#1 vs #2`) | Usterka `(c)` `reordered_reduction_ulp_drift` (`DISABLE_ALL` i `ENABLE_ALL`) |
|---:|---|---:|---:|---:|---:|
| `-1` | `block_precision_mask` | bit-exact (`0.0`) | **ROZBIEŻNY** (`max_abs=1.0`, idx `0`) | bit-exact (`0.0`) | bit-exact (`0.0`) |
| `0` | `layer_0` | `0 ULP` (`0.0`) | `635 828 ULP` (`3.800e-2`) | `0 ULP` (`0.0`) | `0 ULP` (`0.0`) |
| `1` | `layer_1` | `0 ULP` (`0.0`) | `390 947 ULP` (`4.660e-2`) | `0 ULP` (`0.0`) | **`1 ULP`** (`2.384e-7`, idx `3`) |
| `2` | `layer_2` | `0 ULP` (`0.0`) | `386 352 ULP` (`4.606e-2`) | **`5 243 ULP`** (`1.250e-3`, idx `0`) | `3 ULP` (`4.768e-7`) |
| `3` | `layer_3` | `0 ULP` (`0.0`) | `414 362 ULP` (`4.481e-2`) | `10 242 ULP` (`1.230e-3`) | `4 ULP` (`7.153e-7`) |
| `4` | `logits` | `0 ULP` (`0.0`) | `2 002 276 819 ULP` (`3.094e-2`, `3/3` tekstów) | `980 608 ULP` (`3.363e-4`, `3/3` tekstów) | `2 048 ULP` (`5.960e-7`, `3/3` tekstów) |

---

## 5. Wnioski i gotowość do dalszych kroków

1. **Sam potok `AIM .multi.aim -> read_multi -> ONNX -> ORT CPU` jest w pełni powtarzalny bitowo (`0 ULP`)** na syntetycznej 4-warstwowej sieci we wszystkich 12 świeżych procesach, w 4 kolejnych wywołaniach na sesję i w obu poziomach optymalizacji ORT.
2. **Historyczny incydent z `ROADMAP.pl.md:77` pozostaje formalnie `nierozstrzygnięty`** bez uruchomienia diagnostyki na rzeczywistym skrypcie wyboru bloków (co wymaga zgody właściciela projektu). Jednocześnie usterka `(a)` pokazuje minimalny, w pełni realistyczny mechanizm czysto pythonowy (`set` + `PYTHONHASHSEED` przy remisie ocen bloków), który wywołuje dokładnie opisany objaw na pierwszych trzech tekstach bez żadnego błędu po stronie ONNX Runtime.
3. **Narzędzie diagnostyczne przeszło pełną walidację syntetyczną (`3/3` trafne lokalizacje, `16/16` (`100%`) testów jednostkowych PASS zarówno pod `-I -B`, jak i `-I -B -O`, w tym regresje odrzucenia dryfu wewnątrz pojedynczej konfiguracji ORT oraz walidacji ścisłego schematu/typów `bool` w `evaluate_protocol_verdict`, `0` plików `__pycache__` / `.pyc`)** i jest gotowe do audytu docelowego skryptu wyboru bloków jako kolejnego kroku po akceptacji właściciela.
