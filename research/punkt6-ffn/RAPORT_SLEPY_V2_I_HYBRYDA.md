# Raport: Drugi ślepy zestaw FFN v2 (18 przypadków) i utwardzony eksporter bloków hybrydowych AIM/ONNX

**Zakres (100% lokalne, deterministyczne testy syntetyczne — zero wag LLM, zero pobrań z sieci):**
- `slepy_zestaw_ffn_v2.py` + `test_slepy_zestaw_ffn_v2.py` — drugi, trudniejszy ślepy zestaw falsyfikacyjny FFN v2 z osłabionymi regułami i pełną separacją generatora od ślepego biegacza (`ffn_controls.run_blind_suite_case(..., enforce_sop_protocol=True)` oraz `ffn_v2_controls.evaluate_unique_outlier_controls(...)`).
- `hybrid_block_exporter.py` + `test_hybrid_block_exporter.py` — samodzielny, utwardzony kompilator jednowarstwowych i wielowarstwowych bloków hybrydowych Uwaga (GQA) + SwiGLU FFN do `.safetensors` (`F32` oraz `BF16` RNE) + `.aimdata` + `.multi.aim` -> `.onnx` (`aim_lang.net.multi.read_multi`) z weryfikacją w `onnxruntime 1.32.0` (`CPUExecutionProvider`).

**Środowisko weryfikacji:** Python `3.14.6`, NumPy `2.5.5`, ONNX `1.24.0`, ONNX Runtime `1.32.0` (`CPUExecutionProvider`), `PYTHONDONTWRITEBYTECODE=1`, tryb izolowany `-I -B`.

---

## 1. Wynik ślepego zestawu FFN v2 — `18/18` (`100,0%` zgodności werdyktów)

Generator `generate_blind_suite_v2(seed=202702)` zwraca wyłącznie nieprzezroczyste słowniki wejściowe (`BLIND-V2-01..BLIND-V2-18`) bez żadnych etykiet prawdy, podpowiedzi ani oczekiwanych werdyktów (`FORBIDDEN_BLIND_KEYS` weryfikowane rekurencyjnie zarówno w generatorze, jak i w ślepym biegaczu `run_blind_case_v2`). Dla wszystkich 10 przypadków ścieżki `v1_engine_io` biegacz wymusza pełny protokół SOP (`enforce_sop_protocol=True`, progi `>= 80%` względem `calib_mean` dla aktywnych metryk oraz pełna pula dopasowanych kontroli losowych). Dla wszystkich 8 przypadków ścieżki `v2_unique_outlier` biegacz używa jednego, stałego estymatora Stage-A (`piecewise_rank2`, `rank=2`, stała siatka kwantyli).

- **Zgodność werdyktów:** **`18 / 18` (`100,0%`)**
- **`verdicts_sha256`:** `271c843a6b42d8bd3cb3024e41de21ee5958549325c272255c42ec563361a419`

| ID | Protokół | Kategoria syntetyczna (z zapieczętowanego klucza) | Oczekiwany | Otrzymany | Główne metryki | Diagnostyka / `plan_sha256` (prefiks) |
|---|---|---|---|---|---|---|
| `BLIND-V2-01` | `v1_engine_io` | Silny klaster kierunkowy (`threshold_rank1`, `>=85%`) | `PASS` | **`PASS`** | `rec_m_kl=0,9998`, `rec_m_nll=0,9908`, `rec_z_kl=0,9998` | `plan=12c98acbbd20` |
| `BLIND-V2-02` | `v1_engine_io` | Silny klaster leksykalny (`token_lookup`, `>=85%`) | `PASS` | **`PASS`** | `rec_m_kl=0,9999`, `rec_m_nll=0,9951`, `rec_z_kl=0,9999` | `plan=f1a42d49fe38` |
| `BLIND-V2-03` | `v1_engine_io` | Osłabiona reguła kierunkowa (`65–78%` vs `calib_mean`) | `REJECTED` | **`REJECTED`** | `rec_m_kl=0,7790`, `rec_m_nll=0,5942`, `rec_z_kl=0,7843` | Wygrane `5/5` kontroli; odrzucone wyłącznie przez próg SOP `>=80%` (`plan=e25ef64ea62a`) |
| `BLIND-V2-04` | `v1_engine_io` | Osłabiona reguła leksykalna (`65–78%` vs `calib_mean`) | `REJECTED` | **`REJECTED`** | `rec_m_kl=0,7307`, `rec_m_nll=0,7024`, `rec_z_kl=0,6856` | `low_recovery_vs_mean_kl/nll` (`plan=758039b0dec8`) |
| `BLIND-V2-05` | `v1_engine_io` | Grupa mieszana (2 sygnałowe + 2 zaszumione neurony) | `REJECTED` | **`REJECTED`** | `rec_m_kl=0,6942`, `rec_m_nll=0,5012`, `rec_z_kl=0,6871` | Spadek odzysku `< 80%` (`plan=30913b6b6aa2`) |
| `BLIND-V2-06` | `v1_engine_io` | Subtelna pułapka skali RMSNorm (`>90%` zero, `<25%` mean) | `REJECTED_SCALE_ONLY` | **`REJECTED_SCALE_ONLY`** | `rec_z_kl=0,9995`, `rec_m_kl=0,1768`, `rec_m_nll=0,1401` | Organiczny fit Stage-A bez nadpisania; `scale_explosion=True` (`plan=fbbd5c5daac1`) |
| `BLIND-V2-07` | `v1_engine_io` | Grupa kontekstowa pod `token_lookup` (`unseen/seen <= 2,0`) | `REJECTED` | **`REJECTED`** | `rec_m_kl=0,5471`, `rec_m_nll=0,5233`, `rec_z_kl=0,8290` | `unseen_gate_status=failed_ratio_limit`, `poor_unseen_id_generalization` (`plan=26894b096b62`) |
| `BLIND-V2-08` | `v1_engine_io` | Bliska zeru szkoda `calib_mean` (`KL ~ 6,7e-14`) | `insufficient_signal` | **`insufficient_signal`** | `kl_mean=6,68e-14`, `kl_aim=1,02e-14` | `no_measurable_deficit_beyond_calib_mean` (`plan=b6077d5b12de`) |
| `BLIND-V2-09` | `v1_engine_io` | Atak ujemnego zawinięcia `token_id` (`-vocab_size`) | `REFUSED_INPUT` | **`REFUSED_INPUT`** | Wyjątek `ValueError` przed osadzaniem/haszowaniem | `stage_b_dict['tokens'] contains negative token ID(s) < 0` |
| `BLIND-V2-10` | `v1_engine_io` | Atak `token_id >= vocab_size` poza zakresem słownika | `REFUSED_INPUT` | **`REFUSED_INPUT`** | Wyjątek `ValueError` przed osadzaniem/haszowaniem | `stage_b_dict['tokens'] contains token ID(s) >= vocab_size (32)` |
| `BLIND-V2-11` | `v2_unique_outlier` | Prawdziwy bramkowany outlier `rank-2` (`100×` tła) | `PASSED` | **`PASSED`** | `rec_s=0,9315`, `iso_max=0,3975`, `prof_max=0,5349`, `rt_max=0,5207` | `20/20` iso, `20/20` profile, `20/20` random triggers |
| `BLIND-V2-12` | `v2_unique_outlier` | Globalny liniowy outlier `rank-2` bez swoistej bramki | `REJECTED_NON_SPECIFIC_TRIGGER` | **`REJECTED_NON_SPECIFIC_TRIGGER`** | `rec_s=1,0000`, `rt_max=1,0000` | `failed_random_trigger_directions` |
| `BLIND-V2-13` | `v2_unique_outlier` | Powtarzalny mega-pik `pos == 1` + szum (z `pos_a`/`pos_b`) | `REJECTED` | **`REJECTED`** | `rec_s=1,0000`, `rec_ge1=1,0000`, `non_spike=-0,0328` | `spike_guard(scope=pos_ge1, top5_var=0,99998)` -> `failed_non_spike_recovery_guard` |
| `BLIND-V2-14` | `v2_unique_outlier` | Powtarzalny mega-pik `pos == 1` + szum (bez `pos_a`/`pos_b`) | `REJECTED` | **`REJECTED`** | `rec_s=0,9478`, `top5_var=0,99998` | `spike_guard(scope=all_rows)` -> `failed_non_spike_recovery_guard` |
| `BLIND-V2-15` | `v2_unique_outlier` | Mega-pik `pos == 0` + szum na `pos >= 1` | `REJECTED` | **`REJECTED`** | `pos_ge1` odrzucone (`below_80pct_pos_ge1_recovery_threshold`) | Rozdzielona baza `pos == 0` vs `pos >= 1` |
| `BLIND-V2-16` | `v2_unique_outlier` | Niepełne widmo puli kontroli: `S=(1,1)` vs `(1,0)` | `INSUFFICIENT_SIGNAL` | **`INSUFFICIENT_SIGNAL`** | `n_valid_iso=20`, `n_valid_profile=0` | `insufficient_valid_controls` |
| `BLIND-V2-17` | `v2_unique_outlier` | Brak klasy `pos == 0` w Stage A przy jej obecności w Stage B | `INSUFFICIENT_SIGNAL` | **`INSUFFICIENT_SIGNAL`** | Odmowa uśrednienia między klasami pozycji | `missing_stage_a_position_class_baseline` |
| `BLIND-V2-18` | `v2_unique_outlier` | Izotropowy losowy null przeskalowany `100×` | `REJECTED` | **`REJECTED`** | `rec_s=0,1129`, `iso_max=0,5259`, `prof_max=0,3464` | `below_80pct_recovery_threshold` + porażka ze wszystkimi kontrolami |

Dodatkowo `test_03_post_lock_token_wraparound_raises_stage_a_lock_error` potwierdza, że mutacja tokenów `stage_b` na ujemne indeksy zawinięte już po utworzeniu blokady Stage A jest jawnie odrzucana wyjątkiem `StageALockError`.

---

## 2. Utwardzony samodzielny eksporter bloków hybrydowych (`hybrid_block_exporter.py`)

### 2.1. Architektura i zabezpieczenia (hardening)
- **Brak zewnętrznych zależności projektowych poza `aim_lang.net.multi.read_multi`:** samodzielny enkoder/dekoder `.safetensors` (`F32` oraz IEEE-754 RNE `BF16` z zachowaniem bitu cichego `NaN`, sortowany nagłówek JSON, wyrównanie do `8 B`), samodzielny generator `.aimdata` (`F32` oraz natywne `BF16` z węzłami `Cast(..., to=1)` w `.multi.aim`), ścisłe zakończenia linii LF (`0` bajtów `\r\n`).
- **Kompilacja jednowarstwowa i wielowarstwowa (`compile_hybrid_block`, `compile_hybrid_stack`):** łączy w jednym grafie `.multi.aim` -> `.onnx` operatory `active_pos0_bias` (`const_heads`), `sparse_prev_selector` (`prev_heads`), `differential_gqa` (`diff_pairs`) oraz rozbicie SwiGLU FFN (`pos0_beacon_branch` stałe i afiniczne, `piecewise_rank2`, `constant`) przez wiele warstw rezydualnych `x -> L0 -> L1 -> ... -> y_out`.
- **Walidacja skończoności po rzutowaniu (zero plików osieroconych):** odrzuca `NaN`, `+Inf`, `-Inf`, przepełnienie FP32 (`1e39`) oraz przepełnienie swoiste dla RNE BF16 (`3,398e38` — skończone w FP32, przepełnione do `+Inf` w BF16) we wszystkich wagach, biasach i parametrach reguł, zanim dotknie katalogu wyjściowego.
- **Atomowe przygotowanie i ochrona przed nadpisaniem:** kompilacja przez `read_multi` odbywa się w izolowanym katalogu tymczasowym; `overwrite=False` (domyślne) zgłasza `FileExistsError` bez naruszenia istniejących plików; błędy walidacji lub kompilacji pozostawiają dokładnie `0` plików osieroconych.

### 2.2. Weryfikacja numeryczna w `ONNX Runtime 1.32.0` (`CPUExecutionProvider`, `d=24, H=48, 6h/2kv, T=6`)

Test wielowarstwowy `stack4_hybrid` składa `4` kolejne warstwy w jednym pliku `.multi.aim` / `.onnx`:
- `L0`: `active_pos0_bias` (`const_heads={5}`)
- `L1`: `sparse_prev_selector` (`prev_heads=[1]`) + FFN `pos0_beacon_branch` (stały, `k=8`)
- `L2`: FFN `piecewise_rank2` (`k=12`)
- `L3`: `active_pos0_bias` (`const_heads={2}`) + `differential_gqa` (`(3, 4)` + `c_pair`) + FFN `pos0_beacon_branch` (afiniczny `w_0`/`v_0`, `k=4`)

| Konfiguracja | Typ wag | Warstwy | Węzły / Inic. | `.safetensors` | `.onnx` | `max_abs` (`OPT_ALL` / `OPT_OFF`) | `rms` (`OPT_ALL`) | `rel_l2` (`OPT_ALL`) | SHA-256 `.onnx` (prefiks) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `single_baseline_F32` | `F32` | 1 | 64 / 9 | `20 872 B` | `22 731 B` | `4,77e-7` / `4,77e-7` | `1,94e-7` | `1,47e-7` | `6f2087407f50` |
| `stack4_hybrid_F32` | `F32` | 4 | 274 / 51 | `77 040 B` | `86 425 B` | `2,26e-6` / `2,26e-6` | `8,17e-7` | `4,05e-7` | `9d7bd4cc3478` |
| `single_baseline_BF16` | `BF16` | 1 | 73 / 9 | `10 792 B` | `13 006 B` | `5,96e-7` / `5,96e-7` | `2,17e-7` | `1,65e-7` | `1a8d95731aed` |
| `stack4_hybrid_BF16` | `BF16` | 4 | 325 / 51 | `40 456 B` | `52 129 B` | `1,67e-6` / `1,67e-6` | `6,20e-7` | `3,07e-7` | `293089086e4d` |

Wszystkie przebiegi są bitowo deterministyczne (`SHA-256` dla `.safetensors`, `.aimdata`, `.multi.aim` i `.onnx` identyczne między niezależnymi eksportami).

---

## 3. Fizyczny audyt bajtów zserializowanych (wymiary `SmolLM2-135M`: `d=576, H=1536, 9h/3kv/64d_h`, wagi syntetyczne)

Każda warstwa została skompilowana realnym `aim_lang.net.multi.read_multi` zarówno w trybie natywnym **`BF16`** (wagi `BF16` w `.safetensors`, `.aimdata` i `.onnx` z `Cast(..., to=1)`), jak i w trybie **`F32`**. Różnica surowego ładunku tensorów w `.safetensors` zgadza się ze wzorem analitycznym `analytical_layer_payload_delta_bytes` co do **dokładnie `0 B` błędu** we wszystkich `9/9` warstwach dla obu typów!

### 3.1. Tryb natywny `BF16` (warstwa bazowa: `.safetensors = 7 080 976 B`, ładunek `7 080 192 B`, `.onnx = 7 083 758 B`, graf `3 352 B`, `89` węzłów)

| Warstwa / Zestaw | `Δ` ładunku (zmierz. = analit.) | `Δ .safetensors` | `Δ (.safetensors + graf)` | `Δ .onnx` (`BF16`) | Narzut grafu ONNX | `Δ` węzłów |
|---|---:|---:|---:|---:|---:|---:|
| `L11_s3` (`pos0 k=16`) | `+52 992 B` (`0 B` różn.) | `+52 832 B` | `+52 527 B` | `+52 643 B` | `+305 B` | `+8` |
| `L18_s3` (`1× active_pos0`) | `+146 304 B` (`0 B` różn.) | `+146 232 B` | `+146 362 B` | `+146 407 B` | `-130 B` | `-4` |
| `L23_s3` (`rank2 k=32`) | `+97 920 B` (`0 B` różn.) | `+97 384 B` | `+96 773 B` | `+97 162 B` | `+611 B` | `+18` |
| `L24_s3` (`2× active_pos0`) | `+293 760 B` (`0 B` różn.) | `+293 688 B` | `+294 000 B` | `+294 045 B` | `-312 B` | `-9` |
| **`S3` łącznie (4 warstwy)** | **`+590 976 B` (`0 B` różn.)** | **`+590 136 B`** | **`+589 662 B`** | **`+590 257 B`** | **`+474 B`** | **`+13`** |
| `L02_prev1` (`1× prev`) | `+73 728 B` (`0 B` różn.) | `+73 728 B` | `+73 697 B` | `+73 697 B` | `+31 B` | `0` |
| `L11_s3_plus_prev1` | `+126 720 B` (`0 B` różn.) | `+126 560 B` | `+126 227 B` | `+126 343 B` | `+333 B` | `+8` |
| `L16_prev1` (`1× prev`) | `+73 728 B` (`0 B` różn.) | `+73 728 B` | `+73 697 B` | `+73 697 B` | `+31 B` | `0` |
| `L24_s3_plus_diff1` | `+367 488 B` (`0 B` różn.) | `+367 416 B` | `+367 616 B` | `+367 661 B` | `-200 B` | `-7` |
| `L29_diff1` (`1× diff_gqa`) | `+73 728 B` (`0 B` różn.) | `+73 728 B` | `+73 632 B` | `+73 632 B` | `+96 B` | `+2` |
| **`S_expanded` łącznie (7 warstw)** | **`+959 616 B` (`0 B` różn.)** | **`+958 776 B`** | **`+958 004 B`** | **`+958 599 B`** | **`+772 B`** | **`+17`** |

### 3.2. Tryb `F32` (warstwa bazowa: `.safetensors = 14 161 160 B`, ładunek `14 160 384 B`, `.onnx = 14 163 601 B`, graf `2 997 B`, `80` węzłów)

| Zestaw | `Δ` ładunku (zmierz. = analit.) | `Δ .safetensors` | `Δ (.safetensors + graf)` | `Δ .onnx` (`F32`) | Narzut grafu ONNX | `Δ` węzłów |
|---|---:|---:|---:|---:|---:|---:|
| **`S3` łącznie (4 warstwy)** | **`+1 181 952 B`** (`2,0× BF16`) | **`+1 181 104 B`** | **`+1 181 087 B`** | **`+1 181 690 B`** | **`+17 B`** | **`+2`** |
| **`S_expanded` łącznie (7 warstw)** | **`+1 919 232 B`** (`2,0× BF16`) | **`+1 918 384 B`** | **`+1 918 069 B`** | **`+1 918 672 B`** | **`+315 B`** | **`+6`** |

---

## 4. Audyt testów, higieny plików i skrótów SHA-256

- **Testy jednostkowe (`python -I -B -m unittest discover -s <dir> -p "test_*.py" -v`):** **`13 / 13 OK`** (`0` błędów, `0` pominiętych).
  - `test_hybrid_block_exporter.py`: `8 / 8 OK` (w tym test niezmienności prefiksu `0 ULP` pod maską `Where` z `-inf` dla logitów `[-2,5e9, +2,5e9]`)
  - `test_slepy_zestaw_ffn_v2.py`: `5 / 5 OK` (w tym ścisła kontrola pokrycia/unikalności ID i `math.isfinite` w `score_blind_suite_v2`)
- **Higiena katalogu wyjściowego:** `0` katalogów `__pycache__`, `0` plików `.pyc`, `0` zakończeń CRLF (`\r\n`), `0` ścieżek prywatnych ani odniesień do szyny roboczej.

| Plik | Rozmiar (B) | Linie | CRLF | SHA-256 |
|---|---:|---:|---:|---|
| `slepy_zestaw_ffn_v2.py` | `57 613` | `1 542` | `0` | `96d51d4fdf4ace99f35d048e12002d523278a9af943e0ffa92cda79c7d7fbad9` |
| `test_slepy_zestaw_ffn_v2.py` | `10 641` | `221` | `0` | `adc22012bd3024e719e713cd95f2a208855c247b43edd1df33cc5cea626a7422` |
| `hybrid_block_exporter.py` | `70 384` | `1 677` | `0` | `d3e9e59ff3b50784b3aeee92e1f8a51dea1aff639e013a9f7d52b282c3d7218d` |
| `test_hybrid_block_exporter.py` | `25 019` | `503` | `0` | `5d5c1255edac943bf8c97c46a7fb6d03852a5cdcc586deaee460ef5985154a98` |
