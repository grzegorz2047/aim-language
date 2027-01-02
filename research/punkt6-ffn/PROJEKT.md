# Projekt: Punkt 6 — zamiana grup neuronów SwiGLU FFN i diagnostyka proporcji uwagi w AIM

## Zakres i odtwarzalność

Katalog `research/punkt6-ffn/` zawiera **samowystarczalny, lokalnie reprodukowalny** pakiet badawczy, kompilator i zestaw testów działający wyłącznie na danych syntetycznych (bez pobierania i bez ładowania wag prawdziwych modeli LLM). Wyniki empiryczne dla `SmolLM2-135M-Instruct@12fd25f7` opisane w [RAPORT.md](RAPORT.md) pochodzą z zewnętrznych przebiegów w środowisku obliczeniowym (Etapy 1–5) ze wskazanymi w raporcie skrótami SHA-256 plików `REPORT.json` i wcześniej zarejestrowanymi hipotezami (`H1–H3`, `H4–H6`, `H7–H9`).

## Składniki pakietu

1. **Protokół i prototyp zamiany grup neuronów SwiGLU FFN (`ffn_aim_proto.py`, `ffn_controls.py`):**
   - Rozbicie warstwy SwiGLU `MLP(x) = MLP_{S^c}(x) + f_S(x)` na resztę `S^c` i małą, deterministyczną regułę AIM `f_S` dla grupy `k` neuronów `S`.
   - Cztery rodziny reguł bazowych (`constant`, `token_table` ze słownikiem `SortedTokenMapper` i jawnym fallbackiem OOV, `rank1_linear`, `piecewise_2way` z gałęzią `if`) oraz dokładny rachunek bajtów w `BF16` (`min_profitable_k`, strażnik ujemnego zysku bajtów).
   - Ścisły protokół Etapu A (`discovery`, zamrożony kryptograficznie SHA-256) → Etap B (`holdout`) z:
     * **4 bramkowanymi kontrolami interwencyjnymi**: `zero`, `calib_mean` (z opcjonalnym rozdziałem `pos == 0` vs `pos >= 1`), `foreign_*` (surowy dawca + dopasowane normowo `foreign_wrong_trigger` i `foreign_wrong_direction`) oraz `matched_random_groups` (wymagające pełnej puli ważnych grup kontrolnych `R_1..R_M`),
     * **stratifikacją `unseen_id` i `changed_context`** (diagnostyka + opcjonalna twarda bramka `max_unseen_to_seen_mse_ratio`),
     * **nieujemną miarą wierności NLL per token (`abs_delta_nll_tok = mean(|nll - clean_nll|)`)** eliminującą fałszywy odzysk `> 100%` z przypadkowego znoszenia znaków,
     * **ochroną przed wyciekiem prefiksów przyczynowych (`>= 5` tokenów)** między Etapem A i Etapem B, pełnym strażnikiem `assert_sop_thresholds` oraz jawnym oznaczaniem reguł podanych ręcznie (`aim_params_source="override"`, werdykt `PASS_OVERRIDE` zamiast zwykłego `PASS`).
2. **Eksporter AIM `net` / `net multi` + deterministyczny `.safetensors` / `.aimdata` i wykonanie w ORT (`ffn_net_exporter.py`, `ffn_v2_exporter.py`, `ffn_v2_controls.py`):**
   - Czysto-pythonowy, bitowo deterministyczny zapis/odczyt `.safetensors` (`F32` oraz `BF16` RNE z obsługą `-0.0`/`±inf`/qNaN), deterministyczny koder realnych plików `.aimdata`, zapis źródeł `.aim`/`.multi.aim` z dokładnymi końcami linii LF (`UTF-8`), walidacja skończoności po rzutowaniu `f32`/`bf16`, strażnik nadpisywania (`overwrite=False`) bez pozostawiania osieroconych plików przy błędzie oraz referencyjne/diagnostyczne skompensowane sumowanie rozbite FP32 w NumPy (`two_sum_f32` + `neumaier_matmul_f32`, poza grafem ONNX).
   - Dla standardowego kompilatora `aim_lang.net.build.build_net` (`.aim`): warianty `F32` kompilują się bezpośrednio (dla `token_table` tworzony jest dedykowany `<name>.lookup.safetensors` z dokładnie zadeklarowaną wagą `f_tok_table`); dla `storage_dtype="BF16"` emitowany jest kompletny `.safetensors` + `.aimdata` + `.multi.aim` z jawnymi wagami `bf16` i `Cast(..., to=1)` kompilowany przez `aim_lang.net.multi.read_multi` (ponieważ `build_net` obsługuje wyłącznie `F32`/`I64`).
   - W `.multi.aim` rodzina `token_table` wykonuje mapowanie surowych identyfikatorów słownikowych `tok_id -> tok_idx` bezpośrednio w grafie ONNX (`f_tok_sorted_ids` + `Equal`/`Cast`/`ReduceMax`/`ArgMax`/`Gather` z jawnym fallbackiem OOV do wiersza `0`), a `constant` używa `Expand` dla dowolnego `seq_len >= 1`.
   - Kontrole dla unikalnych outlierów (`ffn_v2_controls.py`) bez luzowania progu `≥ 80%`:
     * `20` rozłącznych losowych grup `k`-neuronowych (z jawnym oznaczeniem `local_r2_scale_invariant=True`: w jednorodnym lokalnym `R²` skalarne skalowanie `alpha = rms_s / rms_r` skraca się algebraicznie i działa dopiero przy wstrzyknięciu resztkowym do dalszych warstw modelu),
     * `20` grup kontrolnych **dopasowanych profilem energii per neuron** (`profile_matched_controls`, wyrównujących posortowane widmo RMS i efektywną liczbę neuronów `N_eff` — nieskracalne w lokalnym `R²`),
     * `20` losowych jednostkowych kierunków wyzwalacza na samej grupie `S`,
     * oddzielna baza `pos == 0` vs `pos >= 1` (wyznaczana wyłącznie w Etapie A, bez cofania do średniej łącznej), test wyłączenia pojedynczej dominującej pozycji `pos* >= 1` wybranej wyłącznie w Etapie A oraz strażnik rzadkiego piku z centrowaniem po medianie Etapu A (`non_spike_recovery`, odcinający `floor(5% · n)` wierszy przy `> 90%` wariancji i `n >= 20`, uruchamiany zarówno na `pos >= 1`, jak i na wszystkich wierszach przy podanych pozycjach; bez pozycji wniosek obejmuje wyłącznie zachowane `>= 95%` wierszy po odcięciu — dla gęstszych pików `T < 20` wymagane jest podanie `pos_a`/`pos_b`).
3. **Granice proporcji uwagi, diagnostyka `< 4 KiB` i most 30 warstw FFN ↔ Uwaga (`attn_proportions.py`, `ffn_attn_bridge.py`):**
   - Ciasne dwupoziomowe górne ograniczenie top-`k` z water-fillingiem Lagrange'a, certyfikowany czysty-NumPy LP na atomach Venna dla przedziału `[M_min, M_max]`, bezwarunkowa wierzchołkowa dolna granica `L2` dla zmiennych proporcji na `12` odczytach, kontrprzykłady (`CE 1a`, `CE 1b`, `CE 3a`, `CE 3b`) oraz walidacja skończoności i maski przyczynowej wejść uwagi.
   - Zwarta diagnostyka per-pozycja `GroupPositionDiagnostic` (`1 180 B` binarnie + CRC32) rozróżniająca Klasy I/II/III i mieszanki adwersarialne, adapter do `netdbg/address_cells.py` (`48 B` FP64), rozszerzenie post-`O` `PostOV0HeadRecord` (`52 B`/głowicę, `≤ 64 B`) oraz jawne indeksowanie nagłówków CSV po identyfikatorze głowicy `L{l}.H{h}` w `ffn_attn_bridge.py`.
4. **Ślepy zestaw falsyfikacyjny v2 oraz hybrydowy eksporter całego bloku Attention + FFN (`slepy_zestaw_ffn_v2.py`, `hybrid_block_exporter.py`, [RAPORT_SLEPY_V2_I_HYBRYDA.md](RAPORT_SLEPY_V2_I_HYBRYDA.md)):**
   - Trudniejszy, ściśle odseparowany ślepy zestaw v2 (`18` przypadków adwersarialnych na mini-transformerach syntetycznych: osłabione reguły `< 80%`, organiczna pułapka skali RMSNorm, ataki ujemnymi/poza-zakresowymi ID tokenów, piki na `pos == 1` z/bez pozycji, częściowe widmo i brakujące klasy pozycji Etapu A) — `18/18` (`100%`) dokładnych werdyktów bez wycieku etykiet do runnera.
   - Samowystarczalny, utwardzony kompilator całych jedno- i wielowarstwowych bloków hybrydowych (GQA Attention: `active_pos0_bias`, `sparse_prev_selector`, `differential_gqa` + podział SwiGLU FFN) do deterministycznych plików `.safetensors` (`F32` i IEEE-754 RNE `BF16`), `.aimdata`, `.multi.aim` i `.onnx` przez `aim_lang.net.multi.read_multi`, z weryfikacją w `onnxruntime` CPU oraz dokładnym audytem bajtów (`0 B` rozbieżności ładunku na syntetycznych wymiarach SmolLM2-135M).

## Kontrakt użycia Etapu A → Etapu B (`ffn_controls.py`)

Funkcja `evaluate_stage_b(...)` sprawdza spójność strukturalną zamrożonego zamka Etapu A, poprawność parametrów wszystkich reguł (w tym zagnieżdżonych `trigger_rule`) oraz rozłączność prefiksów `>= 5` tokenów Etapu B względem zamrożonego indeksu `stage_a_prefix_sha256`, ale nie przyjmuje na wejściu samego korpusu `stage_a`. Przed uruchomieniem oceny w Etapie B wywołujący musi więc:
1. zachować oryginalny, wcześniej zamrożony skrót `plan_sha256` z Etapu A (nie akceptować odświeżonych sum kontrolnych z niezweryfikowanego pliku),
2. wywołać jawnie `verify_stage_a_lock(lock, stage_a=stage_a)` wobec rzeczywistego korpusu Etapu A, aby potwierdzić zgodność `stage_a_prefix_sha256` oraz `stage_a_unique_token_ids` z danymi discovery.

## Budżet bajtów (`SmolLM2-135M`: `d=576, H=1536`, `BF16`, spójny narzut `B_hdr=256 B`)

Każdy pojedynczy neuron SwiGLU kosztuje `3 * d * 2 = 3 456 B` w `BF16`. Poniższe wartości odpowiadają dokładnie funkcji `v2_rule_byte_budget(..., dtype="bf16", program_overhead_bytes=256)`. Rzeczywiste zserializowane rozmiary plików `.safetensors` (BF16) i grafów `.onnx` podano dodatkowo w [RAPORT.md](RAPORT.md) (§4).

| Rodzina reguł AIM | Parametry (`BF16` + skalary `f32`) | Payload | Razem (`+256 B`) | `k_min` (zysk netto > 0) |
|---|---:|---:|---:|---:|
| `pos0_beacon_branch` (`constant`) | `2d` | `2 304 B` | `2 560 B` | **1** |
| `pos0_beacon_branch` (`affine_rank1`) | `4d` | `4 608 B` | `4 864 B` | **2** |
| `threshold_rank1` (`piecewise_2way`) | `5d + 8 B` | `5 768 B` | `6 024 B` | **2** |
| `piecewise_rank2` (`rank=2`) | `11d + 4 B` | `12 676 B` | `12 932 B` | **4** |
| `piecewise_4way_2gate` (`rank=1`) | `14d + 8 B` | `16 136 B` | `16 392 B` | **5** |

## Uruchomienie testów

```bash
PYTHONDONTWRITEBYTECODE=1 python -I -B -m unittest discover -s research/punkt6-ffn -p "test_*.py" -v
```

Wszystkie `8` plików testowych (`test_attn_proportions.py`, `test_ffn_aim_proto.py`, `test_ffn_attn_bridge.py`, `test_ffn_controls.py`, `test_ffn_net_exporter.py`, `test_ffn_v2.py`, `test_slepy_zestaw_ffn_v2.py`, `test_hybrid_block_exporter.py`) działa w pełni lokalnie na danych syntetycznych (zero pobierania wag LLM). Testy wymagające zewnętrznych archiwów pomiarowych aktywują się wyłącznie przez opcjonalne zmienne środowiskowe (`AIM_FFN_REPORT_PATH`, `AIM_ADDRESSES_JSON`, `AIM_DYNAMIC_RESULT_GZ`, `AIM_LIMITS_JSON`, `AIM_CONTRASTS_JSON`, `AIM_PILOT_CSV_PATH`, `AIM_DEBUGGER_ROOT`) i czysto się pomijają, gdy archiwów brak.
