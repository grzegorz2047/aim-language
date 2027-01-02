# Raport weryfikacji syntetycznej protokołu `480 × 5 = 2 400` par dla SmolLM2-360M (ROADMAP.pl.md pkt 8)

## 1. Zakres i reżim izolacji

Niniejszy raport dokumentuje kompletny, pre-rejestrowany protokół (`PLAN_360M_2400_PAR.md`), wektorowy symulator i niezależny oceniacz czysto w NumPy (`protokol_2400_par.py`), pełny zestaw testów jednostkowych (`test_protokol_2400_par.py`) oraz pełnoskalowy benchmark 7 reżimów (`WYNIKI_2400_PAR.json`) dla **punktu 8** z `ROADMAP.pl.md` (**SmolLM2-360M**: $32 \times 15 = 480$ głowic $\times 5$ rodzin reguł = **$2\,400$ par**, wybór **$\le 1$ pary**, fizyczny sejf dla **432 tekstów**).

Zasady ścisłej izolacji zachowane w całym przebiegu:
- **100% danych syntetycznych** generowanych w pamięci (deterministyczny `PCG64`, zero pobierania i uruchamiania prawdziwych modeli LLM).
- **Zero dostępu do rzeczywistego zbioru końcowego 432 tekstów holdout**, zero dostępu do zewnętrznych archiwów oraz zero modyfikacji kodu produkcyjnego.
- Wszystkie uruchomienia wykonane pod `python -I -B` (Python 3.14.6, NumPy 2.5.5) ze zmienną `$env:PYTHONDONTWRITEBYTECODE='1'`; w katalogu wynikowym jest dokładnie **0** katalogów `__pycache__` i **0** plików `.pyc`.
- Brak polegania na `assert` w walidacji i niezmiennikach bezpieczeństwa — zweryfikowano pod flagą `-O` (`test_validation_safe_under_python_O_flag`).

---

## 2. Podsumowanie parametrów i bramek protokołu (`smol360m-2400-v1`)

| Parametr / Bramka | Wartość pre-rejestrowana |
|---|---|
| Siatka przeszukiwania | $32 \text{ warstwy} \times 15 \text{ głowic} = 480 \text{ głowic} \times 5 \text{ reguł} = \mathbf{2\,400}$ par |
| Rodziny reguł | `R1_BOS_CURR_PREFIX`, `R2_LOCAL_WINDOW_EXP`, `R3_PREV_TOKEN_COPY`, `R4_INDUCTION_MATCH`, `R5_SPARSE_TOPK_ANCHOR` |
| Maksymalna liczba wybieranych par | **`1`** (`max_selected_pairs == 1`, twardy niezmiennik w `ProtocolConfig`, `ProtocolLock`, `SealedHoldoutVault`) |
| **Gate 0** (Powtarzalność międzyprocesowa) | `max_ulp_tol = 0` (`0 ULP`), `replay_tol = 0.0`, $\ge 2$ świeże procesy; porażka zatrzymuje bieg przed Stage A/V |
| **Gate 1** (Mierzalna szkoda `calib_mean`) | $\overline{\Delta\text{NLL}_{\text{mean}}} \ge \tau_{\text{damage}} = 0{,}005$, $\text{CI}_{\text{lo}} > 0{,}0$, $\text{CI\_width}/\overline{\Delta\text{NLL}_{\text{mean}}} \le 0{,}80$; Stage A Bonferroni $\alpha = 0{,}05/480$, konserwatywne $df = n_d - 1 = 47$ ($t_{\text{crit}} \approx 4{,}021$) |
| **Gate 2** (Odzysk $\ge 80\%$ i precyzja) | $\text{rec\_vs\_mean} \ge 0{,}80$, $\text{CI}_{\text{lo}}(\text{rec}) \ge 0{,}80$, $\text{CI}_{\text{lo}}(\text{recovery\_slack}) \ge 0{,}0$, $\text{CI\_width}(\text{rec}) \le 0{,}15$; Stage A Bonferroni $\alpha = 0{,}05/2\,400$, konserwatywne $df = n_d - 1 = 47$ ($t_{\text{crit}} \approx 4{,}521$) |
| **Gate 3** (Pokonanie prostszych zamienników) | Jednoczesne $\text{CI}_{\text{lo}} > 0{,}0$ wobec: `zero`, `calib_mean`, `foreign_head_rule` oraz `simpler_subrule` |
| **Gate 4** (Fizyczny sejf `SealedHoldoutVault`) | $N_H = 432$ ($3 \times 144$, waga domenowa $\frac{1}{3}$), jawne `doc_ids` w `SplitNLLTensor` (bez cichej autogeneracji), obowiązkowe `calib_doc_ids` (`STAGE_C_N_DOCS = 96`, odrzucane `None` / goły `str` / `bytes` / `len != 96` / duplikaty) oraz programowa rozłączność `doc_ids` i macierzy NLL pomiędzy `C / A / V / H` przed Gate 0, obowiązkowy pre-Stage-A 64-hex `rule_params_sha256`, zamek SHA-256 `ProtocolLock`, odmowa otwarcia przy porażce Gate 0 / 0 kandydatach / braku precyzji, jednokrotne otwarcie (`HoldoutVaultAlreadyOpenedError` przy drugiej próbie), `ProtocolLockError` przy manipulacji |
| Obowiązkowy zakres uogólnienia | `generalization_scope = "single_pair_only_no_cross_head_generalization"` |
| `config_sha256` | `272e091972258028e171101845e691412739ca022e264260e7f72036bba0aef2` |

---

## 3. Wyniki pełnoskalowego benchmarku 7 reżimów (`WYNIKI_2400_PAR.json`)

Benchmark uruchamia pełną siatkę `480 × 5 = 2 400` par z pełnym warstwowym bootstrapem (`B_A = 2 000`, `B_V = 4 000`, `B_H = 10 000` losowań `PCG64`) oraz rzeczywistym testem Gate 0 w dwóch świeżych izolowanych podprocesach `python -I -B`.

- **Czas wykonania pełnego benchmarku 7 reżimów:** `4.025 s` (powtórny bieg weryfikacyjny potwierdził bitowo identyczny `benchmark_sha256`).
- **Deterministyczny skrót benchmarku (`benchmark_sha256`, bitowo identyczny w obu biegach):**  
  `7bae087be4117eea4016384cae81e2f13091b6122157571abb46aeed79b75d8c`
- **Rzeczywista kontrola międzyprocesowa Gate 0 (`2` świeże podprocesy `python -I -B`):**  
  `passed = true`, `max_ulp = 0`, `max_abs_diff = 0.0`, identyczne `run_digests`: `9219eef08e28950ac79ec5555ea3f52cc44079e20c08001f032a0324bebc0259`, `digest_sha256 = eacbf42e61b28bb4d6b9973c5ceaead2bc90a3044b6100cecaba5ed0c36985b3`.

### 3.1. Zbiorcza tabela wszystkich 7 reżimów

| # | Reżim | Opis scenariusza | Wybrane pary | `holdout_opened` / `opened_count` | Werdykt (`verdict`) | Kluczowa weryfikacja |
|---|---|---|---|---:|---|---|
| **1** | `pure_2400_null` (5 ziaren: `101–105`) | `12 000` ocen par (`5 × 2 400`), w tym po `240` aktywnych głowic z realną szkodą `calib_mean` i regułami poniżej progu 80% | **`0/5`** (`0` fałszywych wyborów) | `False` / `0` | `nierozstrzygnięte` | `n_stage_a_shortlist = 0` na wszystkich 5 ziarnach; FWER chroni przed przekłamaniami po selekcji |
| **2a** | `insufficient_precision` (zaszumiona szkoda) | Wszczepiona para `(14, 7, R1)`: $\Delta\text{NLL}_{\text{mean}} = 0{,}030$, $\text{SD} = 0{,}220$ (CI przecina `0`) | `0` | `False` / `0` | `nierozstrzygnięte` | `verdict_detail = "nierozstrzygnięte: brak precyzji pomiaru"`, `n_precision_blocked_stage_a = 1` |
| **2b** | `insufficient_precision` (szeroki CI odzysku na Stage V) | Wszczepiona para `(19, 3, R4)` przechodzi Stage A (`shortlist=1`), na Stage V CI odzysku `[0.6373, 0.9308]` przecina `0.80` (szer. `0.2935 > 0.15`) | `0` | `False` / `0` | `nierozstrzygnięte` | `verdict_detail = "nierozstrzygnięte: brak precyzji pomiaru"`, `stage_v_n_imprecise = 1` |
| **3** | `repeatability_gate_failed` | Wstrzyknięta rozbieżność `1 ULP` na Gate 0 (mimo obecności prawdziwej pary w `2 400`) | `0` | `False` / `0` | `nierozstrzygnięte` | Zatrzymanie **przed** Stage A i Stage V (`stage_a = None`, `stage_v = None`), `max_ulp = 1` |
| **4** | `scale_or_simpler_rule_decoy` | 3 pułapki: (A) `95%` wobec `zero`, gorsza niż `calib_mean`; (B) `91%` wobec `calib_mean`, gorsza niż `simpler_subrule`; (C) `90%`, gorsza niż `foreign_head_rule` | `0` | `False` / `0` | `nierozstrzygnięte` | `2 000` par pokonuje samo `zero` ($\ge 80\%$), `8` par zawodzi na Gate 3; wszystkie pułapki odrzucone |
| **5** | `one_true_pair_among_2399_nulls` | Dokładnie 1 prawdziwa para `(16, 0, R4_INDUCTION_MATCH)` wśród `2 399` zer/szumów | **`[[16, 0, "R4_INDUCTION_MATCH"]]`** (`len == 1`) | **`True` / `1`** | **`PASSED_SINGLE_PAIR`** | Holdout 432: szkoda `0.048047` CI `[0.047597, 0.048499]`, odzysk `91.04%` CI `[90.64%, 91.42%]`, `vs_simpler` CI `[0.015114, 0.015991]`; 2. próba otwarcia rzuca `HoldoutVaultAlreadyOpenedError`; `generalization_scope = "single_pair_only_no_cross_head_generalization"` |
| **6** | `two_competing_true_pairs` | 2 konkurujące prawdziwe pary: `(6, 8, R1)` i `(21, 12, R4)` (obie zaliczają Stage V: `n_passing_before_cap = 2`) | **`[[21, 12, "R4_INDUCTION_MATCH"]]`** (`len == 1`) | **`True` / `1`** | **`PASSED_SINGLE_PAIR`** | Ścisły limit `<= 1`; deterministyczny wybór wg najwyższego `ci_lo(recovery_slack)` na Stage V; `(6, 8, R1)` wyłącznie w `runner_up_candidates` |
| **7** | `lock_tampering` | Manipulacja wybraną parą oraz obniżenie progu `min_recovery` (`0.80 -> 0.50` z przeliczeniem hasha) po Stage V | — (zablokowano) | `False` / **`0`** | `ProtocolLockError` | Oba wektory (i 6 wektorów w `unittest`) przechwycone przez `ProtocolLockError` **zanim** sejf się otworzy (`opened_count == 0`) |

### 3.2. Szczegóły ziaren w Reżimie 1 (`pure_2400_null`, 5 ziaren × 2 400 par)

| Ziarno | Zbadane pary | Głowice po Gate 1 FWER | Krótka lista Stage A | Wybrane pary | `holdout_opened` | `opened_count` | Werdykt |
|---:|---:|---:|---:|---:|---:|---:|---|
| `101` | `2 400` | `240` | `0` | `0` | `False` | `0` | `nierozstrzygnięte` |
| `102` | `2 400` | `240` | `0` | `0` | `False` | `0` | `nierozstrzygnięte` |
| `103` | `2 400` | `240` | `0` | `0` | `False` | `0` | `nierozstrzygnięte` |
| `104` | `2 400` | `240` | `0` | `0` | `False` | `0` | `nierozstrzygnięte` |
| `105` | `2 400` | `240` | `0` | `0` | `False` | `0` | `nierozstrzygnięte` |

---

## 4. Wyniki testów jednostkowych (`unittest discover`)

Polecenie:
```bash
PYTHONDONTWRITEBYTECODE=1 python -I -B -m unittest discover -s research/protokol-360m-2400 -p "test_*.py" -v
```
Wynik: **`Ran 22 tests in 6.888s — OK (22/22 PASS, 0 FAIL, 0 ERROR)`** (również **`22/22 PASS`** pod flagą `python -I -B -O`).

| Grupa testów | Testy | Status |
|---|---|---|
| Prymitywy matematyczne i Gate 0 | `test_grid_dimensions_and_invariants`, `test_student_t_exact_analytical_identities` (Cauchy $df=1$, $df=2$, granica normalna), `test_ieee754_ulp_distance_exactness` (`±0.0`, przejścia przez zero, `float32/64`), `test_real_cross_process_gate0_repeatability` (2 świeże podprocesy `-I -B`) | **4/4 PASS** |
| 7 reżimów pełnoskalowych (`2 400` par) | `regime1` (5 ziaren), `regime2a` (zaszumiona szkoda), `regime2b` (szeroki CI na Stage V), `regime2c` (szeroki CI na Stage A+V), `regime3` (`1 ULP` halt + `HoldoutRefusedError`), `regime4` (3 pułapki: `zero 95%`, `simpler_subrule`, `foreign_rule`), `regime5` (1 prawdziwa para + `HoldoutVaultAlreadyOpenedError`), `regime6` (2 konkurujące pary `<= 1`), `regime6b` (dokładny remis leksykograficzny), `regime7` (6 wektorów manipulacji `ProtocolLockError` + nienaruszony sejf) | **10/10 PASS** |
| Bezpieczeństwo, rozłączność `C/A/V/H`, FWER `df=47` i niepowtarzalność holdoutu | `test_holdout_non_replication_rejects_and_seals_permanently`, `test_validation_safe_under_python_O_flag` (`-O`), `test_split_doc_id_and_payload_disjointness_enforced_across_c_a_v_h` (`A=V`, skopiowane tablice, nakładki `C∩A`, `A∩V`, `V∩H`, duplikaty), `test_missing_or_malformed_stage_c_rule_params_sha256_rejected_before_stage_a`, `test_stage_a_unequal_single_domain_variance_fwer_bound_df47` (wariancja skupiona w jednej domenie $\sigma=(1,0,0)$), `test_split_nll_tensor_requires_explicit_valid_doc_ids` (brak/None/str/bytes/zła długość `doc_ids`), `test_calib_doc_ids_mandatory_and_strictly_validated_before_gate0` (`None`, goły 96-znakowy `str`/`bytes`, `len == 95`, duplikaty przed Gate 0), `test_single_repeated_doc_id_between_stage_a_and_row_permuted_stage_v_rejected` (1 wspólny `doc_id` mimo przestawionych wierszy i różnych hashy tablic) | **8/8 PASS** |

---

## 5. Skróty kryptograficzne SHA-256 artefaktów i zamków

### 5.1. Zamki kryptograficzne i skróty protokołu z `WYNIKI_2400_PAR.json`

| Obiekt | SHA-256 |
|---|---|
| `config_sha256` (`ProtocolConfig`) | `272e091972258028e171101845e691412739ca022e264260e7f72036bba0aef2` |
| `cross_process_gate0.digest_sha256` | `eacbf42e61b28bb4d6b9973c5ceaead2bc90a3044b6100cecaba5ed0c36985b3` |
| `regime5.lock_sha256` (`(16, 0, R4_INDUCTION_MATCH)`) | `b9713123355d5e7ca09d05e6a4e3c26ee1e571469cceaf728ba9076ef37d9314` |
| `regime6.lock_sha256` (`(21, 12, R4_INDUCTION_MATCH)`) | `774e1b42e8d67884a9e65a69e53738018852a03267915993a838741a106c6266` |
| `benchmark_sha256` (deterministyczny) | `7bae087be4117eea4016384cae81e2f13091b6122157571abb46aeed79b75d8c` |

### 5.2. Pliki w katalogu `research/protokol-360m-2400/`

| Plik | Rozmiar (B) | SHA-256 |
|---|---:|---|
| `PLAN_360M_2400_PAR.md` | `18 617` | `481b81edf4cdc45bebd6ef1f7ad099491a17f8bac9dd38d29b9e85aa0437c562` |
| `protokol_2400_par.py` | `100 454` | `d899242f5923a5f4bccd7c21e122d36d4bf915c497f940ad17f7e5523be7c9ca` |
| `test_protokol_2400_par.py` | `51 736` | `7e3d3eed68e26eebee60ed51ad1dbbfd17589ea911791ebd9bb3fe5e0327e6d1` |
| `WYNIKI_2400_PAR.json` | `8 006` | `b8eaadd1c00d9bf4fed461370f5b79cc2f69da11f6fe348530388c74a52cdce0` |

*(Liczba `__pycache__` oraz `.pyc` w katalogu: **0**.)*

---

## 6. Polecenia odtworzenia

```bash
PYTHONDONTWRITEBYTECODE=1 python -I -B -m unittest discover -s research/protokol-360m-2400 -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python -I -B research/protokol-360m-2400/protokol_2400_par.py --benchmark --out research/protokol-360m-2400/WYNIKI_2400_PAR.json
```
