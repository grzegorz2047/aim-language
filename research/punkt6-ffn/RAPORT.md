# Raport: Punkt 6 (FFN / SwiGLU), obwód dwóch beaconów `pos0` i eksporter AIM/ORT

Gałąź robocza `antigravity/punkt6-ffn` (na podstawie `origin/main` = `91d2943`).  
Projekt, założenia i budżet bajtów: [PROJEKT.md](PROJEKT.md).

> **Uwaga o pochodzeniu wyników i odtwarzalności:** kod protokołu, eksporterów AIM/ONNX, kontroli oraz wszystkie testy jednostkowe w `research/punkt6-ffn/` działają w pełni lokalnie i samowystarczalnie wyłącznie na danych syntetycznych (zero pobierania wag LLM). Tabele empiryczne dla `SmolLM2-135M-Instruct@12fd25f7` (`model.safetensors` SHA-256 `5af571cb...68ab8c`) pochodzą z pięciu zewnętrznych przebiegów w środowisku obliczeniowym CPU (`REPORT.json` SHA-256):
> - Etap 1 (`AG-CLOUD-FFN-PROBE-1`): `4979c0bfd02e07d3acc9e608186a5921fe20034cb5d33b687f5d169d3ef3a418`
> - Etap 2 (`AG-CLOUD-FFN-PROBE-2`): `3e0447c7397b177b2bcf4068473ff354b8d61705f35f9d1a3e1b7b8c75ed31ea`
> - Etap 3 (`AG-CLOUD-BEACON-PARKING-3`, zarejestrowane z góry `H1–H3`): `faab3683031b21032825138c8bb6c751fc158c79cb95ac8c13f8e2e2dcb93adf`
> - Etap 4 (`AG-CLOUD-HYBRID-JOINT-4`, zarejestrowane z góry `H4–H6`): `1ea750c9f66704c62802b3fa7b108b07419181c04eec815653b2dca77db28a59`
> - Etap 5 (`AG-CLOUD-SCAN-BOS-5`, zarejestrowane z góry `H7–H9`): `04ed90aaa924720afddd4dd8f6ff86a5110d3cee33ad36881e82cd9059e74ba2`

## 1. Wniosek główny

1. **Eksploracyjna 30-warstwowa sonda SwiGLU (`AG-CLOUD-FFN-PROBE-1`, `SmolLM2-135M-Instruct@12fd25f7`, `588,95 s`, `1318 MB` RSS, `7/7 replay_ok=True`, `KL ≈ 2e-9`):**
   - W całym modelu jest **`0,0%` martwych i `0,0%` rzadkich (`<1%`) neuronów** (`0/46 080`) — proste statyczne przycinanie martwych neuronów usuwa `0%`.
   - **`L00.MLP` jest w `98,9%` czystą funkcją `token_id`** (`R²_adj(x_0) = 0,940`, `R²_adj(h_0) = 0,981`, `R²_adj(y_0) = 0,989`; na parach o zmienionym kontekście `0,995`, cosinus `0,997`, OOS na znanych ID `0,982`), podczas gdy warstwy środkowe `L13..L18` są w `65–68%` kontekstowe (`R²_adj = 0,318–0,356`). Mała tabela korpusowa (`64` wiersze) przegrywa `3–4×` na nieznanych ID (`49,4%` pozycji holdout).
   - **Odkryto obwód dwóch sekwencyjnych beaconów `pos == 0` zapisywanych przez FFN i bezpośrednio sterujących sinkami uwagi:**
     - **Mini-Beacon #1 (`L02 -> L09`):** `L02.MLP` zapisuje na `pos0` normę `598,7` (`22×` więcej niż `pos ≥ 1`), podnosząc `resid_pos0` do `~806` przez `L03..L08` (uwaga `first` rośnie do `15,85–19,03%`), a `L09.MLP` (`526,5`) go kasuje (`first` spada do `0,28%` w `L11`).
     - **Mega-Beacon #2 (`L11 -> L28/L29`):** mimo `0` tokenów BOS, `L11.MLP` zapisuje na `pos0` impuls **`24 428,0`** (`717×` większy niż `pos ≥ 1` `34,0`, `top16_static_write = 1,000`), podbijając `resid_pos0` z `165,9` do **`24 446,0`** przez całe `L12..L27`. Po przejściu przez `RMSNorm` stosunek `post_rmsnorm_x_norm[pos0 / pos≥1]` spada **`12×`** (`1,5619 -> 0,1316 -> 0,1194` w `L23`), co tłumi `V_0` (w niezależnym archiwum QR trójkątne **dolne** ograniczenie post-`O` `|1 - r| <= ||O_h V_0|| / RMS||O_h z|| <= 1 + r` spada z `0,95–2,39` w `L11` do `0,23–0,41` w `L12` i `0,0446` w `L23`; bezpośrednie stłumienie `||V_0|| / ||V_{q>=1}||` zmierzono w Etapach 3 i 5) i powoduje `150×` skok masy uwagi na `j=0` (`0,28% -> 42,28%..78,42%`). W `L28.MLP` (`15 606,0`, `N_eff(PR) = 9,8/1536`) i `L29.MLP` (`5 948,5`) beacon jest kasowany (`24 086 -> 8 846`, uwaga `first` spada `64,99% -> 49,77%`). Korelacja międzywarstwowa `r(log10(resid_pos0), first_attn) = +0,8889` ma charakter opisowy (dwa płaskowyże `L03..L08` i `L12..L27`); dowód przyczynowy podano w Etapach 2–3.
   - **Surowa ocena `5` kontroli na `7` warstwach (`L00, L01, L07, L15, L23, L28, L29` × `k=4, 8, 16`):** **`0/21` PASSED** pod ostrym progiem `80%` (`6/21` `REJECTED`, `15/21` `insufficient_matched_controls`). Kontrole odrzuciły fałszywe trafienia (`L15 k=4`, `L29 k=4,8`, `BranchlessGateReplacement` `R² = -35,46`) i wskazały najmocniejszego realnego kandydata treściowego `pos ≥ 1`: **`L23` (`[332, 424, 476, 1299]`)**, który już dla `rank-1` osiągnął `local R² = +0,886` (`unseen = +0,875`) i `78,3%` odzysku KL względem średniej.
   - **Dryf naiwnego rozbicia FP32:** sięgnął `2,93e-3` w `L28` i `1,46e-3` w `L29` (kasowanie skali `10⁴` na `pos0`), co bezpośrednio uzasadnia referencyjną diagnostykę skompensowanego sumowania w NumPy (`two_sum_f32` / `neumaier_matmul_f32` w `ffn_net_exporter.py`, poza grafem ONNX).

2. **Most 30 warstw FFN ↔ Uwaga i podział wszystkich `270` głowic (`ffn_attn_bridge.py`):**
   - Rozłączny podział `270/270` głowic `SmolLM2-135M`:
     - `active_pos0_bias`: **`3`** (`L18.H8`, `L24.H6`, `L24.H8` — zastępowalne jednym stałym wektorem `O_h V_0`),
     - `noop_pos0_beacon_sink`: **`97`** (`100%` wyłącznie w `L12..L29`, `0` w `L00..L11`, np. `L18.H6`),
     - `early_v_subspace_rescue`: **`9`** (`L0–L1`),
     - `sparse_lag_pointer`: **`33`** (w tym `L16.H0`, `L13.H2`),
     - `contextual_open`: **`128`** (w tym `9/9` `L4`).
   - Rozszerzenie `PostOV0HeadRecord` mieści się w dokładnie **`52 B`/głowicę (`≤ 64 B`)**, a wspólna paczka dla 3-głowicowej grupy KV (`GroupPositionDiagnostic` `1 180 B` + `3 × 52 B`) to **`1 336 B` (`1,30 KiB` ≪ `4 KiB`)**. W teście syntetycznym `build_synthetic_l18_g2_twins()` paczka rozróżnia parę bliźniaków o **bitowo identycznej macierzy uwagi** (głowica `0` typu `L18.H6` vs syntetyczna głowica kontrolna `(18, 7)` o identycznym `A` lecz wzmocnionym `O_h V_0`), natomiast w prawdziwym modelu `L18.H6` (`first = 0,89`) i `L18.H8` (`first = 0,9999`) różnią się już samą masą `first` i stanowią rzeczywistą parę kontrastową wysokiego `first`.

3. **Kompilacja realnym `aim_lang` (`origin/main`) i wykonanie w `ONNX 1.24.0` / `ORT 1.32.0` (`ffn_net_exporter.py`, `ffn_v2_exporter.py`):**
   - W `ffn_v2_exporter.py` wszystkie **`8/8`** wariantów reguł (w ramach `7` rodzajów `VALID_V2_RULE_KINDS`) kompiluje się w **`F32`** przez `aim_lang.net.multi.read_multi` do realnych, zweryfikowanych SHA-256 plików `.aimdata` + `.onnx` i wykonuje w `ORT 1.32.0` (`y_total` `max_abs < 1e-5`, **`0 ULP`** na `y_s` dla `constant`, `token_table` z mapowaniem surowych `tok_id` w grafie, `pos0_beacon_const`, `pos0_beacon_affine`, `piecewise_rank2`). W `ffn_net_exporter.py` **`4` bazowe rodziny reguł** (`constant`, `token_table`, `rank1_linear`, `piecewise_2way`) kompilują się zarówno w **`F32`** (`build_net` i `read_multi`), jak i natywnie w **`BF16`** (`.safetensors` + `.aimdata` + `.multi.aim` z rzutowaniem `Cast(..., to=1)` przez `read_multi`); funkcje `two_sum_f32` / `neumaier_matmul_f32` są czysto-NumPy narzędziami diagnostycznymi (nie stanowią operatorów w grafie ONNX). Zewnętrzny 4-warstwowy eksport hybrydowy `S3` (`hybrid_block_exporter`, §4) pochodzi z zewnętrznego środowiska obliczeniowego Etapu 4 i nie jest modułem katalogu `research/punkt6-ffn/`.
   - Prawdziwe sieci z `if` (`aim_lang.net.build_net` + `.safetensors`): `pos0_beacon_branch` (`constant`) osiąga **`0 ULP`** dla `pos ∈ {0, 1, 7}` (warianty afiniczne z `w_0`/`v_0` są jawnie odrzucane w `compile_and_export_if_net` zamiast po cichu pomijane); `piecewise_rank2` kompiluje się i wykonuje w obu gałęziach (`rel_l2 < 1e-5`).
   - `ffn_v2_controls.py` na syntetycznym unikalnym outlierze (`20` losowych grup `k`-neuronowych, `20` grup dopasowanych profilem energii per neuron `N_eff`, `20` losowych kierunków wyzwalacza oraz rozdzielona baza `pos0`/`pos>=1` i strażnik dominacji piku): kierunkowy outlier `rank-2` -> **`PASSED`**; izotropowy null -> **`REJECTED`**; globalnie liniowy bez bramki -> **`REJECTED_NON_SPECIFIC_TRIGGER`**; pik `pos == 0` + szum `pos >= 1` -> **`REJECTED`**.

## 2. Etap 2 sondy VM (`AG-CLOUD-FFN-PROBE-2` — wyniki zweryfikowane)

Przebieg na `SmolLM2-135M-Instruct@12fd25f7` (`388,50 s`, `1538,8 MB` RSS, `exit=0`, `31` różnych pierwszych tokenów bez BOS, `423` niewidziane ID = `50,7%` pozycji holdout, `replay_ok=True` `KL ≈ 2,1e-9`) rozstrzygnął trzy hipotezy Etapu 1. Wszystkie poniższe wartości `ΔB` używają jednej, spójnej konwencji `v2_rule_byte_budget` (`BF16`, narzut programu `+256 B`, jak w [PROJEKT.md](PROJEKT.md)); konserwatywny wariant z wielonagłówkowym narzutem `DEFAULT_HEADERS` (`+1 440..+2 752 B`) oraz fizyczny audyt zserializowanych plików podano w §4.

### 2.1. Eksperyment 1 — pełnosłownikowe złożenie całej warstwy `L00.MLP` (`5,31 MB` BF16): wynik negatywny
- Nawet wyrocznia FP32 dla wszystkich `49 152` tokenów (`113 MB`, `MLP_0(RMSNorm(0,7691·E[id] + mu_attn))`) daje `local R² = 0,855` (`unseen = 0,822`), ale po propagacji przez `29` warstw kończy z **`KL = 0,792`, `ΔNLL = +0,6064`, `top-1 = 59,52%`** (na `8` podpróbkowych tekstach holdout `N = 504`).
- Pełnosłownikowe SVD `L00.MLP` ma wysoki rząd (`r=64`: `58,8%`, `r=128`: `79,1%`, `r=256`: `92,5%`), a najlepszy wariant bez tabeli (`silu_bn_r256_bf16`, `591 KB`, `+4,72 MB` oszczędności) daje `local R² = 0,706`, `KL = 1,377`, `top-1 = 38,89%`.
- **Wniosek:** post-hoc zamiana *całej* warstwy `L00.MLP` bez destylacji wzmacnia pozostałe `~14%` wariancji z `L00.Attn` w dalszych warstwach — do AIM nadają się chirurgiczne zamienniki grup `k`-neuronowych, nie hurtowe składanie całego `L00.MLP`.

### 2.2. Eksperyment 2 — treściowa grupa outlierów `L23` (`k = 4, 8, 16, 32`) (`4/4 PASS_ISO_80`)

**Zakres próby i zastrzeżenia metodologiczne:** lokalne `R²` (`all`/`unseen`/`chg`) policzono na wszystkich `16/16` tekstach holdout (`1 024` tokeny), natomiast metryki końcowe po propagacji przez `L24..L29` (`KL`, `ΔNLL`, `top-1`, `iso20`, `rtrig20`) w poniższej tabeli Etapu 2 policzono na ustalonej, stratyfikowanej domenowo podpróbie `6` tekstów holdout (`hold-00,01,04,05,08,09`, `N = 378` pozycji docelowych), aby `4 × 40 = 160` pełnych przebiegów kontrolnych zmieściło się w limicie czasu CPU — wynik dla `L23 k=32 piecewise_rank2` został następnie **w pełni potwierdzony na wszystkich `16/16` tekstach holdout (`N = 1 008` przy `T=64` oraz `N = 2 032` przy `T=128`)** w Etapach 4 i 5 (`KL = 0,00822`, `ΔNLL = -0,00023`, `top-1 = 96,13%`).  
Warto dodatkowo odnotować trzy zastrzeżenia: (a) w jednorodnym lokalnym `R²` skalarne przeskalowanie `alpha = rms_s / rms_r` skraca się algebraicznie (natomiast w poniższych przebiegach końcowych `L24..L29` `alpha` realnie skalowało perturbację wchodzącą do `RMSNorm`); (b) w grupie `L23` większość energii siedzi w top-4 neuronach (`k=4` Stage-A RMS `75,60` vs `k=32` `78,07`, tj. `96,8%` RMS w top-4, przy zastrzeżeniu kowariancji `||C+R||² = ||C||² + ||R||² + 2<C,R>`); (c) werdykt `PASS_ISO_80` wymagał `rec_m >= 0,80` oraz `20/20` wygranych nad `iso20` max i `rtrig20` max — średni margines nad `rtrig20` mean wyniósł `+0,024..+0,042` (poniżej lokalnego `trigger_margin = 0,05` w `ffn_v2_controls.py`).

| `k` | Rodzina główna | `R²` (`all`/`unseen`/`chg`, `16` tek.) | `rec_m` (`r1`/`r2`/`4w`, `6` tek.) | `iso20` śr. / max (wygr.) | `rtrig20` śr. / max (wygr.) | `KL(mean -> prim)` | `ΔNLL` | `top-1` | `ΔB` BF16 (`+256 B`) | Werdykt |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | `piecewise_4way_2gate` | 0,924 / 0,915 / 0,933 | 0,892 / **0,909** / 0,890 | 0,179 / 0,312 (20/20) | 0,866 / 0,888 (20/20) | `1,43e-1 -> 1,58e-2` | `-0,0374` | `95,77%` | `-2 568 B` (`r2`: `+892 B`) | `PASS_ISO_80` |
| 8 | `piecewise_4way_2gate` | 0,922 / 0,911 / 0,931 | 0,887 / **0,906** / 0,886 | 0,260 / 0,656 (20/20) | 0,857 / 0,869 (20/20) | `1,43e-1 -> 1,63e-2` | `-0,0365` | `94,97%` | **`+11 256 B`** (`r2`: `+14 716 B`) | `PASS_ISO_80` |
| 16 | `piecewise_4way_2gate` | 0,918 / 0,908 / 0,927 | 0,884 / **0,903** / 0,885 | 0,152 / 0,442 (20/20) | 0,856 / 0,867 (20/20) | `1,43e-1 -> 1,65e-2` | `-0,0371` | `94,71%` | **`+38 904 B`** (`r2`: `+42 364 B`) | `PASS_ISO_80` |
| 32 | `piecewise_rank2` | 0,915 / 0,912 / 0,919 | 0,890 / **0,916** / 0,903 | 0,234 / 0,575 (20/20) | 0,874 / 0,890 (20/20) | `1,47e-1 -> 1,24e-2` | `-0,0237` | **`95,50%`** | **`+97 660 B`** (`DEFAULT_HEADERS`: `+96 220 B`) | `PASS_ISO_80` |

### 2.3. Eksperyment 3 — mikro-gałąź `if pos == 0` na `L11`, `L28`, `L29` (`31` pierwszych tokenów, wszystkie `16/16` tekstów holdout, `N = 1 008`)

| Cel | `k` | `pos0` `cos` (śr. / min) | `pos0` `R²` | `KL(zero)` | `KL(branch)` | `pos0` / `ge1` KL | `ΔNLL` | `top-1` | `ΔB` BF16 (`+256 B`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L11` | 4 | **1,00000 / 0,99997** | **0,99316** | `2,64e+0` | **`1,94e-3`** | `1,02e-1 / 3,21e-4` | `-0,0027` | **`98,12%`** | `+11 264 B` |
| `L11` | 8 | **1,00000 / 0,99997** | **0,99319** | `2,31e+0` | **`2,20e-3`** | `9,87e-2 / 6,46e-4` | `-0,0004` | **`97,62%`** | `+25 088 B` |
| `L11` | 16 | **0,99999 / 0,99997** | **0,99322** | `2,36e+0` | **`2,57e-3`** | `9,99e-2 / 9,99e-4` | `+0,0014` | **`96,92%`** | **`+52 736 B`** |
| `L28` | 4 | **1,00000 / 1,00000** | **0,99998** | `5,10e-1` | `1,64e-2` | `3,30e-4 / 1,67e-2` | `+0,0201` | `94,25%` | `+11 264 B` |
| `L28` | 8 | **1,00000 / 1,00000** | **0,99998** | `5,34e-1` | `2,36e-2` | `2,81e-4 / 2,40e-2` | `+0,0260` | `92,86%` | `+25 088 B` |
| `L28` | 16 | **1,00000 / 1,00000** | **0,99998** | `5,43e-1` | `2,94e-2` | `3,02e-4 / 2,99e-2` | `+0,0296` | `91,37%` | **`+52 736 B`** |
| `L29` | 16 | 0,98694 / 0,80748 | 0,97272 | `1,44e-1` | `9,47e-2` | `2,72e-1 / 9,18e-2` | `+0,0920` | `81,05%` | `+52 736 B` (odrzucone) |
| **`L11 + L28`** | 4 | łącznie | łącznie | `3,02e+0` | **`1,85e-2`** | `1,05e-1 / 1,71e-2` | `+0,0174` | `93,25%` | **`+22 528 B`** |
| **`L11 + L28`** | 16 | łącznie | łącznie | `3,50e+0` | **`3,26e-2`** | `1,03e-1 / 3,15e-2` | `+0,0314` | `90,28%` | **`+105 472 B`** |

- Na `L11` i `L28` zapis `pos == 0` jest z dokładnością `cos = 1,00000` (`R² = 0,9932` i `0,99998`) jednym stałym wektorem niezależnym od słowa (niezależnie potwierdzone `0/948` miejsc `≥ 10%` poza `pos0` w `L11.MLP`). Łączna podmiana `L11 + L28` (`k=16`) redukuje `KL(zero) = 3,50` o `99,1%` do `0,0326` przy **`+105 472 B`** zysku netto BF16 (`+105 984 B` samego payloadu). Natomiast `L29` ma słabszą niezmienniczość (`min cos = 0,719–0,807`) i duży wkład na `pos ≥ 1` (`top-1 = 81,05%`), więc zostaje poza gałęzią `if pos == 0`.
- Dodatkowa korelacja z niezależnymi wynikami debuggera uwagi: w Mini-Beaconie #1 (`L02.MLP`) pojedynczy neuron `90` (`+ 430`) odtwarza `32/32` miejsca znacznikowe poza `pos0`.

### 2.4. Skala i granice interpretacji

- **Ułamek całego modelu i prostsze odniesienie:** w skali całego `SmolLM2-135M` (`~269,0 MB` BF16; `30` warstw FFN = `159,25 MB` BF16) dodatni bilans bajtów BF16 (`+256 B` narzutu) pojedynczych grup wynosi:
  - `L23` `k=8` `piecewise_4way_2gate` (`+11 256 B`): **`0,0042%`** modelu (`0,0071%` FFN),
  - `L23` `k=32` `piecewise_rank2` (`+97 660 B`): **`0,0363%`** modelu (`0,0613%` FFN),
  - `L11 + L28` `k=16` (`+105 472 B`): **`0,0392%`** modelu (`0,0662%` FFN).
  Dla tej samej grupy `L23` `k=32` proste usunięcie bajtów (`zero`, `+110 592 B`) psuje model do `KL = 0,2400`, `ΔNLL = +0,2274`, `top-1 = 83,86%`, a stała średnia (`calib_mean`, `+109 184 B` w konwencji `+256 B`, tj. `+109 440 B` samego payloadu bez `256 B` narzutu) daje `KL = 0,1466`, `ΔNLL = +0,1355`, `top-1 = 86,24%` — wobec `piecewise_rank2` (`+97 660 B`): `KL = 0,0124`, `ΔNLL = -0,0237`, `top-1 = 95,50%`. Wynik stanowi potwierdzone **rozpoznanie i izolację funkcji wybranej grupy** w AIM, a nie argument kompresyjny w skali całego modelu (nie porównywano go z globalnym przycinaniem najtańszych neuronów ani kwantyzacją).
- **Zakres niskiego dryfu poza `pos == 0`:** niski dryf **`pos >= 1 KL <= 1,0e-3`** dotyczy **wyłącznie** wybranej grupy `k ∈ {4, 8, 16}` neuronów w **`L11`** (`3,21e-4..9,99e-4`) na `16` tekstach holdout (dla porównania w `L28` `pos >= 1 KL = 1,67e-2..2,99e-2`, ponieważ grupa `L28` niesie także istotną składową treściową poza pozycją `0`) i **nie** oznacza obojętności całej warstwy `L11.MLP` poza pozycją `0`.

## 3. Etap 3 sondy VM — weryfikacja przyczynowa obwodu `pos0` (`AG-CLOUD-BEACON-PARKING-3`)

Przebieg na `SmolLM2-135M-Instruct@12fd25f7` (`79,74 s`, `1219 MB` RSS, `exit=0`, `16` niewidzianych tekstów holdout × `q >= 1` = `1 008` zapytań/głowicę, maks. błąd tożsamości `o(q) = g(q)·m + (1-g(q))·r(q)` równy **`3,55e-15`**, `C0 replay_ok=True` `KL = 2,34e-9`) potwierdził wszystkie **`3/3`** zarejestrowane z góry hipotezy (`H1`, `H2`, `H3`):

### 3.1. Interwencje przyczynowe na żywym 30-warstwowym modelu (`16` tekstów holdout, `N = 1 008`)

| Interwencja | `KL` | `pos0 KL` | `pos>=1 KL` | `ΔNLL` | `top-1` | Uwagi |
|---|---:|---:|---:|---:|---:|---|
| `C0_replay_clean` | `0,00000` | `0,00000` | `0,00000` | `0,00000` | `100,00%` | `87` ścisłych: `g_avg = 0,751`, `med r_within = -0,876` |
| `C1_strict87_zero_v0` (`m = 0`, zachowane `(1-g)`) | `0,06955` | `0,00000` | `0,07068` | `+0,03139` | `82,74%` | `23,5×` mniejsze KL niż `C5` |
| `C2_strict87_calib_mbar` (`m = m_bar` BF16) | **`0,00013`** | `0,00000` | **`0,00013`** | `+0,00057` | **`99,50%`** | **`12 398×`** mniejsze KL niż `C5` |
| `C4_all97_calib_mbar` (wszystkie `97` głowic naraz) | **`0,00014`** | `0,00000` | **`0,00015`** | **`+0,00003`** | **`99,50%`** | `pos0` nie przenosi informacji o pierwszym słowie |
| `C5_control_renorm_no_pos0_87` (usunięcie `j=0` z softmaxu) | `1,63530` | `0,00000` | `1,66160` | `+1,33760` | `37,90%` | brak `(1-g)` wzmacnia resztę `1/(1-g)` razy |
| `C6_active3_const_bias` (`L18.H8`, `L24.H6`, `L24.H8`, `q>=1`) | **`0,00519`** | `0,00000` | **`0,00528`** | `+0,00561` | **`98,41%`** | **`96,4%`** odzysku KL vs `C7` (`+217 728 B` dla samego `q>=1`) |
| `C7_active3_zero` (`q>=1`) | `0,14424` | `0,00000` | `0,14657` | `+0,16031` | `76,09%` | punkt odniesienia `zero` |
| `C8_no_L11_mlp_pos0` (`y_11[0] = 0`) | `2,33710` | `5,52950` | `2,28560` | `+2,13780` | `29,86%` | `97` głowic: `g_avg = 0,105`, `med r_within = +0,323` |
| `C9_const_L11_mlp_pos0` (`y_11[0] = c_0` BF16) | **`0,00186`** | `0,10930` | **`0,00012`** | `+0,00178` | **`98,61%`** | `97` głowic: `g_avg = 0,753`, `med r_within = -0,881` |

### 3.2. Niezmienniczość `m = O_h V_0` (`Rule M`) i uściślenia recenzyjne

- **Kontrast `L03..L09` vs `L12..L29` (`Rule M`: `o(q) = g(q)·m_bar + (1-g(q))·r(q)` przy prawdziwych `g` i `r`):** przed `L11` (`L03..L09`) wektor `O_h V_0` zależy od pierwszego słowa (`m_cos_med = 0,8155`), więc `Rule M <= 20%` na `16/16` tekstów holdout przechodzi jedynie **`3/63`** głowic; natomiast w `L12..L29` po `147×` podbiciu `resid_pos0` przez `L11.MLP` (`165,9 -> 24 446,0`) i wynikającym z niego `~12×` spadku stosunku norm po `RMSNorm` (`1,5619 -> 0,1316`, por. §1) `m_cos_med = 0,9984` (`0,9993` w całych `L12..L29`) i `Rule M <= 20%` na wszystkich `16/16` niewidzianych tekstach przechodzi **`82/87`** ścisłych głowic, **`91/97`** wszystkich z tej klasy oraz **`155/162` (`95,7%`)** całych warstw `L12..L29` (z `6/97` porażek `3` leżą w `L29` po skasowaniu beacona przez `L28.MLP`, a `Rule Z` `m=0` przechodzi `0/97`).
- **Pięć ograniczeń interpretacji:**
  1. Ujemna korelacja liniowa (`86/87` ścisłych, `med r_within = -0,876`, `r_partial = -0,875`) zachodzi w `160/162` głowic `L12..L29` i wynika ze wzoru `o = g·m + (1-g)·r` przy wysokim `||r||/||m|| = 6,55x` i słabym `r(g, ||r||) = -0,182`.
  2. Na głowicach z bardzo wysokim `g ≈ 0,95` (np. `L17.H3`: Pearson `-0,966`, Spearman `+0,399`; `L18.H6`: `-0,985` vs `+0,232`; mediana Spearmana: `-0,721`) korelację liniową napędzają nieliczne zapytania o niskim `g`.
  3. Trafniejsza nazwa niż „noop” dla tej klasy w `L12..L29` to **stały dodatek (`g·m_bar`) plus tłumienie `(1-g)`**, ponieważ wyzerowanie samego `V_0` (`C1`) zmienia `17%` odpowiedzi top-1 (mediana `||m||/||o|| = 0,413`).
  4. `Rule M` używa prawdziwych `g` i `r` — dowodzi niezmienniczości wektora `m = O_h V_0` między różnymi pierwszymi słowami, nie zamkniętego wzoru na wyjście głowicy bez `r`.
  5. Samo `C6` obejmowało wyłącznie `q >= 1` (`+217 728 B`); bezwarunkową podmianę również na `q = 0` (`+438 912 B`, usunięcie `3 × W_Q` i `3 × W_O`) zweryfikowano przyczynowo w Etapie 4 (`H4`).

## 4. Etap 4 sondy VM — łączny stos hybrydowy Uwaga + FFN i fizyczny audyt bajtów (`AG-CLOUD-HYBRID-JOINT-4`)

Przebieg na `SmolLM2-135M-Instruct@12fd25f7` (`355,78 s`, `1212,2 MB` RSS, `exit=0`, wszystkie `16/16` tekstów holdout `N = 1 008`, `J0 replay_ok=True` `KL = 2,25e-9`) zweryfikował trzy zarejestrowane z góry hipotezy (`H4–H6`):

- **`H4` POTWIERDZONA (bezwarunkowa zamiana `L18.H8`, `L24.H6`, `L24.H8` na wszystkich `q >= 0`):** zastąpienie całej głowicy pojedynczym stałym wektorem `m_bar` BF16 również na `q = 0` daje **`KL = 0,0051944`** (`96,43%` odzysku wobec `zero` `0,14551`, `top-1 = 98,41%`, różnica wobec `q >= 1` jedynie `2e-7` KL), uwalniając bezwarunkowo `3 × (W_Q + W_O) - 3 × m_bar` = **`+438 912 B` BF16** (przed narzutami).
- **`H5` POTWIERDZONA (łączny stos konserwatywny `S3`: `active3 (q>=0)` + `L11 k=16 pos0` + `L23 k=32 piecewise_rank2`):** łączny **`KL = 0,01618`**, **`ΔNLL = -0,00165`**, **`top-1 = 92,76%`** (`99,39%` odzysku KL vs `zero`), stosunek interakcji `KL(S3) / (KL(A)+KL(B)+KL(C)) = 0,9947` (brak nieliniowej eksplozji przy składaniu FFN + Uwaga), bilans formuły BF16 **`+587 548 B`** (`+589 308 B` w konwencji `+256 B`).
- **`H6` SFALSYFIKOWANA (stos agresywny `S3 + L28 k=16`):** `KL = 0,04636`, `ΔNLL = +0,02573`, **`top-1 = 88,00%`** (`0,87996 < 0,88` progu `H6`, choć interakcja nadal niemal addytywna `1,0143`) — potwierdza, że `L28 k=16` przekracza budżet jakościowy na `pos >= 1`.
- **Fizyczny audyt zserializowanych bajtów (`hybrid_block_exporter`, syntetyczne wymiary `SmolLM2-135M` `d=576, H=1536, 9h/3kv`, kompilacja realnym `aim_lang.net.multi.read_multi` + `ORT 1.32.0`):**
  - Dla stosu `S3` (`4` warstwy `L11, L18, L23, L24`): fizyczna redukcja zserializowanego pliku `.safetensors` (`BF16`) wynosi **`+590 125 B`**, a po odliczeniu fizycznego narzutu protobuf grafu `.onnx` (`+17 B`, `+2` węzły netto) **`+590 108 B`** (`0,219%` modelu `269,0 MB`; w wariancie `FP32` `.onnx`: `+1 181 690 B`).

## 5. Etap 5 sondy VM — addytywność per dokument, ChatML `BOS` i skan pozostałych 25 warstw FFN (`AG-CLOUD-SCAN-BOS-5`)

Przebieg na `SmolLM2-135M-Instruct@12fd25f7` (`440,62 s`, `1576,7 MB` RSS, `exit=0`) na `16/16` dokumentach holdout (predykcja następnego tokenu `seq[1:]` dla zapytań `q = 0..T-2`) oceniał hipotezy `H7–H9` na dwóch rozdzielnych siatkach:
- **siatka podstawowa `raw_T64`** (`T = 64`, `16 × 63 = 1 008` pozycji docelowych: `16` na `pos == 0` oraz `992` na `pos >= 1`) — dla zarejestrowanej oceny `H7` i `H9`,
- **siatka rozszerzona `T = 128`** (`raw_T128` i `chat_T128`, `16 × 127 = 2 032` pozycje docelowe: `16` na `pos == 0` oraz `2 016` na `pos >= 1`) — dla `H8` oraz pomocniczej kontroli dłuższego kontekstu:

- **`H7` POTWIERDZONA (addytywność per dokument i 8-maskowa interakcja Möbiusa dla `S3`, siatka `raw_T64`, `N = 1 008`):** na wszystkich `16/16` dokumentach holdout stosunek `KL_i(S3) / (KL_i(A)+KL_i(B)+KL_i(C))` mieści się w przedziale **`[0,9010; 1,0245]`** (mediana **`0,9875`**), a 3-czynnikowa interakcja Möbiusa wynosi `I_ABC(KL) = +1,23e-5` i `I_ABC(ΔNLL) = +5,35e-5` (`S3` `top-1 = 934 / 1 008 = 92,66%`: `pos == 0` `7 / 16 = 43,75%`, `pos >= 1` `927 / 992 = 93,45%`).
- **`H8` POTWIERDZONA (niezmienniczość pod ChatML `<|im_start|>` na `pos == 0` oraz dłuższy kontekst `T = 128`, `N = 2 032`):** wektor beacona pod ChatML (`id=1` na `pos 0`) pokrywa się z surowym tekstem z dokładnością **`cos(c0_chat, c0_raw) = 0,99999`** (stosunek norm `1,0254`). Stos `S3` daje na `raw_T128` (`N = 2 032`) **`KL = 0,01265`, `top-1 = 1 925 / 2 032 = 94,73%`** (`pos == 0`: `7 / 16 = 43,75%`, `pos >= 1`: `1 918 / 2 016 = 95,14%`; `99,39%` odzysku KL vs `zero`), a na `chat_T128` (`N = 2 032`) **`KL = 0,02008`, `top-1 = 1 861 / 2 032 = 91,58%`** (`0,915846...`; `pos == 0`: `0 / 16 = 0,00%`, `pos >= 1`: `1 861 / 2 016 = 92,31%`; z dopasowanym `c0_chat`: **`1 878 / 2 032 = 92,42%`**, `pos == 0`: `16 / 16 = 100,00%`, `pos >= 1`: `1 862 / 2 016 = 92,36%`).
- **`H9` SFALSYFIKOWANA (granica skalowania multi-layer na `raw_T64`, `N = 1 008`: `914 / 1 008 = 90,67% < 91,0%` o `-0,33 pkt proc.`):**
  - Pełny skan wszystkich pozostałych `25` nietestowanych warstw FFN dał **wynik negatywny (`0/25` warstw osiągnęło `cv_r2 >= 0,80`**, maksimum `0,4035` w `L07 k=16`) — w `SmolLM2-135M` klaster treściowy `L23` oraz obwód beaconów `pos0` (`L11/L28`) są unikalnymi punktami o takiej prostocie FFN.
  - Równoległy skan nowych kandydatów uwagi wyłonił `4/5` operacji spełniających kryteria indywidualne (wobec `zero`: `diff_L24.(H4,H5)` `KL=0,00048`/`94,1%`, `diff_L29.(H0,H1)` `KL=0,00125`/`89,5%`, `prev_L16_H0` `KL=0,00104`/`96,2%`, `prev_L11_H1` `KL=0,00485`/`84,3%`; do pełnej kwalifikacji wymagają jeszcze niezależnego porównania względem `calib_mean`), a rozszerzony 7-warstwowy stos (`+958 450 B` fizycznie w BF16+ONNX) zatrzymał się na zarejestrowanej siatce `raw_T64` na `KL = 0,02378`, `ΔNLL = +0,00543`, **`top-1 = 914 / 1 008 = 90,67%`** (`pos == 0`: `7 / 16 = 43,75%`, `pos >= 1`: `907 / 992 = 91,43%`, poniżej założonego progu `91,0%`; pomocniczo na `raw_T128` `N = 2 032`: `KL = 0,02114`, **`top-1 = 1 872 / 2 032 = 92,13%`**, `pos == 0`: `6 / 16 = 37,50%`, `pos >= 1`: `1 866 / 2 016 = 92,56%`).

## 6. Weryfikacja lokalna (na gałęzi `antigravity/punkt6-ffn`)

Wszystkie **`6`** plików testowych (`test_attn_proportions.py`, `test_ffn_aim_proto.py`, `test_ffn_attn_bridge.py`, `test_ffn_controls.py`, `test_ffn_net_exporter.py`, `test_ffn_v2.py`) uruchamiane poleceniem z [PROJEKT.md](PROJEKT.md) (`python -I -B -m unittest discover -s research/punkt6-ffn -p "test_*.py" -v`) pod `ONNX 1.24.0` + `ORT 1.32.0` z `PYTHONDONTWRITEBYTECODE=1` przechodzą w **`75` testach (`70` zaliczonych, `5` pominiętych przez `skipTest` dla opcjonalnych zewnętrznych archiwów `AIM_*`, `0` błędów)**. W całym diffie względem `origin/main` nie ma ścieżek lokalnych, wag LLM ani odniesień do wewnętrznych identyfikatorów roboczych.
