# Raport badawczy (Tor 3): Dobór startu dla `debugger-zapas` oraz syntetyczne obwody `L15.H7/H8 → L17.H0` i `L29.MLP`

> [!IMPORTANT]
> **Główne wyniki (`N = 30` deterministycznych ziaren, FP64, czysty NumPy, `14/14` testów jednostkowych PASS):**
> 1. **Q1 (`debugger-zapas`):** Dwuetapowy algorytm `two_stage_p_plus_jacobian_cosine` (ze strumieniowymi kopcami min-heap top-`K_ver` w pamięci `O(M + K_ver)`, bez słowników par/reakcji `O(M^2)`) osiągnął **`100.0%` Top-1** (`30/30`) i **`100.0%` Top-3 recall** (`90/90` par ground-truth) przy **`0/30` (`0.0%`, 95% CI Wilsona `[0.0%, 11.35%]`) fałszywych wyborów wabików RMSNorm**, używając średnio **`36.67` przebiegów w przód + `1` przebieg wsteczny** — czyli **`16.25×` mniej przebiegów w przód** niż dokładna wyrocznia `O(M^2)` (`596` przebiegów w przód; redukcja liczby przebiegów, nie czasu ściennego) przy `100%` zgodności z nią. Ponieważ dla `N = 30` górny kres 95% przedziału Wilsona przy `0/30` wynosi `11.35% > 5%`, ścisły werdykt **Q1a** wynosi **`NIEROZSTRZYGNIĘTE`** (zgodnie z pre-rejestrowanym progiem CI w `PLAN_ZAPAS_I_OBWODY.md` §4.2; zejście górnego kresu Wilsona `<= 5%` przy `0` trafieniach wymaga `N >= 73` ziaren), natomiast **Q1b** wynosi **`POTWIERDZONE`**. Samo `frozen_scale_p_filter` wyeliminowało wabiki (`0/30`), lecz osiągnęło tylko **`33.3%` Top-3 recall** (przegapiło oba uśpione/selektywne obwody zapasowe Hydra). Metody `naive_single_kl` i `write_l2_norm` zostały zdominowane przez wabiki skali (`96.7%` i `100.0%` fałszywych wyborów Top-1).
> 2. **Q2 (`L15.H7/H8 → L17.H0`):** Anty-znosząca się para głowic (`cos = -0.9934`, `reader_q_cos = -1.0000`) daje potężne eksplozje przy pojedynczej ablacji (`KL = 2.17` i `2.19` nata), ale niemal całkowite zniesienie przy ablacji łącznej (`KL(ab) = 4.69×10⁻⁵`, **`cancel_ratio = 1.12×10⁻⁵ << 0.15`**, `I = -4.36`), ze **`100.0%` mediacją przyczynową** przez czytnik `L3.H0.Q` (wobec `cancel_ratio = 1.8448` dla kontroli konstruktywnej).
> 3. **Q3 (`L29.MLP`):** Sparowany test zaburzeń o równej normie L2 (`max_rel_diff = 7.58×10⁻¹⁶`) bezbłędnie rozróżnia naprawę selektywną (`S_sel = +0.9970`, `30/30 selective_subspace_repair`), uniwersalne wyostrzanie (`S_sel = +0.0009`, `30/30 universal_sharpening`) oraz kontrolę hybrydową (`S_sel = +0.3932`, `30/30 nierozstrzygnięte`) zarówno przy normalnym, jak i zamrożonym `RMSNorm`.

---

## 1. Zestawienie werdyktów wobec pre-rejestrowanego planu

Wszystkie progi zostały zapisane z góry w [PLAN_ZAPAS_I_OBWODY.md](PLAN_ZAPAS_I_OBWODY.md) przed uruchomieniem pomiarów na `30` ziarnach (`20270300..20270329`).

| Pytanie | Zakres weryfikacji | Wynik zmierzony (`N = 30`) | Próg pre-rejestrowany | Werdykt |
|---|---|---|---|---|
| **Q1a** | Odporność na wabik skali `RMSNorm` (`4` metody × `2` zbiory, 95% CI Wilsona) | `KL = 9.40`, `P_frozen = 5.53×10⁻¹⁷`, `rho_scale = 1.000`; fałszywy wybór Top-1: `naive = 30/30` (`a`) i `29/30` (`u`), `L2 = 30/30`, `frozen_P = 0/30` (`CI [0.0%, 11.35%]`), `two_stage = 0/30` (`CI [0.0%, 11.35%]`) | `KL >= 0.50`, `P_frozen <= 0.02`, `rho >= 0.95`; `naive/L2 >= 80%` (95% CI), `frozen_P/two_stage <= 5%` (górny kres 95% CI Wilsona `<= 5%`) | **NIEROZSTRZYGNIĘTE** *(0/30, CI Wilsona do `11.35% > 5%`)* |
| **Q1b** | Recall `O(M)` `two_stage` vs `frozen_P` i `O(M^2)` | `Top-1 = 100%`, `Top-3 = 100%` (`+66.7 pp` ponad `frozen_P = 33.3%`, rozłączne 95% CI), Hydra `Top-1 = 100%` (`R = +2.09`, `R/I = 1.000`), koszt `36.67` fwd + `1` bwd (`16.25×` mniej przebiegów fwd od wyroczni `596` fwd) | `Top-1 >= 90%`, `Top-3 >= 90%`, `frozen_P <= 50%`, rozłączne 95% CI, CI różnicy `> +20 pp`, budżet `<= 45` fwd i `>= 8×` redukcja przebiegów fwd | **POTWIERDZONE** |
| **Q2** | Anty-znosząca się para `H_a, H_b → H_target.Q` | `write_cos = -0.9934`, `reader_q_cos = -1.0000`, `KL(a) = 2.17`, `KL(b) = 2.19`, `cancel_ratio = 1.12×10⁻⁵`, `I = -4.36`, mediacja `100.0%`, kontrola konstruktywna `cancel_ratio = 1.8448` | `cos <= -0.95`, `cancel_ratio < 0.15`, `I < -0.80`, mediacja `>= 85%`, kontrola `> 1.00` | **POTWIERDZONE** |
| **Q3** | Selektywny vs uniwersalny późny MLP (`L4.MLP`) | `selective`: `S_sel = +0.9970` (`30/30`), `universal`: `S_sel = +0.0009` (`30/30`), `hybrid_50_50`: `S_sel = +0.3932` (`30/30 nierozstrzygnięte`); pełna zgodność normalny/zamrożony RMSNorm | `sel: S_sel >= 0.50`, `uni: |S_sel| <= 0.15`, `hyb: 30/30 nierozstrzygnięte`, `ΔL2 < 10⁻¹²` | **POTWIERDZONE** |

**Weryfikacja numeryczna i higiena:**
- Silnik [zapas_i_obwody_synth.py](zapas_i_obwody_synth.py) przeszedł **`14/14` testów jednostkowych (`100% PASS`)** w [test_zapas_i_obwody.py](test_zapas_i_obwody.py): w tym zgodność analitycznego Jakobianu logitów z różnicami skończonymi `< 1e-7` (dla obu trybów `RMSNorm`), ścisłą tożsamość `I = P + R` (`< 1e-12`), determinizm bitowy, zapis CLI w czystym UTF-8 LF z dokładną liczbą bajtów, weryfikację porwania uwagi `L3.H0`, identyczność strumieniowego kopca `O(M + K_ver)` z pełnym Etapem 1 oraz testy graniczne werdyktów Wilsona (`Q1a`) i rozłączności CI / progu `8×` (`Q1b`).
- Pełne wiersze per-ziarno i statystyki zbiorcze odtwarza deterministycznie polecenie `PYTHONDONTWRITEBYTECODE=1 python -I -B research/zapas-obwody/zapas_i_obwody_synth.py --output WYNIKI_ZAPAS_I_OBWODY.json` (zapisując `486 181` B, SHA-256 `0abe8830768bd0e65a0d85ea9cb012abb3603c8ab753a24bac046719e3a25db0`).
- Zero katalogów `__pycache__` i zero plików `.pyc` (`PYCACHE_COUNT = 0`).

---

## 2. Q1 — Dobór startu dla `debugger-zapas` (`O(M)` vs `O(M^2)`)

### 2.1. Ujednolicony benchmark wieloobwodowy (`M = 25`, `300` par, `3` pary docelowe, `2` wabiki, `N = 30`)

W każdej z `30` losowo obróconych sieci (`Q ∈ O(64)`) współistniały: dwa wabiki skali RMSNorm (`L0.MLP`, `L1.MLP`), dwa aktywne dystraktory bez zapasu (`L1.H0`, `L2.H2`) oraz trzy prawdziwe pary obwodowe: `(L1.H1, L3.MLP)` (uśpiona Hydra, średnie `I = +0.9774`, `R = +0.9778`, `f10 = 0.0018`), `(L1.H2, L1.H3)` (anty-znoszenie przez `L3.H0.Q`, `I = -5.6379`, `cos = -0.9934`, `cancel_ratio = 1.00×10⁻⁵`) i `(L2.H0, L4.MLP)` (selektywna naprawa późnego MLP, `I = +0.5206`, `R = +0.5208`, `f10 = 0.0018`).

| Algorytm | Top-1 hit (`95% CI` Wilsona) | Top-3 recall (`3` pary GT) | Top-1 fałszywy wybór wabika | Top-3 udział wabików | Przebiegi `fwd` (śr. ± SD) | Przebiegi `bwd` | Złożoność |
|---|---:|---:|---:|---:|---:|---:|---|
| `write_l2_norm` | `0.0%` (`[0.0, 11.4]`) | `0.0%` | **`100.0%`** | `100.0%` | `1.00 ± 0.00` | `0` | `O(1)` |
| `naive_single_kl` | `3.3%` (`[0.6, 16.7]`) | `20.0%` | **`96.7%`** | `80.0%` | `26.00 ± 0.00` | `0` | `O(M)` |
| `frozen_scale_p_filter` | `100.0%` (`[88.6, 100.0]`) | **`33.3%`** | **`0.0%`** | `0.0%` | `26.00 ± 0.00` | `0` | `O(M)` |
| **`two_stage_p_plus_jacobian_cosine`** | **`100.0%`** (`[88.6, 100.0]`) | **`100.0%`** (`Etap 1: 100.0%`) | **`0.0%`** | **`0.0%`** | **`36.67 ± 0.48`** (`[36, 37]`) | **`1`** | **`O(M + K_ver)`** |
| `bruteforce_oracle_ipr` (odniesienie) | `100.0%` (`[88.6, 100.0]`) | `100.0%` | `0.0%` | `0.0%` | `596.00 ± 0.00` | `0` | `O(M^2)` |

**Kluczowe obserwacje z tabeli:**
- **Dlaczego samo `frozen_scale_p_filter` nie wystarcza:** zamrożenie skal `RMSNorm` w `100%` eliminuje wabiki `L0.MLP` i `L1.MLP`, dzięki czemu trafia w parę anty-znoszącą się `(L1.H2, L1.H3)` na pozycji Top-1. Jest jednak **całkowicie ślepe** na pary Hydra (`(L1.H1, L3.MLP)` i `(L2.H0, L4.MLP)`), ponieważ pojedyncza ablacja `S` przy zamrożonym `RMSNorm` nadal pozwala na przebudzenie zapasu `D`, maskując szkodę (`P_frozen ≈ 0.0018 << 0.25` dystraktorów `L1.H0`, `L2.H2`). Sparowana przewaga `two_stage` nad `frozen_scale_p_filter` w Top-3 recall wynosi dokładnie **`+66.67 pp`** (`95% CI: [+66.67, +66.67]`).
- **Dlaczego `two_stage_p_plus_jacobian_cosine` widzi wszystkie trzy typy obwodów w koszcie `O(M)`:** już w Etapie 1 (`26` fwd + `1` bwd) iloczyn Fishera–Rao $\text{Cov}_{p_{\text{clean}}}(J_S u_S^{\text{clean}}, J_D \Delta u_D^{(S)}) > 0$ jednoznacznie wyciąga aktywne pary zapasowe (a jego znak automatycznie odróżnia naprawiające zapasy `> 0` od dolnych mediatorów szkody `< 0`, takich jak `L1.H2 → L3.H0`!), natomiast wynik anty-znoszenia $(-\cos(u_a, u_b))_+^2 \cdot \min(P_{\text{frozen}}(a), P_{\text{frozen}}(b))$ wychwytuje pary przeciwstawne. Już sam Etap 1 osiąga `100.0%` Top-3 recall, a Etap 2 (`K_ver = 6`, koszt `10.67` fwd średnio) potwierdza dokładne `I, P, R`.
- **Skalowanie liczby przebiegów do rozmiarów `SmolLM2-135M` (`M = 300` części = `30 × (9 głowic + 1 MLP)`):**
  - Pełna wyrocznia `O(M^2)` (`I, P, R`): `1 + 300 + 44 850 + 43 770 ≈ 88 921` przebiegów w przód.
  - `two_stage_p_plus_jacobian_cosine` (`K_ver = 12`, pamięć robocza `O(M + K_ver)` przez strumieniowe kopce): `1 + 300 + 24 = 325` przebiegów w przód + `1` przebieg wsteczny — **~`270×` redukcja liczby przebiegów w przód** (nie czasu ściennego, który zależy od kosztu pojedynczego przebiegu wstecznego i rzutowania Jakobianu).

### 2.2. Izolowane archetypy (a) `rmsnorm_scale_decoy` i (b) `dormant_hydra_backup` (`N = 30`)

| Archetyp i metryka | Średnia ± SD | `95% CI` (bootstrap) | Zakres `[min, max]` |
|---|---:|---:|---:|
| **(a) `rmsnorm_scale_decoy`: `KL(L0.MLP)` normalny** | `9.3970 ± 0.4615` | `[9.2318, 9.5555]` | `[8.6127, 10.3711]` |
| **(a) `P_frozen(L0.MLP)` (zamrożony RMSNorm)** | `5.53×10⁻¹⁷ ± 3.38×10⁻¹⁷` | `[4.40×10⁻¹⁷, 6.68×10⁻¹⁷]` | `[8.77×10⁻¹⁸, 1.52×10⁻¹⁶]` |
| **(a) Współczynnik artefaktu skali `rho_scale`** | `1.0000 ± 0.0000` | `[1.0000, 1.0000]` | `[1.0000, 1.0000]` |
| **(a) `max \|I_frozen(L0.MLP, D)\|`** | `2.16×10⁻¹⁵ ± 1.34×10⁻¹⁵` | `[1.70×10⁻¹⁵, 2.63×10⁻¹⁵]` | `[2.36×10⁻¹⁶, 5.33×10⁻¹⁵]` |
| **(b) `dormant_hydra_backup`: `f10 = KL(L1.H1)`** | `0.0106 ± 0.0056` | `[0.0087, 0.0127]` | `[0.0034, 0.0233]` |
| **(b) `f01 = KL(L3.MLP)` (uśpiony w przebiegu czystym)** | `2.0×10⁻⁷ ± 1.0×10⁻⁷` | `[0.0000, 0.0000]` | `[0.0000, 0.0000]` |
| **(b) `f11 = KL(L1.H1, L3.MLP)` (ablacja łączna)** | `2.0978 ± 0.0087` | `[2.0947, 2.1008]` | `[2.0794, 2.1114]` |
| **(b) Dekompozycja `I / P / R`** | `I = +2.0872`, `P = -0.0008`, **`R = +2.0879`** | `R ∈ [2.0832, 2.0926]` | `R/I ∈ [1.0003, 1.0005]` |
| **(b) Norma `L3.MLP`: czysta → po ablacji `L1.H1`** | `0.0007 → 2.4173` (**`3450×` przebudzenie**) | `[2.4008, 2.4351]` | `[2.3358, 2.5314]` |

- **Na izolowanym archetypie `(b)` (`dormant_hydra_backup` + wabik + dystraktor):** `naive_single_kl`, `write_l2_norm` oraz `frozen_scale_p_filter` osiągnęły **`0.0%` Top-1** i **`0.0%` Top-3**, podczas gdy `two_stage_p_plus_jacobian_cosine` osiągnął **`100.0%` Top-1 (`30/30`)** przy `0.0%` fałszywych wyborów wabika (`37.33` fwd + `1` bwd).
- **Ważna obserwacja diagnostyczna z archetypu `(a)` (sieć bez żadnych obwodów zapasowych):** w sieci bez żadnej prawdziwej pary zapasowej wszystkie `300` wyników Etapu 1 leży na poziomie szumu numerycznego `~10⁻¹⁷`, przez co sortowanie bez progu odcięcia wpuściło `L0.MLP` w `2/90` (`2.22%`) miejsc Top-3 (przy `0.0%` w Top-1). **Konkretny wniosek inżynierski:** przed wejściem do Etapu 2 należy nałożyć minimalny próg istotności `S_pre >= tau_min` (np. `10⁻⁴` nata), dzięki czemu na sieci bez obwodów Etap 2 wykonuje `0` przebiegów i zwraca pustą listę bez losowania szumu maszynowego.

---

## 3. Q2 — Anty-znoszące się pary głowic (`L15.H7/H8 → L17.H0.Q` archetyp, `N = 30`)

| Metryka (archetyp `c`, `L1.H2` & `L1.H3 → L3.H0.Q`) | Średnia ± SD | `95% CI` (bootstrap) | Zakres `[min, max]` | Próg pre-rejestrowany |
|---|---:|---:|---:|---|
| Kosinus zapisu `cos(u_a, u_b)` | **`-0.9934 ± 0.0017`** | `[-0.9940, -0.9928]` | `[-0.9969, -0.9898]` | `CI_high <= -0.95` (PASS) |
| Kosinus przesunięcia zapytań `cos(ΔQ_L3.H0^(a), ΔQ_L3.H0^(b))` | **`-1.0000 ± 0.0000`** | `[-1.0000, -1.0000]` | `[-1.0000, -1.0000]` | `CI_high <= -0.95` (PASS) |
| Pojedyncza ablacja `KL(H_a)` | `2.1731 ± 0.3363` | `[2.0550, 2.2881]` | `[1.5138, 2.7746]` | `>= 0.50` (PASS) |
| Pojedyncza ablacja `KL(H_b)` | `2.1887 ± 0.3389` | `[2.0688, 2.3052]` | `[1.4922, 2.7310]` | `>= 0.50` (PASS) |
| Łączna ablacja `KL(H_a, H_b)` | **`4.69×10⁻⁵ ± 2.09×10⁻⁵`** | `[3.96×10⁻⁵, 5.43×10⁻⁵]` | `[1.06×10⁻⁵, 8.58×10⁻⁵]` | — |
| **Współczynnik znoszenia `KL(ab) / (KL(a)+KL(b))`** | **`1.12×10⁻⁵`** | `[9.18×10⁻⁶, 1.34×10⁻⁵]` | `[2.35×10⁻⁶, 2.61×10⁻⁵]` | **`CI_high < 0.15` (PASS)** |
| Interakcja `I(H_a, H_b)` | **`-4.3617 ± 0.6715`** | `[-4.5928, -4.1224]` | `[-5.5055, -3.0060]` | `< -0.80` (PASS) |
| **Mediacja przez `L3.H0`** (spadek KL po zamrożeniu `L3.H0`) | **`99.997%`** (`1.0000`) | `[1.0000, 1.0000]` | `[1.0000, 1.0000]` | `CI_low >= 85%` (PASS) |
| *Kontrola pozytywna (para konstruktywna `L2.H0, L2.H1`): `cos`* | `+0.9967 ± 0.0012` | `[+0.9963, +0.9971]` | `[+0.9939, +0.9988]` | `>= +0.90` (PASS) |
| *Kontrola pozytywna: `cancel_ratio`* | **`1.8448 ± 0.0189`** | `[1.8381, 1.8518]` | `[1.8154, 1.8977]` | `> 1.00` (PASS) |

**Interpretacja dla `ROADMAP.pl.md` (wiersz 129) i `ag_cloud_det_dbg_research.md` §3.2:**
- W `SmolLM2-135M` wykazano wcześniej (Tor 2 raportu `AG-CLOUD-DET-DBG-1`), że `L15.H7` i `L15.H8` mają ujemny cosinus różnic w `after_O15` (`-0.501`) aż do `L17.H0.Q` (`-0.565`, `100%` tekstów ujemnych), podczas gdy samo zastąpienie średnią głowic `L15.H6–H8` zmieniło zapis `L17.H0` tylko o `2.06%`.
- Nasz obwód syntetyczny pokazuje dokładnie, jak należy rozstrzygnąć to pytanie na prawdziwym modelu po uzyskaniu zgody właściciela: **nie** przez samo uśrednianie całej trójki, lecz przez pomiar **czterech wielkości razem**: (1) `KL(L15.H7 off)`, (2) `KL(L15.H8 off)`, (3) `KL(L15.H7 off, L15.H8 off)` dla wyliczenia `cancel_ratio`, oraz (4) mediację przez zamrożenie `L17.H0.Q`. Jeżeli `L15.H7` i `L15.H8` tworzą parę anty-znoszącą się, to właśnie pojedyncza ablacja wybucha, a wspólna ablacja (lub uśrednienie obu razem!) znosi się wzajemnie — co wyjaśnia, dlaczego jednoczesne uśrednienie całej grupy mogło ukryć efekt na poziomie zapisu `L17.H0`.

---

## 4. Q3 — Selektywna vs uniwersalna naprawa końcowego MLP (`L29.MLP` archetyp, `N = 30`)

Dla wszystkich `30` ziaren maksymalny względny błąd równości normy L2 między zaburzeniem celowanym $\delta_{\text{targeted}}$ a `8` losowo-ortogonalnymi zaburzeniami $\delta_{\text{rand-orth}}$ wyniósł **`7.58×10⁻¹⁶`** (`< 10⁻¹²`), a względna różnica bazowej szkody przy zamrożonym `L4.MLP` wyniosła **`0.96%`** w trybie normalnym RMSNorm (`< 10%`) oraz **`0.0000%`** w trybie zamrożonego RMSNorm.

| Wariant `L4.MLP` | Tryb RMSNorm | `Rec(targeted)` | `Rec(rand_orth)` | Indeks selektywności `S_sel` (`95% CI`) | Stosunek `rho_sel` | Klasyfikacja (`30` ziaren) |
|---|---|---:|---:|---:|---:|---|
| **`selective`** | Normalny | `0.9970 ± 0.0019` | `0.0000 ± 0.0000` | **`+0.9970`** (`[0.9963, 0.9976]`) | `0.0000` | **`30/30 selective_subspace_repair`** |
| **`selective`** | Zamrożony | `0.9964 ± 0.0017` | `0.0000 ± 0.0000` | **`+0.9964`** (`[0.9958, 0.9970]`) | `0.0000` | **`30/30 selective_subspace_repair`** |
| **`universal`** | Normalny | `0.9959 ± 0.0031` | `0.9950 ± 0.0033` | **`+0.0009`** (`[0.0007, 0.0011]`) | `0.9991` | **`30/30 universal_sharpening`** |
| **`universal`** | Zamrożony | `0.9936 ± 0.0036` | `0.9936 ± 0.0036` | **`0.0000`** (`[0.0000, 0.0000]`) | `1.0000` | **`30/30 universal_sharpening`** |
| *`hybrid_50_50` (kontrola)* | Normalny | `0.9968 ± 0.0022` | `0.6037 ± 0.0086` | **`+0.3932`** (`[0.3905, 0.3957]`) | `0.6056` | **`30/30 nierozstrzygnięte`** |
| *`hybrid_50_50` (kontrola)* | Zamrożony | `0.9956 ± 0.0022` | `0.5864 ± 0.0082` | **`+0.4093`** (`[0.4068, 0.4116]`) | `0.5889` | **`30/30 nierozstrzygnięte`** |

**Interpretacja i protokół przeniesienia na `L29.MLP` w `SmolLM2-135M`:**
1. Dwa czysto mechanistyczne, bezbiasowe warianty SwiGLU dają **identyczny** wynik w zwykłej dekompozycji `(L2.H0, L4.MLP)` (`Rec(targeted) ≈ 0.996` w obu wariantach!), więc sama ablacja `L28.MLP → L29.MLP` **nie pozwala rozróżnić** naprawy selektywnej od uniwersalnego wyostrzania.
2. Rozróżnienie staje się jednoznaczne dopiero po sparowaniu dokładnego przesunięcia $\delta_{\text{targeted}} = x_{\text{pre-L29}}(\text{src off}) - x_{\text{pre-L29}}(\text{clean})$ z `M_rand >= 8` zaburzeniami $\delta_{\text{rand-orth}}$ o tej samej składowej rzutowanej na podprzestrzeń logitów (lub `W_U`) i równonormowej składowej ortogonalnej w pozostałej przestrzeni.
3. Równoległy pomiar przy zamrożonym `RMSNorm` (`base_kl_diff = 0.00%`) chroni przed błędnym przypisaniem efektu skali (jak obserwowany w `AG-CLOUD-DET-DBG-1` skok `max_norm_ratio = 3.452` dla `L28.MLP → L29.MLP`) do mechanizmu naprawczego.

---

## 5. Rekomendacja inżynierska dla `debugger-zapas`

Dla modułu szukania części zapasowych debuggera sieci rekomendujemy zastąpienie naiwnego doboru części startowych po surowym `|ΔKL|` lub normie `||u||_2` poniższą procedurą **`O(M + K_ver)`**:

1. **Etap 0 (1 czysty przebieg + 1 zamrożony przebieg wsteczny):**
   - Zapisać wszystkie wyjścia $u_m^{\text{clean}}$, mianowniki `RMSNorm` $\text{rms}_\ell^{\text{clean}}$ oraz czysty rozkład $p_{\text{clean}}$.
   - Wykonać **1 przebieg wsteczny** przy zamrożonych mianownikach `RMSNorm` (`detach()` na `rms`), wyznaczając czysty wpływ liniowy każdego komponentu w przestrzeni logitów (lub top-$k$ logitów / marginesu odpowiedzi) $\delta_m = J_m u_m^{\text{clean}}$.
2. **Etap 1 (`M` pojedynczych ablacji z zamrożoną skalą `RMSNorm`, koszt `O(M)`):**
   - Dla każdego komponentu $S \in \{1 \dots M\}$ wykonać 1 przebieg z ablacją $S$ i zamrożonymi skalami `RMSNorm`.
   - Odczytać jednocześnie $P_{\text{frozen}}(S)$ oraz wektory reakcji wszystkich dolnych komponentów $\Delta u_D^{(S)} = u_D(S\text{ off, RMS frozen}) - u_D^{\text{clean}}$ (zero dodatkowych przebiegów!).
   - Wyznaczyć **dwa bezkosztowe rankingi par** (`0` przebiegów):
     - **Aktywny zapas (Hydra):** $S_{\text{hydra}}(S, D) = \max(0, \text{Cov}_{p_{\text{clean}}}(\delta_S, J_D \Delta u_D^{(S)})) \cdot \max(0, \cos_F(\delta_S, J_D \Delta u_D^{(S)}))$.
     - **Para anty-znosząca się:** $S_{\text{anti}}(a, b) = \max(0, -\cos(u_a^{\text{clean}}, u_b^{\text{clean}}))^2 \cdot \min(P_{\text{frozen}}(a), P_{\text{frozen}}(b))$.
   - Odfiltrować pary poniżej minimalnego progu szumu `S_pre < tau_min` (np. `10⁻⁴` nata — zapobiega weryfikacji szumu FP na pustych sieciach).
3. **Etap 2 (celowana weryfikacja `K_ver` kandydatów, koszt `<= 2·K_ver`):**
   - Tylko dla `K_ver` najlepszych par powyżej `tau_min` wykonać pełną dekompozycję `conditional 1.2` (`I = P + R`, normalny i zamrożony `RMSNorm`) oraz obliczyć `cancel_ratio` i **zapisywać surowe wiersze per-dokument** (aby natychmiast wychwytywać pojedyncze wartości odstające).
4. **Ograniczenia badania syntetycznego:**
   - W prawdziwych modelach (np. `SmolLM2-135M`, `V = 49 152`) pełny Jakobian `V × d` należy zastąpić Jakobianem **top-$k$ logitów** (`k = 32..64`, pokrywających `> 99%` masy $p_{\text{clean}}$) lub projekcją losową / gradientem marginesu celu — zachowując koszt `O(1)` przebiegu wstecznego.
   - Przeniesienie protokołów Q2 (`L15.H7/H8 → L17.H0.Q`) i Q3 (`L29.MLP`) na prawdziwe wagi `SmolLM2-135M` wymaga osobnej zgody właściciela projektu (zgodnie z `ROADMAP.pl.md`).

---

## 6. Integralność artefaktów i sumy kontrolne (SHA-256)

Wszystkie pliki źródłowe i raport znajdują się w katalogu `research/zapas-obwody/` (pełny plik `WYNIKI_ZAPAS_I_OBWODY.json` jest pominięty w repozytorium i odtwarzany deterministycznie przez `zapas_i_obwody_synth.py`). Zweryfikowano `0` katalogów `__pycache__` i `0` plików `.pyc`.

| Plik | Rozmiar (B) | SHA-256 (dysk) |
|---|---:|---|
| [PLAN_ZAPAS_I_OBWODY.md](PLAN_ZAPAS_I_OBWODY.md) | `16 976` | `b1efaa12ffbfbd1158a642838fe920a809b40a7320a2dac41d37fc270079760a` |
| [zapas_i_obwody_synth.py](zapas_i_obwody_synth.py) | `88 926` | `d3c4c64160c2f44e408e44093a57f7bd590343264cc688f9bba9c7af15accd53` |
| [test_zapas_i_obwody.py](test_zapas_i_obwody.py) | `25 900` | `3da394038bbedf40ffc4c865badbf909f4dc36d0424b5d7ec0725fefc4d9efd3` |
| `WYNIKI_ZAPAS_I_OBWODY.json` *(generowany przez `zapas_i_obwody_synth.py`)* | `486 181` | `0abe8830768bd0e65a0d85ea9cb012abb3603c8ab753a24bac046719e3a25db0` |
| [RAPORT_ZAPAS_I_OBWODY.md](RAPORT_ZAPAS_I_OBWODY.md) | *(ten plik)* | *(weryfikowany przez `Get-FileHash` po zapisie)* |
