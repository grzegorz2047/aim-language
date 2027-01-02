# Plan badawczy (pre-rejestrowany): Tor 3 — Dobór startu dla `debugger-zapas` oraz syntetyczne obwody `L15.H7/H8 → L17.H0` i `L29.MLP`

**Status:** Pre-rejestrowany przed implementacją i uruchomieniem pomiarów (`2027-01-02`).  
**Zakres:** `ROADMAP.pl.md` („Pytania do wzięcia”, wiersze 129–131) oraz kontynuacja wniosków z `ag_cloud_det_dbg_research.md` (Tor 2 i Tor 4).  
**Zasada wiodąca:** Wszystkie hipotezy, progi ilościowe, budżety przebiegów w przód (*forward passes*) oraz kryteria werdyktu `"nierozstrzygnięte"` są ustalone **przed** wykonaniem pomiarów na `N = 30` deterministycznych ziarnach syntetycznych sieci. Żaden bieg nie obejmuje prawdziwych modeli LLM.

---

## 1. Pytania badawcze (Q1–Q3)

### Q1 — Dobór części startowych w `debugger-zapas` (`O(M)` vs `O(M^2)`)
> *„Jak szukanie zapasu ma wybierać części na start? To da się sprawdzić na sztucznych sieciach.”* (`ROADMAP.pl.md`, wiersz 131)

**Diagnoza problemu:**
1. **Naiwny ranking po pojedynczej ablacji `|ΔKL|` (`naive_single_kl`)** oraz **ranking po normie zapisu `||u_m||_2` (`write_l2_norm`)** systematycznie wybierają mylące punkty startu z dwóch przeciwnych powodów:
   - **Fałszywe alarmy (wabiki skali RMSNorm, *scale decoys*):** komponent zapisujący wektor o dużej normie w podprzestrzeni ortogonalnej do semantycznych czytników i unembeddingu (analogia do kotwicy skali `L2.MLP` w `SmolLM2-135M`) ma ogromną normę `||u||_2` i przy zwykłej ablacji wywołuje gwałtowne załamanie mianownika `RMSNorm`, skutkujące skokiem temperatury logitów i ogromnym `ΔKL`. Tymczasem po zamrożeniu skal `RMSNorm` jego wpływ wynosi `P_frozen ≈ 0` i nie istnieje dla niego żaden prawdziwy obwód zapasowy.
   - **Ślepe plamki (uśpione obwody zapasowe Hydra, *dormant Hydra backup*):** gdy główny komponent `S` ma aktywny zapas `D` (uśpiony w przebiegu czystym, budzący się dopiero po wyłączeniu `S`), pojedyncza ablacja `S` daje małe `ΔKL(S)` (bo `D` natychmiast naprawia wyjście), a pojedyncza ablacja `D` daje `ΔKL(D) ≈ 0` i `||u_D||_2 ≈ 0` (bo `D` jest uśpiony). Zarówno `naive_single_kl`, `write_l2_norm`, jak i samo `frozen_scale_p_filter` (ranking po samym `P_frozen(S)`) nie widzą takiej pary.
2. **Proponowane rozwiązanie `O(M)` (`two_stage_p_plus_jacobian_cosine`):**
   - **Etap 1 (`1` czysty przebieg + `1` analityczny przebieg wsteczny Jakobianu + `M` pojedynczych ablacji z zamrożoną skalą RMSNorm):**
     - Zamrożenie skal `RMSNorm` natychmiast eliminuje wabiki skali (`P_frozen(decoy) ≈ 0`, brak propagacji zaburzenia w dół).
     - Podczas tego samego `M`-krotnego skanu rejestrujemy bez dodatkowych przebiegów wektor aktywnej reakcji każdego komponentu dolnego `D > S`:
       $$\Delta u_D^{(S)} = u_D(S\text{ off, RMS frozen}) - u_D^{\text{clean}}.$$
     - Z pojedynczego przebiegu wstecznego otrzymujemy dokładny Jakobian logitów końcowych względem wyjścia każdego komponentu $J_m = \partial z_{\text{final}} / \partial u_m \in \mathbb{R}^{V \times d}$. W metryce Fishera–Rao względem czystego rozkładu $p_{\text{clean}}$ ($\text{Cov}_{p_{\text{clean}}}(\cdot, \cdot)$) obliczamy w czasie `0` dodatkowych przebiegów:
       - **Wynik aktywnego zapasu (Hydra):**
         $$S_{\text{hydra}}(S, D) = \max\big(0,\; \text{Cov}_{p_{\text{clean}}}(J_S u_S^{\text{clean}},\; J_D \Delta u_D^{(S)})\big) \cdot \max\big(0,\; \cos_F(J_S u_S^{\text{clean}},\; J_D \Delta u_D^{(S)})\big)$$
       - **Wynik pary anty-znoszącej się:**
         $$S_{\text{anti}}(a, b) = \max\big(0,\; -\cos(u_a^{\text{clean}}, u_b^{\text{clean}})\big)^2 \cdot \min\big(P_{\text{frozen}}(a),\; P_{\text{frozen}}(b)\big)$$
       - Łączny wynik przesiewu Etapu 1: $S_{\text{pre}}(a, b) = \max(S_{\text{hydra}}(a, b), S_{\text{anti}}(a, b))$.
   - **Etap 2 (weryfikacja tylko `K_ver = 6` najlepszych par kandydujących):**
     - Dokładna dekompozycja `2×2` (`f11` oraz `f10_freeze_D` przy zamrożonej skali RMSNorm, co najwyżej `2 * K_ver = 12` przebiegów w przód) potwierdza dokładne wartości `I, P, R` oraz współczynnik znoszenia.
     - Łączny koszt rośnie jak `O(M + K_ver)` (`38` przebiegów w przód + `1` wsteczny dla `M = 25`) wobec `O(M^2)` (`626` przebiegów pełnej wyroczni `I, P, R` lub `326` dla samego `I`).

### Q2 — Anty-znoszące się pary głowic (archetyp `L15.H7` i `L15.H8 → L17.H0`)
> *„Głowice L15.H7 i L15.H8 zapisują dla L17.H0 niemal przeciwne zmiany. Czy te zmiany się znoszą?”* (`ROADMAP.pl.md`, wiersz 129)

Badamy mechanizm, w którym dwie głowice tej samej warstwy (`H_a, H_b`) zapisują niemal przeciwne wektory (`cos <= -0.95`) w podprzestrzeni czytanej przez zapytanie (`Q`) dolnej głowicy `H_target`:
- W przebiegu czystym zapisy `u_a + u_b ≈ 0` znoszą się wzajemnie, więc `H_target` kieruje uwagę poprawnie.
- Pojedyncza ablacja `H_a` lub `H_b` odsłania niezniesiony sygnał drugiej głowicy, porywając zapytanie `H_target.Q` i wywołując eksplozję `KL`.
- Wspólna ablacja `(H_a, H_b)` przywraca znoszenie (`KL(a,b) / (KL(a) + KL(b)) < 0.15`), dając silnie ujemną interakcję `I(a, b) << 0`.
- Testujemy dodatkowo **mediację przyczynową** (zamrożenie `H_target` przy ablacji pojedynczej usuwa eksplozję `KL`) oraz **kontrolę pozytywną** (para konstruktywna z `cos >= +0.90` daje współczynnik znoszenia `> 1.0`).

### Q3 — Selektywna vs uniwersalna naprawa końcowego MLP (archetyp `L29.MLP`)
> *„Czy L29.MLP naprawia każdą słabą odpowiedź, czy tylko brak określonych części?”* (`ROADMAP.pl.md`, wiersz 130)

Konstruujemy dwa rozłączne, w pełni mechanistyczne (bezbiasowe SwiGLU) warianty późnego MLP (`L4.MLP`) w identycznej sieci bazowej:
1. **`selective_subspace_repair` (naprawa selektywna obwodu):** bramki SwiGLU w `L4.MLP` obserwują specyficzny podpis podprzestrzenny `v_tag` górnego komponentu `U_src = L2.H0` (ortogonalny do przestrzeni logitów `W_U`). `L4.MLP` budzi się i odbudowuje logity **wyłącznie**, gdy uszkodzenie usuwa podpis `U_src`.
2. **`universal_sharpening` (uniwersalne wyostrzanie słabej odpowiedzi):** 3-neuronowy pasmowy układ SwiGLU (gładki „namiot” na skali logitów $s_k$) w `L4.MLP` jest uśpiony zarówno dla silnej czystej odpowiedzi, jak i dla klas nieaktywnych, ale budzi się dla **każdego** osłabienia dominującego logitu niezależnie od kierunku pozostałej części zaburzenia.

**Protokół rozróżniający (sparowany test normy L2):**
Dla każdego ziarna i każdego wariantu porównujemy odzysk naprawy `L4.MLP` dla dwóch zaburzeń wejścia `L4.MLP` o **identycznej normie L2** ($\|\delta_{\text{targeted}}\|_2 = \|\delta_{\text{rand-orth}}\|_2 = \eta$) i **identycznej składowej osłabiającej logit celu**:
- $\delta_{\text{targeted}}$: dokładne przesunięcie strumienia rezydualnego wywołane ablacją górnego komponentu `L2.H0` (osłabia logit celu + usuwa podpis `v_tag`),
- $\delta_{\text{rand-orth}}$: `M_rand = 8` losowych zaburzeń zachowujących tę samą składową osłabiającą logit celu, lecz zastępujących składową `v_tag` równonormowym wektorem losowym ściśle ortogonalnym do wszystkich funkcjonalnych podprzestrzeni ($E_{\text{const}}, E_{\text{pos}}, E_{\text{cue}}, E_{\text{logit}}, E_{\text{sup}}, E_{\text{anti}}, E_{\text{decoy}}$).

Test wykonujemy równolegle w trybie **normalnym RMSNorm** oraz **zamrożonego RMSNorm**, aby wykluczyć artefakt zmiany skali normy.

---

## 2. Architektura syntetycznego stanowiska i ścisłe definicje metryk

### 2.1. Architektura (`Pure NumPy FP64`)
- **Model:** 5-warstwowy Transformer Pre-RMSNorm (`L = 5`), w każdej warstwie `H = 4` głowice uwagi przyczynowej (`d_head = 16`) oraz `1` bezbiasowy SwiGLU MLP.
- **Wymiary:** `d_model = 64`, `V = 16` tokenów słownika (`4` klasy docelowe `0..3`), długość sekwencji `T = 6`, partia `B = 8` losowych promptów na ziarno, pomiar na ostatniej pozycji `t = T - 1`.
- **Adresowalne części:** `M = 25` (`L0.H0..H3, L0.MLP, ..., L4.H0..H3, L4.MLP`), co daje dokładnie $\binom{25}{2} = 300$ nieuporządkowanych par (każda jest albo parą przyczynową góra→dół, albo parą głowic tej samej warstwy).
- **Brak wyrównania z osiami współrzędnych:** Dla każdego z `N = 30` deterministycznych ziaren (`seed = 20270300 .. 20270329`) losowana jest niezależna macierz ortogonalna $Q \in O(64)$ (rozkład QR z macierzy Gaussa z jednoznaczną orientacją znaków) oraz niezależne partie promptów i drobny szum tła w nieużywanych komponentach.

### 2.2. Dekompozycja `conditional 1.2` (`I, P, R`) i metryki
Dla metryki degradacji $f(\text{run}) = D_{\text{KL}}(p_{\text{clean}} \,\|\, p_{\text{run}}) \ge 0$ (z $f_{00} = 0$):
- $f_{10} = f(S\text{ off})$, $f_{01} = f(D\text{ off})$, $f_{11} = f(S\text{ off}, D\text{ off})$,
- $f_{10}^{\text{freeze}(D)} = f(S\text{ off}, u_D \leftarrow u_D^{\text{clean}})$ (wyjście `D` zamrożone na czystym przebiegu).
- **Całkowita interakcja (`CoAx`):** $I(S, D) = f_{00} - f_{10} - f_{01} + f_{11}$.
- **Pasywny zapas:** $P(S, D) = f_{00} - f_{10}^{\text{freeze}(D)} - f_{01} + f_{11}$.
- **Aktywna reakcja:** $R(S, D) = f_{10}^{\text{freeze}(D)} - f_{10}$.
- **Tożsamość algebraiczna (weryfikowana w testach do `< 1e-12`):** $I(S, D) \equiv P(S, D) + R(S, D)$.
- **Zamrożona skala RMSNorm:** $P_{\text{frozen}}(S) = D_{\text{KL}}(p_{\text{clean}} \| p_{S\text{ off, RMS frozen}})$, współczynnik artefaktu skali $\rho_{\text{scale}}(S) = 1 - \frac{P_{\text{frozen}}(S)}{\text{KL}(S) + 10^{-12}}$.
- **Współczynnik znoszenia (Q2):** $\text{cancel\_ratio}(a, b) = \frac{\text{KL}(a\text{ off}, b\text{ off})}{\text{KL}(a\text{ off}) + \text{KL}(b\text{ off})}$.
- **Odzysk naprawy końcowego MLP (Q3):**
  $$\text{Rec}(\delta) = \frac{\text{KL}_{\text{frozen}(L4.\text{MLP})}(\delta) - \text{KL}_{\text{free}(L4.\text{MLP})}(\delta)}{\text{KL}_{\text{frozen}(L4.\text{MLP})}(\delta)}, \qquad S_{\text{sel}} = \text{Rec}(\delta_{\text{targeted}}) - \overline{\text{Rec}}(\delta_{\text{rand-orth}}), \qquad \rho_{\text{sel}} = \frac{\overline{\text{Rec}}(\delta_{\text{rand-orth}})}{\text{Rec}(\delta_{\text{targeted}})}.$$

---

## 3. Cztery archetypy obwodów i układ benchmarku (`N = 30` ziaren)

| Archetyp / Benchmark | Zaszczepione komponenty | Cel weryfikacji |
|---|---|---|
| **(a) `rmsnorm_scale_decoy`** | Wabik `L0.MLP` (duża norma w $E_{\text{decoy}}$, ortogonalny do $W_U$ i czytników) + główna głowica zadania `L1.H0` + tło | Potwierdzenie wysokiego `KL`, niskiego `P_frozen ≈ 0`, zerowego prawdziwego zapasu i podatności metod naiwnych na wabik |
| **(b) `dormant_hydra_backup`** | Para Hydra `(L1.H1 → L3.MLP)` + wabik `L0.MLP` + dystraktor bez zapasu `L2.H2` | Potwierdzenie małego `KL(S)`, zerowego `KL(D)`, dużego `R(S,D)` oraz ślepoty `naive_single_kl`, `write_l2_norm` i samego `frozen_scale_p_filter` |
| **(c) `anti_canceling_pair`** | Para `(L1.H2, L1.H3) → L3.H0.Q` + kontrola konstruktywna `(L2.H0, L2.H1)` + wabik `L0.MLP` | Weryfikacja Q2: `cos <= -0.95`, `cancel_ratio < 0.15`, mediacja przez `L3.H0`, kontrola pozytywna `cancel_ratio > 1.0` |
| **(d) `selective_vs_universal_late_mlp`** | Dwa bliźniacze modele różniące się wyłącznie wagami `L4.MLP` (`selective` vs `universal`) + kontrola `hybrid_50_50` w testach jednostkowych | Weryfikacja Q3: czyste rozdzielenie przez `S_sel` i `rho_sel` na zaburzeniach równej normy L2 (normalny i zamrożony RMSNorm) |
| **Ujednolicony benchmark wieloobwodowy (`M = 25`)** | Równocześnie w jednej sieci: 2 wabiki (`L0.MLP`, `L1.MLP`), 3 pary docelowe (`(L1.H1, L3.MLP)` Hydra, `(L1.H2, L1.H3)` anti-cancel, `(L2.H0, L4.MLP)` selective late-MLP) oraz 2 dystraktory bez zapasu (`L1.H0`, `L2.H2`) | Porównanie 4 algorytmów doboru startu (`Top-1`, `Top-3` recall na parach ground-truth, odsetek fałszywych wyborów wabika, dokładna liczba forward passes vs wyrocznia `O(M^2)`) |

---

## 4. Pre-rejestrowane hipotezy, progi ilościowe, budżety i kryteria `"nierozstrzygnięte"`

Wszystkie przedziały ufności (95% CI) liczone są deterministycznym bootstrapem (`2000` próbek, stałe ziarno) po `N = 30` ziarnach dla wielkości ciągłych oraz przedziałem Wilsona dla proporcji binarnych.

### 4.1. Budżety przebiegów w przód (*forward passes*, `M = 25`, `K_ver = 6`)

| Algorytm | Wzór kosztu | Limit dla `M = 25` | Uwagi |
|---|---|---:|---|
| `write_l2_norm` | `1` | `1` fwd (`0` bwd) | Odczyt normy z czystego przebiegu |
| `naive_single_kl` | `1 + M` | `26` fwd (`0` bwd) | Zwykłe pojedyncze ablacje |
| `frozen_scale_p_filter` | `1 + M` | `26` fwd (`0` bwd) | Pojedyncze ablacje z zamrożoną skalą RMSNorm |
| `two_stage_p_plus_jacobian_cosine` | `1 + M + 2·K_ver` | `<= 45` (`38` fwd + `1` bwd) | Etap 1: `26` fwd + `1` bwd; Etap 2: `<= 12` fwd (`K_ver=6`) |
| `bruteforce_oracle_I` (odniesienie) | `1 + M + M(M-1)/2` | `326` fwd | Pełny skan `O(M^2)` dla `I` |
| `bruteforce_oracle_IPR` (odniesienie) | `1 + M + M(M-1)` | `626` fwd | Pełny skan `O(M^2)` dla `I, P, R` |

### 4.2. Progi decyzyjne i kryteria `"nierozstrzygnięte"`

| Pytanie | Hipoteza i próg potwierdzenia (**POTWIERDZONE**) | Warunek obalenia (**OBALONE**) | Warunek **„NIEROZSTRZYGNIĘTE”** |
|---|---|---|---|
| **Q1a (Odporność na wabik RMSNorm)** | Na archetypie `(a)` oraz w benchmarku wieloobwodowym: `KL(decoy) >= 0.50`, `P_frozen(decoy) <= 0.02`, `rho_scale >= 0.95`; fałszywy wybór wabika w Top-1 wynosi `>= 0.80` dla `naive_single_kl` i `write_l2_norm`, a `<= 0.05` dla `frozen_scale_p_filter` i `two_stage_p_plus_jacobian_cosine`. | `two_stage` lub `frozen_scale_p_filter` ma fałszywy wybór wabika `>= 0.20`, albo metody naiwne mają `<= 0.20`. | Fałszywy wybór wabika leży w strefie pośredniej `(0.05, 0.20)` lub 95% CI obejmuje próg. |
| **Q1b (Skuteczność `two_stage` vs `O(M)` i `O(M^2)`)** | W benchmarku wieloobwodowym (`3` pary ground-truth, `N = 30`): `two_stage_p_plus_jacobian_cosine` osiąga `Top-1 hit >= 0.90` i `Top-3 recall >= 0.90` przy koszcie `<= 45` fwd (`>= 8×` taniej niż `bruteforce_oracle_IPR`), pokonując `frozen_scale_p_filter` (`Top-3 recall <= 0.50`) z rozłącznymi 95% CI oraz osiągając `Top-1 >= 0.90` na izolowanym archetypie `(b)` `dormant_hydra_backup` (przy `R(S,D) >= 0.70`, `R/I >= 0.80`). | `two_stage` ma `Top-3 recall < 0.70`, nie przewyższa `frozen_scale_p_filter` lub przekracza budżet `45` fwd. | `Top-3 recall` mieści się w `[0.70, 0.90)` albo 95% CI różnicy względem `frozen_scale_p_filter` obejmuje `0` lub przecina próg `+0.20`. |
| **Q2 (Anty-znoszenie `H_a, H_b → H_target`)** | Średni `cos(u_a, u_b) <= -0.95` (górny kres 95% CI `<= -0.95`), `cos(ΔQ_target^{(a)}, ΔQ_target^{(b)}) <= -0.95`, `KL(a) >= 0.50`, `KL(b) >= 0.50`, górny kres 95% CI dla `KL(ab)/(KL(a)+KL(b)) < 0.15`, `I(a,b) < -0.80`, zamrożenie `H_target` zbija eksplozję o `>= 85%`, a kontrola konstruktywna ma `cos >= +0.90` i `cancel_ratio > 1.00`. | `cos(u_a, u_b) > -0.80` lub dolny kres 95% CI dla `cancel_ratio >= 0.30` lub brak mediacji przez `H_target` (`< 50%`). | Którykolwiek z 95% CI przecina próg (`-0.95` dla kosinusa, `0.15` dla `cancel_ratio`, `0.85` dla mediacji) lub `cancel_ratio ∈ [0.15, 0.30)`. |
| **Q3 (Selektywny vs uniwersalny późny MLP)** | Równość normy L2 (`rel_diff < 1e-12`) i dopasowanie szkody bazowej (`< 10%`). Wariant `selective`: `Rec(targeted) >= 0.65`, `Rec(rand_orth) <= 0.15`, dolny kres 95% CI dla `S_sel >= 0.50`, `rho_sel <= 0.25`. Wariant `universal`: `Rec(targeted) >= 0.65`, `Rec(rand_orth) >= 0.65`, cały 95% CI dla `S_sel` w `[-0.15, +0.15]`, `rho_sel >= 0.80`. Zgodność werdyktu w trybie normalnym i zamrożonego RMSNorm. | Warianty nie dają się rozdzielić (odwrócone znaki lub nakładające się CI) albo kontrola `hybrid_50_50` nie zostaje oznaczona jako `"nierozstrzygnięte"`. | `Rec(targeted) < 0.30`, lub `S_sel` (bądź jego 95% CI) przecina pasmo niejednoznaczności `(0.15, 0.50)`, lub tryb normalny i zamrożonego RMSNorm dają sprzeczne werdykty. |

---

## 5. Artefakty końcowe i weryfikacja integralności

Po zakończeniu implementacji i uruchomieniu pełnych testów w katalogu roboczym powstaną wyłącznie:
1. `PLAN_ZAPAS_I_OBWODY.md` (ten dokument),
2. `zapas_i_obwody_synth.py` (silnik syntetycznych obwodów FP64 + 4 algorytmy doboru startu + runner 30 ziaren),
3. `test_zapas_i_obwody.py` (testy jednostkowe: zgodność analitycznego Jakobianu z różnicami skończonymi `< 1e-7`, tożsamość `I = P + R`, licznik forward passes, wszystkie 4 archetypy, kalibracja ścieżki `"nierozstrzygnięte"`),
4. `WYNIKI_ZAPAS_I_OBWODY.json` (pełne wyniki po 30 ziarnach, w tym wiersze per-ziarno — zgodnie z rekomendacją z `ag_cloud_det_dbg_research.md` §6.3!),
5. `RAPORT_ZAPAS_I_OBWODY.md` (tabele zbiorcze, werdykty wobec pre-rejestrowanych progów, rekomendacja inżynierska dla `debugger-zapas`, sumy kontrolne SHA-256).

Obowiązkowa weryfikacja: `0` plików `.pyc`, `0` katalogów `__pycache__`, `100%` zdanych testów jednostkowych.
