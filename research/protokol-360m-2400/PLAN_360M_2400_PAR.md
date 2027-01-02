# Pre-rejestrowany protokół weryfikacji reguł dla SmolLM2-360M (`480 × 5 = 2 400` par)

**Identyfikator protokołu:** `smol360m-2400-v1`  
**Odniesienie w mapie rozwoju:** `ROADMAP.pl.md`, punkt 8 („Sprawdzić reguły na większym modelu”) oraz „Zasady, których się trzymamy”  
**Status etapu:** Weryfikacja czystego oprogramowania i symulacja pełnoskalowa (`2 400` par) wyłącznie na danych syntetycznych. **Zero dostępu do rzeczywistych wag SmolLM2-360M oraz zero dostępu do rzeczywistego zbioru 432 tekstów `held`.**  
**Warunek uruchomienia na modelu rzeczywistym:** Wyłącznie po zaliczeniu 100% testów syntetycznych, sprawdzeniu powtarzalności (Gate 0) oraz uzyskaniu jawnej zgody właściciela projektu.

---

## 1. Cel badania i przestrzeń przeszukiwania (`480 × 5 = 2 400` par)

Architektura docelowa **SmolLM2-360M** obejmuje:
- $L = 32$ warstwy transformera (indeksy `0..31`),
- $H_l = 15$ głowic zapytań na warstwę (indeksy `0..14`; GQA z 15 głowicami Q i 5 głowicami KV),
- łącznie $H = 32 \times 15 = \mathbf{480}$ głowic uwagi,
- $R = \mathbf{5}$ pre-rejestrowanych rodzin czytelnych reguł (łącznie $480 \times 5 = \mathbf{2\,400}$ par `(layer, head, rule_family)`).

### 1.1. Pięć rodzin reguł i ich prostsze podreguły zagnieżdżone

Każda rodzina reguł przybliża sposób łączenia wektorów wartości $V$ przez daną głowicę (parametry dopasowywane wyłącznie na rozłącznym zbiorze kalibracyjnym **Stage C**):

| Kod rodziny | Opis reguły | Prostsze podreguły zagnieżdżone (`simpler_subrule`) |
|---|---|---|
| `R1_BOS_CURR_PREFIX` | 3-składnikowa kombinacja wypukła: bieżący token + pierwszy token (BOS) + przyczynowa średnia prefiksu (wzorowana na L6.H8 ze SmolLM2-135M) | `current_only`, `bos_only`, `prefix_mean_only`, podzbiór 2-składnikowy |
| `R2_LOCAL_WINDOW_EXP` | Wykładniczo zanikające lokalne okno ostatnich tokenów + kotwica BOS | `prev1_only`, `bos_only`, jednorodne okno bez zaniku |
| `R3_PREV_TOKEN_COPY` | Przesunięte kopiowanie tokenu poprzedniego (`pos-1`, `pos-2`) z awaryjnym cofnięciem na BOS | `current_only`, `bos_only`, jednorodna średnia pozycyjna |
| `R4_INDUCTION_MATCH` | Reguła indukcyjna (kopiowanie następnego tokenu po wcześniejszym wystąpieniu wzorca, z cofnięciem na BOS/bieżący token) | `current_only`, `prev1_only`, jednorodny prefiks bez dopasowania |
| `R5_SPARSE_TOPK_ANCHOR` | Rzadkie zakotwiczenie na tokenach strukturalnych/interpunkcyjnych + BOS + bieżący token | `bos_only`, `current_only`, średnia pozycyjna |

### 1.2. Twardy niezmiennik liczności wyboru (`<= 1`)

Protokół dopuszcza wybór **co najwyżej jednej pary** (`max_selected_pairs = 1`, `len(selected_pairs) <= 1`). Wybór więcej niż jednej pary do oceny końcowej na zbiorze 432 tekstów jest fizycznie zablokowany przez walidację konfiguracji, zamek kryptograficzny `ProtocolLock` oraz sejf `SealedHoldoutVault`.

---

## 2. Podział danych i pełna separacja etapów (brak przecieku)

Wszystkie zbiory dokumentów są ściśle rozłączne i zrównoważone w trzech domenach (`wiki`, `dialog`, `python`) z równą wagą domenową $\frac{1}{3}$ (zgodnie z trójdomenową konwencją protokołu bazowego). Każdy podział niesie unikalne identyfikatory dokumentów `doc_ids`, a przed uruchomieniem Gate 0 / Stage A egzekwowane są programowo: (1) parami rozłączność `doc_ids` pomiędzy Stage C (`calib_doc_ids`), Stage A, Stage V i `SealedHoldoutVault` (oraz rozłączność surowych macierzy NLL `array_content_sha256`), a także (2) jawny, pre-rejestrowany 64-znakowy skrót parametrów ze Stage C `rule_params_sha256` (naruszenie podnosi `ProtocolLockError` przy `opened_count == 0`):

| Etap | Nazwa | Rozmiar (domyślny) | Rola | Czy wolno dopasowywać parametry? |
|---|---|---:|---|---|
| **Gate 0** | `repeatability_probe` | $N_0 = 16$ syntetycznych sekwencji | Sprawdzenie powtarzalności bitowej między niezależnymi procesami | Nie |
| **Stage C** | `calibration` | $N_C = 96$ ($3 \times 32$) | Wyznaczenie wektorów `calib_mean` (480 głowic) oraz dopasowanie parametrów 5 rodzin reguł i podreguł zagnieżdżonych; zamrożenie parametrów SHA-256 | **Tak (wyłącznie tutaj)** |
| **Stage A** | `screening` | $N_A = 144$ ($3 \times 48$) | Przesiew wszystkich `2 400` par z kontrolą błędu rodzinnego FWER (Bonferroni) | Nie |
| **Stage V** | `validation` | $N_V = 144$ ($3 \times 48$) | Niezależne potwierdzenie krótkiej listy ze Stage A (sparowany warstwowy bootstrap), test precyzji, wybór max. 1 zwycięzcy i wybicie zamka SHA-256 | Nie |
| **Gate 4** | `sealed_holdout` | **$N_H = 432$ ($3 \times 144$)** | **Fizycznie zapieczętowany sejf jednokrotnego otwarcia (`SealedHoldoutVault`)** wyłącznie dla 1 zamrożonej pary | Nie (tylko 1 odczyt) |

---

## 3. Definicje wielkości pomiarowych i kontrastów

Dla każdego dokumentu $i \in \{1, \dots, N\}$ (ważonego po $\frac{1}{3}$ na domenę) mierzymy średni ujemny logarytm wiarygodności (NLL w natach na token; im niższy, tym lepszy):

- $B_i$ (`base`): oryginalny, nienaruszony model,
- $M_i$ (`calib_mean`): zastąpienie wyjścia głowicy $(l, h)$ jej średnią wyznaczoną na Stage C,
- $Z_i$ (`zero`): wyzerowanie wyjścia głowicy $(l, h)$,
- $R_i$ (`rule`): zastąpienie wyjścia głowicy $(l, h)$ regułą $r$ zamrożoną po Stage C,
- $F_i$ (`foreign_head_rule`): reguła dopasowana dla innej, obcej głowicy $(l', h')$,
- $S_i$ (`simpler_subrule`): najlepsza prostsza podreguła zagnieżdżona z rodziny $r$ (lub skalowany zamiennik bazowy).

Definiujemy sparowane kontrasty na poziomie dokumentu:
1. **Szkoda zastąpienia średnią:**
   $$\Delta\text{NLL}_{\text{mean},i} = M_i - B_i$$
2. **Strata reguły względem oryginału:**
   $$\Delta\text{NLL}_{\text{rule},i} = R_i - B_i$$
3. **Odzysk straty względem `calib_mean` (iloraz średnich ważonych domenowo):**
   $$\text{rec\_vs\_mean} = \frac{\overline{M - R}}{\overline{M - B}} = 1 - \frac{\overline{R - B}}{\overline{M - B}} \quad (\text{zdefiniowane wyłącznie gdy } \overline{M - B} > 0)$$
4. **Zlinearyzowany margines progu 80% odzysku (`recovery_slack`):**
   $$\text{recovery\_slack}_i = \frac{M_i - B_i}{5} - (R_i - B_i)$$
   Dla $\overline{M - B} > 0$ nierówność $\overline{\text{recovery\_slack}} \ge 0$ jest algebraicznie równoważna $\text{rec\_vs\_mean} \ge 0{,}80$, a dzielenie przez dokładne `5.0` w IEEE-754 eliminuje błąd reprezentacji binarnej `0.2`.
5. **Kontrasty pokonania prostszych zamienników:**
   $$\text{vs\_zero}_i = Z_i - R_i, \quad \text{vs\_calib\_mean}_i = M_i - R_i, \quad \text{vs\_foreign}_i = F_i - R_i, \quad \text{vs\_simpler}_i = S_i - R_i$$
6. **Diagnostyczny odzysk względem `zero` (NIE jest bramką zaliczenia):**
   $$\text{rec\_vs\_zero} = \frac{\overline{Z - R}}{\overline{Z - B}}$$
   Służy wyłącznie do wykrywania złudzenia skali (np. `rec_vs_zero = 95%`, gdy reguła w rzeczywistości przegrywa z `calib_mean`).

---

## 4. Pięć bramek decyzyjnych (Gate 0 – Gate 4)

### Gate 0 — Warunek wstępny: powtarzalność międzyprocesowa (Prerequisite)

Przed rozpoczęciem Stage A (i przed jakimkolwiek wyborem) uruchamiamy co najmniej $K_{\text{proc}} \ge 2$ niezależnych, świeżych procesów na deterministycznym zestawie syntetycznym `repeatability_probe`.
- Mierzymy maksymalną odległość bitową IEEE-754 (**ULP**) oraz maksymalną różnicę bezwzględną $\max |y^{(k)} - y^{(0)}|$.
- **Próg zaliczenia:** `max_ulp <= max_ulp_tol` (domyślnie **`0 ULP`**) ORAZ `max_abs_diff <= replay_tol` (domyślnie **`0.0`**).
- **W razie porażki:** Natychmiastowe zatrzymanie protokołu **przed Stage A i Stage V** (`stage_a = None`, `stage_v = None`), `holdout_opened = False`, `verdict = "nierozstrzygnięte"`, `verdict_detail = "nierozstrzygnięte: niezaliczona bramka powtarzalności (Gate 0)"`.

### Gate 1 — Mierzalna szkoda zastąpienia średnią (`calib_mean`) + ochrona przed 2 400 porównaniami

Zastąpienie wyjścia głowicy średnią `calib_mean` musi mierzalnie pogorszyć NLL:
- **Próg efektu punktowego:** $\overline{\Delta\text{NLL}_{\text{mean}}} \ge \tau_{\text{damage}} = \mathbf{0{,}005}$ nata/token.
- **Próg istotności statystycznej i precyzji:**
  - **Na Stage A (ochrona FWER dla $M_{\text{heads}} = 480$ głowic):** jednostronny sparowany test $t$ warstwowy względem $H_0: \mu_{\text{damage}} \le 0$ z poprawką Bonferroniego $\alpha_{A,\text{head}} = \frac{\alpha_{A,\text{FWER}}}{480} = \frac{0{,}05}{480} \approx 1{,}0417 \times 10^{-4}$ przy konserwatywnym ograniczeniu Behrensa–Fishera na liczbę stopni swobody $df = n_d - 1 = 47$ (zamiast równo-wariancyjnego $N_A - 3 = 141$, aby ograniczyć ogon $H_0$ przy dowolnych nierównych wariancjach domenowych $\sigma_0^2, \sigma_1^2, \sigma_2^2$, w tym wariancji skupionej w jednej domenie: $t_{\text{crit}}(47) \approx 4{,}021$, dodatkowo raportowana diagnostyka Welcha–Satterthwaite'a $\text{df}_{\text{WS}}$).
  - **Na Stage V i Holdout (sparowany warstwowy bootstrap `PCG64`):** dolny kres przedziału ufności $\text{CI}_{\text{lo}}(\Delta\text{NLL}_{\text{mean}}) > 0{,}0$, brak losowań bootstrapowych z $\overline{\Delta\text{NLL}_{\text{mean}}}^{(b)} \le 0$, oraz kontrola względnej szerokości przedziału ufności:
    $$\frac{\text{CI}_{\text{hi}}(\Delta\text{NLL}_{\text{mean}}) - \text{CI}_{\text{lo}}(\Delta\text{NLL}_{\text{mean}})}{\overline{\Delta\text{NLL}_{\text{mean}}}} \le w_{\text{dmg,max}} = 0{,}80$$
- Jeśli $\overline{\Delta\text{NLL}_{\text{mean}}} \ge \tau_{\text{damage}}$, ale $\text{CI}_{\text{lo}} \le 0$ lub szerokość względna przekracza $0{,}80$ $\Rightarrow$ status `insufficient_precision` (`"nierozstrzygnięte: brak precyzji pomiaru"`).

### Gate 2 — Odzysk $\ge 80\%$ straty `calib_mean` i kontrola precyzji pomiaru

Kandydacka reguła musi odzyskać co najmniej **80%** straty spowodowanej przez `calib_mean`:
- **Próg punktowy:** $\text{rec\_vs\_mean} \ge \mathbf{0{,}80}$.
- **Stage A (ochrona FWER dla $M = 2\,400$ par):** jednostronny sparowany test $t$ dla $\text{recovery\_slack} > 0$ z poprawką Bonferroniego $\alpha_{A,\text{pair}} = \frac{0{,}05}{2\,400} \approx 2{,}0833 \times 10^{-5}$ przy konserwatywnym $df = n_d - 1 = 47 \Rightarrow t_{\text{crit}}(47) \approx 4{,}521$ (gwarantuje kontrolę FWER pod normalnym $H_0$ również dla wariancji skupionej w pojedynczej domenie).
- **Stage V i Holdout (sparowany warstwowy bootstrap):**
  - Poziom ufności na Stage V skorygowany o rozmiar krótkiej listy $K_A$ ze Stage A: $1 - \frac{0{,}05}{\max(1, K_A)}$ (95% dla $K_A = 1$, 97,5% dla $K_A = 2$ itd.); na Holdout zawsze dwustronne 95% (dokładnie 1 zamrożona para).
  - **Zaliczenie (`pass`):** $\text{rec\_vs\_mean} \ge 0{,}80$ ORAZ $\text{CI}_{\text{lo}}(\text{rec\_vs\_mean}) \ge 0{,}80$ ORAZ $\text{CI}_{\text{lo}}(\text{recovery\_slack}) \ge 0{,}0$ ORAZ szerokość przedziału ufności odzysku $\text{CI}_{\text{hi}}(\text{rec\_vs\_mean}) - \text{CI}_{\text{lo}}(\text{rec\_vs\_mean}) \le w_{\text{rec,max}} = \mathbf{0{,}15}$ (15 punktów procentowych).
  - **Odrzucenie (`fail`):** $\text{CI}_{\text{hi}}(\text{rec\_vs\_mean}) < 0{,}80$ oraz $\text{CI}_{\text{hi}}(\text{recovery\_slack}) < 0{,}0$.
  - **Brak precyzji (`insufficient_precision`):** przedział ufności przecina próg $0{,}80$ ($\text{CI}_{\text{lo}} < 0{,}80 \le \text{CI}_{\text{hi}}$) LUB szerokość przedziału przekracza $0{,}15$ LUB w Gate 1 zabrakło precyzji $\Rightarrow$ werdykt **`"nierozstrzygnięte"`** z uzasadnieniem **`"nierozstrzygnięte: brak precyzji pomiaru"`**, **bez otwierania sejfu 432 tekstów**.

### Gate 3 — Pokonanie wszystkich prostszych zamienników

Reguła musi jednocześnie pokonać wszystkie cztery punkty odniesienia:
1. `zero` ($\text{vs\_zero} = Z - R > 0$),
2. `calib_mean` ($\text{vs\_calib\_mean} = M - R > 0$),
3. `foreign_head_rule` ($\text{vs\_foreign} = F - R > 0$),
4. `simpler_subrule` ($\text{vs\_simpler} = S - R > 0$).

- **Na Stage A:** każdy z 4 kontrastów musi przejść jednostronny test $t$ na poziomie Bonferroniego $\alpha_{A,\text{pair}} = \frac{0{,}05}{2\,400}$.
- **Na Stage V i Holdout:** dolny kres przedziału bootstrapowego $\text{CI}_{\text{lo}} > 0{,}0$ dla **wszystkich czterech** kontrastów jednocześnie. Porażka choćby jednego (np. reguła pokonuje `zero` o 95%, ale przegrywa z `calib_mean` albo z prostszą podregułą zagnieżdżoną) skutkuje odrzuceniem kandydata (`fail`).

### Zasada deterministycznego wyboru najwyżej 1 pary na Stage V (`<= 1`)

Jeżeli więcej niż jedna para zaliczy wszystkie bramki (Gate 1, Gate 2, Gate 3) na rozłącznym zbiorze Stage V, wybieramy **ściśle jedną parę** według deterministycznego porządku zapisanego przed pomiarem:
1. Najwyższy dolny kres przedziału ufności `ci_lo(recovery_slack)` na Stage V (malejąco),
2. Rozstrzygnięcie remisu 1: najwyższy `ci_lo(rec_vs_mean)` (malejąco),
3. Rozstrzygnięcie remisu 2: najwyższy `ci_lo(vs_simpler)` (malejąco),
4. Rozstrzygnięcie remisu 3: najniższa krotka leksykograficzna `(layer, head, rule_idx)` (rosnąco).

Pozostałe pary ze Stage V trafiają wyłącznie do listy informacyjnej `runner_up_candidates` i **nigdy nie są testowane na zbiorze końcowym 432 tekstów**.

### Gate 4 — Zamek kryptograficzny SHA-256 i fizyczny sejf 432 tekstów (`SealedHoldoutVault`)

1. **Zamek `ProtocolLock`:** Po wyborze dokładnie 1 zwycięskiej pary na Stage V wybijany jest niezmienny zamek SHA-256 wiążący:
   - kanoniczny JSON konfiguracji (`config_sha256`),
   - skrót audytu Gate 0 (`gate0_digest`),
   - skrót wyników Stage A (`stage_a_digest`),
   - skrót wyników Stage V i wybranej pary (`stage_v_digest`),
   - wybraną parę `selected_pair = (layer, head, rule_family)`,
   - jawny, pre-rejestrowany przed Stage A 64-znakowy skrót zamrożonych parametrów reguły ze Stage C (`rule_params_sha256`, bez wyliczania post-hoc),
   - łączny skrót integralności `lock_sha256`.
2. **Ochrona przed manipulacją (`ProtocolLockError`):** Przed otwarciem sejf weryfikuje (a) wewnętrzną zgodność `lock_sha256` i `config_sha256`, (b) zgodność `lock.config_sha256` z konfiguracją zamrożoną w sejfie **przed rozpoczęciem Stage A**, oraz (c) zgodność `stage_v_digest` i wybranej pary z raportem Stage V. Każda próba podmiany pary lub obniżenia progu po Stage V podnosi `ProtocolLockError` **zanim licznik otwarć zostanie zwiększony** (`opened_count == 0`).
3. **Fizyczna odmowa otwarcia:** Gdy Gate 0 nie przejdzie, gdy `0` par się zakwalifikuje albo gdy brakuje precyzji pomiaru, `SealedHoldoutVault` fizycznie odmawia otwarcia (`holdout_opened == False`, `opened_count == 0`, `verdict == "nierozstrzygnięte"`).
4. **Jednokrotność otwarcia (`HoldoutVaultAlreadyOpenedError`):** Przy pierwszym legalnym otwarciu sejf natychmiast zwiększa `opened_count` z `0` na `1`, trwale się pieczętuje (`sealed_permanently = True`) i udostępnia wyłącznie wektor 432 dokumentów dla tej jednej zamrożonej pary. Każda druga próba otwarcia podnosi `HoldoutVaultAlreadyOpenedError`.

---

## 5. Pre-rejestrowana tabela werdyktów i obowiązkowe ograniczenie uogólnienia

| Stan końcowy | `holdout_opened` | `verdict` | Znaczenie |
|---|---:|---|---|
| Gate 0 niezaliczona | `False` | `nierozstrzygnięte` | Brak powtarzalności bitowej; zatrzymanie przed Stage A/V |
| Brak kwalifikującego się kandydata (`0/2400`) | `False` | `nierozstrzygnięte` | Żadna para nie przeszła Stage A/V (w tym fałszywe zamienniki `zero`) |
| Brak precyzji pomiaru (Gate 1 lub Gate 2 na Stage A/V) | `False` | `nierozstrzygnięte` | Przedział ufności przecina próg lub jest zbyt szeroki (`nierozstrzygnięte: brak precyzji pomiaru`) |
| Otwarty sejf 432 tekstów: wszystkie bramki 1–3 zaliczone | `True` (`opened_count == 1`) | `PASSED_SINGLE_PAIR` | Potwierdzono dokładnie 1 parę; **zakaz uogólniania na inne głowice** |
| Otwarty sejf 432 tekstów: definitywna porażka bramki 1, 2 lub 3 | `True` (`opened_count == 1`) | `REJECTED_ON_HOLDOUT` | Hipoteza obalona na zbiorze końcowym; sejf trwale zamknięty (zakaz powtórki) |
| Otwarty sejf 432 tekstów: brak precyzji pomiaru | `True` (`opened_count == 1`) | `nierozstrzygnięte` | Zbiór końcowy nie rozstrzygnął progu; sejf trwale zamknięty |

### Obowiązkowe ograniczenie zakresu wniosków (`generalization_scope`)

Każdy wynik po otwarciu sejfu 432 tekstów otrzymuje obowiązkowe, nieusuwalne pole:
```text
generalization_scope = "single_pair_only_no_cross_head_generalization"
```
wraz z jawnym zastrzeżeniem: **jedna potwierdzona para `(layer, head, rule_family)` w SmolLM2-360M nie stanowi dowodu ani podstawy do uogólnienia na pozostałe 479 głowic ani na pozostałe rodziny reguł.**

---

## 6. Reżimy syntetycznej weryfikacji oprogramowania (przed kontaktem z prawdziwym modelem)

Zgodnie z zasadą „Program sprawdzamy na sztucznych sieciach ze znaną odpowiedzią, zanim dotknie prawdziwego modelu”, moduł `protokol_2400_par.py` musi zaliczyć 100% testów w 7 reżimach (`test_protokol_2400_par.py`):

1. **`pure_2400_null` (5 niezależnych ziaren):** `0/5` fałszywych wyborów mimo `2 400` par (`holdout_opened == False`, `verdict == "nierozstrzygnięte"`).
2. **`insufficient_precision`:** zaszumiona szkoda `calib_mean` oraz szeroki przedział ufności odzysku przecinający `80%` (zarówno na Stage A, jak i na Stage V) $\Rightarrow$ `holdout_opened == False`, `verdict == "nierozstrzygnięte"`, `verdict_detail == "nierozstrzygnięte: brak precyzji pomiaru"`.
3. **`repeatability_gate_failed`:** rozbieżność $\ge 1$ ULP na Gate 0 zatrzymuje bieg przed Stage A i Stage V (`holdout_opened == False`).
4. **`scale_or_simpler_rule_decoy`:** pułapka 95% odzysku wobec `zero` (przy przegranej z `calib_mean`), pułapka pokonania `zero` i `calib_mean` przy przegranej z `simpler_subrule`, oraz pułapka braku swoistości wobec `foreign_head_rule` $\Rightarrow$ odrzucenie wszystkich pułapek, `holdout_opened == False`.
5. **`one_true_pair_among_2399_nulls`:** wybór dokładnie jednej wszczepionej pary `(layer, head, rule)`, zamek SHA-256, jednokrotne otwarcie syntetycznego sejfu 432 tekstów (`opened_count == 1`), `PASSED_SINGLE_PAIR`, `generalization_scope == "single_pair_only_no_cross_head_generalization"`, oraz `HoldoutVaultAlreadyOpenedError` przy drugiej próbie otwarcia.
6. **`two_competing_true_pairs`:** ścisły wybór `<= 1` pary (deterministyczny zwycięzca Stage V wg `ci_lo(recovery_slack)` i leksykograficznego remisu).
7. **`lock_tampering`:** modyfikacja wybranej pary lub progów po Stage V podnosi `ProtocolLockError` przed otwarciem sejfu (`opened_count == 0`).
