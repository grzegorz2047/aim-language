# Zagadka 6 + pytanie o `L16.H0` — pakiet przed uruchomieniem modelu

Katalog zawiera kompletny, przedrejestrowany zestaw dokumentacji metodologicznej, implementacji pomiarowo-oceniającej oraz testów syntetycznych dla **Zagadki 6** (*czy znaczniki neuronów `L2.MLP` psują kopiowanie poprzez zmianę wag uwagi w warstwach `L3..L9`*) oraz osobnego pytania o selektywność spadku marży głowicy kopiowania `L16.H0`.

> **Zasada nienaruszalności Planu 2:** Wszystkie progi decyzyjne, warunki wstępne oraz dokładne brzmienie 4 zdań wniosku z `PLAN.md` (Plan 2, rewizja `cf10abe`) pozostają niezmienione. Plik `DODATEK_PLAN2.md` doprecyzowuje wyłącznie wspólny sparowany bootstrap, odmowę dzielenia przy niedodatnim mianowniku, kontrole anty-podmiany, oddzieloną diagnostykę drugorzędną `#7` oraz dodatkowe pozycje opisowe bez wpływu na werdykt.

> **Blokada ziarna `31013`:** Ziarno docelowe `REAL_SMOL_SEED = 31013` jest zamrożoną, nieużywaną stałą zarezerwowaną wyłącznie dla przyszłego, osobno zatwierdzonego jednokrotnego biegu na SmolLM2-135M (za jawną flagą CLI `--run-real-smollm2-approved`). Żaden test syntetyczny ani test na losowej sieci nie może zużyć ziarna `31013`.

---

## Zawartość katalogu `research/badania/zagadka-6/`

| Plik | Rola |
|---|---|
| `PLAN.md` *(w gałęzi repozytorium `cf10abe`)* | Zamrożony Plan 2: pytania, progi, tabela 4 zdań, Zdanie 2, Osobne pytanie `L16.H0`, lista kontroli rachunku. |
| `DODATEK_PLAN2.md` | Dodatek przedkodowy: wspólny sparowany bootstrap (`PCG64`, `B=10000`, `seed=60601`), jawna odmowa przy mianowniku `<= 1e-12`, niezmienniki kontroli rachunku (23 kontrole `REQUIRED_CHECKS`, anty-podmiana, weryfikacja planu `(warstwa, głowica)`), diagnostyka drugorzędna `#7` (`L16.H0` attention-only, swobodne `V`), wycinki częściowe `L3..L5`/`L6..L9` oraz 8 losowych grup 63 głowic. |
| `zagadka6.py` | Program pomiarowy i oceniający (`run_att`, `recompute_attention`, `measure`, `boot_ratio`, `boot_ratio_diff`, `classify_share`, `sentence1_from_answers`, `judge_sentence2`, `judge_l16h0_question`, `judge`, `evaluate_run`, `again`, `report`). |
| `losowa_siec6.py` | Weryfikacja pełnego profilu `SMOL` (30 warstw × 9 głowic, 3 grupy KV, `neurons=450`) na małej sieci losowej: wszystkie 23 kontrole rachunku, niezmienność tablic `clean`, zgodność `0.0` z `Net.run(hold)`, grupy `8 × 63` z `L3..L29 \ {L16.H0, L13.H2}`, pełnoprecyzyjny JSON `allow_nan=False`. |
| `testy6.py` | Bateria 21 testów jednostkowych i syntetycznych: 6 mechanizmów Planu 2 + mechanizm `#7` (`L16.H0`), Oracle jednosekwencyjny FP64, 12 wstrzyknięć błędów anty-podmiany i planu głowic, odmowa przy niedodatnim mianowniku, 16 kierunków z per-draw gate, roundtrip `float64` tuż przy progach, blokada ziarna `31013` oraz granice werdyktów Planu 2. |
| `README.md` | Niniejsza instrukcja struktury, bramek decyzyjnych i uruchamiania testów bez dostępu do modelu produkcyjnego. |

---

## Zamrożone bramki decyzyjne (przed uruchomieniem prawdziwego modelu)

### 1. Hipoteza główna `H_attn_L3_L9` (warstwy czytające `L3..L9`, wagi po softmaxie przy swobodnym `V`)
- **Wspólny sparowany bootstrap:** `B = 10000`, `PCG64`, `bootstrap_seed = 60601` (`!= 31013`), kwantyle `[2.5, 97.5]`, `method = "linear"`, jedna tablica indeksów `ix` dla wszystkich estymatorów i różnic.
- **Warunek wstępny:** w biegu swobodnym `with the note` ma średnią szkodę `>= 1.0`, a `pair`, `pair times 1.5`, `other neurons` i `random direction` `>= 0.5`, zawsze z dolnym końcem 95% CI `> 0`.
- **Klasyfikacja udziału (`R` i `A`):**
  - `co najmniej połowa`: `lo >= 0.5`
  - `od 15% do połowy`: `lo >= 0.15` i `hi <= 0.5`
  - `najwyżej 15%`: `hi <= 0.15` (dla `hi < -0.15` dopisek `, a nawet w drugą stronę`, bez zmiany kategorii)
  - `nierozstrzygnięte`: w pozostałych przypadkach (przecięcie progu, brak skończoności lub odmowa mianownika).
- **Zdanie 1 (znaczniki):** dokładnie 4 zdania z tabeli 1 `PLAN.md` dla par `(co najmniej połowa / najwyżej 15%)` oraz wiersz rezerwowy wypisujący obie odpowiedzi wprost bez dalszego wniosku; oceniane osobno dla `pair`, `pair times 1.5` (z jawną flagą rozbieżności) oraz `with the note`.
- **Zdanie 2 (znaczniki a inne zmiany):** 4 sparowane różnice `R(para) - R(kontrola)` i `R(para×1,5) - R(kontrola)`:
  - `bardziej przy znacznikach`: `lo >= 0.15` we wszystkich 4 porównaniach
  - `podobnie`: `lo >= -0.15` i `hi <= 0.15` we wszystkich 4 porównaniach
  - `bardziej przy innych zmianach`: `hi <= -0.15` we wszystkich 4 porównaniach
  - inaczej `nierozstrzygnięte`.
  - **Różne drogi:** wyłącznie gdy wyszło `bardziej przy znacznikach`, `pair` ma `removed == co najmniej połowa`, a obie grupy kontroli mają `removed == najwyżej 15%` ORAZ `att_only == najwyżej 15%`.

### 2. Osobne pytanie `H_L16H0` (marża głowicy `L16.H0`, poza Zdaniami 1 i 2)
- **Warunek wstępny:** średni spadek marży `L16.H0` przy `pair` `>= 0.3` z 95% CI powyżej zera (`lo > 0`).
- **Werdykt (iloraz średniego spadku 8 kontroli przez spadek przy `pair`):**
  - `potwierdzone`: `hi <= 0.5` w obu rodzajach kontroli
  - `niepotwierdzone`: `lo >= 0.5` w co najmniej jednym rodzaju kontroli
  - `nierozstrzygnięte`: w pozostałych przypadkach lub przy odmowie dzielenia.
- **Diagnostyka drugorzędna `#7` (`secondary_l16h0_attention`):** zatrzymanie samych wag uwagi `L16.H0` przy swobodnym `V`, raportowane wyłącznie w *Opisie obok* bez wpływu na werdykty Planu 2.

### 3. Reguły `"nierozstrzygnięte"` i twarda bramka ważności biegu
- **Odmowa dzielenia (`EPS_DENOM = 1e-12`):** jeśli średnia mianownika `<= 1e-12` LUB choć jedno z `10 000` losowań bootstrapowych ma średnią mianownika `<= 1e-12`, program odmawia dzielenia (`share=None`, `range=None`, `refused=True`, klasyfikacja `nierozstrzygnięte`) i propaguje odmowę na różnice sparowane oraz na ocenę 16 pojedynczych kierunków (odmowy zliczane osobno, nigdy jako brak trafienia).
- **23 obowiązkowe kontrole (`REQUIRED_CHECKS`):** jakakolwiek brakująca, ujemna, niefinityczna lub przekroczona kontrola w `broken(chk)` powoduje twarde oddzielenie biegu nieważnego (`valid=False`, `checks_ok=False`, `verdicts_emitted=False`, `result=None` — zero wystawionych werdyktów).
- **Kontrola pliku surowego (`again()`):** wymaga `finalized === true`, zgodności `texts_done == len(words) == cfg["texts"]`, dokładnych kształtów tablic bez ucinania, pełnej precyzji `float64` (`allow_nan=False`) oraz deterministycznego składu `random_head_groups` z `HEAD_GROUP_SEED = 60602`.

---

## Zależności i uruchamianie testów offline (bez pobierania modelu)

Wymagania: Python 3 + NumPy oraz moduły z repozytorium:
- `research/debugger` (`netdbg`, rewizja `6f23b2c`)
- `research/badania/zagadka-5/skrypty` (`zagadka.py`, `losowa_siec.py`, `testy2.py`)

Wszystkie uruchomienia wykonuj z flagami `-I -B` (lub `PYTHONDONTWRITEBYTECODE=1`) tak, aby nie tworzyć katalogów `__pycache__` ani plików `.pyc`.

Przykładowe uruchomienie z katalogu głównego repozytorium (po podpięciu ścieżek do `research/debugger` oraz `research/badania/zagadka-5/skrypty`):

```bash
PYTHONDONTWRITEBYTECODE=1 python -I -B -c "
import runpy, sys
sys.path[:0] = ['research/badania/zagadka-6', 'research/debugger', 'research/badania/zagadka-5/skrypty']
runpy.run_path('research/badania/zagadka-6/losowa_siec6.py', run_name='__main__')
"

PYTHONDONTWRITEBYTECODE=1 python -I -B -c "
import sys, unittest
sys.path[:0] = ['research/badania/zagadka-6', 'research/debugger', 'research/badania/zagadka-5/skrypty']
import testy6
unittest.main(module=testy6, argv=['testy6.py', '-v'])
"
```

### Interfejs CLI `zagadka6.py`
- `zagadka6.py trial` — próbny bieg na syntetycznej sieci 8-warstwowej (`TRIAL_CONTROL_SEED = 61001`, nie używa ziarna `31013`).
- `zagadka6.py judge RAW.json [--profile smol]` — ponowna deterministyczna ocena sfinalizowanego zapisu surowego z pełną walidacją kształtu i profilu.
- `zagadka6.py --run-real-smollm2-approved` — **wyłącznie po osobnej zgodzie** na jednorazowy bieg docelowy na SmolLM2-135M (ziarno `31013`, 64 ciągi); uruchamiać wyłącznie raz, przy braku istniejących plików wynikowych.
