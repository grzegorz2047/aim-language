# Dodatek przedkodowy do Planu 2 (Zagadka 6 + pytanie o L16.H0)

Data: 2.01.2027  
Zakres: doprecyzowania metodologiczne, statystyczne i rachunkowe przed napisaniem `zagadka6.py`, `losowa_siec6.py` i `testy6.py` (zgodnie z przedkodowym przeglądem metodologicznym).

> **Zasada nienaruszalności Planu 2:** Niniejszy dodatek **nie zmienia żadnych progów ani brzmienia wniosków** zapisanych w `research/badania/zagadka-6/PLAN.md` (Plan 2, rewizja `cf10abe`). Wszystkie poniższe uściślenia dotyczą wyłącznie: (a) wspólnego sparowanego bootstrapu, (b) jawnej odmowy dzielenia przy niedodatnim mianowniku, (c) niezmienników kontroli rachunku (w tym anty-podmiany), (d) oddzielonej diagnostyki drugorzędnej `#7` (zatrzymanie samej uwagi `L16.H0`) oraz dodatkowych pomiarów w sekcji *Opis obok, bez werdyktu*.

---

## 1. Zamrożone reguły i zdania Planu 2 (bez zmian)

Poniższe reguły pochodzą wprost z `research/badania/zagadka-6/PLAN.md` (Plan 2) i obowiązują bez żadnych modyfikacji (uwaga audytowa: Plan 2 używa progów `0,5` i `0,15` / `±0,15`, nie skróconych progów `25%` czy `10%` z nieformalnych streszczeń):

1. **Miara i szkoda:**
   - 64 nowe ciągi (`token 0`, 32 losowe słowa, powtórka 32 słów), ziarno docelowe `31013` (**nietknięte** do czasu osobnej zgody na bieg prawdziwego modelu).
   - Miara: `log odds` właściwego słowa dla słów 2–32 powtórki.
   - **Szkoda** warunku `c`: spadek względem biegu bez dopisku: $\text{szkoda}_i(c) = \text{lead}_i(\text{bez dopisku}) - \text{lead}_i(c)$.
   - Dla każdej zmiany $c \in \{\text{dopisek}, \text{para}, \text{para razy } 1{,}5, 8 \times \text{inne neurony}, 8 \times \text{kierunki losowe}\}$ w trzech biegach (`swobodny`, `uwaga zatrzymana`, `sama uwaga`), zawsze względem **jej własnej** szkody swobodnej:
     - **Ile szkody znika** przy zatrzymanej uwadze warstw 3–9:
       $$R(c) = \frac{\overline{\text{szkoda}}(\text{swobodny}) - \overline{\text{szkoda}}(\text{zatrzymana})}{\overline{\text{szkoda}}(\text{swobodny})}$$
     - **Ile szkody powstaje** od samej uwagi warstw 3–9:
       $$A(c) = \frac{\overline{\text{szkoda}}(\text{sama uwaga})}{\overline{\text{szkoda}}(\text{swobodny})}$$
   - Dla obu rodzajów kontroli (`other neurons`, `random direction`) najpierw uśredniamy szkodę po 8 kierunkach (osobno dla każdego tekstu), a dopiero z tej średniej liczymy udział.

2. **Klasyfikacja odpowiedzi (95% przedział z bootstrapu całych tekstów `[lo, hi]`):**
   - **co najmniej połowa:** `lo >= 0.5`
   - **od 15% do połowy:** `lo >= 0.15` i `hi <= 0.5`
   - **najwyżej 15%:** `hi <= 0.15` (gdy cały przedział leży poniżej `−0.15`, tj. `hi < -0.15`, dopisujemy „a nawet w drugą stronę”; kategoria w tabeli pozostaje „najwyżej 15%”)
   - **nierozstrzygnięte:** w pozostałych przypadkach oraz przy odmowie dzielenia (sekcja 3).

3. **Warunek wstępny:**
   - W biegu swobodnym: `dopisek` szkodzi co najmniej o `1.0`, a `para`, `para razy 1,5` i obie średnie kontroli co najmniej o `0.5`, zawsze z przedziałem 95% powyżej zera (`lo > 0`).
   - Bez spełnienia warunku wstępnego nie ma zdania korzystającego z danej zmiany.

4. **Zdanie 1 (znaczniki — dokładnie 4 zdania z tabeli 1 Planu 2 + wiersz rezerwowy):**
   - `(co najmniej połowa, co najmniej połowa)` → `zmiana patrzenia w warstwach 3–9 jest potrzebna do co najmniej połowy szkody i sama daje co najmniej połowę`
   - `(co najmniej połowa, najwyżej 15%)` → `zmiana patrzenia jest potrzebna, ale szkodzi dopiero razem z tym, co zapisały znaczniki`
   - `(najwyżej 15%, co najmniej połowa)` → `zmiana patrzenia wystarcza, ale znaczniki szkodzą też bez niej`
   - `(najwyżej 15%, najwyżej 15%)` → `gdy reszta sieci działa swobodnie, zmiana patrzenia w warstwach 3–9 ani nie jest potrzebna, ani sama nie szkodzi bardziej niż w 15%`
   - `(pozostałe)` → obie odpowiedzi podane wprost, bez dalszego wniosku.
   - Liczone osobno dla `pary`, obok dla `pary razy 1,5` (przy różnicy odpowiedzi program mówi o tym wprost) oraz osobno dla `dopisku`.

5. **Zdanie 2 (znaczniki a inne zmiany):**
   - Cztery różnice udziału zdjętej szkody: `R(para) - R(inne neurony)`, `R(para) - R(losowe)`, `R(para×1,5) - R(inne neurony)`, `R(para×1,5) - R(losowe)`.
   - **bardziej przy znacznikach:** `lo >= 0.15` we wszystkich 4 porównaniach.
   - **podobnie:** `lo >= -0.15` i `hi <= 0.15` we wszystkich 4 porównaniach.
   - **bardziej przy innych zmianach:** `hi <= -0.15` we wszystkich 4 porównaniach.
   - inaczej **nierozstrzygnięte**.
   - **Różne drogi** stwierdzamy wyłącznie wtedy, gdy wyszło „bardziej przy znacznikach”, `para` ma zatrzymaną uwagę `co najmniej połowa`, a kontrole obu rodzajów mają zarówno zatrzymaną uwagę `najwyżej 15%`, jak i samą uwagę `najwyżej 15%`.
   - Obok zawsze stoi liczba pojedynczych kierunków (z 16), dla których średnia z tekstów daje `R >= 0.5` (bez wpływu na werdykt).

6. **Osobne pytanie z Planu 2: `L16.H0` (marża poprzedniego słowa):**
   - Warunek wstępny: średni spadek marży `L16.H0` przy `parze` `>= 0.3` z przedziałem 95% powyżej zera (`lo > 0`).
   - Dla obu rodzajów kontroli: iloraz średniego spadku z 8 kierunków przez spadek przy `parze`.
   - **potwierdzone:** `hi <= 0.5` w obu rodzajach kontroli.
   - **niepotwierdzone:** `lo >= 0.5` choć w jednym rodzaju kontroli.
   - inaczej **nierozstrzygnięte**.
   - Obok zawsze stoi liczba z 16 pojedynczych kierunków ze spadkiem `> 0.5` spadku przy parze. Nie wchodzi do Zdań 1 i 2.

---

## 2. Wspólny sparowany bootstrap po dokumentach (`Shared Paired Document Bootstrap`)

1. **Jedno losowanie indeksów dla całego pomiaru:**
   - Liczba losowań: `bootstrap_draws = 10000`.
   - Generator: jawny `PCG64` (`numpy.random.Generator(numpy.random.PCG64(bootstrap_seed))`).
   - Ziarno bootstrapu: `bootstrap_seed = 60601` (jawnie różne od ziarna próbki `31013`).
   - Kwantyle: `[2.5, 97.5]`, metoda interpolacji: `"linear"` (`np.percentile(..., [2.5, 97.5], method="linear")`).
   - Tablica indeksów dokumentów `ix` o kształcie `(10000, N)` jest losowana **dokładnie raz** i używana jednocześnie do oceny:
     - wszystkich średnich szkód (warunków wstępnych),
     - wszystkich udziałów `R(c)` i `A(c)`,
     - wszystkich 4 sparowanych różnic udziałów w Zdaniu 2 (gdzie w losowaniu `b` odejmujemy `R_b(para) - R_b(kontrola)` na tej samej próbce dokumentów `ix[b]`),
     - osobnego pytania `L16.H0` z Planu 2,
     - wszystkich pozycji *Opisu obok*: pojedynczych warstw `L3..L9`, wycinków częściowych (`L3..L5`, `L6..L9`), warstw `L10..L15` i `L3..L29`, 8 losowych 63-głowicowych grup kontrolnych z `L3..L29 \ {L16.H0, L13.H2}`, oraz drugorzędnej diagnostyki `#7` (zatrzymanie samej uwagi `L16.H0`).

2. **Rejestrowanie metadanych i tablic na dokument w JSON:**
   - Plik wynikowy zapisuje obiekt `bootstrap`:
     ```json
     {
       "bootstrap_draws": 10000,
       "quantiles": [2.5, 97.5],
       "quantile_method": "linear",
       "generator": "PCG64",
       "bootstrap_seed": 60601,
       "eps_denom": 1e-12,
       "texts": 64
     }
     ```
   - Plik wynikowy oraz surowy plik `raw-*.json` zachowują pełną precyzję `float64` (zero zaokrąglania przed oceną `judge()` ani w tablicach `per_document`; zaokrąglanie występuje wyłącznie w formatowaniu prezentacyjnym funkcji `report()`).
   - Plik `raw-*.json` zapisuje pełne metadane `meta` (w tym listy wylosowanych głowic `random_head_groups`, `model_heads`, `model_layers`, `expected_texts`) oraz jawną flagę `finalized`, ustawianą na `true` **dopiero po zakończeniu ostatniego bloku i ostatniej kontroli skończoności** (`values that are not finite`). Funkcja `again()` nie ucina tablic (`v[:n]`) i wymaga `finalized === true`, zgodności `texts_done === len(words) === cfg['texts']` (dla `SMOL`: `64`), dokładnego kształtu każdej miary (`lead`, `hit`, wszystkie `* margin`, `by word`, itd.) równego `N`, pełnego zbioru 23 obowiązkowych kontroli w `checks` (z odrzucaniem wartości ujemnych `< 0`) oraz dokładnego składu i kolejności `meta['random_head_groups']` zgodnych z deterministycznym odtworzeniem z `HEAD_GROUP_SEED`.
   - Sekcja `per_document` zapisuje sparowane tablice `float64` długości `N` dla **wszystkich** ocenianych i bootstrapowanych wielkości (`zero_lead`, 5 grup `changes`, wszystkie 16 pojedynczych kierunków `each_direction`, `l16h0_drop`, `secondary_l16h0`, `single_layers`, `partial_slices`, `later_layers`, `all_after`, `random_head_groups`), dzięki czemu każdy werdykt i przedział można bitowo odtworzyć z jednego pliku JSON.
   - Zapis JSON odbywa się wyłącznie z `allow_nan=False` (żadne `NaN`, `Infinity`, `-Infinity` nie mogą trafić do pliku).

---

## 3. Jawna odmowa dzielenia przy niedodatnim mianowniku

- Próg dodatniości mianownika: `EPS_DENOM = 1e-12`.
- Dla każdego ilorazu $\bar{u} / \bar{d}$ liczonego na pełnej próbie i na `B = 10000` losowaniach bootstrapowych `d_b = d[ix].mean(axis=1)`:
  - Jeśli pełna próba ma $\bar{d} \le 10^{-12}$ **lub** w choć jednym losowaniu bootstrapowym $d_b \le 10^{-12}$ (`bad_draws > 0`):
    1. Program **nie wykonuje dzielenia** (ani dla estymaty punktowej, ani dla żadnego losowania).
    2. Program **nie odrzuca po cichu** złych losowań bootstrapowych.
    3. Wynik ilorazu ma postać: `share = null`, `range = null`, `refused = true`, `refusal_reason = "..."`, `den_mean`, `den_boot_min`, `bad_draws`.
    4. Klasyfikacja takiego ilorazu (oraz każdej różnicy korzystającej z niego) to zawsze `"nierozstrzygnięte"`.
  - **Ta sama bramka dla wszystkich 16 pojedynczych kierunków kontroli** (zarówno dla licznika kierunków z `R >= 0.5` obok Zdania 2, jak i dla licznika kierunków ze spadkiem `> 0.5` przy `Osobne pytanie: L16.H0`): każdy z 16 kierunków przechodzi pełną bramkę `boot_ratio` (średnia pełnej próby i każde z `10 000` losowań `> 1e-12`). Kierunki odmówione są raportowane oddzielnie (`resolved_count` oraz `refused_count`) i **nigdy** nie są wliczane jako brak trafienia.
- Dzięki temu iloraz z mianownikiem przecinającym zero nigdy nie generuje `NaN`/`Inf`, sztucznie zawężonych przedziałów ani ukrytych wyjątków.

---

## 4. Niezmienniki kontroli rachunku i wykrywanie podmian (Anti-Swap)

Wszystkie kontrole rachunku z Planu 2 zostają doprecyzowane tak, aby wykluczyć porównywanie tablicy z jej własną kopią i wymusić wykrycie podmiany tekstu lub warunku:

1. **Dokładna odtwarzalność (exact replay = `0.0`):**
   - Bieg `bez dopisku` z zatrzymaną własną uwagą warstw czytających daje dokładnie `0.0` różnicy stanu końcowego i `log odds` względem biegu `bez dopisku` bez zatrzymania.
   - Bieg swobodny z `parą` oraz bieg swobodny z kontrolą (`other neurons 0`) po podstawieniu ich własnej uwagi również dają `0.0` różnicy.
2. **Niezależne przeliczenie uwagi (anti-swap — 100% pokrycia warunków):**
   - Zamiast porównywać tablicę uwagi z jej własną kopią w pamięci, kontrola rachunku przelicza uwagę wzorcową **niezależnie po raz drugi** bezpośrednio od embeddingu `m.emb[rows]`:
     - dla `bez dopisku` przez wszystkie warstwy po zmianie (`0..layers-1`), sprawdzając źródło uwagi we wszystkich biegach `held` (wszystkie 19 warunków głównych, pojedyncze warstwy `L3..L9`, wycinki częściowe, `later`, `all_after`, `#7` `held L16.H0` oraz wszystkie losowe grupy głowic),
     - dla **wszystkich 19/19** warunków w `all_change_names()` (a dla `pary` również do warstwy `L16.H0`), sprawdzając źródło uwagi we wszystkich 19 biegach `att_only` oraz w biegu `#7` `att_only L16.H0`.
   - Każde podstawienie `a_used` w biegu `held` musi być zgodne z niezależnie przeliczoną uwagą `bez dopisku` (wykrywa podmianę indeksu tekstu `roll` oraz podmianę warunku).
   - Każde podstawienie `a_used` w biegu `att_only` musi być zgodne z niezależnie przeliczoną uwagą biegu swobodnego **tego samego warunku i tych samych tekstów** (wykrywa nawet wzajemną podmianę dwóch różnych niezerowych kontroli), a w 19 biegach głównych musi się dodatkowo różnić od uwagi `bez dopisku` (`max |a_att_only - a_zero| > 1e-7`).
3. **Semantyka zatrzymania wyłącznie wag uwagi `a` (GQA + swobodne `V`):**
   - Podstawienie odbywa się na wagach po softmaxie `a[:, h, :, :]` **przed** mnożeniem `a @ V`, przy czym `V` jest każdorazowo wyliczane na żywo z bieżącego stanu rezydualnego `x` z poprawnym mapowaniem GQA (`head -> head * groups // heads`).
   - Kilka biegów `held` i `att_only` (`para`, `dopisek`, `other neurons 0`) jest krzyżowo weryfikowanych starszą funkcją z pierwszej próby (`zagadka.Net.run(hold=...)`).
   - W testach syntetycznych (`testy6.py`) bieg wsadowy z zatrzymywaniem uwagi jest dodatkowo sprawdzany względem niezależnego jednosekwencyjnego przelotu w FP64 (`Oracle`, zgodność `< 1e-5` / zgodność FP32).
4. **Pozostałe niezmienniki:**
   - W warstwach bez zatrzymania uwaga jest liczona na nowo (`a_used == a_fresh`).
   - Wiersze macierzy uwagi sumują się do `1` (`max |sum - 1| <= 1e-4`) i nie patrzą w przód (wszystkie wagi powyżej przekątnej równe dokładnie `0`).
   - Stan za warstwą zmiany (`layer + 1`) zmienia się dokładnie o zamówioną zmianę w biegach ze zmianą, a w biegach `sama uwaga` pozostaje dokładnie taki jak w `bez dopisku` (`0.0`).
   - Zachowane są wszystkie kontrole z piątej próby: addytywność dwóch neuronów i reszty MLP, stałość pierwszego miejsca między tekstami, długość kontroli, zgodność `own pass` z `Batch`, zgodność `whole + note` z biegiem `clean`, brak wartości niefinitycznych.
   - **Niezależna weryfikacja planu `(warstwa, głowica)` (`held head set differs from plan`):** `run_att(..., applied_holds=...)` loguje każdą faktycznie podstawioną parę `(l, h)` bezpośrednio w miejscu przypisania `a_used[:, h] = pat` / `a_used[:] = spec` (bez ufania kluczom `hold_att` w `see()`). Każdy bieg `put()` weryfikuje brak duplikatów oraz dokładną równość faktycznie podstawionych par z jawnym planem `expected_hold_plan` (wykrywa pustą maskę `{}`, brak warstwy, podmianę `H1` za `H0` oraz pominięte podstawienie w `run_att`), sprawdza świeżość uwagi wszystkich pozostałych par `(l, h) ∉ expected_hold_plan`, a porównanie krzyżowe z `Net.run(hold=...)` buduje mapę trzymań bezpośrednio z `expected_hold_plan` i niezależnie przeliczonych wag uwagi.
   - **Pełny obowiązkowy zestaw 23 kontroli (`REQUIRED_CHECKS`):** `broken(chk)` wymaga obecności każdej z 23 obowiązkowych kontroli oraz wartości nieujemnej w limicie `0.0 <= v <= LIMITS[k]` (`broken({})` zwraca wszystkie 23 braki — nigdy `[]`, a wartości ujemne `< 0` są odrzucane).
   - Każdy błąd lub brak kontroli (`broken(chk)` niepuste) **twardo oddziela wynik nieważny**: funkcja `evaluate_run()` (używana w `main()` i `again()`) oraz `report()` ustawiają `valid = false`, `checks_ok = false`, `verdicts_emitted = false`, `result = null` i **nie wystawiają ani nie zapisują żadnych werdyktów**.

---

## 5. Diagnostyka drugorzędna `#7` (B.7): zatrzymanie samej uwagi `L16.H0`

Niezależnie od **Osobnego pytania: L16.H0** z Planu 2 (które bada spadek marży `L16.H0` w biegach swobodnych), dodajemy czysto oddzieloną diagnostykę drugorzędną w sekcji `secondary_l16h0_attention` (*Opis obok*, bez wpływu na Zdanie 1, Zdanie 2 ani Osobne pytanie `L16.H0` z Planu 2):

- Dwa dodatkowe biegi na `parze`, zatrzymujące wyłącznie wagi uwagi po softmaxie **jednej głowicy** `L16.H0` (w sieciach syntetycznych jej odpowiednika z `cfg["watch"]["previous"][0]`, np. `L6.H0`), podczas gdy `V` tej głowicy oraz wszystkie pozostałe głowice i MLP działają swobodnie:
  1. `pair | l16h0 held`: wpisana `para`, uwaga `L16.H0` jak w `bez dopisku`.
  2. `pair | l16h0 att_only`: bez zmiany (`bez dopisku`), uwaga `L16.H0` jak w biegu swobodnym z `parą`.
- Udziały `removed` i `att_only` względem swobodnej szkody `pary` są oceniane na **tym samym wspólnym bootstrapie `ix`**, z tą samą regułą odmowy dla niedodatniego mianownika i flagą diagnostyczną `over_half = (removed.category == "co najmniej połowa")` (`lo >= 0.5`).
- W mechanizmie syntetycznym `#7` (`przez_uwage_L16_H0`) główny werdykt Planu 2 dla warstw `L3..L9` wskazuje brak działania przez uwagę `L3..L9`, podczas gdy diagnostyka drugorzędna `#7` wyraźnie sygnalizuje `L16.H0 > 50%` (a Osobne pytanie `L16.H0` z Planu 2 potwierdza selektywny spadek marży `L16.H0`).

---

## 6. Dodatkowe pomiary w sekcji *Opis obok, bez werdyktu*

Obok pozycji już zapisanych w Planie 2 (pojedyncze warstwy `L3..L9`, warstwy `L10..L15`, warstwy `L3..L29`, każdy z 16 kierunków osobno, marże 4 głowic kopiujących, przesunięcia uwagi na pierwsze miejsce i oznaczone słowa), dodatek rejestruje na tym samym wspólnym bootstrapie `ix` (wyłącznie opisowo, bez modyfikowania werdyktów Planu 2):

1. **Wycinki częściowe warstw czytających na `parze`:**
   - W SmolLM2-135M: `L3..L5` oraz `L6..L9` (+2 biegi).
   - Raportowane: udział zdjętej szkody z 95% przedziałem na wspólnym `ix`.
2. **8 losowych 63-głowicowych grup kontrolnych z `L3..L29 \ {L16.H0, L13.H2}`:**
   - Losowane bez zwracania z puli wszystkich głowic warstw `3..29` z wyłączeniem `L16.H0` i `L13.H2` (w SmolLM2: 241 głowic, grupy po 63 głowice), osobnym generatorem `PCG64(HEAD_GROUP_SEED)` z ziarnem `HEAD_GROUP_SEED = 60602` (≠ `31013` i ≠ `60601`).
   - Dla każdej grupy `g = 0..7`: bieg na `parze` z zatrzymaniem uwagi tylko tych 63 głowic przy swobodnym `V`, oceniany na wspólnym `ix` (udział zdjętej szkody oraz sparowana nadwyżka `R(L3..L9) - R(grupa_g)` i nadwyżka względem średniej 8 grup).
   - Konfigurowalne przez `cfg["random_head_groups"]` (8 w pełnej konfiguracji SmolLM2 i `losowa_siec6.py`).

---

## 7. Izolacja ziarna `31013` i zakaz uruchomienia prawdziwego modelu

- Ziarno `REAL_SMOL_SEED = 31013` jest przechowywane wyłącznie jako nieużywana stała dla przyszłego, osobno zatwierdzonego biegu na SmolLM2-135M (za jawną flagą CLI `--run-real-smollm2-approved`, połączoną ze sprawdzeniem braku istniejących plików wyników).
- Żaden test syntetyczny (`testy6.py`), tryb próbny (`trial`) ani test na małej sieci losowej (`losowa_siec6.py`) nie może przekazać ani zużyć ziarna `31013`; funkcja `measure()` posiada twardą blokadę odrzucającą `control_seed == 31013` bez jawnego parametru `allow_real_seed=True`.
