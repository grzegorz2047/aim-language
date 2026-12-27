# AIM 4.9 • Ile daje sieć proponująca przydziały?

[Pomiar](../examples/planning/benchmark.py) sprawdza poprawność planów i czas całego wywołania. Porównuje [graf ONNX z wykonawcą SafeTensors](planista-graf.md) i z niezależnym [algorytmem bitowym](../examples/roadmap/balance.py). Wyniki dla sieci uczonej porównuj zarówno z LPT po jednej poprawce, jak i z ośmioma losowymi zestawami wag. Drugi punkt odniesienia pozwala sprawdzić, ile zysku daje sama liczba prób.

## Wynik dla dołączonych wag

[Pełny raport JSON](../examples/planning/results.json) dotyczy [ośmiu wierszy dobranych na treningu](uczenie-planu.md) i ziarna testowego 501. We wszystkich siedmiu wariantach, dwóch reprezentacjach i 10 768 rekordach sprawdzono łącznie 150 752 wyniki. Nie wykryto błędnych rozstrzygnięć ani różnic masek między ONNX i SafeTensors dla tych samych wag.

| Sposób wyboru porządku | Optimum potwierdzone bez tabeli | Pozostało do obliczenia lub odmowy |
|---|---:|---:|
| Samo LPT | 1797 / 10 000 (17,97%) | 8203 |
| LPT i jedna poprawka | 6645 / 10 000 (66,45%) | 3355 |
| Dodatkowo 8 losowych propozycji | 9963 / 10 000 (99,63%) | 37 |
| Dodatkowo 8 wyuczonych propozycji | 9983 / 10 000 (99,83%) | 17 |

Udział potwierdzeń z wyuczonymi wagami przekroczył cel 85%. Poprawa względem LPT po jednym ruchu wyniosła 33,38 punktu procentowego przy celu 10 punktów. Największą różnicę dała możliwość sprawdzenia dodatkowych przydziałów. W porównaniu z ośmioma losowymi propozycjami dobór wag dał o 20 potwierdzeń więcej w tej konkretnej próbie, czyli 0,20 punktu procentowego. Przy braku potwierdzenia tryb `fast` zwrócił `UNKNOWN`, a tryb `exact` uruchomił obliczenie tabeli i wyznaczył optimum. Dla każdej z 10 000 kolejek głównej próby to optimum osiągało dolne ograniczenie.

[Dodatkowe kontrole](kontrola-nauki.md) obejmują 20 zestawów losowych, podstawienie kontrolne i metodę Karmarkara–Karpa na trzech rozkładach.

### Trudniejsze dane

Każda grupa dodatkowa zawiera 128 wejść. Poniżej wyniki dla wyuczonych wag. Rozstrzygnięcie szybkiej ścieżki obejmuje także dowód niewykonalności terminu.

| Grupa | `fast` OPTIMAL | `fast` INFEASIBLE | `fast` UNKNOWN | `exact` OPTIMAL | `exact` INFEASIBLE |
|---|---:|---:|---:|---:|---:|
| Krótkie kolejki | 69 | 0 | 59 | 128 | 0 |
| Powtarzające się czasy | 119 | 0 | 9 | 128 | 0 |
| Jedna dominująca praca | 128 | 0 | 0 | 128 | 0 |
| Optimum ponad granicą | 0 | 0 | 128 | 64 | 64 |
| Terminy wokół optimum | 59 | 33 | 36 | 85 | 43 |

W obu trybach dla wszystkich 128 uszkodzonych rekordów otrzymano status błędu. Wynik głównej próby nie opisuje wszystkich rozkładów wejścia. Przykładowo przy krótkich kolejkach tylko 69 ze 128 rozstrzygnięto bez tabeli.

### Czas i rozmiar

Lokalna seria na Windows 11, Pythonie 3.14.6, NumPy 2.5.5 i ONNX Runtime 1.32.0. Czasy w mikrosekundach na jeden rekord dla 512 wywołań po rozgrzewce. Kolumny podają medianę i 95. percentyl.

| Wariant | SafeTensors p50 / p95 | ONNX p50 / p95 |
|---|---:|---:|
| `reference` | 144,50 / 251,32 | 914,10 / 1365,02 |
| `fast_lpt` | 142,35 / 275,29 | 270,65 / 468,78 |
| `exact_lpt` | 225,60 / 475,72 | 406,50 / 1540,37 |
| `fast_random` | 212,10 / 607,86 | 449,20 / 873,89 |
| `exact_random` | 222,70 / 566,74 | 327,05 / 664,86 |
| `fast_trained` | 183,75 / 382,53 | 312,55 / 509,34 |
| `exact_trained` | 189,70 / 395,82 | 362,00 / 591,65 |

Bezpośredni algorytm bitowy w Pythonie był najszybszy, z medianą 9,20 µs i 95. percentylem 16,54 µs. Jeżeli priorytetem jest czas na CPU i można wdrożyć kod Pythona, dla tego zadania wybierz wersję bitową. Planista AIM pozwala dostarczyć całą procedurę w pojedynczym modelu. Pliki `exact_trained` zajęły 28 336 B w SafeTensors i 43 152 B w ONNX. Szczyt zajętości pamięci procesu ze wszystkimi wariantami wyniósł około 102,5 MiB. To pojedyncza seria z ustaloną kolejnością pomiarów. Obciążenie hosta może zmieniać czasy, szczególnie dla podobnych wariantów. Wyniki nie uzasadniają wniosku, że trening zawsze skraca czas wykonania.

## Uruchomienie

Po [instalacji](cli.md) w aktywnym środowisku Pythona w katalogu repozytorium wykonaj krótką próbę. Do tego pomiaru wystarczą pliki źródłowe projektu.

```sh
python examples/planning/benchmark.py --count 24 --timed 12
```

Aby dołączyć wariant uczony, przygotuj plik SafeTensors zawierający tylko tensor `proposer.weight` o kształcie `[8,24]`, typie `float32` i wartościach całkowitych od 0 do 255. Przykład korzysta z [gotowych wag](../examples/planning/proposer.safetensors). Możesz podać własny plik. Pełne porównanie wymaga wielokrotnego wykonania wszystkich metod na ponad dziesięciu tysiącach kolejek.

```sh
python examples/planning/benchmark.py --proposal examples/planning/proposer.safetensors --count 10000 --seed 501 --timed 512 --json
```

Bez `--json` zobaczysz tabelę głównej próby. Bez `--proposal` skrypt porównuje pięć wariantów. Dodanie wag rozszerza porównanie do siedmiu. Każdy wariant ma dwie reprezentacje wykonawcze.

| Wariant | Pierwsze propozycje | Jeśli nie da się potwierdzić optimum |
|---|---|---|
| `reference` | Pomija propozycje | Dokładne obliczenie |
| `fast_lpt`, `exact_lpt` | LPT i jedna poprawka | `fast` zwraca `UNKNOWN`, `exact` uruchamia dokładne obliczenie |
| `fast_random`, `exact_random` | Jak wyżej i osiem propozycji z losowymi wagami | Tak samo, zależnie od trybu |
| `fast_trained`, `exact_trained` | Jak dla `random`, z wagami z pliku | Tak samo, zależnie od trybu |

W każdym wariancie termin krótszy niż dolne ograniczenie kończy obliczenia bez szukania przydziału. Losowe wagi pochodzą z `np.random.default_rng(42).integers(0, 256, (8, 24))` po zamianie na `float32`. To ziarno dotyczy wag. Ziarno wejść jest osobnym parametrem. Zamroź wagi i parametry uczenia przed pomiarem. Dobieranie ich na tych samych kolejkach obciąża wynik.

## Wejścia i kontrola jakości

- `uniform24` zawiera domyślnie 10 000 kolejek po 24 niezależne czasy od 1 do 255 minut, bez terminu. Generator `random.Random(501)` losuje przez `randint(1, 255)`.
- Każda dodatkowa grupa obejmuje do 128 rekordów, najwyżej tyle, ile podano przez `--count`. Korzystają z osobnego generatora z ziarnem większym o 1. `short` obejmuje od zera do ośmiu prac, `repeated` używa wielokrotności siedmiu, a `dominant` zawiera jedną pracę o czasie 255 i kilka krótszych.
- W `loose_bound` kolejka 3k, 3k, 4k ma dolne ograniczenie 5k i optimum 6k. Terminy 5k i 6k występują na zmianę. `deadlines` używa terminu tuż poniżej optimum, równego optimum lub o minutę dłuższego. `invalid` obejmuje zły licznik, zerowy czas lub złe dopełnienie.
- Dla każdego rekordu w każdym wariancie wynik, maska, droga i status muszą być identyczne w ONNX i SafeTensors. Skrypt przelicza obciążenia i porównuje koszt z niezależnym rozwiązaniem dokładnym. Dopuszcza alternatywne optymalne maski. Przy błędnym potwierdzeniu lub rozbieżności kończy pracę z błędem.
- W `methods` wybierz wariant i grupę, np. `methods.exact_trained.groups.uniform24`. Pole `confirmed_rate` jest udziałem certyfikowanych przydziałów bez algorytmu dokładnego wśród wszystkich rekordów grupy. Pole `paths` rozdziela wyniki według źródła decyzji. Odczytaj osobno `infeasible`, `unknown` i `invalid`. Wskaźnik `confirmed_rate` nie obejmuje niewykonalnych terminów.
- Porównaj `confirmed_rate` wybranego modelu z 0,85, a różnicę względem `fast_lpt` z 0,10. Są to cele dla głównego zbioru. Różnica względem `fast_random` mówi, czy dobrane wagi wypadły lepiej od tej konkretnej losowej próby przy identycznej liczbie propozycji. Pojedynczy losowy model nie wystarcza do uogólnienia korzyści z treningu.

## Koszty i interpretacja

W sekcji `timing` znajdziesz medianę `p50_us`, 95. percentyl `p95_us` i liczbę wywołań na sekundę `records_per_second`. Pomiar po najwyżej ośmiu próbach rozgrzewających obejmuje pierwszych `--timed` rekordów z głównej próby, ograniczonych do `--count`. Każde wywołanie otrzymuje gotowy wektor 27 bajtów. Wliczamy odczyt rekordu, obsługę terminu i wytworzenie wyniku wraz z wykonaniem potrzebnych obliczeń dokładnych. Poza czasem wywołania pozostają generowanie danych, porównanie z wzorcem i przygotowanie programu. ONNX Runtime używa jednego wątku na CPU.

`python_bitset` podaje czas wersji bitowej z tym samym rekordem wejściowym. Wersja `fast` może odmówić, więc przy wymaganiu zawsze dokładnej odpowiedzi porównaj przede wszystkim `reference`, `exact` i `python_bitset`. Trafność i czas obliczeń są oddzielnymi kryteriami. Dla każdej reprezentacji sprawdź `bytes` i `load_ms`. Pole `build_pair_ms` obejmuje budowę obu wersji z gotowymi wagami. Pierwsze wywołanie może obejmować koszt importu bibliotek. `dp_state_bytes` mierzy logiczną tablicę sum, a `process_peak_bytes` szczyt pamięci całego procesu ze wszystkimi wariantami. Powtórz pomiar przy porównywalnym obciążeniu komputera.

[Krótki test raportu](../tests/test_planner_graph_benchmark.py) i [testy samego grafu](../tests/test_planner_graph.py) uruchomisz przez `python -m unittest tests.test_planner_graph_benchmark tests.test_planner_graph`. Obejmują też niewystarczający budżet tabeli oraz celowo błędne maski i koszty.
