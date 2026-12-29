# Dev6.6 · Dwie serie SmolLM2 na Intel Arc

W [Dev6.7 sprawdziliśmy szybkość w trzech aktywnych sesjach](szybki-smol-25.md). Osobne narzędzie do [generacji tekstu](tekst-smol-25.md) uruchamia domyślnie oryginalny ONNX.

Oryginalny ONNX pozostaje domyślny. Sprawdzamy wyłącznie SmolLM2-135M-Instruct w FP32 na DirectML z przechwytywaniem grafu. A i A2 są niezależnymi uruchomieniami tego samego oryginału. C korzysta z przygotowanego przez AIM grafu ze współdzieloną tabelą w układzie transponowanym. [Historia pilotażu i korekta rzadkich spowolnień](statystyka-smol-25.md) wyjaśniają, dlaczego jeden pomiar czasu lub samo porównanie średnich nie wystarcza.

## Plan przed pierwszym pomiarem

Ustalenia z Claude i Antigravity na UAMB zapisaliśmy w wątku #1561, w szczególności #1563, #1567 i #1570–1572. Intensywne odczyty licznika Windows mogą wpływać na czas tworzenia sesji. [Program](../tools/qwen4/bench_smol_series.py) uruchamia dwie niezależne serie. Każda paczka obejmuje wszystkie sześć kolejności A, A2 i C po jednym razie w kolejności ustalonej przed pomiarem. Zaczynamy od wejścia o długości 32 tokenów. Długości 1 i 200 wymagają własnych prób i nie mogą zastąpić rozstrzygnięcia dla 32.

| Seria | Ziarno | Trójki | Procesy | Co oceniamy |
|---|---:|---:|---:|---|
| Pamięć | 250610 | 24 | 72 | Największy zaobserwowany odczyt współdzielonej pamięci GPU w procesie |
| Czas i stan końcowy | 250608 | 330 | 990 | 7 miar czasu i szybkości, 4 liczniki procesu, końcowa pamięć GPU |

Każdy proces tworzy osobną sesję. Generuje siedem razy po 56 kroków, w tym pierwsze żądanie ze sprawdzeniem modelu, rozgrzewkę i pięć powtórzeń. Wymagamy identycznych tokenów oraz skrótów wszystkich logitów FP32 w każdym kroku względem profilu. Próg 1% dotyczy każdej z 13 miar osobno względem obu kontroli. Nie dotyczy wartości logitów. Nie sumujemy pamięci procesu i GPU na wspólnym RAM.

- **Pamięć.** [Próbnik](../tools/qwen4/smol_series_gpu.py) obserwuje PID co 25 ms od chwili przed pierwszym żądaniem do końca ostatniego. Wymagamy dodatniego odczytu podczas tworzenia sesji, przed pierwszym tokenem i na końcu. Luka ponad 75 ms unieważnia serię. Oceniany estymator to średnia geometryczna stosunków największych próbek w parach. Jednostronne granice 95% liczymy rozkładem t z 3 stopniami swobody z czterech średnich paczek logarytmów stosunków. Założenie niezależności i normalności czterech średnich wymaga ostrożności. Krótszy pik może umknąć wszystkim odczytom.
- **Czas.** Licznik GPU otwieramy po ostatnim żądaniu, gdy sesja wciąż istnieje. Zapisujemy każdą próbę do pierwszych dwóch kolejnych dodatnich odczytów w odstępie co najmniej 25 ms, maksymalnie 40 prób. Jako stan końcowy służy ostatni odczyt. Granice dla 55 paczek i 11 grup po 5 paczek stosujemy łącznie, biorąc szerszy zakres. GLS z AR(1) równym 0,5 służy tylko do sprawdzenia wrażliwości. Zapisujemy to przed obiema seriami jako `include_gls=false`. Pozostają wymagania dla rzadkich spowolnień, w tym warunkowe założenie o maksymalnym koszcie 3×.
- **Przerwania.** Wymagamy zasilania sieciowego i pełnej sekundy poniżej 25% CPU przed każdym procesem. Po 300 sekundowych próbach zatrzymujemy całość. Po błędzie technicznym końcowego zapytania o kartę dopuszczamy do trzech zapytań z zapisem błędów. Zmiana urządzenia unieważnia serię. Dozwolone są najwyżej dwa pełne podejścia na fazę i długość, drugie wyłącznie po zapisanej awarii technicznej, np. luce próbkowania lub przekroczeniu czasu. Zachowujemy przerwaną serię dla kontroli bitów. Nie podmieniamy procesów, nie łączymy prób, nie powtarzamy po rozbieżności bitów ani na podstawie wyniku.
- **Decyzja.** [Analiza](../tools/qwen4/smol_series_stats.py) wyznacza osobne granice dla każdego porównania. Potwierdzony dryf A/A2 blokuje wnioskowanie, a niepewność kontroli raportujemy oddzielnie. Pełne dane pozwalają rozpoznać regresję lub podać wynik warunkowy. Kod 0 potwierdza uzyskanie kompletu pomiarów. Żaden wynik nie włącza automatycznie nowego wykonawcy.

## Odtworzenie

Przykład wymaga interpretera z DirectML i tokenizers, oryginału z rewizji `12fd25f77366fa6b3b4b768ec3050bf629380bac`, gotowego katalogu C i powiązanych profili 56 kroków. Ustaw zmienne dla lokalnych plików. Każdy katalog wynikowy musi być nowy. Do sprawdzenia procedury dodaj `--smoke` do każdej fazy i wybierz odrębne katalogi. Pojedyncza trójka nie wchodzi do analizy.

```powershell
$common = @('--model', $original, '--external', $layout, '--tokenizer', $tokenizer,
            '--native-profile', $profileA, '--external-profile', $profileC,
            '--gls', 'sensitivity', '--length', '32')
$program = 'tools/qwen4/bench_smol_series.py'
python $program @common --phase memory --directory $memory
python $program --directory $memory --review $memoryPlanSha256
python $program @common --phase timing --directory $timing
python $program --directory $timing --review $timingPlanSha256
python $program --memory-result $memory $memoryResultSha256 --timing-result $timing $timingResultSha256 --output combined.json
```

Zachowaj wypisane niezależnie skróty planu i raportu każdej fazy. Łączenie wymaga ponownego odtworzenia obu raportów z kompletu surowych danych. Odciski źródeł programu, środowiska, urządzenia, zasilania, profili i wejścia muszą się zgadzać.

## Wyniki na Arc 130V dla 32 tokenów

Kod pomiaru zamroziliśmy w `db55cff`. ONNX Runtime 1.24.4 korzystał z DirectML na Intel Arc 130V. Obie próby techniczne dały łącznie 42 zgodne generacje. W serii czasu było sześć odczytów już po żądaniach. W próbie pamięci było 739 odczytów i największa przerwa 36,47 ms. Oba raporty odtworzyliśmy, a procesy wyłączyliśmy z analizy.

### Pamięć GPU

Pierwsze podejście objęło 72 procesy, 504 generacje i 28 224 kroki. Wszystkie tokeny i skróty logitów były zgodne z profilami. Wśród 17 962 prób odczytu (w tym 15 687 dodatnich) największa przerwa wyniosła 59,27 ms. W każdym procesie przynajmniej 27 dodatnich odczytów przypadło na tworzenie sesji. Raport odtworzony z zapisów zgadza się w całości.

W każdej z 24 trójek C miał mniejszą największą próbkę niż obie kontrole. W każdym z 72 procesów tylko jeden odczyt osiągnął maksimum dla tego procesu. W niezależnym przeliczeniu surowych danych przez Claude (UAMB #1579) uzyskano te same granice.

| Wariant | Mediana największej próbki na proces, B | Największy pojedynczy odczyt, B |
|---|---:|---:|
| A | 792 033 280 | 918 503 424 |
| A2 | 797 943 808 | 817 844 224 |
| C | 682 018 816 | 690 753 536 |

| Stosunek największych próbek | Zmiana średniej geometrycznej | Dolna granica jednostronna 95% | Górna granica jednostronna 95% |
|---|---:|---:|---:|
| C/A | −14,69% | −16,90% | −12,43% |
| C/A2 | −14,62% | −15,80% | −13,43% |
| A2/A | −0,08% | −2,01% | +1,89% |
| A/A2 | +0,08% | −1,85% | +2,05% |

C mieści się w limicie dla tej miary wobec obu odniesień. Porównanie dwóch oryginałów pozostaje niepewne, bo obie górne granice przekraczają 1%, a obie dolne są poniżej. Brak potwierdzonego dryfu. Nie można z tych prób wyliczyć ciągłego maksimum pamięci, oszczędności całego RAM ani szybkości.

### Skróty archiwum

Katalog lokalny to `E:/AIM/results/dev6`. Każdy wiersz wskazuje odrębny plan i wynik. Surowe dane pozostają poza repozytorium.

| Katalog | SHA-256 planu | SHA-256 raportu |
|---|---|---|
| `dx66-splitcheck-t1` | `b467a030990ff3288669933e45a6d8d0ceeb9e1ac6979794beeb3c514a197229` | `56a9da0132df919fa51a01fabb253aa24c8f728f3f41c9a3534dd7f436c81694` |
| `dx66-splitcheck-m1` | `c4e339d2d9f527b862afb5623354e2b8e368661da4d80e4ee3487aeb15003ef2` | `7d18023e0592d7090209ef01ecb8b2d61cc7df51e6fe504a90a7cd53a2828e6c` |
| `dx66-memory32-1` | `39cfd97e4303c5ad3a132f1aa440463a7040496ddb36706e45974c9f04470216` | `792d1b5930ea7d486d3f87f06a66621a22b4c87bffb315c1c04a5a96167bc4d5` |

## Zamknięcie Dev6.6 i szybki odczyt czasów

Pełnej serii 990 procesów nie uruchomiliśmy ze względu na koszt około 2,5 godziny na tym laptopie. Oryginalny ONNX pozostaje domyślny. Nie uzyskaliśmy potwierdzenia limitu 1% dla czasu generowania. Nie rozpoczynaliśmy kolejnych serii dla 1 i 200 tokenów.

[Podsumowanie](../tools/qwen4/summarize_smol_series.py) odtwarza pomiar pamięci i wylicza czasy z tych samych zapisów. Wykorzystuje istniejące środowisko, bez tworzenia sesji modelu. Jest to analiza wtórna z licznikiem pamięci aktywnym w trakcie generowania. Nie zastępuje niezależnej serii czasu ani nie łączy się z wcześniejszym pilotażem.

```powershell
$memory = 'E:/AIM/results/dev6/dx66-memory32-1'
$sha = '792d1b5930ea7d486d3f87f06a66621a22b4c87bffb315c1c04a5a96167bc4d5'
python tools/qwen4/summarize_smol_series.py --directory $memory --result-sha256 $sha --output czasy.json
```

W każdym procesie dla pięciu ciepłych żądań liczymy średnią geometryczną czasów i szybkości oraz medianę wartości p50 i p95. W tabeli podajemy średnie geometryczne z 24 procesów na wariant. Zmiana oznacza stosunek wartości C do danej kontroli po odjęciu 1 i przeliczeniu na procenty. W wierszu szybkości wzrost jest korzystny. We wszystkich pozostałych korzystny jest spadek.

| Miara | ONNX A | ONNX A2 | AIM C | C/A | C/A2 |
|---|---:|---:|---:|---:|---:|
| Dekodowanie, tok/s | 100,73 | 100,91 | 100,38 | −0,35% | −0,52% |
| Ciepłe żądanie, ms | 569,86 | 568,53 | 571,19 | +0,23% | +0,47% |
| Pierwszy token w ciepłej sesji, ms | 23,73 | 23,44 | 23,20 | −2,23% | −1,03% |
| p50 kroku, ms | 9,864 | 9,846 | 9,876 | +0,12% | +0,30% |
| p95 kroku, ms | 10,320 | 10,300 | 10,331 | +0,10% | +0,30% |
| Pierwszy token ze startem sesji, ms | 2047,58 | 2041,77 | 1541,12 | −24,73% | −24,52% |
| Pierwsze żądanie ze startem sesji, ms | 2737,20 | 2732,72 | 2239,51 | −18,18% | −18,05% |

Start C do pierwszego tokenu był szybszy w każdej trójce. Dekodowanie C było wolniejsze o ponad 1% w 6 trójkach względem A i 10 względem A2. Dla A2 różnica szybkości zmieniła się od −1,96% w pierwszej paczce do +0,55% w ostatniej. Te liczby opisują zmienność poszczególnych prób. Nie potwierdzają ani nie wykluczają regresji średniej powyżej 1%.
