# Dev6.7 · Szybki test generowania na Intel Arc

[Program](../tools/qwen4/bench_smol_quick.py) mierzy ciepłe żądania w trzech sesjach na jednym GPU. Dwie niezależne sesje A i A2 korzystają z oryginalnego SmolLM2-135M-Instruct w ONNX. Sesja C korzysta z przygotowanego przez AIM grafu ze współdzieloną tabelą w układzie transponowanym. Wszystkie używają tego samego ONNX Runtime DirectML z przechwytywaniem grafu. Wynik dotyczy jednego laptopa i danego wejścia. Uruchomienie trzech sesji w jednym procesie zmienia warunki pracy GPU.

## Jak odtworzyć próbę

Potrzebne są oryginalny model i tokenizer, katalog wariantu C i pasujące profile dla 56 kroków z [pomiaru Dev6.6](serie-smol-25.md). Ustaw ścieżki i wybierz nowy katalog dla każdej próby. Przykład używa PowerShell i środowiska Pythona z DirectML.

```powershell
$program = 'tools/qwen4/bench_smol_quick.py'
$common = @('--model', $original, '--external', $layout, '--tokenizer', $tokenizer,
            '--native-profile', $profileA, '--external-profile', $profileC,
            '--length', '32')
python $program @common --directory $check --smoke
python $program @common --directory $trial
python $program --directory $trial --review $planSha256
```

Zachowaj wypisany przed próbą skrót planu i końcowy skrót wyniku. Tryb `--review` odtwarza obliczenia z surowych danych w tym samym środowisku bez tworzenia sesji GPU. Tryb `--smoke` sprawdza jeden proces z jedną rundą po rozgrzewce. Nie podaje oszacowań wydajności.

## Co dokładnie mierzymy

Projekt ustalono z Claude i Antigravity przed pomiarem w UAMB #1584 i #1588–1593. Jedna próba techniczna i jedna seria, bez zastępowania procesów. Ponowienie dopuszczamy wyłącznie po zapisanej awarii technicznej, nigdy z powodu różnicy bitów czy wyniku szybkości.

1. Każdy z sześciu procesów tworzy trzy sesje. Wykorzystujemy wszystkie sześć kolejności tworzenia po jednym razie. Każda sesja ma oddzielne bufory KV i wejścia dekodowania. Między żądaniami kasujemy stan KV. Wielotokenowe wejście wiążemy ponownie tak jak w oryginalnym pomiarze.
2. Przed procesem wymagamy zasilania sieciowego i pełnej sekundy poniżej 25% CPU. Po utworzeniu sesji każda generuje dwa razy na rozgrzewkę. Następnie wykonujemy 12 rund po trzy żądania, po jednym na wariant. Żądania są wykonywane kolejno. W każdej szóstce każda możliwa kolejność występuje raz. Ziarno wynosi 250607. W trakcie tych rund wyłączamy cykliczne odśmiecanie Pythona i nie wprowadzamy przerw dobieranych na podstawie obciążenia.
3. Każda generacja obejmuje pierwszy token i 55 kolejnych. Zegar uwzględnia m.in. tokenizację wejścia, zerowanie pamięci KV, kopiowanie wyniku i dekodowanie tekstu. Skróty pełnych logitów FP32 liczymy po zatrzymaniu zegara. Sprawdzamy każdy krok, również podczas rozgrzewki. Odczyty licznika pamięci GPU wykonujemy dopiero po ostatnim żądaniu z nadal otwartymi sesjami. Licznik obejmuje cały proces. Osobno sprawdzamy wcześniejsze profile A i C i wybór DirectML dla każdej sesji.
4. [Statystyka](../tools/qwen4/smol_quick_stats.py) porównuje żądania w tych samych rundach. Najpierw liczy średnią logarytmów stosunków z 12 rund jednego procesu. Następnie wyznacza osobne jednostronne granice 95% rozkładem t dla **sześciu** średnich i 5 stopni swobody. Wymaga to założenia niezależnych procesów i w przybliżeniu normalnych średnich. 72 rund współdzielą sesje. Względną stratę szybkości podajemy jako 1 minus stosunek szybkości. Dla czasu jest to stosunek czasu minus 1. W obu przypadkach dodatnia wartość oznacza pogorszenie.
5. Najpierw sprawdzamy A2 wobec A. Jeżeli granice dla danej miary wykluczają zero, ocenę C dla tej miary oznaczamy jako niepewną. Próg 1% jest oddzielny dla każdej miary i obu odniesień. W raporcie pozostają wszystkie wyniki procesów, pozycje najgorszych rund oraz liczby przekroczeń. Test nie ocenia czasu startu, szczytu pamięci ani częstości rzadkich przestojów pojedynczej sesji. Nie łączymy go ze starszymi wynikami i nie przełączamy automatycznie wykonawcy.

## Pomiar na Intel Arc 130V

Próba techniczna obejmowała 9 zgodnych generacji. Po rozgrzewce było dostępne 1,48 GB RAM, powyżej ustalonego minimum 0,5 GB. Następnie pełna seria zajęła około **3 min 56 s**. W ONNX Runtime 1.24.4 wszystkie 252 generacje dały zgodne tokeny i skróty logitów. Do czasu wliczyliśmy 216 żądań. Przy 32 tokenach wejściowych i 56 krokach oznacza to 14 112 sprawdzonych kroków łącznie z rozgrzewkami. Odtworzenie danych dało identyczny raport. Claude niezależnie potwierdził liczbę procesów, zgodność bitów i efekt kolejności w UAMB #1596.

**Kontrola.** Dwa uruchomienia oryginału różniły się o 1,05% w szybkości dekodowania. Granice dla tej różnicy obejmują zero i przekraczają próg 1%. Rozrzut jest zbyt duży do rozstrzygnięcia. Przyjmujemy nadal oryginalny ONNX jako domyślny. Próba nie wykazała, że strata AIM mieści się w 1%. Nie wykazała też trwałej regresji przekraczającej ten próg.

Wartości w nawiasach to dolna i górna granica jednostronna 95%. Każda kolumna A, A2 i C pokazuje średnią geometryczną z 72 mierzonych żądań.

| Miara | ONNX A | ONNX A2 | AIM C | Strata A2/A | Strata C/A | Strata C/A2 |
|---|---:|---:|---:|---:|---:|---:|
| Dekodowanie, tok/s | 96,90 | 95,88 | 95,29 | 1,05% (−7,50% do 8,93%) | 1,66% (−7,82% do 10,30%) | 0,61% (−8,35% do 8,83%) |
| Pierwszy token, ms | 26,25 | 26,21 | 26,19 | −0,16% (−8,25% do 8,65%) | −0,22% (−7,71% do 7,87%) | −0,07% (−7,60% do 8,08%) |
| Całe żądanie, ms | 594,02 | 600,06 | 603,54 | 1,02% (−7,02% do 9,74%) | 1,60% (−7,24% do 11,29%) | 0,58% (−7,69% do 9,59%) |
| p50 kroku, ms | 10,266 | 10,364 | 10,418 | 0,95% (−7,06% do 9,65%) | 1,48% (−7,55% do 11,38%) | 0,52% (−8,12% do 9,96%) |
| p95 kroku, ms | 10,849 | 10,953 | 11,024 | 0,96% (−7,59% do 10,29%) | 1,61% (−7,62% do 11,76%) | 0,65% (−6,73% do 8,60%) |

Straty szybkości dekodowania w sześciu procesach. Numeracja procesów i rund zaczyna się od jedynki.

| Para | P1 | P2 | P3 | P4 | P5 | P6 | Rundy ze stratą powyżej 1% | Największa strata |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A2/A | −9,12% | 2,48% | 12,38% | 10,51% | −12,29% | −0,15% | 34/72 | 16,90% (P4, R3) |
| C/A | −14,64% | 13,30% | 5,34% | −1,11% | −7,98% | 11,94% | 37/72 | 15,89% (P3, R8) |
| C/A2 | −5,06% | 11,09% | −8,04% | −12,99% | 3,84% | 12,08% | 36/72 | 14,01% (P6, R4) |

### Wpływ miejsca sesji

Dopiero po zakończeniu serii zauważyliśmy, że we wszystkich sześciu procesach szybkość dekodowania malała wraz z pozycją utworzenia sesji. [Audyt pozycji](../tools/qwen4/audit_smol_quick.py) liczy szybkość z 55 czasów kroków każdego żądania i rozdziela kolejność tworzenia od kolejności wykonania w rundzie. Ta analiza opisuje obserwację. Nie zmieniamy na jej podstawie przyjętej metody ani wyniku testu.

| Grupowanie, tok/s | Pozycja 1 | Pozycja 2 | Pozycja 3 |
|---|---:|---:|---:|
| Utworzenie sesji, wszystkie warianty | 101,27 | 98,27 | 88,96 |
| Utworzenie sesji, A | 102,04 | 99,79 | 89,35 |
| Utworzenie sesji, A2 | 101,14 | 97,30 | 89,56 |
| Utworzenie sesji, C | 100,66 | 97,73 | 87,97 |
| Wykonanie w rundzie, wszystkie warianty | 96,26 | 96,14 | 95,65 |

Trzecia utworzona sesja osiągnęła o **12,16% mniej tok/s** od pierwszej. Każdy wariant zajmował każdą pozycję dwa razy. Równomierne rozłożenie nie usuwa rozrzutu porównań wewnątrz procesów. Kolejność tworzenia pokrywa się z pierwszą rozgrzewką, a druga rozgrzewka przebiega odwrotnie. Dostępny RAM po rozgrzewce i na końcu wahał się od 1,12 do 1,78 GB. Nie ustaliliśmy przyczyny. Oddzielenie wpływu tworzenia od pierwszego użycia wymagałoby niezależnej zmiany tych kolejności.

```powershell
$trial = 'E:/AIM/results/dev6/dx67-quick32-1'
$planSha256 = 'e64003dd876731d3929e5bab3292bd97c1662c5d1edc79c7bf5f483470a9382f'
$resultSha256 = 'ac5c2c0ea6f979b1d87a83d993226e71da0606fd0a4dac5b7fb073b4e103fe6c'
python tools/qwen4/bench_smol_quick.py --directory $trial --review $planSha256
python tools/qwen4/audit_smol_quick.py --directory $trial --result-sha256 $resultSha256 --output kolejnosc.json
```

Pliki pomiarowe pozostają poza repozytorium. Kod pomiaru zamroziliśmy w `3986f14`. Dla próby technicznej `dx67-quickcheck-1` SHA-256 planu to `d5976d30e2f48b4ef304210071282557830694710f4ca469629dc871d65daebc`, a raportu `503872913708cee1502f5cf0a8c6f4b89173333c7af5a6531c64e1037734b8e8`.
