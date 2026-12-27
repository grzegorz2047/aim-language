# Rysik · Czy specjalizacja modelu wygrywa z C?

**Na tej maszynie nie uzyskaliśmy powtarzalnej przewagi nad ręcznie optymalizowanym C.** W pierwszym uruchomieniu dla 4096 szkiców wygenerowany kod wygrał medianą i w 16 z 21 par. W drugim wygrał tylko raz. Po związaniu pomiaru z jednym procesorem logicznym różnice były mniejsze, ale duże partie nadal zwykle lepiej obsługiwał ręczny kod. Przeglądarka i domyślna [aplikacja](laboratorium-10.md) używają zwykłego ONNX. Żadna z nich nie korzysta z kompilacji do C w tle.

Praktyczny zysk dotyczy samego ONNX. Wariant [integer.onnx](../examples/lab10/integer.onnx) ma 54 681 bajtów zamiast 215 619 bajtów pełnego [rysik.onnx](../examples/lab10/rysik.onnx). W dwóch ostatnich próbach przetwarzał partię 4096 zwykłych szkiców około 4,85 i 5,67 razy szybciej niż pełny ONNX. Można go wypróbować w aplikacji przez `--engine integer`. Zawiera wyłącznie graf do wykonania, bez pełnego opisu programu AIM.

## Co stało się z pierwszym wynikiem

Poniżej mediany całej partii 4096 zwykłych szkiców w mikrosekundach. Wiersz to oddzielny proces, osobne ładowanie modeli i kompilacja bibliotek. Kolumna C zawiera najmniejszą medianę wśród ręcznych implementacji w tym procesie. Porównuję z nią ten sam wariant `lowered4` we wszystkich wierszach. Każdy link prowadzi do surowych wyników wraz z kolejnością, czasami, kosztami startu oraz macierzami pomyłek.

| Próba | Wątek | ONNX AIM | ONNX integer | C ręczny | AIM → C | Szybsze pary AIM → C |
|---|---|---:|---:|---:|---:|---:|
| [1](../examples/lab10/results.json) | system | 18 040,8 | 3531,6 | 1751,3 | 1520,4 | 16/21 |
| [2](../examples/lab10/repeat.json) | system | 19 302,6 | 3655,2 | 1722,6 | 5270,0 | 1/21 |
| [3](../examples/lab10/pinned.json) | CPU 2 | 18 784,2 | 2916,9 | 989,6 | 990,4 | 10/21 |
| [4](../examples/lab10/pinned-repeat.json) | CPU 2 | 12 634,6 | 2371,2 | 762,7 | 828,3 | 8/21 |
| [5](../examples/lab10/single.json) | CPU 2 | 18 683,9 | 3856,1 | 1046,7 | 1170,4 | 11/21 |
| [6](../examples/lab10/single-repeat.json) | CPU 2 | 14 721,1 | 2596,5 | 919,0 | 939,1 | 10/21 |

W próbach 3 i 4 dla **jednego znaku** wygenerowane `lowered` potrzebowało 0,91 i 0,88 µs, a najlepsze ręczne C 1,05 i 0,94 µs. Dlatego do prób 5 i 6 dołączyliśmy jeszcze dwie ręczne implementacje przeznaczone dla pojedynczych szkiców. Wyniki w obu kierunkach nie uzasadniają stałej przewagi. Różnice rzędu dziesiątych części mikrosekundy obejmują też koszt wywołania przez Python i ctypes.

| Dane | AIM → C 5 / 6 w µs | C ręczny 5 / 6 w µs |
|---|---:|---:|
| Standard, 1 znak | 1,14 / 1,06 | 0,99 / 1,12 |
| Standard, 16 | 4,95 / 5,30 | 4,31 / 4,29 |
| Standard, 128 | 31,48 / 31,50 | 29,74 / 29,74 |
| Standard, 1024 | 256,30 / 235,65 | 280,25 / 228,25 |
| Trudne, 4096 | 1029,7 / 1594,5 | 1034,7 / 1460,4 |
| Losowe bajty, 4096 | 964,1 / 1413,1 | 877,2 / 1510,0 |

Dla jednej ramki zestawiam `lowered`, dla pozostałych `lowered4`. Para oznacza dwa wywołania metod na tym samym fragmencie danych w jednej rundzie. Liczba wygranych par i kolejność median mogą się różnić. Dla próby 6 i 4096 zwykłych szkiców p95 wyniósł 3852,6 µs dla AIM → C i 4426,3 µs dla ręcznego C. Komputer był współdzielony. Rezerwacja pomiarowa nie usuwa ruchu innych procesów, a przypięcie wątku nie stabilizuje częstotliwości. Nie rozstrzygamy przyczyny wahań.

## Ile czeka użytkownik

Te same funkcje Pythona wczytują z dysku [12 szkiców](../examples/lab10/szkic.json), sprawdzają JSON, rasteryzują kreski, uruchamiają wybraną metodę, weryfikują odpowiedź, formatują i zapisują nowy SVG. To pomiar z rozgrzanym modelem i powtarzanym plikiem. Nie obejmuje startu interpretera, kompilacji, wyświetlenia ani użytkownika. Po pomiarze każdego wywołania porównujemy cały plik bajt po bajcie z [wzorcem](../examples/lab10/rysunek.svg). Nie mierzono przeglądarki.

| Próba | ONNX AIM | SafeTensors | ONNX integer | C ręczny | AIM → C |
|---|---:|---:|---:|---:|---:|
| 5, mediana w ms | 2,918 | 2,740 | 2,784 | 2,637 | 2,671 |
| 6, mediana w ms | 4,627 | 4,385 | 4,598 | 3,917 | 4,246 |

Na diagramie różnice między metodami są małe w porównaniu ze zmiennością pomiaru. Przed kolejną optymalizacją warto zmierzyć osobno normalizację śladów i obsługę pliku.

## Metody i równoważność

- Kompilator AIM buduje [rysik.aim](../examples/lab10/rysik.aim) w ONNX i SafeTensors. [Eksperymentalny translator](../examples/lab10/lower.py) rozpoznaje konkretny plan z SafeTensors i odrzuca inne układy operacji. Buduje dodatkowo `integer.onnx` z MatMulInteger oraz trzy wersje kodu **C** dla 1, 2 i 4 wierszy. Pomija 461 zerowych bloków z 1664 bloków wag 8 × 4 i wpisuje stałe przesunięcia w kod. Jest to eksperyment laboratoryjny poza standardowym kompilatorem.
- [Ręczny C](../examples/lab10/reference.c) ma dostęp do tych samych wag, pakowania i optymalizacji pustych bloków. `direct` liczy kolejne wiersze z autowektoryzacją. `sparse` przecina maski wejść i wag. `tiled` przetwarza cztery wiersze z szesnastoma prototypami, `compact` pomija puste bloki, a `compact8` używa ośmiu wierszy oraz takiej samej mapy niezerowych bloków 8 × 4 jak generator. Warianty `single` i `wide` przetwarzają po jednym znaku z ciasnym pakowaniem lub z ośmioma akumulatorami. Ręczne C można również wygenerować z identycznym rozwinięciem pętli. Próba mierzy korzyść z automatycznej specjalizacji względem tych implementacji.
- Wszystkie wywołania przyjmują `uint8[B,256]` i zwracają `uint8[B,1]`, długość i status `int64[B]`. Wartości bezwzględne iloczynu skalarnego nie przekraczają 4 112 640, a przesunięcia 2²². Ich suma mieści się w dokładnych liczbach całkowitych float32. Dla ścieżki AVX2 suma dwóch iloczynów nie przekracza 32 130. Ręczny i wygenerowany C kodują remis w czterech dolnych bitach, preferując niższy kod. Zgodność porównano z niezależnym iloczynem int32 dla **12 480 z 12 480 rekordów** w każdej próbie i po każdym pomiarze.
- W każdym procesie powtarza się ten sam zbiór. Przy ziarnie 1701 było 4102 trafień na 4160, w tym 58 błędnych akceptacji z 320 sztucznych bazgrołów. Przy ziarnie 1702 było 3942 trafień, 113 błędnych odmów, 44 niepotrzebne akceptacje i 61 pomylonych symboli. Trudniejsza seria ma większe obroty i deformacje. Używa tych samych rodzin figur co trening. Pozostałe 4160 wejść z ziarnem 1703 to losowe bajty do sprawdzenia wydajności i zgodności, bez oceny jakości rozpoznawania.

## Odtworzenie

Windows 11, Core Ultra 5 226V, Python 3.14.6, NumPy 2.5.5, ONNX Runtime 1.32.0, GCC 16.2.0 z `-std=c17 -O3 -march=native -Wall -Wextra -shared -fPIC`, AVX2 i AVX-VNNI. Jeden wątek obliczeń. Dane i bufory wyjściowe ONNX oraz C są przypięte do wywołania przed pomiarem. Ścieżka SafeTensors przydziela odpowiedź w środku. W każdej rundzie losujemy wspólny fragment wejścia oraz kolejność metod. Po trzech rundach rozgrzewających mierzymy 21 rund po 51, 19, 5, 2 i 1 wywołaniu dla kolejnych rozmiarów partii. Wynik rundy dzielimy przez liczbę wywołań.

Z katalogu projektu wykonaj każde polecenie dwukrotnie pod inną nazwą wyjściową. Numer procesora logicznego wybierz w zakresie dostępnym na własnym komputerze. Do pełnej próby natywnej potrzeba GCC i AVX2.

```console
python examples/lab10/bench.py --initial -o poczatek.json
python examples/lab10/bench.py --initial --cpu 2 -o staly.json
python examples/lab10/bench.py --cpu 2 -o dodatkowe.json
```

W pierwszym procesie trening trwał 630 ms, kompilacja AIM 162 ms, przygotowanie grafu integer 3,25 ms, wczytanie zwykłego ONNX 14,4 ms i SafeTensors 1,16 ms. GCC zbudował bibliotekę odniesienia w 1,38 s i bibliotekę z generowanym kodem w 6,21 s. Sam generator potrzebował 8,3 ms. Nawet przy utrzymaniu korzystnej pierwszej różnicy 230,9 µs na 4096 znaków zwrot samej różnicy kompilacji wymagałby około 21 tysięcy partii, czyli 86 milionów znaków. Kolejne próby nie potwierdziły tej oszczędności. Tryb laboratoryjny w aplikacji buduje obie biblioteki od nowa i nie przechowuje ich po zamknięciu.
