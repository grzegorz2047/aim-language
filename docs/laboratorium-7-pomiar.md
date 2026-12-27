# Ogonek • pomiar AIM i C

**Zoptymalizowane C było szybsze w każdym porównaniu median dla tego samego wejścia.** Dla partii 2048 okien polskiego tekstu program AIM potrzebował 3286,3 µs, a eksperymentalny graf ONNX z mnożeniem całkowitym 536,3 µs. To przyspieszenie 6,13 razy. Graf wyprzedził gęste obliczenie C. Jednak C korzystające z dziewięciu aktywnych cech wykonało tę samą pracę w 66,3 µs, czyli jeszcze 8,09 razy szybciej.

[Program AIM](../examples/lab7/marks.aim) · [Źródło C](../examples/lab7/reference.c) · [Skrypt pomiarowy](../examples/lab7/bench.py) · [Surowe czasy](../examples/lab7/results.json) · [Wariant z indeksami](laboratorium-7-indeksy.md)

## Powtórzenie

W aktywnym środowisku AIM uruchom polecenia z katalogu repozytorium. Do pełnego porównania potrzebny jest kompilator GCC dostępny jako `gcc`. Wskaż nowy katalog docelowy. Powstają w nim biblioteka C na bieżący procesor oraz `results.json`. Nie trzeba pobierać danych ani trenować modelu.

```sh
python examples/lab7/bench.py --output dist/lab7/proba-1
python -m unittest tests.test_lab7_bench tests.test_lab7_compact -v
```

Skrypt podaje medianę w mikrosekundach na **całą partię**. W raporcie otwórz np. `results.audit.243`, odszukaj `batch` równe 2048 i porównaj `methods`. Wartości `median_us` i `p95_us` podano w mikrosekundach, wszystkie pojedyncze czasy `times_ns` w nanosekundach. Pole `graph_over_c` dzieli medianę najszybszego grafu przez medianę najszybszego C w tym samym wierszu. Wartość większa od 1 oznacza przewagę C.

## Co mierzymy

Klasyfikator przyjmuje kontekst dziewięciu symboli i wybiera jedną z trzech decyzji. Mierzymy od przekazania przygotowanych buforów do zapisania wszystkich trzech wyników, wliczając wywołanie biblioteki z Pythona. Obie strony zwracają `output` typu `uint8[B,1]`, `length` typu `int64[B]` równe 1 i `status` typu `int64[B]` równe 0. Porównujemy wyłącznie warianty o identycznym formacie wejściowym. W pełnym interfejsie C samo znajduje aktywne cechy w 243 bajtach podczas pomiaru.

Przygotowanie słów, sprawdzenie danych, wczytanie wag, związanie buforów, wstawienie znaków do tekstu i obsługa okna pozostają poza tym pomiarem. Odrębny [pomiar edytora](../examples/lab7/timing.json) obejmuje także pracę z tekstem. Poprawność obliczenia klasy nie przesądza o językowej poprawności podpowiedzi.

* `audit` zawiera 790 okien [tekstu kontrolnego](../examples/lab7/audit.txt) po usunięciu znaków diakrytycznych. Liczba różnych okien wynosi 726. W partii dłuższej niż tekst okna powtarzają się cyklicznie.
* `random` zawiera 10 000 różnych syntetycznych okien. Środkowa litera należy do zbioru kandydatów na polski znak. Pozostałe osiem symboli losujemy z alfabetu 27 symboli. To kontrola wpływu rozkładu wejść i dostępu do pamięci.
* W każdej próbie losujemy początek kolejnego wycinka i kolejność metod. Wszystkie metody dostają te same rekordy. Ziarno bazowe wynosi 707. Liczba prób po pięciu rozgrzewkach wynosi 257 dla B=1, 65 dla B=128, 25 dla B=2048 oraz 21 dla B=8192.
* Sesje ONNX Runtime używają `CPUExecutionProvider` i wiązania buforów I/O. C otrzymuje przez `ctypes` adresy tych samych tablic. Przed każdym wywołaniem zapisujemy w buforach wynikowych wartości kontrolne, po wywołaniu sprawdzamy każdy bajt odpowiedzi, długość i status. Obie operacje są poza zegarem. Żadna metoda nie korzysta z zapamiętanych odpowiedzi.

## Pełne wejście, 243 bajty na okno

Każda z dziewięciu grup ma 27 bajtów. W każdej grupie dokładnie jeden bajt ma wartość 1, pozostałe są zerami. Gęsty wariant C sumuje wszystkie składniki warstwy wejściowej, z układem wag pozwalającym wektoryzować 64 neurony. Wariant `sparse` bierze tylko dziewięć kolumn, a `pairs` wykorzystuje cztery tablice sum par kolumn i ostatnią kolumnę. Przygotowanie tablic zależy wyłącznie od wag.

Na tym procesorze C znajduje jedynkę przez maskę AVX2 i pozycję najmłodszego ustawionego bitu. Sumy i ReLU mieszczą się w 16 bitach. Druga warstwa wykorzystuje iloczyny ze znakiem i akumulację 32-bitową AVX-VNNI. Na maszynie bez tych rozszerzeń skrypt korzysta z dostępnej ścieżki AVX2 lub przenośnego C17.

W tabeli podano mediany w µs na partię. Kolumna `marks` oznacza standardowy program AIM. `integer` to osobny eksperyment w pamięci, zbudowany z tych samych wag przez `integer_graph` w skrypcie pomiarowym.

| Dane | B | marks | integer | C gęste | C sparse | C pairs |
|---|---:|---:|---:|---:|---:|---:|
| Tekst | 1 | 22,5 | 11,8 | 1,5 | 1,1 | 1,1 |
| Tekst | 128 | 195,2 | 44,3 | 69,7 | 4,9 | 7,6 |
| Tekst | 2048 | 3286,3 | 536,3 | 1085,1 | 66,3 | 105,4 |
| Tekst | 8192 | 14 502,8 | 2350,8 | 4303,0 | 236,7 | 291,3 |
| Losowe | 1 | 32,7 | 18,4 | 2,2 | 1,5 | 1,5 |
| Losowe | 128 | 167,9 | 41,2 | 35,2 | 3,3 | 6,4 |
| Losowe | 2048 | 3186,3 | 551,8 | 993,1 | 47,3 | 63,9 |
| Losowe | 8192 | 12 442,2 | 1693,5 | 2776,7 | 241,9 | 335,6 |

Dla tekstu przy B=2048 p95 wyniosło kolejno 3855,8, 623,4, 1371,9, 80,6 i 127,7 µs. Dla B=1 samo przejście z Pythona jest istotnym składnikiem czasu. Dlatego w raporcie jest także `native_series`. W pętli wewnątrz C dla 8192 losowych rekordów, jeden rekord na wywołanie, mediana czasu serii podzielona przez liczbę wywołań wyniosła 27,9 ns dla `sparse`. To pomiar przepustowości serii po rozgrzewce. Nie porównujemy go z opóźnieniem wywołania ONNX z Pythona.

## Drugi interfejs, dziewięć bajtów na okno

Obu stronom podajemy gotowe numery symboli 0…26. Można je otrzymać bezpośrednio przez `ogonek.encode_indices(text)`. Nie wliczamy rozpakowania ze starego formatu. Oba grafy z [opisu indeksów](laboratorium-7-indeksy.md) używają `Gather` i `ReduceSum`. Dla C wykorzystujemy te same metody, pomijając wyszukiwanie jedynek. Czasy w µs na partię.

| Dane | B | ONNX indeksy | ONNX pary | C indeksy | C pary |
|---|---:|---:|---:|---:|---:|
| Tekst | 1 | 9,8 | 10,2 | 0,9 | 0,9 |
| Tekst | 128 | 31,9 | 28,1 | 1,9 | 1,8 |
| Tekst | 2048 | 759,7 | 640,1 | 31,0 | 30,9 |
| Tekst | 8192 | 4502,4 | 2994,9 | 131,3 | 125,2 |
| Losowe | 1 | 19,8 | 21,1 | 1,9 | 1,8 |
| Losowe | 128 | 33,8 | 34,6 | 2,3 | 3,2 |
| Losowe | 2048 | 1188,7 | 802,7 | 42,0 | 56,9 |
| Losowe | 8192 | 4174,3 | 3652,7 | 115,0 | 162,8 |

Na tekście dla B=2048 p95 wyniosło 1303,6, 928,8, 54,7 i 74,1 µs. Różnica median obu metod C na poziomie 0,1 µs nie uzasadnia wyboru większej tablicy. Na losowych danych wariant C bez par wygrał też medianą.

## Dlaczego można zmienić arytmetykę

Wagi i pierwsze przesunięcie to liczby całkowite z zakresu −127…127. Przesunięcie wyjścia leży w zakresie −8192…8192. Pierwsza suma ma moduł najwyżej 10 × 127 = 1270. Dla każdej klasy granica wynosi 64 × 1270 × 127 + 8192 = 10 330 752, mniej niż 2²⁴. Wyniki cząstkowe są dokładne także w float32. Minimalna różnica jednego punktu i remis pozostają rozróżnialne, a przy remisie wygrywa pierwsza klasa.

W prototypie `integer` pierwsza macierz trafia bez zmiany wartości do int8. `MatMulInteger` mnoży wejście uint8 przez tę macierz z sumą int32. Dalej pozostają float32, ReLU, druga warstwa i wybór klasy. Import dowolnych ułamkowych wag wymaga innej analizy. Przed uruchomieniem sprawdź format danych. Procedury C są wewnętrznymi funkcjami pomiarowymi, zakładają poprawne bufory i nie sprawdzają każdego indeksu.

W każdej próbie wzorcem jest gęsty rachunek int64. Dodatkowo zweryfikowaliśmy wszystkie 790 i 10 000 rekordów w SafeTensors, czterech grafach ONNX i pięciu wariantach C, poza losowaniem prób. [Testy](../tests/test_lab7_bench.py) zawierają niezależne obliczenie na liczbach Pythona, pełne pary symboli, przypadek remisu, skrajnych wag i przewagi jednego punktu. Przechodzą także po wyłączeniu jawnych instrukcji SIMD. Przy braku GCC testy C są pomijane.

## Start, pamięć i ograniczenia

| Graf | Rozmiar w bajtach | Utworzenie sesji z bajtów, ms |
|---|---:|---:|
| marks | 68 320 | 15,81 |
| integer | 17 187 | 1,58 |
| Indeksy | 63 729 | 2,03 |
| Pary | 754 980 | 2,60 |

Utworzenie w pamięci eksperymentalnych grafów `integer` i par trwało odpowiednio 19,24 i 4,22 ms. Sesje powstawały kolejno w jednym procesie, więc pierwsza mogła ponieść wspólny koszt inicjalizacji. Jednorazowa kompilacja C zajęła 1,04 s, załadowanie biblioteki 22,99 ms. Konwersja wag z bajtów zajęła 0,643 ms, transpozycja z włączeniem przesunięcia 0,015 ms i dodatkowa tablica par 0,165 ms. Sieć C zajmuje 31 500 B, tablica par dodatkowo 373 248 B. Szczyt pamięci całego procesu wszystkich prób to 271,2 MiB. Obejmuje wszystkie sesje i dane.

Próba na Windows 11, Intel Family 6 Model 189, jeden wątek obliczeń, Python 3.14.6, NumPy 2.5.5, ONNX Runtime 1.32.0, GCC 16.2.0 z `-O3 -march=native`. P95 to obserwacja o pozycji ⌈0,95 × liczba prób⌉ w uporządkowanych czasach. Przy 21 lub 25 próbach to druga najwolniejsza obserwacja. Wahania obciążenia i taktowania na jednym komputerze ograniczają wnioski. Nie wyciągaj wniosków o innych procesorach lub rzeczywistym czasie korekty całego dokumentu z tych liczb.

## Wnioski dla kompilatora

W planie 8.0 warto rozważyć jawny typ cechy kategorycznej, dowód zakresów i dokładne mnożenie całkowite. Mniejszy rekord nie zawsze wygrywa, bo graf z `Gather` może tworzyć dużą tablicę pośrednią. Dla 2048 okien to 4,5 MiB przy pojedynczych symbolach. W planie 9.0 warto sprawdzić, czy wykonawca może połączyć odczyt kolumn, sumowanie, ReLU i wybór klasy bez zapisu całej tej tablicy. Warunkiem dla domyślnej optymalizacji powinny być zgodne wyniki, zachowany przenośny ONNX oraz spadek p95 po uwzględnieniu pamięci i kosztu startu.
