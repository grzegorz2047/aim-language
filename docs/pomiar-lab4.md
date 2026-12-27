# Lab 04. Ile kosztuje wygenerowanie jednej klatki „Północy”?

**C wygrał w obu porównaniach.** Jeśli potrzebujesz całego obrazu z AIM,
[eksperymentalny graf rastrowy](eksperyment-raster.md) wygenerował go w medianie
w **0,970 ms**. Pozostawia to ponad 32 ms z budżetu 30 klatek/s na konwersję palety,
rysowanie i pozostałe zadania aplikacji. Jeśli pracujesz na niezależnych pikselach,
[zwykły program ramkowy](../examples/lab4/north.aim) obsłużył cały ekran
w medianie w **19,40 ms**. W jednej z 768 prób przekroczył budżet 33,33 ms.

To dwa różne interfejsy. Porównuj czasy **w obrębie jednej tabeli**.
Wyniki obejmują obliczenia, odczyt wejścia i zapis wyniku w pamięci, wraz
z wywołaniem z Pythona. Przygotowanie wejścia, sprawdzanie odpowiedzi,
konwersja indeksów na RGB, wyświetlanie i zapis PNG odbywają się poza pomiarem.
Szybkość wyświetlania na konkretnym ekranie zależy także od tych czynności.

## 20 736 pikseli jako osobne rekordy

Każdy rekord to cztery bajty `x, y, faza, ziarno`. Odpowiedź zawiera dwie cyfry
ASCII kodu koloru oraz dwa pola int64, długość 2 i status 0. Dane odpowiadają
pełnemu obrazowi 192 × 108 w kolejności wierszy, bez pominiętych pikseli.
Każdy czas w tabeli dotyczy **całego ekranu**, także przy podziale na pasy.

| Metoda | Mediana µs | p95 µs | W budżecie 30 kl./s |
|---|---:|---:|---:|
| [north.onnx](../examples/lab4/north.onnx), całość | 19 400,20 | 22 863,80 | 767/768 |
| north.onnx, 4 pasy | 21 236,10 | 26 294,40 | 764/768 |
| north.onnx, 12 pasów | 24 039,90 | 32 308,50 | 743/768 |
| C `direct`, dowolne piksele | 199,30 | 284,70 | 768/768 |
| C `raster`, uporządkowany ekran | 49,35 | 92,10 | 768/768 |

Najbardziej ogólne odniesienie to `direct`. Czyta wszystkie pola, a warunki
oblicza do pierwszej trafionej reguły. Dodatkowy wariant `raster` korzysta
z gwarancji kompletnego uporządkowanego obrazu z jedną fazą i jednym ziarnem.
Odtwarza współrzędne z indeksu i czyta parametry z pierwszego wiersza.
Oblicza kształt zorzy i grzbietów raz na kolumnę, dzieli obraz na pasy o różnych
regułach i korzysta z automatycznej wektoryzacji GCC. Dla dowolnej mieszanki
współrzędnych lub faz używaj `direct`.

## Dwa bajty do całego obrazu

Wejście to `[faza, ziarno]`, a wynik to 20 736 indeksów palety w macierzy
uint8[108,192]. Oba programy samodzielnie wyznaczają współrzędne każdego piksela.

| Metoda | Mediana µs | p95 µs | W budżecie 30 kl./s |
|---|---:|---:|---:|
| [raster.onnx](../examples/lab4/raster.onnx) | 969,55 | 1354,90 | 768/768 |
| C `indexed`, wszystko na bieżąco | 38,45 | 58,50 | 768/768 |
| C `layered`, tablica teł | 12,20 | 21,80 | 768/768 |

Najbliższy grafowi pod względem pamięci jest wariant `indexed`.
W `layered` przygotowanie 256 nieruchomych teł zajęło dodatkowe **12,58 ms**
i **5 308 416 bajtów**. Zorza i fale wciąż powstają na bieżąco.
Przechowywanie całego cyklu 256 gotowych obrazów dla jednego ziarna wymagałoby
tyle samo pamięci na indeksy. Taki odtwarzacz wymagałby wygenerowania nowego
cyklu po zmianie ziarna. Wszystkie mierzone warianty przyjmują dowolne ziarno.

## Ile czasu zajmuje samo wywołanie?

Dodatkowa próba z **jednym pikselem** po 10 rozgrzewkach dała medianę z 257
wywołań 562,2 µs dla north.onnx oraz 0,7 µs dla `direct`. Liczby zawierają
również obliczenia grafu i wskazują skalę kosztu stałego. Nie odejmujemy
ich od wyników dla całej klatki.

Dodatkowo sprawdziliśmy 256 różnych klatek w jednej pętli wewnątrz C.
Jedno przejście przez `ctypes` przypadało na cały cykl. Po jednej rozgrzewce
mediany z trzech średnich czasów na klatkę wyniosły 198,13 µs dla `direct`,
32,95 µs dla `raster`, 16,93 µs dla `indexed` i 4,14 µs dla `layered`.
Rozrzut jest duży. Dla `indexed` same średnie z trzech rund to 16,93,
15,43 i 52,08 µs. Pętla zmienia kolejność dostępu do pamięci i wyklucza
przeplatanie metod, więc różnicy względem tabel nie można w całości przypisać
wywołaniu z Pythona.

## Odtwórz i sprawdź

Po [instalacji zależności](cli.md) i GCC w PATH wykonaj polecenia z katalogu
AIM. Pierwsze uruchamia krótki test. Drugie odtwarza pełne doświadczenie
i zapisuje bibliotekę C oraz `results.json` w nowym katalogu. Za każdym razem
wybierz nieistniejącą ścieżkę. Trzecie sprawdza kod i opublikowany raport.

```powershell
.\.venv\Scripts\python.exe examples/lab4/bench.py --output dist/lab4-bench-short --frames 8 --rounds 1 --warmup 3
.\.venv\Scripts\python.exe examples/lab4/bench.py --output dist/lab4-bench
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_lab4_bench.py -v
```

[Skrypt](../examples/lab4/bench.py) kompiluje [kod C](../examples/lab4/reference.c)
z flagami `-std=c17 -O3 -march=native -Wall -Wextra -fPIC -shared`.
Sam GCC potrzebował 1,304 s, a załadowanie biblioteki 18,24 ms.
Gotowy north.onnx wymagał 167,16 ms na otwarcie programu i pierwszej sesji,
a raster.onnx 27,34 ms na utworzenie kolejnej sesji z bajtów już w pamięci.
Pierwsze otwarcie obejmuje również inicjalizację bibliotek. Oba grafy używają
wstępnie powiązanych buforów I/O. Mierzyliśmy na Intel Core Ultra 5 226V,
Windows 11, GCC 16.2.0 MinGW-w64, Python 3.14.6, NumPy 2.5.5 i ONNX Runtime
CPU 1.32.0, po jednym wątku.

Po 12 klatkach rozgrzewki z różnymi parametrami każda metoda przeszła trzy
cykle faz 0…255 dla ziarna 41. Kolejność metod losowaliśmy przed każdą
klatką z ziarnem 404. Przed wywołaniem skrypt czyści wyjście, a po nim
sprawdza każdy bajt względem bezpośredniego wzoru C oraz porównuje
indeksy z kodami ASCII. Wszystkie metody dały zgodne odpowiedzi dla
**15 925 248 pikseli na metodę**. To próba dla sceny 41 z dodatkową
kontrolą na innych ziarnach w rozgrzewce.

[Pełny raport](../examples/lab4/results.json) podaje czasy każdej klatki
w nanosekundach, skróty plików i wyników, mediany i p95 według pozycji
zaokrąglonej w górę. Najszybszą metodę po każdej stronie wybraliśmy
według mediany. W obu zakresach AIM wygrał z najlepszym C w 0 z 768
par pomiarów. Obciążenie i zarządzanie energią CPU mogą zmienić czasy.
