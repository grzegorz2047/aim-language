# AIM Lab 03. Ławica świateł

W tej grze 2D sterujesz światłem. **Kierunek każdej z 32 ryb wybiera program AIM**. Masz 50 sekund na zapalenie pięciu latarni, zanim skończy się czas. Przyprowadź co najmniej osiem ryb do złotego kręgu i utrzymaj je tam przez 1,25 sekundy. Meduzy rozpraszają ławicę.

![Gra z turkusową ławicą, pięcioma latarniami i trzema meduzami](../examples/lab3/preview.png)

## Zagraj

Po [instalacji zależności](cli.md) w katalogu repozytorium wykonaj w PowerShell poniższe polecenie. W aktywnym środowisku na Linuksie lub macOS zamiast `.\.venv\Scripts\python.exe` użyj `python`. Do otwarcia okna potrzebujesz Tk, które w niektórych dystrybucjach Linuksa występuje jako osobny pakiet `python3-tk`. Gra ma [gotowy plik ONNX](../examples/lab3/shoal.frame.onnx), działa bez kompilatora, bez sieci i bez instalacji GCC.

```powershell
.\.venv\Scripts\python.exe examples/lab3/shoal.py
```

- **Kliknij** w miejscu pierwszej latarni, żeby rozpocząć. Po zakończeniu ponowne kliknięcie zaczyna nową grę.
- **Ruszaj myszą**. Ryby płyną do wskaźnika. Przenieś go do kolejnej latarni, gdy poprzednia zmieni barwę. Przy zbyt małej liczbie ryb w kręgu jego ładowanie cofa się.
- **Spacja** wstrzymuje i wznawia grę. **Esc** zamyka okno.
- Jeśli meduza zasłania drogę, poprowadź światło szerokim łukiem. Duża zmiana kierunku całej ławicy trwa kilka kroków symulacji.

Aby obejrzeć pokaz lub wykonać próbę bez okna, dodaj odpowiednią opcję.

```powershell
.\.venv\Scripts\python.exe examples/lab3/shoal.py --demo
.\.venv\Scripts\python.exe examples/lab3/shoal.py --check
```

W pokazie wskaźnik przeskakuje na kolejne latarnie. W obu trybach kierunki ryb wciąż wyznacza ten sam model. W próbie bez okna ławica uruchomiła 5/5 latarni w 621 krokach, czyli w 15,53 s **czasu symulacji**. To powtarzalny scenariusz do testowania steru. Zegar symulacji ma 40 kroków na sekundę. Po dłuższym zablokowaniu okna gra nadrabia najwyżej 0,2 s naraz.

## Co robi AIM

[Program `shoal.frame.aim`](../examples/lab3/shoal.frame.aim) czyta jeden rekord na rybę, wywołuje model `rudder` i wypisuje cyfrę ASCII wybranego kierunku. W jednej partii program oblicza ruch całej ławicy. [Kod Python](../examples/lab3/shoal.py) przygotowuje obserwacje, wygładza zmianę prędkości, przesuwa obiekty, pilnuje brzegów i zasad gry oraz rysuje scenę na płótnie Tk. To przykład osadzenia steru AIM w aplikacji 2D.

Rekord ma osiem bajtów. W każdej parze podaj składowe X, Y, zaokrąglone i ograniczone do zakresu −128…127, po dodaniu 128. Oś X rośnie w prawo, oś Y w dół.

| Bajty | Obserwacja |
| --- | --- |
| 0, 1 | Wektor od ryby do światła, skrócony do długości najwyżej 94 |
| 2, 3 | Bieżąca prędkość pomnożona przez 7 |
| 4, 5 | Wektor do najbliższej meduzy |
| 6, 7 | Wektor do najbliższej innej ryby |

Przy odległości większej niż 160 pikseli ostatnie dwie pary niezależnie przyjmują zapis `255,255`. Kierunki od `0` do `7` biegną zgodnie z ruchem wskazówek zegara od prawej strony. Przykładowo `2` oznacza ruch w dół, `4` w lewo i `6` w górę.

[Wagi](../examples/lab3/rudder.safetensors) powstały z geometrii, bez treningu na danych. [Generator](../examples/lab3/build.py) wylicza macierze sieci 8 → 72 → 24 → 8. Dla każdego z ośmiu kierunków model ocenia zgodność z celem i dotychczasową prędkością. Następnie odejmuje kary za zbliżenie się do meduzy i innej ryby. Przewidywana pozycja względem meduzy wybiega o 50 pikseli do przodu, a względem sąsiada o 10. Odległość mierzymy sumą modułów składowych, którą można obliczyć przez pary funkcji ReLU. Remis wygrywa pierwszy kierunek. To lokalna reguła omijania, która nie gwarantuje bezkolizyjnego ruchu.

### Wypróbuj własne odczyty

W AIM z obsługą `frame` uruchom [pięć przykładowych wierszy CSV](../examples/lab3/sensory.csv). Każdy wiersz ma osiem liczb dziesiętnych bez nagłówka.

```powershell
.\aim.cmd run examples/lab3/shoal.frame.onnx --rows examples/lab3/sensory.csv
.\aim.cmd run examples/lab3/shoal.frame.safetensors --rows examples/lab3/sensory.csv
```

W obu formatach pierwsza odpowiedź to `{"row": 0, "status": 0, "bytes": [48], "line": 1}`. Pierwsze cztery wiersze dają kolejno bajty 48, 52, 50 i 54, czyli cyfry `0`, `4`, `2` i `6`. W ostatnim wierszu światło jest z prawej jak w pierwszym, lecz meduza pojawia się na wprost. Ster wybiera wtedy bajt 51, czyli kierunek `3`.

### Przebuduj ster

Skrypt generatora zapisuje od nowa `rudder.safetensors` i pomocniczy graf `shoal.complete.onnx`. Następnie kompilator zapisuje program gry w `shoal.frame.onnx` i `shoal.frame.safetensors`. Jeżeli zmieniasz dostarczone wagi ręcznie, zachowaj ich kopię przed uruchomieniem generatora.

```powershell
.\.venv\Scripts\python.exe examples/lab3/build.py
.\aim.cmd build --target frames --precision f32 examples/lab3/shoal.frame.aim
.\.venv\Scripts\python.exe examples/lab3/shoal.py --check --model examples/lab3/shoal.frame.onnx
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_lab3*.py" -v
```

Gra korzysta domyślnie z wyniku kompilatora `--target frames`. ONNX dostaje `input` typu uint8 o kształcie `[N,8]`, zwraca `output` typu uint8 `[N,1]`, a także `length` i `status` typu int64 `[N]`. Gra wymaga długości 1 i statusu 0 dla każdej ryby. W tym modelu wszystkie pośrednie działania dotyczą niewielkich liczb całkowitych, dokładnie reprezentowalnych w float32.

Dla porównania zachowaliśmy [strumieniową pętlę AIM 3.0](../examples/lab3/shoal.aim). Daje taki sam wynik dla pełnych rekordów i znak `!` dla urwanej końcówki. Pomocniczy graf `shoal.complete.onnx` to osobna ręczna specjalizacja wyłącznie tej pętli na pełnych porcjach, z wektorami bajtów na wejściu i wyjściu. Możesz sprawdzić ją przez opcję `--model examples/lab3/shoal.complete.onnx`. Testy porównują oba grafy z bezpośrednim wzorem m.in. dla wszystkich 256 kombinacji wartości skrajnych ośmiu czujników oraz 512 losowych wierszy.

## Próba przeciwko C

**W obu zadaniach wygrała najszybsza badana wersja C.** W sterowaniu prosta geometria całkowitoliczbowa jest dużo tańsza od sieci. Dla gęstych macierzy klasyfikatora cyfr wynik zależy zarówno od rozmiaru partii, jak i sposobu wektoryzacji.

### Osiem kierunków dla 32 ryb

[Wyniki dla skompilowanego programu ramkowego](../examples/lab3/results-frame.json) obejmują 11 rund po 621 różnych stanów symulacji i 19 872 decyzje w każdej rundzie. Na tych samych wejściach obie metody zwróciły identyczne bajty. Mediana czasu na całą ławicę wyniosła **22,18 µs** dla ONNX i **0,89 µs** dla [bezpośredniego wzoru w C](../examples/lab3/native.c). ONNX sprawdzał też długości i statusy. Gotowe obserwacje 32 ryb trafiały do obu implementacji jako 256 bajtów, wynik miał 32 bajty ASCII. Koszt samego wywołania ONNX z tym interfejsem odpowiada ok. 0,09% z 25 ms przeznaczonych na krok gry. To pomiar steru, bez wyszukiwania sąsiadów, aktualizacji pozycji i rysowania.

Środkowe 50% średnich z rund obejmowało 21,10–22,63 µs dla ONNX i 0,84–1,13 µs dla C. W oddzielnej, wcześniejszej sesji ręczny adapter pełnych wierszy AIM 3.0 osiągnął 21,59 µs wobec 1,18 µs dla C. Różne obciążenie i inny interfejs utrudniają porównanie tych dwóch sesji ze sobą.

### Trudniejszy przypadek z Lab 02

Przetworzyliśmy także te same [wytrenowane wagi rozpoznawania cyfr](laboratorium-2.md) bez powtórnego treningu. Każda metoda otrzymuje 64 bajty na pole i zwraca jedną cyfrę ASCII. Tutaj użyliśmy [eksperymentalnego grafu stałej partii](../examples/roadmap/specialize.py), który zawiera przekształcenie wejścia, klasyfikator, ArgMax i ASCII. To oddzielny eksperyment z modelem Lab 02. Wszystkie implementacje zwróciły wyniki zgodne z referencją float64, w tym 1701 trafień i 96 wspólnych pomyłek na 1797 polach testowych UCI.

| Pola | ONNX µs | C automatyczna wektoryzacja µs | C AVX2 4×16 µs | C AVX2 6×16 µs | C OpenBLAS µs | Wygrane ONNX wobec najlepszego C |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 28,85 | 5,43 | — | — | 44,81 | 0/11 |
| 4 | 36,94 | 17,82 | 14,91 | — | 51,63 | 0/11 |
| 12 | 60,41 | 52,39 | 37,31 | 34,27 | 78,26 | 0/11 |
| 24 | 100,96 | 96,19 | 55,92 | 63,70 | 99,47 | 0/11 |
| 64 | 190,39 | 268,93 | 164,66 | 171,00 | 195,67 | 3/11 |
| 96 | 323,88 | 419,15 | 279,65 | 231,30 | 287,04 | 4/11 |
| 192 | 660,19 | 1013,66 | 557,49 | 488,58 | 575,28 | 2/11 |
| 768 | 2238,50 | 3323,03 | 2266,27 | 2279,77 | 2146,90 | 3/11 |

Dla partii 64 pól ONNX miał niższą medianę niż C z automatyczną wektoryzacją i C z OpenBLAS. Ręczne instrukcje AVX2 i FMA liczące jednocześnie 4 przykłady i 16 wyjść dały 164,66 µs. Dla 768 pól ONNX zbliżył się do najlepszego C, lecz przy tej wielkości każda runda obejmowała tylko trzy wywołania. Kwartyle czasów ONNX 2119–2528 µs i C z OpenBLAS 1971–2219 µs zachodzą na siebie. Ten wynik jest wrażliwy na obciążenie komputera.

### Metoda i odtworzenie

[Skrypt](../examples/lab3/bench_c.py) kompiluje lokalnie [jądra C](../examples/lab3/native.c) przez GCC z `-std=c17 -O3 -march=native -ffast-math -fPIC -shared`. Wywołuje je z Pythona przez ctypes. Wagi są pakowane raz, bufory są używane ponownie. Warianty AVX2 wykorzystują FMA, ostatnią warstwę uzupełniają zerami do 16 wyjść i wybierają maksimum z pierwszych 10. Skrypt pomija niedostępne warianty. Opcjonalny OpenBLAS wymaga symbolu `scipy_cblas_sgemm64_` z biblioteki ILP64 dostarczanej w niektórych dystrybucjach NumPy. ONNX Runtime używa przypisanych z góry buforów I/O. Mierzymy również jego kopię wejścia. Oba czasy obejmują wywołanie z Pythona i odebranie bajtów. Nie są to czasy samych instrukcji procesora.

Jedna runda przetwarza cały zestaw w kolejności danych. Dla OCR dopełniamy ostatnią partię początkowymi przykładami i sprawdzamy także powtórzone odpowiedzi. Każda metoda przechodzi pełny test zgodności przed pomiarem. W rundach losujemy kolejność metod z ustalonym ziarnem. Raportujemy medianę z 11 średnich czasów wywołania. Najlepszy wariant C dla danego rozmiaru wybieramy według najniższej mediany.

Sprzęt i środowisko obejmowały Intel Core Ultra 5 226V, Windows 11, GCC 16.2.0 MinGW-w64, Python 3.14.6, NumPy 2.5.5, OpenBLAS 0.3.34.237.2, ONNX 1.24.0 i ONNX Runtime CPU 1.32.0. Wszystko działało jednowątkowo. Pierwsze przygotowanie biblioteki C z kompilacją i wczytaniem trwało 1,53 s w sesji z OCR i 0,84 s w sesji samego steru. Gotowy ster ramkowy wymagał 1,65 ms na sesję i powiązanie buforów, a już wczytany ster C 0,12 ms. Koszt kompilacji grafu gry jest poza pomiarem, bo gra dostarcza gotowy plik. Dla 64 pól OCR eksport ONNX z wag trwał 3,28 ms, przygotowanie sesji 1,59 ms, a przygotowanie AVX2 4×16 z wag 0,46 ms. Pliki [wyników OCR i wcześniejszego steru](../examples/lab3/results.json) oraz [steru ramkowego](../examples/lab3/results-frame.json) zawierają wszystkie rundy.

Pierwsze polecenie poniżej wymaga tylko GCC, Pythona i zależności projektu. Przed drugim przygotuj też [dane UCI według kroku 1](cyfry.md#1-przygotuj-dane-lokalnie). Skrypt wymaga nowego katalogu dla każdej serii.

```powershell
.\.venv\Scripts\python.exe examples/lab3/bench_c.py --output dist/frames-c
.\.venv\Scripts\python.exe examples/lab3/bench_c.py --legacy --dataset dist/digits --output dist/lab3
```

Źródłem cyfr są E. Alpaydin i C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Używamy oryginalnego podziału danych, po dodaniu nagłówków CSV. Gra i testy automatyczne nie wymagają zbioru UCI.
