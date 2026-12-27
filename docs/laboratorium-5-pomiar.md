# Ile trwa dobieranie kolorów w Pracowni mozaiki?

**C wygrało we wszystkich sześciu konfiguracjach.** Dla wzoru tukana 56 × 42 i pełnej palety zwykły graf AIM potrzebował średnio w typowej rundzie 1,49 ms na mapę. C z tablicami kosztów potrzebowało 0,027 ms. To około 55 razy krócej. Oba czasy dotyczą samego doboru kolorów. [Instrukcja programu](laboratorium-5.md) opisuje obsługę i rolę pozostałych części aplikacji.

## Wyniki

Czas w mikrosekundach na **całą mapę**, mediana z 11 średnich rund. Porównanie obejmuje gotowe rekordy, wywołanie biblioteki natywnej z Pythona i zapis trzech tablic wyjściowych do przygotowanych buforów. Odczyt zdjęcia, skalowanie, złożenie rekordów, weryfikacja poprawności i rysowanie okna są poza pomiarem.

| Siatka | Dostępne kolory | AIM 6 | Specjalizacja ONNX | C ogólne | C z tablicami kanałów | C z pełną tablicą |
|---|---:|---:|---:|---:|---:|---:|
| 24 × 18 | 24 | 378,70 | 89,78 | 15,97 | 11,98 | **11,60** |
| 56 × 42 | 24 | 1485,94 | 311,38 | 71,85 | **26,84** | 53,38 |
| 160 × 120 | 24 | 12007,11 | 1981,67 | 550,65 | **120,92** | 327,79 |
| 24 × 18 | 8 | 375,73 | 75,04 | 14,22 | **6,23** | 14,13 |
| 56 × 42 | 8 | 1390,15 | 242,78 | 69,30 | **24,38** | 54,52 |
| 160 × 120 | 8 | 12236,77 | 1596,92 | 576,83 | **124,85** | 336,48 |

Dla 56 × 42 i 24 kolorów środkowe 50% średnich rund mieściło się w zakresach 1368,76–1548,43 µs dla AIM, 299,96–327,30 µs dla specjalizacji ONNX, 69,94–73,41 µs dla ogólnego C, 25,60–27,52 µs dla tablic kanałów i 51,33–54,58 µs dla pełnej tablicy. Małe różnice między wariantami C dla najmniejszej siatki mogą zależeć od obciążenia maszyny i stanu pamięci podręcznej. [Surowe czasy każdej rundy](../examples/lab5/results.json) umożliwiają ich analizę.

## Co wolno założyć poszczególnym wariantom

- **AIM 6** wykonuje dostarczony [mosaic.onnx](../examples/lab5/mosaic.onnx) skompilowany z [mosaic.aim](../examples/lab5/mosaic.aim). Jedna ramka może mieć inny tryb, pozycję i paletę niż kolejna. **C ogólne** (`direct`) zapewnia tę samą swobodę i sprawdza poprawność flag oraz trybu. To najbliższa para do porównania ogólności rozwiązania. C było w niej około 21 razy szybsze przy 56 × 42 i 24 kolorach.
- **Specjalizacja ONNX** (`compact`) to napisany ręcznie [eksperyment](../examples/lab5/specialize.py) z wagami `swatch.safetensors`. Zakłada określony rozmiar, porządek wierszami od lewego górnego rogu, stałą paletę i wspólny poprawny tryb w całej mapie. Zna pozycje z góry, odrzuca wyłączone klasy, zamienia 29 cech na trzy przesunięte kanały i zachowuje pierwotne numery kolorów. Dla tej siatki uzyskano przyspieszenie 4,77 razy wobec grafu AIM. Kompilator AIM obecnie nie generuje tej optymalizacji, a edytor używa zwykłego grafu.
- **C z tablicami kanałów** (`channels`) rozkłada ważoną odległość na sumę kosztów dla R, G i B. Po korekcie każdy kanał przyjmuje 316 wartości od −30 do 285. Dla wspólnej palety wystarczą 3 × 316 × 24 liczby 32-bitowe. Indeks koloru w pięciu najmłodszych bitach rozstrzyga remis podczas szukania minimum.
- **C z pełną tablicą** (`lookup`) zapisuje wynik dla każdej z 316³ trójek skorygowanych kanałów. Oba warianty tablicowe [C](../examples/lab5/reference.c) zakładają wspólną, poprawną maskę i poprawne tryby. Nie stosuj ich do niezweryfikowanych rekordów. Zmiana palety wymaga odtworzenia tablic. Pełna tablica wymaga również dodatkowej pamięci, a w pięciu z sześciu pomiarów przegrywała z mniejszymi tablicami kanałów.

## Koszty przygotowania

Przy pełnej palecie i 56 × 42 załadowanie gotowego grafu AIM, przygotowanie sesji i powiązanie buforów zajęły 15,15 ms. Budowa specjalizacji ONNX z zapisanych wag trwała 1,27 ms, a przygotowanie jej sesji z buforami 2,07 ms. Kompilacja biblioteki C z kodu źródłowego i jej załadowanie trwały razem 761,22 ms. Dostarczona aplikacja ma już skompilowany graf AIM. Koszt kompilacji AIM nie był częścią doświadczenia. Koszty uruchomienia z gotowego pliku i budowania ze źródeł dotyczą różnych czynności.

Utworzenie tablic kanałów dla pełnej palety zajęło 67,9 µs i 91 008 B. Pełna tablica wymagała dodatkowo 54,53 ms i 31 554 496 B. Na podstawie median przy 56 × 42 koszt budowy mniejszych tablic w stosunku do C ogólnego zwraca się po około dwóch mapach tej samej palety. Pełna tablica w tym rozmiarze jest wolniejsza od tablic kanałów już po przygotowaniu. Pomiary przygotowania są jednorazowe i mają charakter orientacyjny.

## Odtworzenie

Potrzebujesz środowiska AIM z `requirements.txt` i polecenia `gcc` w PATH. Z katalogu głównego projektu wykonaj

```powershell
python examples/lab5/bench.py --output dist/lab5-pomiar
```

Wybierz nowy katalog. [Skrypt](../examples/lab5/bench.py) zbuduje bibliotekę C i zapisze `results.json`. Szybka kontrola jednej konfiguracji jest dostępna z parametrami `--short --rounds 3`.

- Pomiar referencyjny wykonano na Intel Core Ultra 5 226V z Windows 11, Pythonem 3.14.6, NumPy 2.5.5, ONNX Runtime 1.32.0 i GCC 16.2.0 MinGW. Użyto jednego wątku obliczeniowego CPU, powiązania buforów ONNX Runtime i wywołań C przez `ctypes`. Flagi GCC to `-std=c17 -O3 -march=native -Wall -Wextra -shared -fPIC`.
- Pełna paleta ma 24 kolory. W mniejszej włączono co trzeci indeks, od 0 do 21. Taki dobór zapewnia stałe warunki dla wszystkich map i różni się od przycisku w edytorze wybierającego kolory według częstości występowania.
- W każdej konfiguracji wykonano rundę rozgrzewkową i 11 mierzonych rund. Na rundę przypada 12 map. Są to tukan, gradient, losowe RGB oraz tukan z dodanym szumem dla trzech poziomów przejść. Ziarno wynosi 42. Kolejność obrazów i metod jest tasowana.
- Każda metoda czyta identyczną tablicę `uint8[N,30]`. Sprawdzamy każdy z N wyników, każdą długość i każdy status po każdym wywołaniu. Niezależny wzorzec oblicza bezpośrednio ważone odległości od dostępnych próbek w arytmetyce całkowitej. Zgodność objęła **5 803 776 pól na metodę** bez rozgrzewki. Ocenia to zgodność obliczeń z regułą, a jakość artystyczną wzoru użytkownik ocenia samodzielnie.

## Co można usprawnić w AIM

W [pierwszym wariancie](../examples/lab5/ascii.aim) na AIM 5 do przekazania indeksu używaliśmy dwóch cyfr dziesiętnych. W AIM 6 rekord `Pixel` nazywa pola, `emit` przekazuje surowy bajt i `aim test` sprawdza go w CSV, także dla wartości `[255]`. Dzięki temu odpada kodowanie i dekodowanie liczb tekstowych.

Kolejny krok wart próby to deklaracja wspólnej maski dla partii. Teraz 24 z 30 bajtów w każdym polu powtarzają identyczne dane. Dla 56 × 42 oznacza to 56 448 bajtów flag zamiast 24. Przydałoby się też przekazanie całej tablicy flag do modelu bez ręcznego wymieniania 24 indeksów. Eksperyment pokazuje łączny efekt kilku uproszczeń. Osobny pomiar powinien rozdzielić ich wkład oraz objąć zmianę palety podczas pracy użytkownika.
