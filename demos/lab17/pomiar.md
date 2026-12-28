# AIM Lab 17 · wielokrotne pytania o tę samą serię

**Hipoteza.** Gdy kilka zapytań różni się tylko dopuszczalnym zakresem początku, jeden profil kosztów i indeks minimów pozwolą zaoszczędzić czas. Sprawdziliśmy też, czy ta metoda daje przewagę nad równie zoptymalizowanym C.

## Trzy możliwe zastosowania

- **Odsłuch długiego nagrania.** [Użytkownik szuka krótkiego hałasu w wielogodzinnym pliku](https://www.reddit.com/r/audio/comments/1bqpaz2). Po wyznaczeniu poziomów można zmieniać zakres, próg i długość interesującego zdarzenia. To wybrane zastosowanie. [Długie nagrania](README.md) przechowują indeks poziomów i stosują osobny program AIM do zdarzeń o zmiennym czasie trwania.
- **Wspólny wolny czas.** [Organizator spotkań około dwudziestu osób](https://www.reddit.com/r/productivity/comments/1oslsti) opisuje problem uzgadniania godzin między grupami. Wymagane osoby mogłyby blokować niedostępne kwadranse, a pozostali nadawać koszt niewygodnym porom. Wystarczą informacje o dostępności bez opisów spotkań.
- **Porównanie godzin dla urządzenia.** [Użytkownik Home Assistant](https://www.reddit.com/r/homeassistant/comments/1p79kry) opisuje wybór czasu pracy zmywarki przy cenach zmienianych co kwadrans. Można porównywać okresy przy jednakowym zużyciu energii. Rzeczywisty program wymagałby obsługi długości cyklu, profilu mocy, taryfy i czasu lokalnego.

Źródła to pojedyncze doświadczenia użytkowników. Nie oceniają popularności pomysłów. Pomiar poniżej obejmuje wspólny przykład wyszukiwania w tablicy. Nie mierzy prędkości skanowania WAV ani działania pełnych aplikacji.

## Zadanie

Wiersz zawiera 96 syntetycznych wartości i Q par granic. Szukamy najtańszych czterech kolejnych wartości, czyli godziny w modelu kwadransowym. Początek musi leżeć w podanym przedziale domkniętym i w zakresie 0–92. Wartość 255 blokuje kwadrans. W razie remisu wygrywa wcześniejszy początek. Każdy wariant czyta identyczną tablicę bajtów i wypisuje jeden wynik uint32 na zapytanie. Wynik to suma pomnożona przez 128 plus początek albo 0xffffffff, gdy nie ma rozwiązania.

Porównujemy trzy algorytmy i trzy środowiska. Warianty C mają dostęp do tych samych metod przygotowania i ponownego użycia danych.

1. **Direct** wyznacza odpowiedź od początku. C i JS pomijają starty spoza przedziału. [direct.aim](direct.aim) tworzy w jednym grafie klucze i drzewo wyboru zwycięzcy dla wszystkich 93 startów. Nie ma wymogu, żeby C naśladował tę dodatkową pracę.
2. **Profile** oblicza 93 koszty raz, a następnie liniowo przegląda wskazany zakres. W wariancie AIM profil wyznacza [profile.aim](profile.aim), a JS odczytuje wyniki Wasm i wybiera minimum.
3. **Index** buduje dodatkowo tablicę minimów bloków długości 1, 2, 4, …, 64. Dwa nakładające się bloki o długości największej potęgi dwójki mieszczącej się w pytaniu pokrywają cały przedział. Wystarczają dwa odczyty do rozstrzygnięcia zapytania. Po stronie AIM indeks i zapytania obsługuje JS. W C obie fazy wykonuje C.

## Wyniki

Mediana w mikrosekundach na **cały dzień z Q zapytaniami**. Każdy pomiar obejmuje przygotowanie profilu i indeksu, jeśli dany wariant ich używa. W tabeli mniejsze wartości są lepsze.

| Q | C direct | C profil | C indeks | JS direct | JS profil | JS indeks | AIM direct | AIM + JS profil | AIM + JS indeks |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,0148 | 0,0361 | 0,0735 | 0,0603 | 0,1865 | 1,1809 | 0,1899 | 0,2361 | 1,1760 |
| 4 | 0,0668 | 0,0503 | 0,0727 | 0,3565 | 0,2685 | 1,3553 | 0,6546 | 0,2962 | 1,3076 |
| 16 | 0,3709 | 0,1940 | 0,0920 | 1,5631 | 0,8320 | 1,3834 | 2,4625 | 0,8752 | 1,3713 |
| 64 | 1,7197 | 1,0330 | 0,1788 | 6,4703 | 2,7711 | 1,5807 | 9,3180 | 2,7984 | 1,7057 |
| 256 | 7,0219 | 4,0914 | 0,5038 | 25,3141 | 11,1453 | 2,9965 | 38,2953 | 11,1633 | 2,8172 |
| 1024 | 28,3539 | 16,4000 | 1,7875 | 100,7781 | 41,5930 | 8,1344 | 154,3555 | 42,2273 | 7,5508 |

Przy 1024 pytaniach hybryda z indeksem była około **20,4 razy szybsza od AIM direct**. Zdołała wyprzedzić C wykonujący każdorazowe przeszukanie, ale **C z indeksem było około 4,2 razy szybsze od hybrydy**. W każdej badanej wielkości Q wygrał któryś wariant C. Względem JS z indeksem hybryda wygrała 9 z 15 rund dla Q = 1024, więc mała różnica median nie wystarcza do wniosku o trwałej przewadze. Przy Q = 1 przygotowanie indeksu było kosztowniejsze od prostego rozwiązania. Praktyczny wniosek dla AIM to rozdzielenie stałej analizy danych od wielokrotnie zmienianych zapytań.

## Metoda i granice

- Intel Core Ultra 5 226V, Windows x64, Node 24.18.0, pojedynczy wątek obliczeń. GCC 16.2.0 MinGW-w64 z `-O3 -march=native -std=c11 -shared`. Kompilator potwierdził wektoryzację pętli m.in. wektorami 32-bajtowymi. [Kod C](native.c) jest ładowany przez Node-API. Wszystkie warianty mierzy [ten sam proces JS](bench.mjs). C ma jedno wywołanie na 128 wierszy. AIM wywołuje standardowy moduł jednej ramki raz na pytanie w wariancie direct albo raz na wiersz w dwóch pozostałych.
- Mierzymy od przekazania gotowego wejścia w pamięci po gotową tablicę odpowiedzi. Koszty wywołań, kopiowania do Wasm, odczytu z Wasm, przygotowania i przeszukiwania tablic są wliczone. Poza czasem pozostają wytworzenie wejścia, wcześniejsza alokacja bufora wyników, weryfikacja odpowiedzi, pliki i interfejs. To przepustowość partii, a nie czas jednego ręcznego kliknięcia.
- Dla każdego Q mamy 128 serii, koszt 0–254 i prawdopodobieństwo blokady 1/20. Dwa końce zakresu losowane osobno i porządkowane. Ziarno 170317. Rozgrzewka i kalibracja liczby powtórzeń, potem 15 rund o zmienianej kolejności. Bufory wejściowe są wielokrotnie czytane z pamięci. Profile i indeksy są odtwarzane przy każdym przebiegu, bez przechowywania wyników poprzedniej partii.
- Wszystkie dziewięć wariantów zgodziło się z prostym obliczeniem na 262 144 przypadkach granicznych obejmujących wszystkie bajtowe pary końców dla czterech profili oraz 174 720 zapytaniach podstawowej próby. W każdej rundzie sprawdzamy ostatni wynik każdej metody. Dodatkowe testy sprawdzają oba modele SafeTensors i ONNX na 512 seriach.
- Jednorazowe obserwacje przygotowania wyniosły ok. 75 ms importu kompilatora Python, 156 ms budowy direct i 29 ms budowy profilu, 338 ms budowy wspólnego modułu C. AIM tworzył jednocześnie ONNX, SafeTensors i Wasm. Ładowanie gotowych modułów w tym procesie trwało ok. 2,44 ms dla C oraz 0,72 i 0,52 ms dla Wasm. To próby startu w jednym środowisku bez kontroli pamięci podręcznej. Nie dodajemy ich do median gorącej pętli.
- [Pełny zapis](results.json) zawiera obserwacje, kolejność, liczbę wywołań, p95 i szczegóły kompilacji. Dla tylko 15 rund p95 obliczane metodą najbliższej rangi jest najwyższą obserwacją. Dla Q = 1024 wyniosło 10,00 µs w hybrydzie z indeksem i 2,16 µs w C z indeksem. Wyniki jednej maszyny mogą się zmienić wraz z obciążeniem, kompilatorem i rozkładem zapytań.

## Powtórzenie

Potrzebne są zależności AIM, GCC, Node.js i lokalne nagłówki Node-API zgodne z wersją Node. Na Windows x64 skrypt szuka `include/node/node_api.h` i `x64/node.lib` w katalogu wersji w pamięci podręcznej node-gyp. Zmienna środowiskowa `NODE_ROOT` pozwala wskazać katalog zawierający te podkatalogi. Na Linuksie domyślną lokalizacją jest prefiks instalacji Node. Skrypt nie pobiera plików. Uruchom z katalogu projektu.

```console
python -B demos/lab17/build_windows.py
python -B demos/lab17/bench.py --check
python -B demos/lab17/bench.py --output moja-proba.json
```

W tym katalogu `build_windows.py` oznacza okna czasowe. `build.py` buduje oddzielną aplikację do nagrań. Strona audio nie wymaga GCC ani Node.
