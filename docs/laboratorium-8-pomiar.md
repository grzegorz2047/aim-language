# Dublety · Pomiary AIM i natywnego C

**Zoptymalizowane C było najszybsze dla każdej badanej partii.** Przy 4096 parach zwykły graf AIM potrzebował 3,595 ms na klasyfikację, ręczna specjalizacja ONNX 1,430 ms, a C z AVX-VNNI 0,167 ms. Specjalizacja przyspieszyła sam graf 2,51 razy i wyprzedziła słabszy wariant C. Nadal była około 8,6 razy wolniejsza od szybszego C.

[Instrukcja aplikacji](laboratorium-8.md) · [Jakość wskazań](laboratorium-8-badanie.md) · [Surowe czasy](../examples/lab8/results.json) · [Skrypt pomiarowy](../examples/lab8/bench.py) · [Kod C](../examples/lab8/reference.c)

## Najpierw cały program

Dla sześciu demonstracyjnych plików PNG program porównał 15 par i wskazał siedem do przeglądu. Skan obejmował odczyt katalogu, dekodowanie i pomniejszanie obrazów, przygotowanie cech, obliczenia grafu, kontrolę szczegółów i złożenie raportu w pamięci. Silnik i biblioteki były już załadowane. Bez okna i zapisu pliku wynikowego. Po rozgrzewce wykonałem dziewięć powtórzeń ze zmienną kolejnością obu metod. Cały raport był identyczny.

| Przygotowanie cech dla AIM | Mediana | Środkowe 50% |
|---|---:|---:|
| NumPy | 118,80 ms | 109,24–132,83 ms |
| Natywne C | 120,45 ms | 112,34–125,36 ms |

Na małym zestawie nie widać stabilnej przewagi kodu C przygotowującego cechy. Przy takiej liczbie plików można pominąć kompilację i użyć `--engine numpy`. To pomiar obu trybów aplikacji z tym samym modelem AIM. Dalsze tabele izolują natywną implementację samej decyzji.

## Te same gotowe rekordy

Mediany w mikrosekundach za całą partię. Każdy wariant dostaje to samo `uint8[B,128]` i zapisuje pełne `uint8[B,1]` oraz `length` i `status` w `int64[B]`.

| Liczba par B | Wykonania | AIM ONNX | ONNX całkowity | C z pętlą po kolumnach | C AVX-VNNI |
|---:|---:|---:|---:|---:|---:|
| 1 | 257 | 62,3 | 46,1 | 3,4 | **2,7** |
| 128 | 41 | 158,6 | 79,5 | 39,7 | **9,2** |
| 2048 | 25 | 1694,8 | 687,7 | 827,6 | **103,5** |
| 4096 | 25 | 3594,8 | 1430,2 | 1811,3 | **166,7** |
| 16384 | 17 | 16465,7 | 4937,0 | 5514,0 | **735,6** |

Przy B = 4096 środkowe połowy wyników wynosiły odpowiednio 3093,3–4360,3 µs, 1248,7–1808,2 µs, 1298,3–2533,0 µs i 124,2–207,1 µs. Zakresy drugiej i trzeciej metody nachodzą na siebie. Przewaga mediany nad C z pętlą zależy od konfiguracji i obciążenia komputera.

## Od dwóch opisów obrazu do wyniku

Wejściem jest wspólna tablica `uint8[384,256]` zawierająca opisy obrazów oraz lista indeksów `uint32[B,2]`. W każdym powtórzeniu kody muszą być identyczne jak w poprzednim porównaniu. Do czasu wchodzi już obliczenie różnic między obrazami. Ostatni wariant może od razu wykorzystać każdą tak obliczoną parę.

| B | C + AIM | C + ONNX całkowity | C w dwóch etapach | C w jednym przebiegu |
|---:|---:|---:|---:|---:|
| 1 | 78,8 | 53,5 | 4,4 | **3,2** |
| 128 | 163,1 | 122,0 | 14,8 | **13,5** |
| 2048 | 1846,6 | 703,8 | 142,1 | **128,8** |
| 4096 | 4005,6 | 1364,9 | **250,3** | 259,8 |
| 16384 | 15615,0 | 6161,0 | **814,5** | 987,0 |

To osobne pomiary. Pojedyncza mediana dwóch etapów może wyjść niższa od pomiaru jednego z nich wskutek wahań pracy komputera. Różnicy czasów obu tabel nie używam do szacowania kosztu przygotowania.

## Dlaczego wyniki są porównywalne

- **Standard** to plik [pairs.onnx](../examples/lab8/pairs.onnx) skompilowany z [pairs.aim](../examples/lab8/pairs.aim). Tak działa aplikacja w trybie ONNX. Używa wyuczonych parametrów w postaci całkowitych wartości zapisanych jako float32.
- [Eksperyment ONNX](../examples/lab8/integer.py) ręcznie przepisuje ten konkretny graf. Używa `MatMulInteger` dla pierwszej warstwy oraz różnicy dwóch końcowych ocen. Druga klasa wygrywa, jeśli jej wynik jest ściśle większy. W remisie zostaje pierwsza. Jest to osobna próba w skrypcie pomiarowym. Kompilator obecnie nie generuje tego wariantu.
- Obie implementacje C mogą korzystać z tych samych całkowitych wag i różnicy ocen. Wersja `classic` układa macierz tak, by kompilator mógł wektoryzować 24 równoległe sumy. Wersja `optimized` pakuje po cztery wagi i na badanym procesorze używa instrukcji AVX-VNNI. Dla CPU bez nich kod oferuje wariant AVX2 oraz przenośne pętle. C rozpoznaje zerowy rekord bez wywoływania sieci. Wszystkie implementacje mają tę samą regułę dla zerowego rekordu i danych poza zakresem. Żadna nie korzysta z gotowej tablicy odpowiedzi dla albumu.
- Wektor wejściowy ma 128 liczb do 63. Wagi mają moduł do 8, wyraz wolny pierwszej warstwy do 8192, drugiej do 131072. Każda pierwotna ocena mieści się w granicy `24 × 8 × (128 × 63 × 8 + 8192) + 131072 = 14 090 240`. Liczby całkowite do tej wartości są dokładne w float32. W specjalizacji porównujemy różnicę ocen z progiem. Dla dostarczonych wag ograniczenie sumy modułów iloczynów z różnicą wag wynosi 878 272. Obliczamy je jako sumę modułów współczynników różnicy pomnożonych przez maksymalne aktywacje ukryte. Po pomiarze dodałem kontrolę tej granicy podczas przygotowania specjalizacji dla innych wag. Zapisany czas jej budowy nie obejmuje tej dodatkowej kontroli. Graf wykonawczy pozostał ten sam.
- [Generator](../examples/lab8/train.py) tworzy 128 obrazów, ich 128 wariantów ze zmianą ekspozycji i szumem oraz 128 kopii. W cyklu 16 pozycji przypada 12 innych scen, trzy warianty i jedna kopia. Każda runda korzysta z nowego losowania indeksów i przetasowania kolejności metod. Ziarno startowe 8807. Taki rozkład ułatwia sprawdzenie wszystkich kodów. Częstość rzeczywistych kopii zależy od kolekcji.
- Po trzech rundach rozgrzewki porównano **437 633 wyniki na metodę**. Po każdym wywołaniu każdy bajt odpowiedzi, długość i status zostały sprawdzone z niezależnym obliczeniem obu ocen w int64. Dla wariantów materializujących cechy sprawdzono też identyczność 128 bajtów każdego rekordu. Dane, kontrola poprawności i czyszczenie wyników nie wchodzą do czasu.
- W tabelach obliczeniowych obie strony mają wcześniej przypisane bufory. Mierzone są pojedyncze wywołania z Pythona przez ONNX Runtime z `io_binding` lub `ctypes`. Dla małych partii uwzględnij koszt tych różnych interfejsów.

## Uruchomienie i odtworzenie

Pomiar na Windows 11, Intel Core Ultra 5 226V, Python 3.14.6, NumPy 2.5.5, ONNX Runtime 1.32.0 i GCC 16.2.0 MinGW. Jeden wątek obliczeniowy. GCC używał `-std=c17 -O3 -march=native -Wall -Wextra -shared -fPIC`. Z aktywnego środowiska AIM uruchom polecenie z nową nazwą pliku. Dodaj `--short` do krótkiej kontroli jednej wielkości partii.

```powershell
python examples/lab8/bench.py --out moj-pomiar.json
```

Jednorazowa budowa biblioteki C zajęła 2003,07 ms, załadowanie 37,40 ms i przygotowanie wag w pamięci 0,28 ms. Wczytanie gotowego grafu AIM z bufora wraz z kontrolą i przygotowaniem sesji zajęło 15,48 ms. Zbudowanie specjalizacji trwało 24,45 ms, a wczytanie jej sesji 2,56 ms. Są to pojedyncze obserwacje. Kompilacja C ze źródła i otwarcie dostarczonego grafu to różne operacje. Pomiar nie obejmuje treningu, kompilacji źródła AIM ani startu interpretera. Wersja C aplikacji dla każdej nowej sesji buduje bibliotekę tymczasową i ładuje zwykły graf AIM.
