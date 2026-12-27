# Pauza · porównanie AIM z C

**C wygrywa samą decyzję we wszystkich rozmiarach partii.** W całym montażu najwięcej daje szybki detektor przerw. Po dodaniu tego samego detektora C do AIM różnica median względem wariantu C spadła poniżej 1 ms w obu seriach, a kierunek różnicy się odwrócił. Wyniki nie potwierdzają trwałej przewagi hybrydy.

[Instrukcja Pauzy](laboratorium-9.md) · [Dane każdej rundy](../examples/lab9/results.json) · [Skrypt](../examples/lab9/bench.py) · [C](../examples/lab9/reference.c) · [AIM](../examples/lab9/gap.aim)

## Od WAV do nowego pliku

Mierzono montaż 30 s syntetycznego WAV PCM16 stereo, 48 kHz, 5 760 044 B. Sygnał z generatora `demo` ma oddzielne odcinki aktywności obu kanałów i cichy szum. Dwie serie mają ziarna 911 i 912. Ustawienia obejmują wszystkie pozycje, próg −48 dBFS, minimum 1000 ms, pozostawienie 501 ms. Każdy wariant wybrał 10 tych samych cięć. W obu seriach wynik ma 2 989 484 B, czyli 15,57 s. Zgodność całych planów i każdego wynikowego WAV z referencją sprawdzano poza pomiarem. Sumy plików zapisano także w JSON.

| Detektor i decyzja | Mediana 1 / 2 w ms | p95 1 / 2 w ms | Szybciej od C w rundach 1 / 2 |
|---|---:|---:|---:|
| C AVX2 + C | 21,064 / 21,825 | 25,785 / 162,658 | — |
| NumPy + AIM ONNX | 28,852 / 28,728 | 37,874 / 41,049 | 1/15 i 5/15 |
| NumPy + AIM SafeTensors | 24,552 / 27,482 | 35,963 / 107,658 | 4/15 i 2/15 |
| C AVX2 + AIM ONNX | 21,243 / 20,853 | 28,706 / 240,182 | 9/15 i 9/15 |

Wariant C korzysta z wyspecjalizowanego skanera opartego na AVX2, wykrywania przejść na maskach bitowych i bezpośredniej arytmetyki całkowitej. Kod obsługuje skrajnie ujemną próbkę PCM. Motywem hybrydy było scalenie porównań obu kanałów w jednym odczycie pamięci i wywołanie grafu raz na partię przerw.

Wspólna otoczka Pythona obejmuje dwukrotny odczyt, kontrolę spójności nagrania, łączenie odcinków, pakowanie rekordów, kontrolę planu i zapis przez plik tymczasowy do nowego WAV. Nie mierzono osobnego programu napisanego w całości w C. Koszty wspólnej części mogą przesłaniać różnice. Plik wejściowy był ponownie używany po rozgrzewce, pamięci podręcznej systemu nie opróżniano, nie wymuszano synchronizacji zapisu z dyskiem. Czas nie obejmuje startu procesu, ładowania modeli, budowy C, GUI, decyzji człowieka i odtwarzania.

## Samo podejmowanie decyzji

Mediana w **µs na partię**, seria 1 / seria 2. Wszystkie silniki przyjmują ten sam spójny bufor `uint8[B,10]`. Zmieniano długość pauzy, obydwa czasy graniczne, częstotliwość, położenie oraz zakres. Zwracają identyczne bajty `uint8[B,7]`, długości i statusy `int64[B]`. C nie wykonuje grafu operacja po operacji. Po sprawdzeniu maski i parametrów od razu liczy oba brzegi. Stosuje wspólne zerowanie buforów i pomija zbędne obliczenia dla odrzuconych rekordów.

| B | C | AIM ONNX | AIM SafeTensors |
|---:|---:|---:|---:|
| 1 | 8,807 / 8,740 | 201,775 / 252,688 | 295,502 / 331,402 |
| 64 | 8,733 / 9,017 | 228,392 / 249,017 | 298,738 / 329,863 |
| 4096 | 64,967 / 60,100 | 2533,800 / 2671,433 | 2277,167 / 2321,700 |
| 65536 | 934,800 / 896,100 | 37635,100 / 43774,600 | 32435,400 / 40663,900 |

Pomiary obejmują wywołanie z Pythona i alokację wyjść. Model AIM używa standardowego FrameProgram z kontrolą portów. C używa ctypes. Dla B równego 1, 64, 4096 i 65536 dzielono czas odpowiednio 40, 24, 3 i 1 wywołania przez ich liczbę. Weryfikowano ostatni wynik każdej grupy. Duże partie to test przepustowości, nie rozkład prawdziwego nagrania.

## Warunki i powtórzenie

27 grudnia 2026 r., Windows 11, Intel64 Family 6 Model 189 Stepping 1, Python 3.14.6, NumPy 2.5.5, ONNX Runtime 1.32.0, GCC 16.2.0 z `-std=c17 -O3 -march=native -shared -fPIC`. Jeden wątek obliczeń na wariant. Po dwóch rozgrzewkach przeplatano warianty w pseudolosowej kolejności, 15 rund na serię. p95 przy 15 obserwacjach oznacza maksimum. Podczas rezerwacji bench-host nie izolowano rdzenia od innych procesów. Widoczne skoki w drugiej serii mają nieustaloną przyczynę.

Osobny, pojedynczy pomiar przygotowania w już uruchomionym Pythonie obejmował kompilację C 833,28 ms, załadowanie DLL 16,04 ms, pierwsze wczytanie ONNX 174,66 ms i następujące po nim SafeTensors 6,65 ms. To obserwacje w jednej kolejności, bez oceny rozrzutu. Ponowny start CLI z `--native-scan` za każdym razem buduje bibliotekę.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python examples/lab9/bench.py -o moja-proba.json
```

Skrypt wymaga GCC i nowej nazwy pliku. Zapisuje kolejność i wszystkie wyniki w mikrosekundach. Do pracy bez GCC wystarczy zwykły [program Pauza](laboratorium-9.md).
