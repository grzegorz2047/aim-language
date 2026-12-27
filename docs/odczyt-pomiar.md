# Próba odczytu numerów w AIM 5.9 i 6.0

**Zachowujemy jedną propozycję i kontrolę operatora.** Na nowych wzorach cyfr osiem propozycji dało tylko dwa dodatkowe poprawne dopasowania na 2048 numerów, a błędnych przybyło 48. Nawet przy jednej propozycji sam szum dał 193 dopasowania na 2048 prób. Status `MATCH` nie uprawnia do automatycznego przyjęcia zlecenia.

[Instrukcja użytkownika](odczyt.md) · [Skrypt badania](../examples/recognition/study.py) · [Wyniki wszystkich prób](../examples/recognition/results.json)

## Jak odtworzyć próbę

W katalogu AIM uruchom w aktywnym środowisku Pythona poniższe polecenia PowerShell. Pełny pomiar korzysta z lokalnego archiwum `dist/uci-digits.zip` z [Laboratorium 02](laboratorium-2.md). Możesz wskazać inny plik przez `--archive`. Skrypt niczego nie pobiera i wymaga wolnej nazwy raportu.

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
python examples/recognition/study.py -o moja-proba.json
```

Bez archiwum sprawdzisz część dotyczącą obcych obrazów, semantyki rozprowadzanych modeli i zgodności z ONNX.

```sh
python -m unittest tests.test_recognition_study -v
```

Ziarno generatora wynosi 82419. Zamroziliśmy przed pomiarem skalę 256, próg 940000, osiem klas na pole, sześć cyfr z kontrolą Luhna oraz dwie wersje programu. `number` rozważa jeden numer, `review` do ośmiu. Każda wersja korzysta z tych samych wag cyfry z Laboratorium 02. Próg reguluje selekcję na podstawie względnych ocen. Nie oznacza 94% szans prawidłowego odczytu. Więcej propozycji zmienia również tę ocenę, przez co może zmienić status pierwotnego numeru.

## Jak mierzyliśmy błędy

Każdy wiersz tabeli opisuje 2048 formularzy. Kolumny par pokazują liczbę poprawnych i błędnych numerów. Liczymy wyłącznie cały numer z zachowaniem zer wiodących. `CORRECTED` to osobna sugestia dla człowieka i puste wyjście programu. Dla uszkodzonego wydruku oczekujemy odmowy, każda sugestia lub dopasowanie to błąd. Pozostałe przypadki to odmowy.

| Próba | MATCH, jedna propozycja | MATCH, osiem | CORRECTED, osiem |
|---|---:|---:|---:|
| Nowe cyfry siedmiosegmentowe | 1 / 40 | 3 / 88 | 0 / 130 |
| Nowe, błąd wydruku | 0 / 45 | 0 / 86 | 0 / 145 |
| Znane obrazy UCI | 1177 / 0 | 1447 / 3 | 243 / 4 |
| Znane, błąd wydruku | 0 / 21 | 0 / 46 | 0 / 303 |
| Znane, przesunięcie w prawo o piksel | 0 / 39 | 1 / 106 | 0 / 165 |

Próba główna zawiera 128 grup po 16 numerów. Grupa dzieli parametry nowego, syntetycznego kroju siedmiosegmentowego. Jeden numer ma dwa wydruki. W drugim zmieniamy pojedynczą cyfrę na inną, co łamie regułę Luhna. Pomiar sprawdza przeniesienie na inny rodzaj obrazu. Nie dowodzi skuteczności na rzeczywistych dokumentach ani na nowych autorach pisma ręcznego. Próba pomocnicza korzysta ze znanych 1797 obrazów testowych UCI, losowanych z powtórzeniami. Wysokie wyniki tej części nie uzasadniają wdrożenia.

Założyliśmy 98% dobrych i 2% uszkodzonych wydruków. Dla różnicy odsetków `MATCH` między ośmioma propozycjami a jedną losowaliśmy parami całe grupy krojów ze zwracaniem, 2000 powtórzeń, ziarno 82420. Przedziały obejmują percentyle 2,5 i 97,5. Podane wartości dotyczą przyjętej mieszanki, bez sugestii. Udział błędów w rzeczywistym użyciu może być inny.

| Kryterium zmiany domyślnego trybu | Pomiar | Przedział 95% |
|---|---:|---:|
| Dolna granica przyrostu poprawnych dopasowań co najmniej 5 pkt proc. | +0,096 pkt proc. | od 0 do +0,239 |
| Górna granica przyrostu błędnych dopasowań do 0 pkt proc. | +2,337 pkt proc. | od +1,614 do +3,104 |
| Najwyższy odsetek dopasowań na obcych danych do 1% | 9,766% | największy z badanych odsetków |

Nie spełniliśmy żadnego z trzech kryteriów. Nie dobieraliśmy na tej próbie lepszego progu.

## Obce dane i kontrole

| Rodzaj danych, po 2048 prób | MATCH, jedna | MATCH, osiem | CORRECTED, osiem |
|---|---:|---:|---:|
| Losowy szum | 193 | 200 | 289 |
| Rzadkie piksele | 1 | 18 | 3 |
| Przemieszane piksele | 174 | 193 | 463 |
| Obrócone obrazy | 30 | 105 | 88 |
| Jedno pole z szumem | 145 | 199 | 352 |
| Puste pole | 0 | 0 | 0 |
| Wartość spoza zakresu | 0 | 0 | 0 |

W dwóch ostatnich próbach obie wersje zawsze zwracały `BAD_INPUT`. Osobny test bez danych UCI z ziarnem 42 powtórzył problem. Dla 256 losowych obrazów uzyskaliśmy 21 i 23 statusy `MATCH`. Dla 16 jednolitych obrazów o jasnościach od 1 do 16 żadna wersja nie zwróciła `MATCH`. Sama poprawność zakresu pikseli i sumy kontrolnej nie wykrywa obcych danych.

Aby oddzielić wpływ reguły i rozpoznawania cyfr, zastąpiliśmy sieć idealnymi ocenami klas o dużej przewadze. Uzyskaliśmy 2048 poprawnych dopasowań przy dobrym wydruku i zero dopasowań lub sugestii przy uszkodzonym. Sama sieć, bez kontroli i selekcji, odczytała poprawnie 1476 znanych i 6 nowych numerów. Sprawdzenie tylko pierwszych klas i sumy, bez progu, dało przy tym odpowiednio 11 i 198 błędnych dopasowań. Ograniczenie do czterech numerów dało na nowej próbie 3 poprawne i 76 błędnych dopasowań. Osiem numerów przy trzech klasach na pole dało 3 i 87.

Dodatkowo rozpoznawaliśmy cyfry po odległości od średniego obrazu każdej klasy z 3823 przykładów uczących UCI. Z tym samym wyborem do ośmiu numerów metoda dała 1053 poprawne i 19 błędnych dopasowań na znanych obrazach, 4 i 123 na nowych. Na pierwszych 256 znanych formularzach sprawdziliśmy 20 sieci losowych o tej samej budowie, z inicjalizacją He i zerowymi przesunięciami. Na 5120 prób dały 285 błędnych dopasowań, 834 błędne sugestie i ani jednego trafienia. Wcześniejsza kontrola z losowaniem wag i przesunięć z rozkładu normalnego o odchyleniu 1 przekraczała zakres ocen we wszystkich 5120 próbach. Raport zachowuje ją w polu `unscaled`.

## Zgodność i koszt

W 12 próbach, po 2048 formularzy dla każdej z dwóch wersji, porównano wszystkie 11 portów NumPy i ONNX Runtime. Wyniki były identyczne dla 49 152 wierszy. Równość wykonań nie gwarantuje prawidłowego odczytu.

Zmierzyliśmy czas całego wywołania `review` po wczytaniu programu, z pobraniem wszystkich portów. Użyliśmy pięciu wywołań rozgrzewających i 60 mierzonych na jednym wątku CPU. Środowisko to Windows AMD64, Python 3.14.6, NumPy 2.5.5 i ONNX Runtime 1.32.0.

| Wykonanie | Formularzy w partii | p50, µs na partię | p95, µs na partię |
|---|---:|---:|---:|
| NumPy | 1 | 586 | 930 |
| ONNX | 1 | 511 | 649 |
| NumPy | 64 | 4017 | 5295 |
| ONNX | 64 | 4270 | 4864 |

Szczyt pamięci procesu całego badania wyniósł 164,6 MiB, łącznie z danymi i wieloma modelami. Wartość `traced_bytes` z pojedynczego wywołania w raporcie pomija alokacje bibliotek natywnych i nie pozwala porównać całego zużycia RAM. Czasy i pamięć zależą od sprzętu i wersji bibliotek.

Metoda wywodzi się z [prototypu Claude’a](proba-numeru.md). Obrazy w części UCI pochodzą ze zbioru E. Alpaydina i C. Kaynaka, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI, 1998, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Łączenie w formularze i zniekształcenia wykonuje skrypt badania.
