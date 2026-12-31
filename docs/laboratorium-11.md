# AIM Lab 11 · Rysik po poprawkach użytkownika

Czy wystarczy kilka poprawek, by rozpoznawać inaczej pochylone strzałki i figury, zachowując znane kształty? Sprawdziłem to na [Rysiku z Lab 10](laboratorium-10.md). Po 96 podpisanych przykładach na styl **prosta wymiana prototypu dała więcej trafień i mniej regresji niż aktualizacja dwóch wektorów wag**. Wyniki dotyczą trzech syntetycznych stylów. Nie badano pisma ludzi.

## Spróbuj na jednym znaku

W środowisku AIM uruchom Pythona w katalogu głównym projektu. Poniższe polecenia wczytają pierwszą figurę testową stylu 0. Nie uczestniczyła w dostrajaniu.

```python
from pathlib import Path
from examples.lab11.adapt import shifted
from examples.lab10.strokes import NAMES
from aim_lang.frames.program import FrameProgram

x, y = shifted(0, 11300, 64)
for file in ("lab10/rysik.onnx", "lab11/demo/profile-0.onnx", "lab11/demo/profile-0.safetensors"):
    output, length, status = FrameProgram.open(Path("examples") / file).run(x[:1])
    print(file, NAMES[output[0, 0]], "oczekiwano", NAMES[y[0]])
```

Bazowy Rysik odpowiada „Nie rozpoznano”. Oba dostrojone modele odpowiadają „Plus”. Zmianę cofniesz przez ponowne otwarcie bazowego pliku. Profil jest pełnym, samodzielnym modelem. W katalogu [demo](../examples/lab11/demo/) są dwie wersje każdego z trzech wybranych modeli. Profil 2 pozostaje identyczny bajt po bajcie z bazowym, bo próba walidacyjna nie uzasadniła zmiany.

Aby odtworzyć wszystkie wyniki w konsoli, zapisać osobną kopię profili z raportem i sprawdzić testy, użyj kolejno

```console
python examples/lab11/adapt.py
python examples/lab11/adapt.py -o moja-proba
python -m unittest -v tests.test_lab11_adapt
```

Wybierz nową nazwę katalogu. Program nie nadpisuje istniejących folderów ani modelu w Lab 10. Używa wyłącznie wygenerowanych przykładów i lokalnych wag. Nie włącza profili w witrynie ani aplikacji użytkownika.

## Hipoteza i metody

Hipoteza zakładała, że ograniczona aktualizacja na błędzie zwiększy trafność dla nowego stylu i lepiej ochroni wcześniejsze odpowiedzi niż zastąpienie wzorca. [Kod doświadczenia](../examples/lab11/adapt.py) porównuje trzy ramiona oraz wybór przez walidację.

- **frozen** zachowuje bazowe 208 prototypów w 13 klasach. Klasa 12 to odmowa.
- **replace** po błędzie zastępuje najlepiej pasujący wzorzec z właściwej klasy poprawionym znakiem. Zachowuje kwantyzację Lab 10 oraz wzór na przesunięcie.
- **pa** stosuje wariant uczenia online Passive-Aggressive I inspirowany pracą Crammera i współautorów z 2006 r. [Artykuł w JMLR](https://www.jmlr.org/papers/v7/crammer06a.html) i [rozdział 7 o klasyfikacji wieloklasowej](https://www.jmlr.org/papers/volume7/crammer06a/crammer06a.pdf) opisują regułę aktualizacji z limitem kroku. W tym eksperymencie wybieramy najlepszy prototyp właściwej klasy i zwycięzcę błędnej klasy. Tylko po pomyłce dodajemy do pierwszego wektora wag `τx` i odejmujemy od drugiego `τx`. Przyjmujemy `τ = min(0,06, (25000 + wynik_błędny − wynik_właściwy) / (2‖x‖²))`. Margines i limit to parametry eksperymentu w skali surowych punktów Rysika. Przesunięcia są zamrożone. Reguła z wieloma prototypami w klasie i pomijaniem poprawnych odpowiedzi to adaptacja metody, bez przenoszenia gwarancji z artykułu.
- **selected** symuluje wybór profilu na osobnych zbiorach kontrolnych. Kandydat musi poprawić liczbę trafień dla nowego stylu, popsuć najwyżej 2 wcześniejsze trafienia w panelu ochronnym i nie zwiększyć liczby fałszywych akceptacji. Wygrywa największa liczba trafień walidacyjnych wśród dopuszczonych kandydatów. Przy remisie pierwszeństwo ma prostsza wymiana. Gdy brakuje kandydata, pozostaje oryginał. Funkcja wyboru dostaje wyłącznie metryki kontrolne.

Aktualizacja wymaga etykiety, którą w doświadczeniu podaje generator. Każdy znak przechodzi przez algorytm raz, bez powtórnego treningu i odtwarzania poprzednich przykładów. Python modyfikuje wagi, następnie kompilator AIM buduje [to samo źródło](../examples/lab10/rysik.aim) z kopią zmienionych parametrów w katalogu tymczasowym. Dla każdej próby i metody oba programy AIM przetwarzają 2188 rekordów kontrolnych i testowych. Program porównuje każdą odpowiedź z wyborem z macierzy wag w NumPy oraz sprawdza długość i status. W żadnej próbie nie było rozbieżności. Lab 11 nie wymaga specjalizacji całkowitoliczbowej ani C. Zmienione wagi PA mogą być ułamkowe, więc specjalizacja całkowitoliczbowa z Lab 10 nie ma tu zastosowania.

## Dane i wyniki

Dla każdego z trzech stylów generator pochyla i obraca figury. Parametry w kolejności ścinanie i kąt w radianach wynoszą (0,45, −0,18), (−0,42, 0,24), (0,22, 0,31). Strumień zawiera 8 przykładów na każdą z 12 znanych klas. Ziarna to 11100 + numer stylu dla uczenia, 11200 + numer stylu dla walidacji po 120 znaków i 11300 + numer stylu dla końcowych prób po 768 znaków. Starsze wzory występują we wspólnym panelu ochronnym 260 znaków i osobnym teście 1040 znaków, również z klasą odmowy, ziarna 11001 i 11002.

Tabela podaje trafienia po uczeniu. Dawny test powtarza się dla każdego z trzech profili, więc 3120 odpowiedzi dotyczy **1040 różnych dawnych wejść**. Regresja oznacza zamianę poprawnej odpowiedzi modelu bazowego na błędną, niezależnie od innych napraw.

| Etykiety strumienia | Metoda | Nowy styl / 2304 | Dawne / 3120 | Dawne regresje | Błędne akceptacje bazgrołów / 240 |
|---|---|---:|---:|---:|---:|
| prawidłowe | frozen | 1175 | 3081 | 0 | 39 |
| prawidłowe | replace | 2013 | 3079 | 2 | 41 |
| prawidłowe | pa | 1966 | 3046 | 36 | 74 |
| prawidłowe | selected | 1997 | 3079 | 2 | 41 |
| co szósta błędna | frozen | 1175 | 3081 | 0 | 39 |
| co szósta błędna | replace | 1633 | 3061 | 22 | 44 |
| co szósta błędna | pa | 1673 | 3024 | 58 | 92 |
| co szósta błędna | selected | 1788 | 3074 | 9 | 43 |

W drugim przebiegu etykietę co szóstego znaku przesuwamy o dwie klasy modulo 12, zaczynając od pierwszego. Ocena i walidacja nadal korzystają z właściwych etykiet. To kontrolowane zaburzenie, bez założenia, że użytkownicy tak często się mylą. W obu seriach wybór dla kolejnych stylów to wymiana, wymiana, oryginał. W czystym strumieniu wymiana zmodyfikowała model odpowiednio 30, 24 i 3 razy. W trzecim stylu oryginał już osiągał 117 ze 120 trafień walidacyjnych. Wymiana nie poprawiła tego wyniku. PA uzyskało 118, ale dodało błędną akceptację, więc selekcja pozostawiła profil bazowy. [Raport JSON](../examples/lab11/demo/results.json) zawiera też błędy strumienia mierzone przed ujawnieniem etykiety.

## Wniosek do AIM 12 i 13

Warto dodać oddzielny profil kandydata, porównanie na dawnych i nowych próbkach oraz jawne zatwierdzenie i cofnięcie. Nowa metoda przegrała z prostszą kontrolą przy prawidłowych etykietach. Mały panel ochronny nie wykrywa wszystkich regresji. Przy błędnych etykietach przepuścił profile psujące łącznie dziewięć dawnych odpowiedzi. Bez niezależnych próbek nie należy obiecywać użytkownikowi zachowania dawnej jakości.

Aktualizacja na dwóch wektorach potrafi zmienić częstość odmów, nawet gdy strumień zawiera tylko znane znaki. Kolejny eksperyment powinien objąć obce kształty także w nowym stylu oraz dane od chętnych użytkowników. Wariant wymiany przechowuje przybliżony ślad w wagach. Model dostrojony na prywatnych szkicach również należy traktować jako prywatny.
