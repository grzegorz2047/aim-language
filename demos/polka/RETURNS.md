# Półka w terminalu • Oddaj tylko policzone pozycje

Zwrot kilku wierszy poprawia wskazane pozycje. Pozostałe zachowują dane z pierwszego spisu. Wykonaj polecenia w katalogu repozytorium AIM, w środowisku z jego zależnościami Python. Program korzysta z dołączonych modeli [spis](spis.aim) i [kolejka](kolejka.aim) w formatach ONNX i SafeTensors. Działa lokalnie. Oryginały, stronę [Półki](README.md) i stan magazynu pozostawia bez zmian.

## Przelicz jedną pozycję

```sh
python demos/polka/returns14.py issue zmiana1
```

Powstanie **nowy** katalog `zmiana1`. W środku znajdziesz `zlecenie.json` z identyfikatorem raportu, `przelicz.csv` z sześcioma pozycjami do sprawdzenia oraz `proba.csv` do opcjonalnej oceny. Drugi arkusz nie jest wymagany do poprawienia spisu. Oba arkusze są bez sugerowanych ilości. Każdy świeżo wydany raport ma własne identyfikatory, nawet gdy używasz tych samych danych.

1. Skopiuj `przelicz.csv` jako `zwrot.csv`. Otwórz jako CSV UTF-8 z separatorem `;`. Wczytaj cztery pierwsze kolumny jako **tekst**, żeby program zachował zera wiodące.
2. Przy magazynie `A1` i SKU `000154` wpisz `3` w kolumnie `ilosc`. Zostaw pustą kolumnę `polka`. Pozostałe wiersze możesz usunąć albo zostawić bez ilości. Zachowaj nagłówek i identyfikatory.
3. Połącz zwrot z oryginałami.

```sh
python demos/polka/returns14.py merge zmiana1 zwrot.csv -o wynik.csv
```

Zobaczysz `rows=11`, `returned=1` i `outstanding=6`. W `wynik.csv` widać wszystkie 11 pozycji. Dla `000154` widać `system=[3]`, `spis=[0]` i `powtorka=3`. Kod `stan_przed` to 1, a `stan_po` to 0. [Kody stanów](README.md) odpowiadają Półce. Liczby ujęte w nawiasy kwadratowe to lista oryginalnych wpisów. Pusta lista oznacza brak pomiaru, `[0]` pomiar równy zero, `[8, 8]` dwa wpisy. Przy braku jednoznacznego porównania `roznica_po` jest pusta.

Każde polecenie `merge` zaczyna od tych samych źródeł. Aby zachować kilka niezależnych części, podaj je łącznie. W celu wycofania zwrotu pomiń go i zapisz nowy wynik. Program odmawia nadpisania pliku.

```sh
python demos/polka/returns14.py merge zmiana1 zwrot.csv druga-czesc.csv -o calosc.csv
```

**Sprawdź odmowę.** Zmień `000154` na `154` albo podaj ten sam uzupełniony arkusz dwukrotnie. Komunikat `ASK` zatrzymuje cały import, kod wyjścia to 2. Dotyczy to również obcego raportu i dwóch odpowiedzi na tę samą pozycję. Pusta ilość z pustą półką oznacza brak odpowiedzi, jawne `0` jest pomiarem.

Gdy rzeczywiście sumujesz niezależne części stanu z różnych półek, nadaj każdej z nich osobny niepusty identyfikator w polu `polka` i dodaj `--separate-shelves`. Przykładowo 1 na półce `L` i 2 na półce `P` dają 3. Zduplikowana nazwa, wpis bez półki obok częściowego wyniku lub suma powyżej 16 777 215 zatrzymują zwrot. Przed sumowaniem sprawdź kompletność półek. Flaga nie sumuje duplikatów pierwotnego spisu.

## Własne pliki

```sh
python demos/polka/returns14.py issue zmiana2 --system stan.csv --count spis.csv --absolute 3 --percent 20 --seed 15
python demos/polka/returns14.py merge zmiana2 wiersze.csv --system stan.csv --count spis.csv -o wynik2.csv
```

Oba oryginały podawaj ponownie do `merge` i `assess`. Zachowaj również `zlecenie.json`. Identyfikator raportu zależy od obu plików, konkretnych modeli, progów, ziarna i nowego oznaczenia sesji. Zmiana nawet kolejności wierszy lub końców linii unieważni dopasowanie. Kolumna `pozycja` wiąże magazyn i SKU z raportem. Weryfikacja służy wykrywaniu pomyłek i nie uwierzytelnia autora pomiaru. Arkusz pobrany ze zwykłego HTML nie zawiera tych identyfikatorów. Zacznij pracę w terminalu poleceniem `issue`.

Format oryginałów to `magazyn;sku;ilosc` lub `magazyn;sku;ilość`. Dopuszczalny jest również przecinek. Wymagane są UTF-8, do 2 MiB i 10 000 pozycji na źródło, 1–8 cyfr ilości, maksymalnie 16 777 215 sztuk. Klucz zachowuje wielkość liter i zera wiodące. Użyj tekstu NFC do 100 znaków bez spacji brzegowych, niewidocznych znaków sterujących i początkowych znaków formuł. Zachowaj prywatność arkuszy i lokalnych raportów.

## Za osobną zgodą sprawdź kolejkę

Arkusz `proba.csv` zawiera pozycje do dodatkowej kontroli w kolejności danych źródłowych. Nadaj kopii nazwę `kontrola.csv`. Wpisz faktyczne wyniki, w tym zera. W ćwiczeniu możesz użyć fikcyjnych pomiarów. Do samej oceny nie potrzeba `merge`. Tę samą odpowiedź przekazuj raz, również gdy wiersz pojawia się w obu arkuszach.

Wykonaj polecenie wyłącznie po wyrażeniu zgody na ocenę tego raportu. Zastąp `ID_RAPORTU` pełnym polem `report` z `zlecenie.json`. Pomyłka w identyfikatorze zatrzyma operację. Zgoda dotyczy jednego wywołania. Nie jest zapisywana jako uprawnienie do kolejnych ocen, nauki, zmiany ilości ani zmiany modelu.

```sh
python demos/polka/returns14.py assess zmiana1 kontrola.csv --consent ID_RAPORTU -o ocena.json
```

- Porównanie obejmuje pierwszych 20 **jednoznacznych niedoborów i nadwyżek** każdej metody lub wszystkie, jeśli jest ich mniej. Brak spisu, duplikaty i kody spoza systemu wymagają oddzielnej obsługi. `rules` oznacza [kolejkę AIM](QUEUE.md) z progami zlecenia. `absolute` sortuje malejąco po bezwzględnej różnicy sztuk. Remisy zachowują kolejność wejścia.
- `first` opisuje wybrany początek kolejki. `missed` obejmuje porównywalne pozycje poza nim. `all` pokazuje całość grupy, `small` pozycje o stanie systemowym do 5 sztuk. `planned` to liczebność grupy, `checked` to otrzymane wyniki, `unknown` to wciąż nieznane. Porównuj `confirmed` z `checked`, pokazując też `unknown`. Braki odpowiedzi nie liczą się jako brak rozbieżności.
- `confirmed` wymaga powtórzenia **kierunku** różnicy, np. ponownego stwierdzenia niedoboru. Powtórzenie dokładnej wielkości nie jest wymagane. `reversed` liczy zmianę kierunku. `discrepancies` obejmuje wszystkie różnice po kontroli. `hidden` pokazuje różnice wykryte wśród pozycji wcześniej zgodnych.
- `random_outside` opisuje osobną próbę do 10 pozycji wylosowanych spoza obu pierwszych dwudziestek przed zwrotami. Obejmuje również pozycje dotąd zgodne. Ziarno służy do powtarzalnego ustalenia próby. Wyników tej grupy nie dodawaj ponownie do `missed`, bo jej część może się tam już znajdować. Przy niepełnym spisie nie znamy rzeczywistej liczby wszystkich pominiętych różnic.

AIM porównuje pierwotny i ponowny spis ze stanem systemowym i wyznacza przyczynę priorytetu. Program Python sprawdza zgodność wyników obu formatów, kojarzy pliki i identyfikatory, porządkuje kolejkę, wybiera próbę i oblicza zestawienia. Ocena zawiera wyniki zbiorcze oraz parametry raportu, bez listy SKU i ilości poszczególnych pozycji. Nie zmienia reguł ani źródeł.

## Powtarzalny przykład, w którym progi przegrywają

```sh
python -m unittest demos.polka.test_returns14
```

W teście `test_complete_comparison_can_disprove_priority` jest 50 fikcyjnych pozycji. Dla 20 stan wynosi 100, a różnica 2. Dla kolejnych 20 stan wynosi 1, a różnica 1. Sześć mniejszych rozbieżności i cztery początkowo zgodne pozycje tworzą pozostałą grupę. Wszystkie ponownie policzono w symulacji.

| Metoda | Potwierdzony kierunek w pierwszych 20 | Potwierdzony kierunek poza nimi |
|---|---:|---:|
| Reguły 3 sztuki lub 20% | 1/20 | 24/26 |
| Wielkość różnicy w sztukach | 18/20 | 7/26 |

W grupie spoza obu czołówek ujawniła się też jedna różnica wśród wcześniej zgodnych pozycji. Przykład celowo sprzyja prostemu sortowaniu i nie przesądza o wyniku w sklepie. W dołączonych oryginałach są tylko cztery jednoznaczne różnice. Obie metody obejmują je wszystkie, więc ten mały zestaw służy do nauki obsługi.
