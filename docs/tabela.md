# AIM 14.0 • Z tabeli do aplikacji offline

[Porównaj stan ze spisem](https://grzegorz2047.pl/aim-language/tabela.html) · [Zwrot kluczy](https://grzegorz2047.pl/aim-language/klucze.html) · [Odczyty licznika](https://grzegorz2047.pl/aim-language/licznik.html) · [Przykładowe pliki](../demos/tabela/)

Kreator tworzy aplikację do porównania **dwóch nieujemnych liczb dla każdego identyfikatora**. Możesz zestawić nakład z liczbą zwrotów, stan ewidencji ze spisem albo dwa odczyty. Do łączenia dwóch oddzielnych tabel po SKU służy [Półka](../demos/polka/README.md).

## Pierwsze uruchomienie

Z katalogu repozytorium po [instalacji](cli.md) wykonaj

```sh
aim pack --from-csv demos/tabela/spis.csv --preview --json
aim pack --from-csv demos/tabela/spis.csv -o porownaj.html
aim test porownaj.aim porownaj.test.csv
```

1. W podglądzie sprawdź nazwy trzech pól `kod`, `stan`, `spis`, próg 1 i `embedded_rows` równe 0. Zobaczysz też wszystkie trzy syntetyczne wiersze z aplikacji.
2. Otwórz `porownaj.html` bez internetu. Najpierw zobaczysz fikcyjne dane. Kliknij **Otwórz CSV**, wybierz [spis.csv](../demos/tabela/spis.csv). Powinny pojawić się kody 0001, 0002 i 0003.
3. Dwa pierwsze kody mają po 8 sztuk w ewidencji. Odznacz pierwszy wiersz i pobierz raport. Pozostaną 0002 oraz 0003. Wczytanie kolejnego pliku resetuje wybór, także gdy nowy plik ma błędy.
4. Przejrzyj wygenerowany program `porownaj.aim` i osiem testów `porownaj.test.csv`. Strona pozwala dodatkowo pobrać przykład, kod, testy i wagi w formatach SafeTensors i ONNX. Wszystkie pliki wynikowe muszą mieć wolne nazwy.

Problem znikającej drugiej pozycji zgłoszono w [Actual Budget #8464](https://github.com/actualbudget/actual/issues/8464). Nasze ćwiczenie sprawdza to zachowanie na fikcyjnym spisie. Porównanie korzysta z dokładnego klucza tekstowego. Ilość ani kwota nie jest identyfikatorem.

## Własne kolumny

```sh
aim pack --from-csv moje.csv --wizard -o kontrola.html
aim pack --from-csv moje.csv --key SKU --before Ewidencja --after Spis --tolerance 2 --delimiter ";" --preview
aim pack --from-csv moje.csv --key SKU --before Ewidencja --after Spis --tolerance 2 --delimiter ";" -o wynik.html
```

Kreator pokaże nazwy pól i poprosi o trzy numery oraz potwierdzenie. Bez wskazania pól AIM szuka dokładnie `kod,stan,spis`. W tabeli z trzema innymi nagłówkami przyjmie ich kolejność. Domyślny separator to przecinek. Dla arkusza ze średnikami dodaj `--delimiter ";"` także do kreatora. Zapisz CSV w UTF-8. Importuj identyfikatory jako tekst. Liczby całkowite od 0 do 16 777 215 mają do 8 cyfr. Przy pustej ilości, zduplikowanym kodzie, znaku formuły na początku identyfikatora lub nieprawidłowym nagłówku popraw dane źródłowe. Limity wynoszą 8 MiB, 10 000 pozycji, 256 kolumn oraz milion komórek.

**N0** pokazuje, czy nowa wartość jest mniejsza, równa lub większa. **N1** oznacza do sprawdzenia wyłącznie różnice bezwzględne większe niż podany próg. Przy progu 2 różnica 2 zostanie pominięta przez N1, a 3 zostanie wskazana. Porównanie działa równolegle. Raport zawiera trzy wybrane pola i wynik N0 tylko dla zaznaczonych rekordów, także na dalszych stronach. Strona niczego nie wpisuje do ewidencji.

**Przed wysłaniem HTML** sprawdź podgląd. Tytuł i trzy nazwy pól staną się publicznie czytelne dla odbiorcy. Model powstaje ze stałego wzorca i wybranego progu. Kreator nie buduje słownika z komórek. Rzeczywiste wiersze pozostają na urządzeniu, a pobrany raport CSV już zawiera wybrane dane. Po pracy zamknij kartę.

## Wybór z brakującymi danymi

```sh
aim pack demos/tabela/wybor.aim -o oferta.html
aim pack examples/decisions/crate.aim -o skrzynia.html
```

[Otwórz porównanie dwóch ofert](https://grzegorz2047.pl/aim-language/wybor.html). Wpisz 80 w pole `cena`. Drugą ofertę stanowi 50 plus dostawa. Zostaw `dostawa` puste, by zobaczyć, kiedy wybór się zmieni. Przy koszcie 29 wygra propozycja 1. Przy 30 obie wygrywają i program pokazuje najpierw 0.

W WebAssembly działa sprawdzanie warunków i kosztu każdego kandydata. JavaScript łączy wyniki i oblicza pytanie dla brakujących pól. Obsługiwane są pełny zakres, lista i `top` dla sieci, których obliczenia są wystarczająco dokładne. [Pola z pytajnikiem](braki.md) wymagają pełnego zakresu i do 65 536 par uzupełnienie–kandydat. Pusty zakres po sprawdzeniu warunku powoduje komunikat. Przy starcie porównujemy wyniki z wykonawcą SafeTensors.

## Powtarzanie testów

```sh
python -m unittest tests.test_pack14 tests.test_pack
cd site
npm ci --ignore-scripts
npx --no-install playwright install chromium firefox
npm run build
node ../tools/pages_15.mjs
```

Testy obejmują identyczność plików po zamianie prywatnych danych, granice liczb, zachowanie starego pliku przy kolizji, odznaczanie wierszy, pełny zakres, listę, sieć, progi, remisy i uszkodzony moduł. Testy dotyku używają emulacji.
