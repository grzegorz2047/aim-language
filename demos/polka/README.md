# Półka · kontrola spisu magazynowego

[Uruchom w przeglądarce](https://grzegorz2047.pl/aim-language/polka.html) lub otwórz **[Polka.html](Polka.html)** w przeglądarce. Jeżeli oglądasz kod na GitHubie, pobierz plik na dysk i otwórz go dwuklikiem. Nie musisz uruchamiać serwera, instalować Pythona ani podłączać komputera do sieci. Potrzebujesz przeglądarki z JavaScript i WebAssembly.

## Sprawdź w minutę

Po otwarciu widzisz wynik porównania dwóch sztucznych plików. Jest 11 pozycji, w tym 4 zgodne oraz 7 wymagających sprawdzenia. W jednoznacznych parach brakuje 6 sztuk, a 3 są nadmiarowe.

1. Wpisz w wyszukiwarce `000154`. W magazynie A1 system wskazuje 3 sztuki, podczas spisu zgłoszono 0.
2. Kliknij **Przelicz**. Załóżmy, że ponowne liczenie dało 3 sztuki. Wpisz 3 i zatwierdź. Pozycja zniknie z listy problemów, braki zmaleją do 3 sztuk.
3. W filtrze **Przeliczone** zobaczysz zmieniony wiersz. **Popraw → Przywróć spis** odwraca tę zmianę.
4. Kliknij **Pobierz raport**. Plik obejmuje **wszystkie wiersze**, także poza filtrem. Zachowuje pierwotne ilości, wynik ponownego spisu, aktualną różnicę ze znakiem i numery wierszy źródłowych.

## Własne pliki

Kliknij **Wyczyść dane**. Wczytaj dwa pliki przez **Otwórz CSV** lub wklej ich treść. Pierwsze otwarcie pliku z dysku zastępuje przykład i usuwa drugą przykładową tabelę. Przy ręcznym wklejaniu wymień zawartość obu pól. Kliknij **Porównaj w AIM**. Wzory pobierzesz przyciskami **Próbka CSV** albo z [system.csv](system.csv) i [liczenie.csv](liczenie.csv).

```csv
magazyn;sku;ilosc
A1;0012;8
A1;12;10
B2;"Pasek, czerwony ""L""";4
```

- Oba pliki mają ten sam układ i nagłówek. Można użyć `ilość` zamiast `ilosc`. Dozwolony separator to średnik albo przecinek. Każdy plik może mieć inny separator. Obsługiwany jest UTF-8 z opcjonalnym BOM, pola w cudzysłowach, podwojone cudzysłowy i nowe linie w polach cytowanych.
- Maksymalnie 2 MiB i 10 000 pozycji na plik. Potrzebny jest co najmniej jeden rekord. Magazyn i SKU wymagają od 1 do 100 znaków liczonych jako jednostki UTF-16. Ilość to od 1 do 8 cyfr, od 0 do 16 777 215 całych sztuk. Nie używaj jednostek mieszanych ani różnych chwil granicznych obu spisów.
- Porównujemy parę magazyn i SKU jako tekst. Usuwamy zewnętrzne odstępy, ujednolicamy końce linii i postać Unicode NFC. Uwzględniamy wielkość liter. Kody `0012` i `12` pozostają osobne. Przy imporcie do arkusza wybierz **typ tekstowy** dla magazynu i SKU. Arkusz może inaczej ukryć początkowe zera.
- Jeśli zobaczysz błąd dotyczący kategorii Unicode `Cf`, sprawdź wskazany wiersz i usuń z magazynu lub SKU niewidoczny znak formatujący. Może to być np. znak zerowej szerokości wklejony razem z kodem. Aplikacja nie łączy takich kluczy automatycznie.
- W eksporcie tekst przypominający formułę, np. kod zaczynający się od `=`, `+`, `-` lub `@`, dostaje początkowy apostrof. Sprawdź, czy arkusz go wyświetla i czy kod nadal zgadza się z oryginałem. Raport służy do sprawdzania, nie do automatycznego importu do ERP.

## Decyzje i kolejne liczenie

| Kod AIM | Stan | Znaczenie |
|---|---|---|
| 0 | Zgodne | Obie ilości równe, także dwa jawne zera. |
| 1 | Niedobór | Spis mniejszy niż stan w systemie. |
| 2 | Nadwyżka | Spis większy niż stan w systemie. |
| 3 | Brak spisu | W systemie jest pozycja bez wiersza w spisie. Trzeba policzyć. |
| 4 | Poza systemem | W spisie jest kod nieobecny w systemie w tym magazynie. |
| 5 | Duplikat | Jedna lub obie strony mają wiele wierszy dla tego samego klucza. |

Duplikat ma pierwszeństwo. Aplikacja nie sumuje powtórzonych wpisów. W raporcie znajdziesz numery wierszy i oryginalne ilości z duplikatów. Jeśli dane pochodzą ze skanera pojedynczych sztuk, przed porównaniem przygotuj jedną wiarygodną sumę na klucz. Nierozstrzygnięte duplikaty, pozycje bez spisu i pozycje poza systemem są wyłączone z sum braków i nadwyżek.

Jeżeli masz dokładnie jeden wpis w systemie i kilka w spisie, policz pozycję od nowa i użyj **Przelicz**. Jeden nowy wynik zastąpi w porównaniu wszystkie wcześniejsze wpisy spisu. Wypróbuj to na przykładowym `CZAPKA-12`. Gdy powtórzenie dotyczy systemu, trzeba zweryfikować dane źródłowe.

**Arkusz do przeliczenia** obejmuje niedobory, nadwyżki, pozycje bez spisu i duplikaty, które można tak rozstrzygnąć. Nie ujawnia oczekiwanych ilości. Plik `przelicz.csv` służy wyłącznie do ręcznego liczenia. Przenieś wynik przyciskiem **Przelicz** przy pozycji. **Wczytanie uzupełnionego arkusza jako spisu zastąpi cały dotychczasowy spis**, także dane o pozycjach zgodnych.

Ręczne zmiany blokują ponowne porównanie i zmianę źródeł. Przed edycją pobierz raport. Przycisk **Odrzuć przeliczenia i edytuj dane** wymaga potwierdzenia. Odświeżenie lub zamknięcie karty usuwa stan. Program nie nadpisuje plików źródłowych i nie zapisuje zmian w systemie magazynowym. Pobrany raport jest zwykłym lokalnym plikiem CSV. Zadbaj o miejsce jego zapisania. Aplikacja nie ma kont, synchronizacji, historii wielu wersji ani integracji ze sprzętem RFID.

## Co przeliczyć najpierw

Rozwiń **Ustaw progi**. [Drugi program AIM](kolejka.aim) kieruje do pierwszej grupy brak spisu i różnicę przy zerowym stanie systemowym. Następnie trafiają tam pozycje, które osiągają próg sztuk lub próg procentowy. W tej grupie największa różnica w sztukach jest pierwsza. W wierszu widać przyczynę, a w raporcie również oba progi. Duplikaty i nowe kody wyjaśnij oddzielnie. Pełny [opis reguły i kodów](QUEUE.md) zawiera też przykład uruchomienia w CLI.

1. Przy początkowych progach 3 sztuki i 20% wybierz filtr **Najpierw przelicz**. Dostaniesz 4 pozycje.
2. Ustaw 10 sztuk i 100%. Pozostaną 2 pozycje. Wyższe progi zmieniają kolejność pracy. Liczby rzeczywistych braków i nadwyżek pozostają takie same.
3. **Przywróć progi** przywraca domyślną kolejkę. Arkusz do przeliczenia obejmuje też mniejsze różnice i pozycje wymagające ręcznego liczenia.

Progi są ustawieniami demonstracyjnymi. W tym prototypie wybiera je użytkownik. Nie sprawdziliśmy w sklepie, czy taka kolejność skraca pracę.

## Jaką pracę wykonuje AIM

[spis.aim](spis.aim) koduje reguły porównania. Kompilator AIM buduje otwarte artefakty SafeTensors i ONNX. Z planu SafeTensors powstaje moduł Wasm osadzony w samodzielnym HTML. Dla każdej pozycji i po ręcznej zmianie to Wasm ustala stan i wylicza wartość bezwzględną rozbieżności. Nie ma ścieżki zastępczej w JavaScript. Reguły są deterministyczne i nie wymagają treningu na danych firmy.

Wejście ma osiem bajtów. Dwa pierwsze oznaczają liczbę wierszy systemu i spisu ograniczoną do 2. Kolejne dwie liczby mają po trzy bajty od najmłodszego. Wyjściem jest kod i trzy bajty różnicy. Dla nieporównywalnych pozycji różnica jest niewykorzystywana. JavaScript parsuje CSV, łączy klucze, formatuje znak różnicy i sumuje wyniki. Strona nie ma zależności sieciowych. W polityce CSP połączenia są zablokowane.

## Skąd pomysł

To prototyp własnego narzędzia do procesu, za który firmy już płacą. [Instrukcja Sortly Stock Counts](https://help.sortly.com/stock-counts) opisuje porównanie ilości fizycznych i ewidencyjnych, weryfikację rozbieżności oraz eksport. Dostęp obejmuje m.in. plan Ultra z [płatnej oferty Sortly](https://www.sortly.com/pricing/). Funkcję [ogłoszono 10 listopada 2025 r.](https://www.sortly.com/blog/new-feature-alert-stock-counts/).

Przykład rzeczywistego wdrożenia opisuje [studium przypadku sieci Brownie przygotowane przez Nedap](https://www.nedap.com/en/retail/inventory-engine/education/case-studies/brownie). Pracownicy sklepów wykonywali cotygodniowe liczenie z czytnikami RFID, a oprogramowanie zestawiało wyniki z ERP. Źródła pochodzą od dostawców. Potwierdzają komercyjne zastosowanie takiego procesu. Półka nie była wdrażana ani testowana u tych firm. W przykładach użyto wyłącznie sztucznych danych.

## Odtworzenie i testy

W środowisku AIM uruchom polecenia z katalogu tego narzędzia. Natywny test WebAssembly wymaga Node.js. Do testów w przeglądarkach potrzebujesz lokalnej instalacji Playwright w `site/node_modules` oraz odpowiednich przeglądarek.

```console
python -B build.py
python -B -m unittest -v test_stock test_queue
node check.mjs
node check.mjs --firefox
```

Budowa bez flagi odtwarza modele spis i kolejka w trzech formatach oraz Polka.html. Opcja `--output` generuje wyłącznie wskazany HTML. Po umieszczeniu źródeł w `demos/polka` można wykonać z katalogu projektu

```console
python -B demos/polka/build.py --output dist/site/polka.html
node demos/polka/check.mjs dist/site/polka.html
```

Testy porównują 5392 rekordy spisu i 73 682 rekordy kolejki w trzech formatach z niezależnym obliczeniem. Sprawdzają też działanie bez sieci, kodowanie, duplikaty, rozróżnienie zera i braku, liczby graniczne, eksport i ochronę przeliczeń. Dodatkowy test zmienia skrypt zawierający moduł Wasm i sprawdza blokadę jego wykonania przez CSP przy niezmienionej polityce strony. Szablon page.html wymaga kompilacji. Do użycia służy gotowy Polka.html.
