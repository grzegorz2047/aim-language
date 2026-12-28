# Wymień źródła i sprawdź, co się zmieni

Przewoźnik przekierował paczkę z Rynku na Lipową. O 18:15 nowy punkt będzie już zamknięty. Poniżej sprawdzisz wpływ powiadomienia na wynik [programu Paczka](paczka-22.md). Ćwiczenie korzysta z lokalnych, fikcyjnych danych.

## 1. Przygotuj dwie wersje

W katalogu repozytorium po instalacji AIM wykonaj poniższe polecenia. Generator tworzy nowe katalogi, dlatego użyj wolnych nazw.

```sh
python demos/paczka22/scenarios.py moj-odbior --case 1 --variant 0
python demos/paczka22/scenarios.py nowe-dane --case 1 --variant 1
aim bind moj-odbior/binding.json --set przyjazd=18:15
```

Na początku odpowiedź brzmi „Tak, zdążysz”. Punkt Rynek 8 jest otwarty do 20:00. Termin odbioru mija o 19:30.

## 2. Obejrzyj podgląd

```sh
aim sources replace moj-odbior/manifest.json zmiany --file nowe-dane/zmiany.csv
```

Podaj ścieżkę do **manifestu źródeł**, identyfikator z jego listy `sources` i tabelę CSV albo JSON. Podgląd pozostawia pliki bez zmian. Otrzymasz JSON z polem `saved` równym `false`. Opcja `--json` mieści wynik w jednym wierszu.

| Pole | Co sprawdzić |
|---|---|
| `sources[].previous` i `sources[].source` | Dotychczasowy i proponowany wpis manifestu, w tym ranga, zakresy, uprawnienia, skrót i daty. |
| `sources[].metadata_changed` | Które spośród `rank`, `scopes`, `can_replace`, `checked` i `expires` zmienią się po zatwierdzeniu. |
| `sources[].compared` | Czy program odnalazł poprzednią kopię ze zgodnym skrótem. |
| `sources[].rows` | Wszystkie proponowane wpisy źródła. |
| `changes` | Różnice według pary `source_id` i `id`. Nowy wpis ma `before: null`, usunięty ma `after: null`. |
| `messages` | Ważne informacje, m.in. o pustej tabeli lub braku poprzedniej kopii. |
| `token` | Kod zatwierdzenia dokładnie tej wersji, z tymi opcjami i datą sprawdzenia. |

Odszukaj w `changes` wpisy `P2` i `T2`. Pierwszy wybiera Lipową 4, drugi potwierdza termin dla tego właśnie punktu. Jeżeli zabraknie `T2`, nie wolno przenosić terminu z Rynku.

**Uwaga na `compared: false`.** Jeśli stary plik zniknął albo został zmieniony w miejscu, AIM nie wie, co usunięto. Dla tej tabeli nie pokaże różnic. Zanim potwierdzisz, sprawdź wszystkie wpisy w `rows` lub odtwórz poprzednią kopię i ponów podgląd.

## 3. Zatwierdź i sprawdź wynik

Jeżeli akceptujesz oba wpisy, przepisz wartość `token` zamiast `KOD`.

```sh
aim sources replace moj-odbior/manifest.json zmiany --file nowe-dane/zmiany.csv --confirm KOD
aim bind moj-odbior/binding.json --set przyjazd=18:15 --json
```

Wynik `[3, 2]` oznacza spóźnienie na Lipową 4. W `evidence` sprawdź `P2`, `L1`, `L2` i `T2`. Wcześniejszy plik `zmiany.csv` pozostaje na dysku. Manifest wskazuje teraz nową kopię. Aby wrócić do dawnych wpisów, ponownie wykonaj podgląd i zatwierdzenie z `--file moj-odbior/zmiany.csv`.

## Wymień kilka powiązanych tabel

```sh
aim sources replace moj-odbior/manifest.json paczka --file nowe-dane/paczka.csv --also zmiany=nowe-dane/zmiany.csv --days 30 --days zmiany=14
```

Każde `--also ID=PLIK` dodaje do zestawu kolejne istniejące źródło. Zweryfikuj wszystkie pozycje i powtórz całe polecenie z `--confirm KOD`. Wszystkie odwołania `replaces` muszą być poprawne w wyniku końcowym. Dzięki temu możesz jednocześnie przenieść wpis między plikami lub poprawić źródło i odwołania do niego.

- Bez opcji AIM zachowuje rangę, zakresy, uprawnienia `can_replace` i termin `expires`. Nowe `checked` to lokalna data podglądu. Po zmianie dnia potrzebny jest nowy podgląd.
- `--rank 7` ustawia rangę głównej tabeli w zakresie 0–127. Powtórzone `--scope A --scope B` ustala jej pełną listę zakresów. Zakres bez wpisów może być istotny.
- `--days 30` przedłuża ważność głównej tabeli do daty przypadającej za 30 dni od dzisiaj. `--days zmiany=14` ustala termin dla wskazanego źródła. Zakres opcji to 1–365 dni. Każde przeterminowane źródło w zestawie wymaga nowego okresu.
- Powtórzenie identyfikatora, błędna data, niezgodna jednostka, nieznany warunek w zadeklarowanym słowniku lub błędne `replaces` przerywają podgląd. Sam nagłówek CSV usuwa wszystkie wpisy z tabeli.
- Zmiana kolejności wierszy lub końców linii może zmienić SHA-256 bez zmiany wpisów. Zaktualizuj każde odwołanie `ID@SHA256` do takiego pliku. Komunikat wskazuje wpisy, które trzeba poprawić.

## Co zrobić po odmowie

| Sytuacja | Działanie |
|---|---|
| Inny kod, dokument, manifest lub opcje | Powtórz podgląd na aktualnych danych i ponownie porównaj zmiany. |
| Brak lub zmiana innego pliku | Odtwórz właściwą kopię albo dodaj tabelę do zestawu przez `--also`. |
| Niepotwierdzony tekst lub przeterminowane źródło poza zestawem | Wymiana pozostałych tabel jest możliwa. Przed użyciem wyniku przejrzyj także ostrzeżenia. |
| Tekst `.txt` | Użyj [procedury zatwierdzania cytatów](zrodla-19.md). Wymiana tabel nie zastępuje tekstu. |
| Obca zawartość pod nazwą kopii | Sprawdź plik. AIM zachowuje go bez zmian. Identyczną kopię wykorzysta ponownie. |

Polecenie `aim sources replace` zwraca kod 2 przy odmowie. W czasie zapisu AIM przygotowuje pełne kopie w katalogu projektu i aktywuje je pojedynczą podmianą manifestu. Katalog projektu musi pozwalać na tworzenie plików oraz podmianę manifestu. Kopie historyczne pozostają w katalogu. Zadbaj o ich prywatność przy udostępnianiu projektu.

## Ten sam mechanizm w asystencie

W [projekcie Dojazd](fakty-21.md) podaj plik `.aim`. Przykład wyświetla podgląd obu powiązanych tabel.

```sh
aim assistant add-source demos/dojazd21/dojazd.aim plan --file demos/dojazd21/plan.csv --also zmiana=demos/dojazd21/zmiana.csv
```

Przy aktualizacji istniejącego źródła ustawienia pozostają bez zmian, chyba że podasz opcje. Nowy główny identyfikator w `add-source` tworzy źródło z domyślną rangą 1, ważnością 7 dni i zakresami z wierszy. Przy nowej pustej tabeli podaj zakres jawnie. Dodatkowe tabele wskazane przez `--also` muszą już należeć do projektu.

Testy uruchomisz poleceniem `python -W error -m unittest tests.test_replace221 tests.test_facts21 tests.test_replace22`.
