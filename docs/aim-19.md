# AIM 19.0 • odpowiedzi na podstawie wielu dokumentów

[Otwórz kalendarz w przeglądarce](https://grzegorz2047.pl/aim-language/odbior19.html). Zmień „Plan gminy” na „Po zmianach”. Data zmieni się z 4 na 11 stycznia 2027. Wybierz „Sprzeczne źródła”, aby zobaczyć, z czego wynika rozbieżność. Wszystkie dane są fikcyjne.

## 18.1 • użyj wspólnych funkcji

Przenieś kod, który powtarza się w kilku programach, do lokalnego modułu. [Funkcje, zakresy i importy](jezyk-18-1.md) opisują składnię i sprawdzanie typów. Program uruchamiany przez serwer musi nadal spełniać jego ograniczenia.

## 18.2 • wczytaj dane

Po [instalacji](cli.md) otwórz katalog główny repozytorium i obejrzyj [manifest kalendarza](../demos/zrodla19/kalendarz.json). Nazwa zakresu oznacza tutaj ulicę, celem jest termin odbioru, a przedmiotem rodzaj odpadu.

```sh
aim sources review demos/zrodla19/kalendarz.json
aim sources ask demos/zrodla19/kalendarz.json --scope lipowa --intent odbior --subject papier --day 2027-01-01
```

Pierwsze polecenie pozwala skontrolować źródła. Drugie szuka terminu obowiązującego w wybranym okresie. Dzień odniesienia nie musi się pokrywać z dniem odbioru. Zobacz, jak przygotować [własne dokumenty i ich dowody](zrodla-19.md). Przy prozie potrzebne są opisane pola i sprawdzenie człowieka. Samo odczytanie pliku nie oznacza zrozumienia wszystkich wyjątków.

## 18.3 • sprawdź regułę

Sprawdź, co się stanie przy dwóch równorzędnych komunikatach. Wybierz `bio` na Lipowej. Potem wyszukaj `szklo` na Sosnowej, gdzie firma odwołała odbiór.

```sh
aim sources ask demos/zrodla19/kalendarz.json --scope lipowa --intent odbior --subject bio --day 2027-01-01 --json
aim sources ask demos/zrodla19/kalendarz.json --scope sosnowa --intent odbior --subject szklo --day 2027-01-01
```

## 18.4 • rozpoznaj wynik i napisz test

| Decyzja | Co z nią zrobić |
|---|---|
| `HIT` | Pokaż wartość i cytaty z `evidence`. |
| `CLARIFY` | Poproś o brakujące pole. Wypróbuj polecenie bez `--scope`. |
| `ASK` | Pokaż powód odmowy. Nie przywracaj dawnego terminu. |
| `CONFLICT` | Pokaż wszystkie równorzędne dowody i poproś o wyjaśnienie. |

Polecenie `ask` zwraca kod procesu 0 dla każdej prawidłowej decyzji. Przy złych danych lub błędzie użycia CLI zwraca 2. Polecenie `test` zwróci 1, gdy odpowiedź odbiegnie od oczekiwania.

```sh
aim sources test demos/zrodla19/kalendarz.json demos/odbior19/pytania.json
```

W swoim pliku dodaj wiersz do listy [przypadków](../demos/odbior19/pytania.json). W `query` wpisz wartości bez prefiksów `--`. W `expect` umieść `decision` i pola, które chcesz porównać, np. `value`, `reason` lub `claims` z posortowanymi identyfikatorami wpisów. Zmień jedną spodziewaną datę i uruchom test ponownie. W polu `diff` zobaczysz wartość oczekiwaną i rzeczywistą.

## 19.0 • uruchom bez serwera

W [ćwiczeniu](../demos/odbior19/) formularz dostarcza cel, ulicę i dane z ręcznie opisanych wpisów trzech wydawców. Jeden model rozpoznaje wpisaną nazwę, drugi rozstrzyga wynik i zwraca powód oraz maskę użytych źródeł. Przycisk zmiany lekcji przełącza dwie przygotowane wersje ucznia. Funkcję decyzji można sprawdzić osobno i zabrać w pliku HTML.

```sh
aim test demos/odbior19/termin.aim demos/odbior19/termin.test.csv
aim pack demos/odbior19/termin.aim --html --output dist/termin.html
python demos/odbior19/build.py
```

`dist/termin.html` pokazuje sam program reguł z jego polami liczbowymi. `dist/odbior19.html` zawiera gotową aplikację z formularzem, tekstem i przyciskami. Jej mały protokół dotyczy tylko jednego miesiąca. Pełny silnik CLI osobno sprawdza aktualność, uprawnienia, zakresy i dowody. Wczytywanie oznaczonej prozy jest eksperymentalne. Nie przeprowadziliśmy jeszcze próby czasowej z użytkownikami.
