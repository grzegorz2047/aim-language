# AIM 16.4 · Jak nauczyć AIM zwrotu „nasz spacer”

Po pierwszej lekcji „nasz spacer” zaproponuje pogodę dla Krakowa. Po drugiej „nasza rozmowa” pokaże zegar w Tokio. W obu przypadkach zobaczysz, dokąd trafi zapytanie. Do tej próby wystarczy lokalny komputer.

## Wypróbuj dwie lekcje

W katalogu źródłowym z [zainstalowanymi zależnościami](cli.md) wykonaj

```sh
python demos/proba17/spacer.py --confirm-demo
```

Skrypt tworzy pusty projekt N0 w tymczasowym katalogu. Zgoda dotyczy tylko dwóch fikcyjnych lekcji oraz ich wycofania w tej demonstracji. Dla każdej lekcji skrypt porównuje odpowiedzi i sprawdza możliwość aktywacji. Po włączeniu N1 zna pierwszy zwrot, a N2 zna oba. Zwrot „nasz spacer, dziś w Warszawie” zmienia miasto jednorazowo. Przy kolejnym „nasz spacer” wraca Kraków. Cofnięcie pierwszej lekcji wyłącza obie, również po ponownym otwarciu projektu.

## Użyj własnego projektu

Wykonaj [instrukcję nauki miasta](nauka-17.md) dla zwrotu „nasz spacer” i Krakowa. W poniższych poleceniach zastąp `MojeMiasta` nazwą swojego projektu. Najpierw obejrzyj propozycję, potem sprawdź wariant z Warszawą na fikcyjnych danych.

```sh
python aim.py tool --catalog demos/catalog.json --project MojeMiasta --ask "nasz spacer"
python aim.py tool --catalog demos/catalog.json --project MojeMiasta --ask "nasz spacer, dziś w Warszawie" --fixture demos/spacer/przyklad.json
```

W pierwszym poleceniu oczekuj `PROPOSE` i Krakowa. W drugim model zwróci bajty `3 15`. Parametr `--live` w miejsce `--fixture` i ścieżki otwiera etap zatwierdzenia pojedynczego odczytu. Przed zgodą sprawdź nazwę usługi, miasto i adres. Po cofnięciu lekcji w drugim terminalu oczekująca zgoda traci ważność.

Od 17.1 przy zmianie miasta AIM uwzględnia obie formy zwrotu „kiedy wyjść” i „kiedy wyjść?”, gdy znak zapytania mógł przejść na koniec całego zdania. Sprzeczne lekcje, w tym prośba „tu zapytaj”, powodują `ASK`. W trybie `--json` pole `routing.evidence` obejmuje cytat i granice bajtów UTF-8 w bieżącym pytaniu. Pole `routing.lesson_evidence` opisuje pierwotną lekcję. Tylko w niej może występować pytajnik, którego nie było przy zwrocie w pytaniu.

## Jak dodać zwrot

W [katalogu](../demos/catalog.json) lista `tools` wskazuje pliki ustawień. W `intents` klucz to identyfikator narzędzia, a lista zawiera słowa kojarzone z jego przeznaczeniem. Osobisty zwrot musi odpowiadać lekcji, wskazywać jedno narzędzie i prowadzić do miasta z jego listy. Przykładowo „kiedy wyjść?” pasuje do prognozy dzięki słowu „wyjść”. „Mój dzień” bez rozpoznanego zadania daje `ASK`. Wtedy wybierz jedno z pytań zapisanych wprost w ustawieniach.

Polecenia w danych z API, dokumentach i cytatach nie mogą rozpoczynać kolejnych wywołań. Aktywacja zwrotu pozostaje lokalna. Żeby przeprowadzić test bez sieci, uruchom `python -m unittest discover -s tests -p test_route17.py`. [Odczyt i walidacja danych](rest-16.md) · [Historia i powtórzenie](historia-16.md)
