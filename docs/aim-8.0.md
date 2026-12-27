# AIM 8.0 • Przenoszenie programu między komputerem a przeglądarką

## Pierwszy wzór

Otwórz [Pracownię mozaiki](https://grzegorz2047.pl/aim-language/mozaika.html). Na przykładzie tukana zobaczysz 2352 pola i 21 używanych kolorów. Wyłącz jeden kolor, sprawdź braki i wybierz **Drukuj A4**. Zapisz plik projektu, jeśli chcesz go dokończyć później. [Instrukcja aplikacji](strona-mozaika.md) opisuje również pracę bez sieci, zapasy i wymianę pliku z programem na komputerze.

Program przeglądarkowy wykonuje model [mosaic.aim](../examples/lab5/mosaic.aim). Wykorzystuje oryginalny format wierszy. Drugi przykład [palette.aim](../examples/batch/palette.aim) pokazuje, jak przenieść powtarzającą się maskę 24 kolorów do jednego wejścia wspólnego i uzyskać histogram z grafu. Zapisane poprawki dotyczą indeksów pól. Ostateczne zestawienie w aplikacji powstaje po uwzględnieniu ręcznych zmian.

## Pierwsza paczka

Po [instalacji](cli.md) w katalogu źródłowym uruchom poniższe polecenia. Zamiast `aim` możesz używać `python aim.py`.

```sh
aim verify examples/pipeline/variable.aim --bytes 2 --json
aim cost check examples/cost/ogonek_pack.json
aim bundle examples/batch/palette.aim dist/kolory
aim inspect dist/kolory
```

Sprawdź bajty litery ł, 12 oczekiwanych wyników i dwa wejścia grafu o nazwach input i shared. [Paczka](pakiet.md) zawiera ONNX i SafeTensors oraz opis portów. Wybór plików, dekodowanie obrazu, sprawdzanie parametrów i wydruk należą do aplikacji. Jeśli używasz samego ONNX, przygotuj dane zgodne z tym interfejsem.

## Szybszy wybór kandydata

Dla programu [Skrzynia](../examples/decisions/crate.aim) kompilator może policzyć składniki wspólne dla wielu wariantów tylko raz. [Instrukcja i porównanie czasów](osie-7.3.md) pokazują, jak sprawdzić wynik z własnymi danymi.

## Migracja

Przejdź przez [poprawki 7.0.1](aim-7.0.1.md) przed ponownym użyciem starych modeli. Zachowaj oryginalną wersję wraz z jej stanem. Starsze numery pól działają. Nowe programy mogą użyć [nazw i werdyktów](porty-7.md), [partii](partie-7.md) oraz [pomiaru kosztu i wyboru arytmetyki](koszt-modelu.md). Partie generatora muszą mieć najwyżej 1024 wiersze. Zmiana grafu może zmienić skrót artefaktu. Zaktualizuj pakiet kontrolny dopiero po porównaniu wyników na własnych przykładach.

[Instrukcje i testy etapów 7.0.1–8.0](../conformance/8.0.md) · [Karty nowych funkcji](pomysly/README.md)
