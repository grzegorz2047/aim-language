# AIM 22.0 · Decyzja na podstawie kilku dokumentów

[Otwórz symulację odbioru paczki](https://grzegorz2047.pl/aim-language/paczka22.html) · [Przejdź do kursu](https://grzegorz2047.pl/aim-language/kurs.html#paczka22) · [Pobierz pliki projektu](../demos/paczka22)

Wpisz **18:15** i sprawdź wynik. Następnie wybierz przekierowanie na Lipową 4. Godzina przyjazdu pozostaje ta sama. Zmieniają się miejsce, źródło potwierdzające termin i godziny otwarcia. Porównaj dowody po obu stronach zmiany. Wszystkie dane w przykładzie są fikcyjne.

## 21.1 · Dostarcz dane zwykłemu programowi AIM

Po [instalacji](cli.md) wykonaj w katalogu repozytorium

```sh
aim bind demos/paczka22/binding.json --set przyjazd=18:15
aim bind demos/paczka22/binding.json --set przyjazd=19:30 --json
```

Na Rynku o 18:15 zdążysz. O 19:30 jest już za późno, choć punkt działa do 20:00. Pole `decision` równe `HIT` mówi, że program wykonał obliczenie. Odpowiedź na pytanie o odbiór znajdziesz w `message` i `output`. Przy braku potwierdzenia program pomija obliczenie i zwraca `output` równe `null`.

Zacznij własny projekt od [rekordu Odbior](../demos/paczka22/odbior.aim). Nadaj każdemu polu typ, jednostkę i zakres. W [pliku wiązania](../demos/paczka22/binding.json) wskaż, które pola mają pochodzić od człowieka, a które z dokumentów. `via` pozwala wykorzystać potwierdzony punkt jako przedmiot odczytu godzin otwarcia. `when` uzależnia termin tej paczki od aktualnego punktu. [Przewodnik po wiązaniu](paczka-22.md) zawiera schemat, przykłady i ograniczenia dat.

## 21.2 · Wybierz, co chcesz poprawić

| Potrzeba | Gdzie wprowadzić zmianę | Jak ją wycofać |
|---|---|---|
| „Książeczkę” oznacza książkę | `/naucz książeczkę` w terminalu albo `aim assistant form` | `undo` ostatniej lekcji lub `forget` wybranej formy |
| „Dokąd zanieść” oznacza pytanie o miejsce | `aim assistant learn` z nazwą celu | `undo` lub `forget` |
| Po remoncie zmieniło się miejsce zwrotu | `aim assistant add-source` z nową wersją tabeli | Wczytaj i zatwierdź wybraną wersję źródła |

[Przećwicz trzy zmiany na kopii biblioteki](odswiez-22.md). Zatrzymaj się na podglądzie, by odrzucić propozycję. Gdy zatwierdzisz zmianę dokumentu, cofnięcie lekcji pozostawi nowy fakt w mocy.

## 21.3 i 21.4 · Sprawdź, co uczeń potrafi po 20 lekcjach

```sh
python demos/poprawki22/badanie.py --question "Czy mogę odebrać paczkę dla brata?"
python demos/poprawki22/badanie.py --details
```

W aplikacji z deklaracją `assistant` parametr `--shadow` w `ask` lub `chat` włącza eksperymentalną sugestię celu po nierozpoznanym pytaniu. Podpowiedź nie uruchamia odczytu. W czacie wybierz cel przez `/cel` albo odrzuć go przez `/nowy`. Ochrona osób i przeczeń działa przed próbą podpowiedzi.

W oddzielnej próbie syntetycznej uczeń odtworzył 20 z 20 lekcji, ale poprawnie zasugerował cel w 20 z 40 nowych pytań. Reguły wybrane na osobnym materiale uzyskały 27 z 40. Uczeń zasugerował cel w sześciu z 24 pułapek, a reguły w dwóch. Cztery przypadki pogorszenia zatrzymały podmianę. [Raport i protokół](badanie-22.md) opisują również eksport, ponowne wczytanie i cofnięcie partii lekcji. Brakuje jeszcze niezależnej próby z ludźmi, więc nie wiemy, czy podpowiedzi oszczędzają użytkownikom czas.

## 22.0 · Uruchom przykład offline

Pobierz `Paczka.html` z [wydania](https://github.com/grzegorz2047/aim-language/releases/tag/v22.0) albo zbuduj stronę z kodu.

```sh
python demos/paczka22/build.py --output Paczka.html
python -m unittest tests.test_binding22 tests.test_replace22 tests.test_poprawki22
```

Otwórz plik w przeglądarce. Strona zawiera zweryfikowane podczas budowania warianty dokumentów i program Wasm, który oblicza wynik dla wpisanej godziny. Można pobrać wagi ONNX i SafeTensors. Zmiana plików na dysku wymaga ponownego zbudowania strony. Przykład nie łączy się z firmą kurierską. Do sprawdzenia strony w Chromium i Firefoksie użyj `node demos/paczka22/check.cjs Paczka.html` po instalacji Playwright w katalogu `site`.
