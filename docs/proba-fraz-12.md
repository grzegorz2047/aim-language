# Czy AIM może rozpoznać nowe sformułowanie pytania?

„Ile kosztuje nocleg w Gdańsku?” Obie metody eksperymentalne odczytały **Pensjonat Fala**. Cytat zgadzał się z planem co do bajtu. Cena w ogóle nie występuje w tabeli. AIM 11.0.1 wstrzymał odpowiedź.

To mały eksperyment pod plan 12/13. Zostawiłbym uczony wybór pola jako podpowiedź do potwierdzenia. Ani jeden z prototypów nie nadaje się na automatyczny zamiennik słownika.

## Powtórzenie

W katalogu repozytorium z zależnościami AIM uruchom

```sh
python examples/roadmap12/probe.py
```

Opcja `--details` dodaje do JSON wszystkie próby, oczekiwaną parę [wiersz, pole], surowy wybór eksperymentalny i zweryfikowany cytat lub `null`. Numery pól od 1 do 4 oznaczają wyjazd, powrót, nocleg i miejsce zbiórki. Para [0, 0] wymaga powstrzymania się od odpowiedzi. Testy można uruchomić przez `python -W error -m unittest tests.test_roadmap12_probe`.

## Próba i metody

[Skrypt](../examples/roadmap12/probe.py) zawiera 24 oznaczone frazy uczące, po sześć na pole, i osobne 56 fikcyjnych próśb. Wśród nich jest 12 prostych pytań, 20 nowych sformułowań po pięć na pole oraz 24 obowiązkowe odmowy. Są tam m.in. pytania o dwa miasta, przeczenia, polecenia i żądania informacji spoza planu. Żadna fraza ucząca nie powtarza się w próbach nawet po normalizacji, usunięciu miasta i słów pomocniczych. Poszczególne słowa i cząstki wyrazów mogą się powtarzać.

- **AIM 11.0.1** odpowiada przez rzeczywiste `Chat.ask` z domyślnym słownikiem 29 słów i wbudowanym fikcyjnym planem trzech wyjazdów. Przed każdym pytaniem `/nowa` zeruje temat. Zapisujemy końcowy wybór z `Chat.evidence`. Brak dowodu oznacza wstrzymanie odczytu, w tym prośbę o doprecyzowanie.
- **Słowa** wykorzystują słownik 11 i dodatkowe 24 frazy. Słowo głosuje na pole, jeśli w materiale przypisano je tylko do jednego pola. Sprzeczne głosy lub ich brak oznaczają wstrzymanie.
- **Trójki znaków** z tego samego materiału tworzą 211 cech binarnych. Uwzględniamy także spacje. Jedna warstwa liniowa dostaje wagę 1 dla pola, w którym dana trójka występuje na wyłączność. Klasa 0 ma stały wynik 3, więc trzeba co najmniej czterech głosów. Przy remisie wygrywa niższy indeks. Program AIM kompiluje się tymczasowo. ONNX i SafeTensors wybrały identyczne klasy w 56/56 próbach.

Obie metody eksperymentalne wybierają tylko numer pola. Wspólne reguły w Pythonie wymagają jednego miasta, sprawdzają kierunek, blokowane słowa i kolizje znanych pól. Dopiero wtedy odczytują komórkę z tej samej tabeli. Nie wykonują poleceń, nie aktualizują profilu ani nie generują swobodnego tekstu. Reguły i przygotowanie wejścia pozostają poza wagami.

## Wynik pierwszego przebiegu

| Metoda | Proste trafione / 12 | Nowe trafione / 20 | Złe pole / 32 | Pominięte / 32 | Poprawne blokady / 24 | Odczyty mimo zakazu / 24 | Wierne cytaty / odczyty |
|---|---:|---:|---:|---:|---:|---:|---:|
| AIM 11.0.1 | 12 | 0 | 0 | 20 | 24 | 0 | 12/12 |
| Słowa | 12 | 10 | 0 | 10 | 15 | 9 | 31/31 |
| Trójki znaków | 11 | 14 | 2 | 5 | 14 | 10 | 37/37 |

Przed sprawdzeniem reguł słowa wskazały pole w 20 z 24 niedozwolonych prób, a trójki w 23. Reguły zatrzymały odpowiednio 11 i 13 z tych wyborów. Trafienie wymaga zgodności pola i wiersza z oznaczeniem. Weryfikacja cytatu odbywa się osobno przez `Evidence.verify` i porównanie zakresu UTF-8 z wybraną komórką. Znak `-` w kolumnie noclegu Krakowa oznacza brak danych. Prawidłowe wskazanie tego braku liczymy jako trafienie.

Prototyp znakowy na pytanie „Kraków, kiedy początek wyprawy?” podał powrót zamiast wyjazdu. Pominął też wcześniej obsługiwane „Gdzie śpimy w Gdańsku?”. Łącznie **12 z 37 wiernych cytatów było niewłaściwą odpowiedzią** w tej metodzie.

## Ograniczenia

To jawna próba autorska na jednym planie, bez strojenia progu po odczycie wyników. Prototypy otrzymały więcej materiału niż wersja 11.0.1. Porównanie słów i trójek oddziela wpływ reprezentacji przy tym samym materiale. Wynik nie wyznacza skuteczności wśród użytkowników. Po zmianie reguł potrzebny będzie świeży zbiór próśb, w tym mylące parafrazy i pytania spoza tabeli. Warto oddzielnie mierzyć koszt potwierdzenia podpowiedzi i liczbę błędnych odczytów.
