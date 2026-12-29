# AIM 7.1 i 7.2 • Karta zlecenia i zmienna długość

## 7.1 • Czy można potwierdzić zamówienie?

Otwórz [ticket.aim](../examples/pipeline/ticket.aim). W katalogu głównym AIM uruchom poniższe polecenia. Wersja z numerami pól pozostaje obsługiwana.

```sh
aim build examples/pipeline/ticket.aim
aim test examples/pipeline/ticket.aim examples/pipeline/ticket.test.csv
python -m unittest tests.test_named_ports
```

W `step` odwołaj się do `schedule.finish as u16le`. Dla planisty dostępne są `verdict, mask, load_a, load_b, finish`. Dla `decide` masz `verdict, choice, cost`. Kompilator odrzuci pomylone typy. W `require` wolno również używać nazw zamiast numerów.

Bezpośrednio po kroku użyj `match schedule.verdict`. Wypisz wszystkie etykiety, każdą dokładnie raz. W planie to UNKNOWN, OPTIMAL, INFEASIBLE. W decyzji dochodzi FEASIBLE. `continue` przepuszcza tylko OPTIMAL lub FEASIBLE. Wybierz `review` (status 7, sprawdzenie przez człowieka) lub `refuse` (6, odmowa) w pozostałych przypadkach. Jeśli brakuje gałęzi, dopisz ją przed kompilacją. Rozgałęzienie steruje dostępnością wyniku. Graf może obliczać również dane odrzuconych kroków. Przy odmowie pozostają diagnostyka i raport, a tekst i obraz są zerowane.

## 7.2 • Przekazywanie tekstu

[Variable](../examples/pipeline/variable.aim) czyta jeden bajt. Wartość 0 daje pusty ciąg, 1 literę A, 2 literę ł. Uruchom `aim verify examples/pipeline/variable.aim --bytes 2 --json`. Sprawdź oba bajty UTF-8 znaku ł, 197 i 130.

`letter.length as u16le` zapisuje liczbę **bajtów** w dwóch bajtach od najmniej znaczącego. `letter.padded` przekazuje cały bufor, zerując dane poza długością. Odbiorca [copy.aim](../examples/pipeline/copy.aim) stosuje długość przy emisji. Wycinek bez `.padded` nadal wymaga pełnych danych. Przy statusie 5 popraw zakres lub zmień `u8` na `u16le` po obu stronach. Indeks 0 oznacza pierwszy bajt. Do wskazywania pozycji w oryginalnym zdaniu użyj skanera tekstu, bo sam bufor po przekształceniach nie przechowuje historii znaków.
