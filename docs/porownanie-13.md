# AIM 12.1 • Co zmieni się po zmianie wag?

`aim diff` uruchamia dwa modele AIM na tych samych wejściach. Potrzebujesz gotowych programów z deklaracją `record` i blokiem `frame` lub `decide` o zgodnych układach wejść. Możesz porównać SafeTensors z ONNX lub dwa pliki tego samego typu. Zwykły plik ONNX bez metadanych programu AIM nie wystarczy. Porównanie nie przełącza wersji w projekcie.

## Dwa terminy pakowania

Po [eksporcie dwóch wersji](pokolenia.md) uruchom

```sh
aim diff N0.onnx N1.safetensors --deadline 15 --json
```

Dla dwóch modeli wyeksportowanych przez `generation` wybierana jest dziedzina `order`, czyli 342 niepuste zamówienia z liczbami sztuk od 0 do 6. Przy zmianie czasów z (2,2,2) na (2,3,2) wartość prognozy zmieni się dla 294 zamówień. Decyzja o zmieszczeniu się w 15 minutach zmieni się dla 26. Dwie kruche i pięć prezentowych paczek zajmą według nowych wag 16 zamiast 14 minut. Czas równy limitowi mieści się w terminie.

Bez `--json` polecenie wypisuje wszystkie zmienione wejścia i ich wyniki. W raporcie JSON `changed` oznacza liczbę zmienionych wyników, `changed_decisions` zmian decyzji, `changed_status` zmian kodu wykonania, `changed_refusals` przejść między odpowiedzią a jej brakiem, a `changed_ties` zmian zbiorów zwycięzców dostępnych na porcie `ties`.

## Własny zakres

```sh
aim diff przed.onnx po.onnx --domain '{"start":[0,13]}' --deadline 5 --json
aim diff przed.onnx po.onnx --domain '{"start":[0,13]}' --limit 8
```

Pierwsze wywołanie dotyczy rekordu z polem `start` i trzynastu wartości od 0 do 12. W drugim polecenie sprawdzi tylko osiem pozycji, pokaże `complete=false` i zakończy się kodem 2. Częściowy wynik nie pozwala włączyć wariantu w `generation`. Uwaga na powłoki usuwające cudzysłowy z JSON. W Pythonie użyj `compare("przed.onnx", "po.onnx", domain={"start": [0, 13]})`.

- Po rozwinięciu tablic wejście może zawierać od 1 do 16 liczb `u8`, `u16le`, `i16le` lub `u24le`, np. `cand[0]`. Pole niewymienione w zakresie przyjmuje całą dziedzinę swojego typu lub zakres zadeklarowany przy `?`.
- Dla `frame` analizowane są bajty, status oraz brak wyniku. `--deadline` dotyczy pojedynczego bajtu czasu. Bez progu zmiana liczby sama w sobie nie jest zmianą decyzji.
- Dla `decide` porównywane są werdykt, wybrany indeks, koszt, status i jawne zbiory remisów, gdy model je eksportuje. `UNKNOWN` i `INFEASIBLE` pozostają rozróżnialne. Przy `?` sprawdzane są konkretne uzupełnienia. Samo pytanie wybrane przez `resolve` przy brakujących danych pozostaje poza zakresem.
- `complete` dotyczy wskazanej dziedziny. Sprawdź `ranges`, `axes`, `total`, `checked`, `first` i `last`. Limit to 65 536 wierszy i do 2 097 152 elementów według szerokości wyjścia lub liczby kandydatów. Zakresy są prawostronnie otwarte. Inne rodzaje programów wymagają oddzielnej procedury porównania.

## Jak odtworzyć wszystkie zmiany

Sąsiadujące rekordy z identyczną parą wyników są zapisane jako pojedynczy przedział w `runs`. Indeksy zaczynają się od zera w porządku pól `axes`. Ostatnie pole zmienia się najszybciej. `skip=1` dla `order` pomija puste zamówienie. `expand` odtwarza każdą zmianę bez ponownego uruchamiania programu.

```python
from aim_lang.learn.diff import compare, expand

report = compare("N0.onnx", "N1.safetensors", deadline=15)
for row in expand(report):
    if row["before"]["fits"] != row["after"]["fits"]:
        print(row["values"], row["before"]["value"], row["after"]["value"])
```

## Jak sprawdzić, czy zmiana jest korzystna

Same różnice nie rozstrzygają poprawności. W [projekcie pakowania](pokolenia.md) osobny program AIM porównuje obie prognozy z dostarczonym wynikiem odniesienia, a Python niezależnie sprawdza jego werdykty. Przy zmianie (2,4,5) na (2,3,4) łączny błąd na 60 kontrolach maleje ze 157 do 27 minut. Powstają jednak dwie nowe fałszywe obietnice dla (1,3,1) i (2,1,2). Weryfikator zatrzymuje taką zmianę.

Uruchom `python -W error -m unittest tests.test_diff13`. [Testy](../tests/test_diff13.py) obejmują 13 startów, pojedynczą zmianę na pozycji 288, rozpakowanie raportu, statusy, remisy, `UNKNOWN`, budżet i fałszywe obietnice.
