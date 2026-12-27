# Czy zdążę w 15 minut?

**Po czterech pomiarach 6 z 342 zamówień wymaga wstrzymania odpowiedzi.** Wystarczy dodatkowo zmierzyć komplet po jednej sztuce A, B i C, żeby w tym fikcyjnym przykładzie rozstrzygnąć wszystkie sześć. Pomysł liczbowego `agree` i pierwotna symulacja pochodzą od Claude’a.

## Uruchomienie

Z głównego katalogu repozytorium z zależnościami AIM wykonaj

```sh
python examples/roadmap13/termin.py
python -W error -m unittest tests.test_roadmap13_termin
```

W JSON `undecided` zawiera zamówienia z granicami czasu, `next_order` wskazuje następny pomiar, a `cases` pokazuje wyniki także po celowym błędzie.

## Co wylicza AIM

[Demonstrator](../examples/roadmap13/termin.py) kompiluje osadzony program `frame`. Na wejściu dostaje liczby sztuk A, B, C oraz cztery parametry hipotezy. Czas wynosi `A·u + B·v + C·w` minut z jednorazowym dodatkiem `d`, kiedy wszystkie trzy rodzaje są obecne. Każdy rodzaj może wystąpić od 0 do 6 razy. Pomijamy puste zamówienie. Czasy jednostkowe należą do 1–9, dodatek do 0–3. Sprawdzamy wszystkie 2916 × 342 = 997 272 par w ONNX i SafeTensors oraz niezależnie w NumPy.

Python przechowuje pomiary, odrzuca hipotezy niezgodne choćby z jednym pomiarem i porównuje skrajne prognozy ocalałych hipotez. Jeżeli najwyższa wynosi do 15 minut włącznie, odpowiada „tak”. Jeżeli najniższa przekracza 15 minut, odpowiada „nie”. Gdy przedział przecina granicę, wstrzymuje odpowiedź. Brak hipotez oznacza konflikt i wstrzymanie wszystkich odpowiedzi. `agree` jest tu nazwą prototypu w Pythonie, bez zmian składni AIM.

## Piąty pomiar

Cztery zdarzenia z [próby pakowania](../examples/roadmap13/paczki.py) to (1,3,0) → 11 min, (0,3,0) → 9, (0,0,2) → 8 i (0,0,5) → 20. Dają czasy jednostkowe 2, 3 i 4. Żaden pomiar nie zawiera kompletu, więc pozostają wszystkie cztery wartości dodatku.

Dla (1,3,1) czas wynosi 15–18 minut. **Zmierz (1,1,1)**, choć już wiadomo, że to małe zamówienie zdąży. Jego prognozy 9–12 minut mają największą rozpiętość, a wśród remisów jest najprostsze według liczby sztuk. Dalszy remis rozstrzyga kolejność leksykograficzna. Dopiero po wyborze Python wywołuje symulator `measured` i otrzymuje 10 minut. Dodatek wynosi 1, więc (1,3,1) wymaga 16 minut.

| Scenariusz | Hipotezy | Tak | Nie | Odmowy | Błędne tak | Błędne nie |
|---|---:|---:|---:|---:|---:|---:|
| Cztery pomiary | 4 | 46 | 290 | 6 | 0 | 0 |
| Dodatkowy pomiar 10 min | 1 | 49 | 293 | 0 | 0 | 0 |
| Tylko hipotezy bez dodatku | 1 | 52 | 290 | 0 | 3 | 0 |
| Wpisano 9 zamiast 10 min | 1 | 52 | 290 | 0 | 3 | 0 |
| Zapisano zarówno 9, jak i 10 min | 0 | 0 | 0 | 342 | 0 | 0 |

Tabela obejmuje całą dziedzinę, łącznie z pomiarami. Błędna rodzina albo jeden niewłaściwy odczyt mogą dać zgodne, lecz fałszywe obietnice. Testy obejmują 24 permutacje pierwszych pomiarów, ich powtórzenie i oba porządki konfliktu.

## Porównanie na losowych zamówieniach

W każdej z 200 rund losujemy bez zwracania cztery zamówienia i sprawdzamy pozostałe 338. Wszystkie metody mają te same pomiary. Używamy `default_rng(13)`, jednego symulatora (2,3,4,1) i dokładnych czasów. Metoda najmniejszych kwadratów (MNK) dopasowuje trzy czasy lub także dodatek, bez ograniczeń całkowitych. Prognozę zaokrąglamy do 8 miejsc, następnie do minut z remisem do liczby parzystej.

| Metoda | Błędne tak | Błędne nie | Odmowy na 67 600 prób |
|---|---:|---:|---:|
| `agree` | 0 | 0 | 88 |
| MNK, trzy cechy | 584 | 450 | 0 |
| MNK, cztery cechy | 38 | 4 | 0 |

MNK zawsze odpowiada. `agree` może odmówić i korzysta z wiedzy o zakresie i całkowitości parametrów. Przy bezbłędnych pomiarach prawdziwa hipoteza pozostaje w zbiorze, więc brak błędów wynika z założeń. Zamówienia powtarzają się między rundami. Tych liczb nie należy traktować jako gwarancji dla nowego procesu ani wyników badania z ludźmi.
