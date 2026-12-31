# Dlaczego nie ma rozwiązania

Gdy `decide` odpowiada `INFEASIBLE` lub `UNKNOWN`, sama odpowiedź nie mówi, co zmienić. `aim why` pokazuje, który warunek z `check` odrzuca kandydatów i ile brakuje. Po [instalacji](cli.md) wykonaj poniższą komendę w katalogu źródeł. Zamiast `aim` możesz używać `python aim.py`.

```sh
aim why examples/decisions/crate.aim --rows examples/decisions/crate.csv
```

Program numeruje wiersze od zera. W drugim wierszu [przykładowej skrzyni](../examples/decisions/crate.aim) brakuje jednego punktu.

```text
Wiersz 1: INFEASIBLE, żaden z 256 kandydatów nie spełnia check.
  …
  total(b.points, m) >= b.minimum
    spełnia 96, tylko ten warunek przeszkadza 5. Najbliżej jest kandydat 6, różnica 1.
```

Pięć zestawów rzeczy odpada wyłącznie przez wymaganą liczbę punktów. Zestawowi 6 brakuje jednego punktu. Wystarczy więc obniżyć `minimum` o 1.

Zamiast `--rows PLIK.csv` można podać `--bytes` i bajty jednego rekordu. Dane z pliku i raport są przechowywane w pamięci, więc do diagnostyki wybierz niewielki fragment CSV. Polecenie nie zmienia źródeł ani danych wejściowych.

## Jak czytać wynik

- **spełnia** to liczba kandydatów, dla których ten warunek jest prawdziwy.
- **tylko ten warunek przeszkadza** to liczba kandydatów spełniających wszystkie pozostałe warunki. Zero przy każdym warunku oznacza, że zmiana jednego nie wystarczy.
- **różnica** mówi, o ile strony porównania mijają się dla najbliższego kandydata. Podajemy ją dla `<=`, `<`, `>=`, `>` i `==` na liczbach. Pierwszeństwo ma kandydat, któremu przeszkadza tylko ten warunek.
- **nie da się obliczyć** oznacza na przykład dzielenie przez zero w tym warunku. Każdy warunek sprawdzamy osobno, także wtedy, gdy w programie osłania go wcześniejszy.

Jeśli pole występuje w kilku warunkach, jego zmiana może naruszyć inny. Po poprawce uruchom program ponownie. Przy `propose … limit` i `top` wynik dotyczy tylko podanych propozycji, a nie wszystkich możliwości.

Warunki powstają z podziału `check` w miejscach `&&`. Warunek z `||` na najwyższym poziomie pozostaje w całości. Dla niespełnionego `require` i błędu obliczeń narzędzie podaje samą przyczynę.

## Python i JSON

Opcja `--json` zwraca pola `passed`, `blocked_alone`, `undefined`, `closest`, `missing` i `other_conditions_met` dla odrzuconych propozycji. Pole `missing` wymaga porównania liczbowego, a `closest` pojawia się tylko dla obliczalnego, niespełnionego warunku. Raport można też uzyskać w Pythonie.

```python
from aim_lang.records.why import explain
report = explain(source, rows, root)
```

`rows` to tablica NumPy `uint8[B, W]`, a `root` to katalog z modelami. Potrzebne jest źródło `.aim`, bo gotowy model nie przechowuje tekstu warunków. Program jest kompilowany raz dla każdego warunku, dlatego narzędzie służy do wyjaśniania pojedynczych decyzji, a nie do stałej pracy.
