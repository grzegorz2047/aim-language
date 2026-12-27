# AIM 1.3 • Większe programy

Jeśli sieć ma ponad 2048 neuronów ReLU, kompilator domyślnie buduje jej rzadkie wagi bez tworzenia pełnych macierzy pośrednich. Taki sam sposób generowania możesz wybrać dla mniejszego programu przez [`--layout sparse`](rzadkie-wagi.md). Opcja `-O` usuwa martwe neurony, łączy identyczne bramki i pakuje współczynniki również bez odtwarzania pełnych macierzy.

## Sortowanie do 32 bajtów

W katalogu AIM po [instalacji](cli.md) uruchom [przykład sortowania](../examples/large/sort32.aim). W porównaniu z wersją dla ośmiu bajtów przykład zwiększa tablicę do 32 pozycji, zmienia liczniki na `u8` i ustawia oba limity pętli na 32.

```powershell
.\aim.cmd check examples\large\sort32.aim
.\aim.cmd build -O examples\large\sort32.aim
.\aim.cmd run examples\large\sort32.opt.onnx --bytes 255 0 0 1 255
.\aim.cmd run examples\large\sort32.opt.safetensors --bytes 255 0 0 1 255
```

Wynik w obu przypadkach to `0 0 1 255 255` i koniec wiersza. Puste wejście daje sam koniec wiersza. Próba zapisu 33. bajtu ma zwrócić błąd indeksu, bez częściowego wyniku. W ONNX oznacza to pusty wektor `output` i `status = 1`.

## Jak interpretować limity

Kompilator sprawdza koszty przed optymalizacją i przed rozpoczęciem treningu. Komenda `check` pozwala sprawdzić program bez tworzenia plików. Budżety dotyczą struktury modelu. Rzeczywiste zużycie pamięci procesu zależy też od środowiska oraz danych wejściowych i wyjściowych.

| Ograniczenie | Maksimum | Jak zmniejszyć koszt |
|---|---:|---|
| Rozmiar stanu `H` | 8192 elementy | Zawęź typy liczników albo zmniejsz tablicę. Każdy bit wartości zajmuje osobne miejsce. |
| Neurony ReLU `R` | 32 768 | Ogranicz liczbę operacji dynamicznego indeksowania w kodzie i wielokrotnie rozwijanych wywołań funkcji. |
| Składniki połączeń `W` i `V` | 1 000 000 | Użyj węższego typu indeksu tablicy. Powtarzające się wkłady są liczone przed sumowaniem. |
| Gęste tensory `h0`, `W`, `b`, `V` w float32 | 32 MiB | Pomiń `--layout dense` lub wybierz `--layout sparse`. |
| Adresy argumentów i miejsca wywołań klasyfikatorów | 32 MiB | Przenieś wielokrotne wywołania z różnymi argumentami do jednej pętli. |
| Kroki na bajt lub koniec wejścia | 10 000 000 | Sprawdź iloczyn limitów pętli zagnieżdżonych. |

Po przekroczeniu budżetu gęstych tensorów lub 2048 neuronów wariant `--layout auto` wytwarza wyłącznie wariant rzadki, oszczędzając pamięć potrzebną na drugą reprezentację. Poniżej obu progów porównuje rozmiary gotowych wariantów. Układ gęsty można wymusić również powyżej 2048 neuronów, o ile mieści się w 32 MiB. Pozostałe limity obowiązują dla obu reprezentacji.

## Rozmiar, czas i pamięć

W próbie z `sort32.aim` polecenie `check` obliczyło `H = 547` i `R = 3054`. Po `-O` zostały 3052 neurony i 25 353 niezerowe pozycje `W` i `V`. Pliki miały odpowiednio 132 629 B (SafeTensors) i 134 467 B (ONNX).

Przykładowy pomiar na Windows, Intel Core Ultra 5 226V, Python 3.14. Mediana trzech wywołań po jednej rozgrzewce. Bez odczytu pliku, dla załadowanych wag i istniejącej sesji ONNX Runtime z jednym wątkiem. Równolegle trwały testy losowe, więc czasy mają znaczenie orientacyjne.

| Bajty na wejściu | SafeTensors z NumPy | ONNX Runtime |
|---|---:|---:|
| `7 0 2` | 63 ms | 108 ms |
| `0 1 2 … 31` | 408 ms | 869 ms |

Szczytowy zestaw roboczy całego procesu wyniósł 93,2 MiB. Uwzględnia interpreter, biblioteki, kompilację, eksport i oba wykonania. Sortowanie przez wstawianie wymaga znacznie większej liczby przesunięć dla wejścia malejącego. Porównując modele, używaj tych samych bajtów w tej samej kolejności.

## Testy na własnym komputerze

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_large -v
.\.venv\Scripts\python.exe tests\verify_sort32.py --jobs 4
```

Drugi test kompiluje model w pamięci, losuje 1000 powtarzalnych ciągów o długościach 0…32 i porównuje oba formaty z `sorted()` w Pythonie. Może trwać kilkanaście minut. Użyj `--samples 10` do krótkiej próby lub `--jobs 1` do ograniczenia liczby procesów. Podczas testu każdy proces ma własne wagi i własną sesję ONNX.
