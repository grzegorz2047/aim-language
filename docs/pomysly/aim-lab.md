# AIM Lab · Porównanie dwóch kolekcji bez pełnej macierzy par

## Problem

W [Dubletach](../laboratorium-8.md) jedna kolekcja 2000 zdjęć daje 1 999 000 różnych par. Zapisanie samych 128-bajtowych rekordów dla wszystkich par zajęłoby 255 872 000 bajtów. Przy porównywaniu kopii z archiwum chcemy też pominąć wszystkie pary utworzone wewnątrz jednego folderu.

## Rozwiązanie i status

**Działa w aplikacji Lab 08.** [Funkcja pair_blocks](../../examples/lab8/dublety.py) zwraca kolejne porcje indeksów `uint32[B,2]`. Gdy przekażesz jedną liczbę, obowiązuje `i < j`. Druga liczba włącza tryb A × B. Indeksy B zaczynają się po ostatniej pozycji A. Porządek jest leksykograficzny, koszt czasu pozostaje proporcjonalny do liczby par. Porcja 4096 par potrzebuje 32 768 bajtów na indeksy i 524 288 bajtów na wejścia klasyfikatora. Pozostałe bufory, dane obrazów i wyniki wymagają osobnej pamięci.

```python
from examples.lab8.dublety import pair_blocks

for chunk in pair_blocks(2, 3, limit=4):
    print(chunk.tolist())
```

Oczekiwane porcje to `[[0, 2], [0, 3], [0, 4], [1, 2]]` oraz `[[1, 3], [1, 4]]`. Wariant `pair_blocks(3)` daje `[[0, 1], [0, 2], [1, 2]]`.

## Propozycja dla języka

Warto rozważyć tę funkcję w standardowym wykonawcy AIM jako źródło partii dla programu rekordowego. Aplikacja przekazywałaby jedną lub dwie tablice rekordów, tryb parowania, limit partii oraz odbiorcę decyzji z indeksami. Wykonawca ograniczałby rozmiar partii zgodnie z kontraktem grafu i pozwalałby przerwać pracę między porcjami. Dzięki temu kolejny autor edytora lub porównywarki mógłby użyć tej samej funkcji. **Ta część jest propozycją.** Nie zmieniłem składni ani kompilatora.

Przed włączeniem do języka trzeba ustalić zachowanie przy pustych kolekcjach, błędach pojedynczych rekordów i wznowieniu od wskazanej pary. Dla obu reprezentacji delikatnym miejscem jest ostatnia, krótsza partia. Dla dwóch folderów nie wolno przypadkowo włączyć porównań z tej samej strony.

## Sprawdzenie

W katalogu AIM uruchom `python -m unittest tests.test_lab8_pairs.PairsTests.test_pair_blocks_order_uniqueness_and_limits -v`. Test sprawdza każdą parę dla małych zbiorów, pustą kolekcję, granice partii, limit zbioru i błędne argumenty. Test `test_folder_modes_and_unchanged_files` sprawdza oba foldery i niezmienność źródeł. [Porównanie czasu obliczeń](../laboratorium-8-pomiar.md) pokazuje oddzielnie przygotowane rekordy oraz przetwarzanie od indeksów dwóch zdjęć.
