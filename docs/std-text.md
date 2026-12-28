# Filtry tekstowe z `std:text`

Chcesz usunąć spacje z `A 1 2` i otrzymać `A12`? Zapisz ten program jako `filtr.aim`. Biblioteka `std:text` jest wbudowana w kompilator. Nie trzeba pobierać dodatkowych plików.

```aim
import "std:text"
remove_spaces()
```
<!-- output: "A12" -->
<!-- input: "A 1 2" -->

Możesz również pobrać gotowe źródła [filtr.aim](../demos/tekst17/filtr.aim), [odstepy.aim](../demos/tekst17/odstepy.aim) i [cyfry.aim](../demos/tekst17/cyfry.aim).

## Uruchomienie

Po [instalacji](cli.md) otwórz PowerShell w katalogu projektu. W pierwszej komendzie tekst w cudzysłowie jest wejściem programu. Kolejne komendy tworzą dwa pliki modelu i uruchamiają każdy z nich osobno.

```powershell
.\aim.cmd verify filtr.aim "A 1 2"
.\aim.cmd build filtr.aim
.\aim.cmd run filtr.onnx "A 1 2"
.\aim.cmd run filtr.safetensors "A 1 2"
```

Każde uruchomienie wypisze `A12` bez dodatkowego końca wiersza. Możesz teraz zmieniać dane bez ponownej kompilacji, np. `.\aim.cmd run filtr.onnx "Ł ó d ź"` zwróci `Łódź`.

W [lekcji o filtrze](https://grzegorz2047.pl/aim-language/kurs.html#filtr) wpisz `A 1 2` w polu **Tekst wejściowy** i wybierz **Wypróbuj kod**. Wynikiem jest `A12`. Wpisz `Ł ó d ź` i wybierz **Uruchom**. Wynikiem jest `Łódź`. Aby sprawdzić inne operacje, otwórz [porządkowanie odstępów](https://grzegorz2047.pl/aim-language/kurs.html#odstepy) albo [wyodrębnianie cyfr](https://grzegorz2047.pl/aim-language/kurs.html#cyfry).

Edytor zachowuje spacje i wiersze. Opcja **Bajty** pozwala obejrzeć kodowanie UTF-8. Przełączenie na **Tekst** jest możliwe tylko wtedy, gdy treść da się przedstawić bez utraty danych. W lekcjach liczbowych wybierz **Pola**. Na przykład w [termometrze](https://grzegorz2047.pl/aim-language/kurs.html#liczby-ujemne) podajesz `-2,3` albo `-2.3`. Formularz odpowiada pierwotnemu układowi danych w danej lekcji. Po zmianie typów lub liczby pól w kodzie możesz przejść na **Bajty**.

Odpowiednik `remove_spaces()` zapisany z użyciem pętli wygląda tak.

```aim
for b in input {
    if b != " " { print b }
}
```
<!-- output: "A12" -->
<!-- input: "A 1 2" -->

## Wybierz jeden filtr

| Wywołanie | Działanie |
|---|---|
| `remove_spaces()` | Usuwa tylko zwykłą spację ASCII (bajt 32). Pozostawia tabulatory, końce wierszy i twarde spacje. |
| `digits_only()` | Zachowuje wyłącznie cyfry ASCII od `0` do `9`, w tym zera na początku. Usuwa też znaki `+` i `-` oraz cyfry z innych alfabetów. |
| `normalize_spaces()` | Usuwa białe znaki ASCII z początku i końca. Każdą wewnętrzną serię zamienia w jedną zwykłą spację. Rozpoznaje bajty 9–13 oraz 32. |

Aby wyodrębnić cyfry z numeru telefonu, zastąp zawartość `filtr.aim` następującym kodem. Dla `+48 123-045` wynikiem będzie `48123045`.

```aim
import "std:text"
digits_only()
```
<!-- output: "48123045" -->
<!-- input: "+48 123-045" -->

Jeśli chcesz zachować wyrazy i wyrównać odstępy, użyj poniższego programu. Dla tekstu `  Łódź   Fabryczna  ` wynikiem będzie `Łódź Fabryczna`.

```aim
import "std:text"
normalize_spaces()
```
<!-- output: "Łódź Fabryczna" -->
<!-- input: "  Łódź   Fabryczna  " -->

Po zmianie źródła uruchom ponownie `verify` lub `build`. Filtry działają na bajtach, zachowując poprawność wejściowego UTF-8. Filtry odstępów pozostawiają wszystkie znaki spoza ASCII bez zmian. Puste wejście daje pusty wynik.

## Reguły wywołania

Każdy filtr sam czyta całe wejście i wypisuje wynik. Wywołaj go bez argumentów bezpośrednio na poziomie pliku głównego albo w `fn main()`. Zapis `print remove_spaces()` jest błędem, bo procedura niczego nie zwraca. Tekst do filtrowania podaj przy uruchomieniu programu. Instrukcja `print "A 1 2"` wypisałaby dosłownie `A 1 2` na wyjściu.

W jednym programie wybierz pojedynczy filtr albo własną pętlę `for … in input`. Nie umieszczaj wywołania filtra wewnątrz warunku, pętli lub funkcji pomocniczej. Powtórzenie importu jest dozwolone. Jeśli własna funkcja, model lub zespół ma nazwę jednego z filtrów, zmień tę nazwę lub pomiń import.
