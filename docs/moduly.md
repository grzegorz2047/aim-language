# Projekt w kilku plikach AIM

Od AIM 17.1 użyj `import "std:text"`, aby włączyć [wbudowane filtry tekstowe](std-text.md). Kompilator zawiera ich kod. Wyrażenie `remove_spaces(input)` zwraca tekst, a `print` wypisuje wynik. Możesz również importować własne funkcje do [osobnego pliku z testami](test-programu.md).

Od AIM 1.5 możesz podzielić program na plik główny i moduły `.aim`. Moduł może definiować funkcje, modele, zespoły i trening. Wszystkie instrukcje uruchamiane na poziomie pliku oraz ewentualne `fn main()` umieść w pliku głównym. Kompilator włącza wywoływane funkcje i modele do wynikowej sieci.

Od AIM 17.2 moduł może eksportować także funkcję `fn scal_numer(kopia: text) -> text`. Zobacz [definicję](../demos/tekst172/numery.aim) oraz [plik z testami](../demos/tekst172/numery.test.aim). Ścieżka `import "numery.aim"` w teście jest względna wobec jego katalogu. Z katalogu repozytorium uruchom `aim test demos/tekst172`.

## Uruchom czytnik kolorów

W katalogu [examples/modules](../examples/modules) znajdują się trzy pliki źródłowe.

| Plik | Rola |
|---|---|
| [reader.aim](../examples/modules/reader.aim) | Pobiera bajty z wejścia i składa je w trójki RGB. |
| [frame.aim](../examples/modules/frame.aim) | Sprawdza liczbę zapisanych składowych względem długości tablicy. |
| [decision.aim](../examples/modules/decision.aim) | Wczytuje klasyfikator, przekazuje mu całą trójkę i wypisuje klasę lub `?` dla oceny poniżej 80. |

Po [instalacji](cli.md) otwórz PowerShell w katalogu projektu. Wskaż kompilatorowi tylko plik główny.

```powershell
.\aim.cmd check .\examples\modules\reader.aim
.\aim.cmd build .\examples\modules\reader.aim
.\aim.cmd run .\examples\modules\reader.onnx --bytes 230 32 55 128 128 128 42 71 238 5
```

Pierwszy piksel daje klasę czerwoną, drugi zostaje odrzucony, a trzeci daje klasę niebieską. Ostatni bajt nie wystarcza do złożenia pełnego piksela.

```text
2
?
4
Brakuje danych RGB
```

Po kompilacji wystarczy sam plik `reader.onnx` i ONNX Runtime albo `reader.safetensors` i odpowiedni wykonawca AIM. Do ponownego zbudowania zachowaj źródła i oryginalny klasyfikator.

## Jak działają ścieżki

Zapisz poniższy przykład w katalogu głównym projektu. `import` ładuje wszystkie definicje z podanego pliku i jego zależności.

```aim
import "examples/modules/frame.aim"
import "examples/modules/decision.aim"

let pixel: [u8; 3] = [230, 32, 55]
if complete(pixel, 3) { decide(pixel) }
```
<!-- output: "2\n" -->

W tym przykładzie [complete](../examples/modules/frame.aim) porównuje `count` z `len(rgb)`. Obie liczby wynoszą 3. [decide](../examples/modules/decision.aim) wywołuje klasyfikator `color(rgb)`. Wypisuje numer klasy, gdy ocena wynosi co najmniej 80, lub znak `?` poniżej tego progu. Dla tej czerwieni zobaczysz `2` i koniec wiersza. Pełne definicje obu funkcji znajdziesz w podlinkowanych plikach.

Ścieżki względne w `import`, `model … from`, `train … from` oraz `validate` liczą się od katalogu **pliku, w którym je zapisano**. Na przykład w `examples/modules/decision.aim` zapis `"../models/color.safetensors"` prowadzi do `examples/models/color.safetensors`, także gdy polecenie uruchomisz z innego katalogu.

Kompilator czyta pliki UTF-8 z opcjonalnym BOM. Po rozwiązaniu ścieżek dołącza ten sam moduł tylko raz. Nazwy funkcji, modeli i zespołów muszą być unikalne w całym projekcie. Kolejność deklaracji w plikach jest dowolna. Łańcuch importów może mieć najwyżej 64 poziomy i nie może zawierać cyklu.

## Tablice jako argumenty

Typ parametru określa zarówno typ elementów, jak i dokładną długość. Funkcja widzi bieżące elementy tablicy wywołującego. Może je czytać, sprawdzać długość i przekazywać do innych funkcji. Zapis do tablicy pozostaje po stronie właściciela. Wyniki funkcji są skalarne.

```aim
fn first(a: [u8; 2]) -> u8 { return a[0] }

let pair: [u8; 2] = [7, 9]
print first(pair)
pair[0] = 4
print first(pair)
```
<!-- output: "74" -->

Przy wywołaniu klasyfikatora lub zespołu przekaż jedną tablicę typu `[u8; N]`, gdzie `N` jest liczbą cech. `color(rgb)` poniżej działa tak samo jak `color(rgb[0], rgb[1], rgb[2])`. Kolejność elementów musi odpowiadać kolejności cech z treningu.

```aim
model color from "examples/models/color.onnx"
let rgb: [u8; 3] = [42, 71, 238]
let (id, score) = color(rgb)
if score >= 80 { print id }
```
<!-- output: "4" -->

## Rozwiązywanie problemów

| Komunikat | Co poprawić |
|---|---|
| Cykl importów | Jeżeli A importuje B, a B importuje A, przenieś wspólne definicje do osobnego C i zaimportuj je z obu plików. |
| Kolizja nazw | Zmień nazwę jednej z konkurujących definicji oraz odwołania do niej. |
| Moduł może zawierać tylko definicje | Przenieś kod wykonywalny do pliku głównego albo do procedury i wywołaj ją w pliku głównym. |
| Parametr tablicowy służy tylko do odczytu | Zwróć z funkcji wyliczoną wartość i zapisz ją w tablicy w miejscu wywołania. |
| Niezgodny typ elementów lub długość | Uzgodnij deklaracje po obu stronach wywołania. Tablica `[u4; 3]` nie zastępuje `[u8; 3]`. |

W komunikacie dotyczącym wnętrza modułu pojawia się ścieżka do pliku, numer wiersza i numer kolumny. Po zmianie źródła wykonaj ponownie `check` oraz `build` na **pliku głównym**.
