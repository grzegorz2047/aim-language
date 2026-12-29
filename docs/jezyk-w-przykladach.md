# Język AIM w przykładach

[English](en/jezyk-w-przykladach.md) · **Polski**

Każdy fragment kodu na tej stronie możesz skopiować i uruchomić. Testy projektu sprawdzają podane wyniki. Jeśli zaczynasz, najpierw zbuduj [kalkulator dostawy](../README.pl.md#pierwszy-program--ile-kosztuje-dostawa). Bez instalacji wypróbujesz kod w [edytorze](https://grzegorz2047.pl/aim-language/playground.html).

Polecenia z `.\aim.cmd` wykonuj w Windows w katalogu projektu. Po [instalacji](cli.md) możesz zamiast nich pisać `aim`.

## Kalkulator

Ten program wypisuje sumę, spację i różnicę. Wynik może przekroczyć 255 lub zejść poniżej zera.

```aim
let a: u8 = 10
let b: u8 = 250
print a + b
print " "
print a - b
```
<!-- output: "260 -240" -->

Gotowy [calc.aim](../examples/calc.aim) czyta pary bajtów podczas wykonania. Skompiluj go raz i uruchom z różnymi liczbami.

```powershell
.\aim.cmd --version
.\aim.cmd build .\examples\calc.aim
.\aim.cmd run .\examples\calc.onnx --bytes 10 250           # 260 -240
.\aim.cmd run .\examples\calc.safetensors --bytes 255 1    # 256 254
```

Opcja `--bytes` przekazuje każdą liczbę od 0 do 255 jako jeden bajt. Argument tekstowy `10` przekazuje dwa bajty UTF-8 odpowiadające cyfrom `1` i `0`. Zobacz [przykłady obliczeń i obsługi przepełnienia](liczby.md) oraz [opis działania układu arytmetycznego](arytmetyka.md).

## Program z pamięcią

[parity.aim](../examples/parity.aim) odpowiada na pytanie, czy w tekście wystąpiła nieparzysta liczba znaków `1`. Flaga zmienia wartość przy każdym takim znaku. Pozostałe bajty niczego w niej nie zmieniają.

```aim
let odd = false
for b in input {
    if b == "1" {
        odd = !odd
    }
}
if odd {
    print "nieparzysta"
} else {
    print "parzysta"
}
```
<!-- output: "parzysta" -->
<!-- input: "101" -->

```powershell
.\aim.cmd run .\examples\parity.onnx 101           # parzysta
.\aim.cmd run .\examples\parity.onnx 111           # nieparzysta
.\aim.cmd run .\examples\greet.safetensors "Łucja" # Cześć, Łucja!
.\aim.cmd run .\examples\spaces.onnx "a    b   c"  # a b c
.\aim.cmd run .\examples\count.onnx BANANA         # 3
.\aim.cmd run .\examples\hello.safetensors --trace
```

Oba wejścia testu parzystości mają tę samą długość i ten sam ostatni znak. Wynik zależy od stanu zapamiętanego w trakcie czytania. Opcja `--trace` dla SafeTensors pokazuje na stderr numer kroku, pozycję wejścia, indeksy aktywnych składowych stanu i zdarzenie. Zwykły wynik trafia na stdout. Zamiast argumentu tekstowego można podać `--stdin`, żeby czytać bajty aż do końca strumienia.

## Pamięć i pętle

Każda komórka poniższej tablicy przechowuje jedną liczbę. Program zaczyna od jej długości i przed odczytem zmniejsza indeks o jeden. Wynikiem jest `247`.

```aim
let values: [u8; 3] = [7, 4, 2]
let i: u8 = len(values)
while i > 0 limit 3 {
    i = wrap(i - 1)
    print values[i]
}
```
<!-- output: "247" -->

Gotowy [sort.aim](../examples/sort.aim) sortuje przez wstawianie do ośmiu liczb od 0 do 255. [histogram.aim](../examples/histogram.aim) zlicza wystąpienia wartości 0, 1, 2 i 3. Każde uruchomienie zaczyna od nowej pamięci.

```powershell
.\aim.cmd --version
.\aim.cmd build .\examples\sort.aim
.\aim.cmd run .\examples\sort.onnx --bytes 7 0 2 255 3 80 7 1
.\aim.cmd run .\examples\histogram.safetensors --bytes 2 0 2 3
```

Sortowanie zwróci `0 1 2 3 7 7 80 255`. Histogram zwróci `1 0 2 1`, bo liczba 2 wystąpiła dwukrotnie, a liczba 1 ani razu. [Przewodnik po pamięci](pamiec.md) pokazuje sposób sprawdzania indeksów i dobierania limitu pętli.

## Funkcje

Funkcja `larger` otrzymuje dwa bajty i zwraca większy. W pętli porównujemy kolejne bajty z największą wartością odczytaną do tej pory. Dla tekstu `ABC` model wypisze `67`, czyli wartość bajtu odpowiadającego literze `C`.

```aim
fn larger(a: u8, b: u8) -> u8 {
    if a > b { return a }
    return b
}

fn main() {
    let best: u8 = 0
    for b in input {
        best = larger(best, b)
    }
    print best
}
```
<!-- output: "67" -->
<!-- input: "ABC" -->

Pełny przykład [functions.aim](../examples/functions.aim) oblicza minimum, maksimum i rozstęp. Aby go uruchomić, wpisz w PowerShellu poniższe polecenia.

```powershell
.\aim.cmd build .\examples\functions.aim
.\aim.cmd run .\examples\functions.onnx --bytes 12 4 25 9
.\aim.cmd run .\examples\functions.safetensors --bytes 12 4 25 9
```

W obu przypadkach wynik to `min = 4, max = 25, rozstęp = 21`. [Przewodnik po funkcjach](funkcje.md) pokazuje też argumenty logiczne, zmienne lokalne, procedury oraz obsługę błędów.

## Przetwarzanie tekstu w przeglądarce

[Otwórz filtr tekstowy](https://grzegorz2047.pl/aim-language/kurs.html#filtr), wpisz `A 1 2` i wybierz **Wypróbuj kod**. Otrzymasz `A12`. Po otwarciu edytora ten sam przycisk ma napis **Uruchom**.

```aim
import "std:text"

let kod = remove_spaces(input)
print kod
```
<!-- output: "A12" -->
<!-- input: "A 1 2" -->

Wyrażenie `remove_spaces(input)` usuwa zwykłe spacje. Dopiero `print kod` wypisuje wynik. Po [instalacji](cli.md) sprawdź funkcje i cały program w katalogu repozytorium.

```sh
aim test demos/tekst17/tekst.test.aim
aim test demos/tekst17/filtr.aim demos/tekst17/filtr.test.csv
```

Obie komendy powinny wypisać `8/8 zgodne`. [Napisz własny test](test-programu.md) · [O bibliotece standardowej](std-text.md) · [Uporządkuj odstępy](https://grzegorz2047.pl/aim-language/kurs.html#odstepy) · [Wybierz cyfry](https://grzegorz2047.pl/aim-language/kurs.html#cyfry)

## Własne funkcje tekstowe i testy

[Połącz numer zamówienia rozbity na dwa wiersze](https://grzegorz2047.pl/aim-language/kurs.html#numer-zamowienia). Funkcja zwraca wartość. Wywołujący decyduje, gdzie jej użyć.

```aim
import "std:text"

fn scal_numer(kopia: text) -> text {
    return remove_spaces(normalize_spaces(kopia))
}

print scal_numer(input)
```
<!-- output: "ZAM-0073/Ł" -->
<!-- input: "ZAM-00\n 73/Ł" -->

[Zobacz testy tej funkcji](../demos/tekst172/numery.test.aim). Każdy wiersz tabeli sprawdza wynik i to, czy ponowne czyszczenie zostawia go bez zmian. W katalogu repozytorium uruchom `aim test demos/tekst172` (12 asercji) lub `aim test` (wszystkie pliki `*.test.aim`). Polecenie `aim test demos/tekst172 -k numery --json` wybiera test po nazwie i tworzy raport dla CI.

[Jak pisać własne funkcje](funkcje.md) · [Lekcja o asercjach](https://grzegorz2047.pl/aim-language/kurs.html#testy-funkcji)

## Wywołanie wytrenowanego modelu

Zapisz ten przykład w głównym katalogu repozytorium. Klasyfikator przyjmuje trzy liczby z zakresu 0–255, po jednej dla każdej składowej koloru RGB. Klasa 2 oznacza czerwony.

```aim
model color from "examples/models/color.safetensors"

if color(230, 32, 55) == 2 {
    print "czerwony"
} else {
    print "inny kolor"
}
```
<!-- output: "czerwony" -->

Pełny przykład [color.aim](../examples/color.aim) odczytuje kolejne trójki bajtów. Dla poniższych sześciu liczb zwróci kolejno `czerwony` i `niebieski`, każdy w osobnym wierszu.

```powershell
.\aim.cmd inspect .\examples\models\color.safetensors
.\aim.cmd build .\examples\color.aim
.\aim.cmd run .\examples\color.onnx --bytes 230 32 55 42 71 238
.\aim.cmd run .\examples\color.safetensors --bytes 230 32 55 42 71 238
```

W katalogu [examples/models](../examples/models) znajdziesz wytrenowany klasyfikator, a w [examples](../examples) cały skompilowany program. Do wykonania wystarczy jeden plik wynikowy oraz odpowiednie środowisko. W [przewodniku](modele.md) znajdziesz instrukcje importu z SafeTensors i ONNX, powtórzenia treningu na CPU oraz przygotowania własnych wag.

## Trening z pliku CSV

Zapisz ten przykład w katalogu głównym repozytorium. Klasyfikator uczy się sześciu kolorów z trzech składowych RGB. Dla czerwonego piksela zwróci indeks klasy `2`.

```aim
model classifier {
    input 3
    hidden 12 relu
    output 6
}

train classifier from "examples/data/colors.csv" {
    epochs 250
    learning_rate 0.5
    validate "examples/data/colors_test.csv"
}

print classifier(230, 32, 55)
```
<!-- output: "2" -->

[Gotowy program](../examples/train.aim) czyta kolejne piksele z wejścia. Polecenie `build` uczy klasyfikator na CPU i tworzy program z wbudowanymi wagami. Osobno zapisuje także klasyfikator do ponownego użycia. Polecenie `train` zapisuje wyłącznie klasyfikatory. Przykład działa lokalnie i nie wymaga pobierania danych.

```powershell
.\aim.cmd build .\examples\train.aim
.\aim.cmd run .\examples\train.onnx --bytes 230 32 55 42 71 238
.\aim.cmd inspect .\examples\train.classifier.safetensors
```

Wynikiem są liczby `2` i `4` w osobnych wierszach. [Przewodnik po treningu](trening.md) opisuje format CSV, walidację na oddzielnym zbiorze i użycie zapisanych wag w kolejnym programie.

## Kiedy program odpowiada „nie wiem”

Oba klasyfikatory w tym przykładzie znają sześć kolorów. Dla szarego piksela każdy wskazuje inną klasę. Program przyjmie odpowiedź zespołu tylko wtedy, gdy wynik wybranej klasy osiągnie 80%. Zapisz przykład w głównym katalogu repozytorium.

```aim
model neural from "examples/models/color.onnx"
model linear from "examples/models/color_alt.safetensors"
ensemble colors = [neural, linear]

let (id, score) = colors(128, 128, 128)
if score >= 80 {
    print id
} else {
    print "nie wiem"
}
```
<!-- output: "nie wiem" -->

[Pełny przykład](../examples/hybrid.aim) czyta kolejne piksele z wejścia i dodaje ocenę procentową. Możesz go uruchomić w obu formatach.

```powershell
.\aim.cmd build .\examples\hybrid.aim
.\aim.cmd run .\examples\hybrid.onnx --bytes 230 32 55 128 128 128 42 71 238
.\aim.cmd run .\examples\hybrid.safetensors --bytes 230 32 55 128 128 128 42 71 238
```

```text
czerwony 98%
nie wiem 33%
niebieski 99%
```

Wynik procentowy pochodzi z ocen modeli. Jego zgodność z rzeczywistą trafnością trzeba sprawdzić na danych z docelowego zastosowania. [Przewodnik po decyzjach hybrydowych](hybrydy.md) pokazuje sposób obliczania wyniku, dobór progu i ponowne użycie zmiennych w pętli.

## Sprawdzenie programu przed zapisaniem

Polecenie `check` sprawdza składnię, typy, limity, modele i CSV bez treningu. Polecenie `verify` kompiluje program w pamięci i porównuje wynik na danym wejściu w obu formatach, z optymalizacją i bez niej. [Przewodnik po sprawdzaniu](sprawdzanie.md) pokazuje też, jak odczytać błędy.

```powershell
.\aim.cmd check .\examples\train.aim
.\aim.cmd verify .\examples\sort.aim --bytes 7 0 2 255 3 80 7 1
```

## Mniejsze pliki wynikowe

Opcja `-O` zapisuje mniejszy program jako `.opt.onnx` i `.opt.safetensors`. Dla sortowania rozmiar pliku ONNX spadł z 2 431 485 do 608 991 bajtów. Kompilator zachowuje wyuczone parametry klasyfikatorów. [Instrukcja optymalizacji](optymalizacja.md) opisuje sposób zapisu wag i porównanie rozmiarów.

```powershell
.\aim.cmd build -O .\examples\sort.aim
.\aim.cmd run .\examples\sort.opt.onnx --bytes 7 0 2 255 3 80 7 1
```

## Składnia

| Zapis | Działanie |
|---|---|
| `print "tekst"` | Wypisuje bajty UTF-8. Napisy obsługują sekwencje JSON, w tym `\n` i `\"`. |
| `let seen = false` | Deklaruje flagę logiczną na najwyższym poziomie. Wartość początkowa to `true` lub `false`. |
| `let x: i8 = -3` | Deklaruje liczbę ze znakiem. Typy bez znaku mają przedrostek `u`. |
| `let sum = x + 5` | Dobiera liczbę bitów do zakresu wyniku. |
| `x = wrap(x - 1)` | Zapisuje tylko bity mieszczące się w typie zmiennej. |
| `if x >= 0 { print x }` | Porównuje liczby i wypisuje wynik dziesiętnie. |
| `fn inc(x: u8) -> u9 { return x + 1 }` | Definiuje funkcję z jednym argumentem i wynikiem liczbowym. |
| `let y = inc(255)` | Zapisuje wynik wywołania w zmiennej. |
| `fn show(x: u8) { print x }` | Definiuje procedurę. Wywołaj ją osobną instrukcją, np. `show(7)`. |
| `fn main() { … }` | Opcjonalny punkt wejścia. Można też pisać instrukcje na poziomie pliku i pominąć `main`. |
| `model color from "models/color.onnx"` | Wczytuje klasyfikator przy kompilacji. Ścieżka jest względna wobec pliku źródłowego. |
| `model color { input 3 hidden 12 relu output 6 }` | Definiuje klasyfikator do treningu w AIM. |
| `train color from "colors.csv" { epochs 250 learning_rate 0.5 }` | Uczy model z danych CSV podczas budowania. |
| `let id = color(42, 71, 238)` | Zapisuje numer klasy o najwyższym wyniku. Przy remisie wybiera najniższy numer. |
| `ensemble colors = [neural, linear]` | Łączy klasyfikatory o zgodnych wejściach i klasach, uśredniając osobno wyniki softmax dla każdej klasy. |
| `let (id, score) = colors(42, 71, 238)` | Tworzy dwie zmienne na numer klasy i ocenę od 0 do 100. Działa też z pojedynczym modelem. |
| `(id, score) = colors(r, g, b)` | Aktualizuje dwie istniejące zmienne liczbowe po jednym wywołaniu. |
| `seen = !seen` | Przypisuje wynik wyrażenia logicznego. |
| `if seen { … } else { … }` | Wybiera blok. Część `else` jest opcjonalna. Warunki można zagnieżdżać. |
| `for b in input { … }` | Przechodzi raz po bajtach wejścia. Dozwolona jest jedna taka pętla na najwyższym poziomie. |
| `let a: [u8; 4] = [0; 4]` | Tworzy cztery liczniki z wartościami początkowymi 0. |
| `a[i] = 5`, `print a[i]` | Zapisuje i odczytuje komórkę o indeksie `i`. Pierwszy indeks to 0. |
| `len(a)` | Zwraca długość tablicy. |
| `while i < len(a) limit 4 { … }` | Sprawdza warunek przed każdym obrotem. Bez `limit` dopuszcza do 256 obrotów. |
| `print b` | Kopiuje bieżący bajt. Działa również dla danych binarnych. |
| `b == "1"`, `b != 49` | Znak `1` ma kod 49, więc `b == "1"` i `b == 49` są równoważne. Warunek `b == 1` sprawdza inny bajt. |
| `# komentarz` | Pomija resztę wiersza. Średniki po instrukcjach są opcjonalne. |

Teksty mogą zawierać dowolne znaki UTF-8, lecz pętla odczytuje po jednym bajcie. Na przykład `ą` ma dwa bajty, więc `print "ą"` jest poprawne, a `b == "ą"` powoduje błąd kompilacji.
