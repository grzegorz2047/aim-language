# Funkcje w AIM Language

Funkcja pozwala raz zapisać obliczenie i używać go w różnych miejscach programu. Każdy przykład w tym przewodniku to osobny program. Możesz skopiować dowolny z nich do pliku `funkcje.aim`.

## Pierwsze wywołanie

```aim
fn add(a: u8, b: u8) -> u9 {
    return a + b
}

print add(250, 10)
```
<!-- output: "260" -->

Słowo `fn` rozpoczyna definicję. W nawiasach podajesz nazwy i typy parametrów, a po `->` typ wyniku. Instrukcja `return` kończy bieżące wywołanie i przekazuje wynik do miejsca, w którym użyto funkcji. Tu `print` wypisze `260`.

Po [instalacji zależności](cli.md) uruchom w katalogu projektu poniższe polecenia PowerShell.

```powershell
.\aim.cmd build .\funkcje.aim
.\aim.cmd run .\funkcje.onnx
.\aim.cmd run .\funkcje.safetensors
```

Po każdej zmianie źródła powtórz `build`. Oba formaty wykonują ten sam program.

Jeśli chcesz od razu sprawdzić funkcje na własnych danych, użyj gotowego programu [functions.aim](../examples/functions.aim). Wybiera minimum i maksimum, po czym oblicza ich różnicę. Argumenty po `--bytes` to liczby całkowite od 0 do 255.

```powershell
.\aim.cmd run .\examples\functions.onnx --bytes 12 4 25 9
.\aim.cmd run .\examples\functions.safetensors --bytes 12 4 25 9
```

Oba polecenia wypiszą `min = 4, max = 25, rozstęp = 21`. Jeśli pominiesz `--bytes` razem z liczbami, model zwróci `Brak danych`.

## Typ wyniku i zakres wartości

Dlaczego `add` zwraca `u9`? Każdy z dwóch parametrów `u8` może mieć wartość do 255. Największa suma wynosi 510, więc potrzebujesz dziewięciu bitów. Kompilator sprawdza **cały dopuszczalny zakres** parametrów, nawet gdy w wywołaniu występują tylko małe liczby.

Dla różnicy dwóch bajtów wybierz typ ze znakiem. Wynik może być ujemny.

```aim
fn difference(a: u8, b: u8) -> i9 {
    return a - b
}

let result = difference(3, 10)
print result
```
<!-- output: "-7" -->

Jeśli licznik ma wracać do zera po 255, użyj `wrap(...)` bezpośrednio po `return`. Typ wyniku określa, ile najmłodszych bitów pozostanie. Więcej przykładów znajdziesz w [przewodniku po liczbach](liczby.md).

```aim
fn next_byte(x: u8) -> u8 {
    return wrap(x + 1)
}

print next_byte(255)
```
<!-- output: "0" -->

## Warunki i wcześniejszy powrót

Funkcja z podanym typem wyniku musi zwrócić wartość na każdej ścieżce. W tym przykładzie dla `a >= b` wywołanie kończy się już na pierwszym `return`. W przeciwnym razie wykonywane jest `return b`.

```aim
fn larger(a: u8, b: u8) -> u8 {
    if a >= b {
        return a
    }
    return b
}

print larger(12, 8)
```
<!-- output: "12" -->

Parametry i wyniki mogą też mieć typ `bool`. Poniżej `is_empty` zwraca wartość logiczną, którą `priority` przyjmuje jako argument. Każda gałąź drugiej funkcji zwraca liczbę.

```aim
fn is_empty(stock: u8) -> bool {
    return stock == 0
}

fn priority(empty: bool) -> u8 {
    if empty {
        return 2
    } else {
        return 1
    }
}

print priority(is_empty(0))
```
<!-- output: "2" -->

## Łączenie funkcji

Wywołanie może być częścią wyrażenia lub argumentem innej funkcji. Definicje umieszczaj na najwyższym poziomie pliku. Funkcja może odwołać się do innej funkcji zdefiniowanej dalej w kodzie.

```aim
fn total(items: u4) -> u6 {
    return with_fee(items) + 2
}

fn with_fee(items: u4) -> u5 {
    return items + 1
}

print total(7)
```
<!-- output: "10" -->

Funkcja `with_fee` deklaruje wynik `u5`. Dla wywołującej ją funkcji `total` oznacza to zakres od 0 do 31. Po dodaniu 2 górna granica wynosi 33, więc `total` zwraca `u6`.

## Argumenty i zmienne lokalne

AIM przekazuje liczby i flagi przez wartość. Funkcja otrzymuje kopię przekazanej wartości. Od AIM 1.5 możesz też przekazać [całą tablicę do odczytu](moduly.md#tablice-jako-argumenty). Funkcja widzi tylko przekazane jej dane i zmienne lokalne.

Wewnątrz funkcji deklaruj zmienne przez `let` bezpośrednio w jej ciele, poza zagnieżdżonymi blokami. Możesz później zmieniać je przez przypisanie. Poniżej lokalna zmienna `result` przechowuje skorygowaną liczbę sztuk, a `stock` w programie głównym nadal ma wartość 5.

```aim
fn reserve_one(count: u4) -> u4 {
    let result: u4 = count
    if count == 0 {
        return 0
    }
    result = wrap(count - 1)
    return result
}

let stock: u4 = 5
print reserve_one(stock)
print " "
print stock
```
<!-- output: "4 5" -->

## Obliczenie i wypisanie wyniku

Dobrą praktyką jest rozdzielenie obliczeń od wypisywania. Gdy funkcja oblicza wartość, zwróć ją przez `return` i pozwól wywołującemu wybrać sposób jej użycia. Tak działają też wbudowane [filtry tekstowe](std-text.md).

```aim
import "std:text"

let kod = remove_spaces(input)
print "["
print kod
print "]"
```
<!-- output: "[A12]" -->
<!-- input: "A 1 2" -->

`remove_spaces` określa, które znaki zachować. Dopiero trzy instrukcje `print` tworzą odpowiedź. Użyj wyniku związanego z `input` tylko raz w całym programie. Własne funkcje `fn` przyjmują liczby, flagi i tablice. Filtry `std:text` korzystają z odrębnej obsługi tekstu w kompilatorze.

## Funkcja z wynikiem tekstowym

Od AIM 17.2 możesz przekazać kilka parametrów `text` i wybrać wynik na podstawie flagi. Sam typ działa bez importu. Moduł `std:text` przyda się, gdy zechcesz zastosować [filtry](std-text.md).

```aim
fn wybierz(a: text, b: text, pierwszy: bool) -> text {
    if pierwszy { return a }
    return b
}

let pokaz_numer = true
let wynik = wybierz(input, "ukryty", pokaz_numer)
pokaz_numer = false
print wynik
```
<!-- output: "ZAM-004" -->
<!-- input: "ZAM-004" -->

Funkcja zapamiętuje wybór przy wywołaniu. Późniejsza zmiana flagi go nie cofnie. Zmień początkowe `true` na `false`, a otrzymasz `ukryty`. Każda ścieżka musi zwracać tekst. W funkcji z wynikiem `text` i podczas wyliczania jej argumentów pomiń `print`, `learn` i `teach`. Do odczytu zwróconego tekstu użyj `print` albo pętli poza taką funkcją.

## Procedury

Jeśli jedynym zadaniem funkcji jest wypisanie danych, pomiń `->` i typ wyniku. Wybierz nazwę, która zapowiada tę czynność, np. `show`. Taką funkcję nazywamy procedurą. Jej wywołanie stanowi osobną instrukcję. Tę samą procedurę można wywołać wielokrotnie.

```aim
fn show(x: u8) {
    print "["
    print x
    print "]"
}

show(42)
show(7)
```
<!-- output: "[42][7]" -->

Samo `return` kończy procedurę wcześniej. W poniższym przykładzie funkcja pomija zero, a wykonanie wraca do następnej instrukcji programu.

```aim
fn show_nonzero(x: u8) {
    if x == 0 { return }
    print x
}

show_nonzero(0)
show_nonzero(42)
```
<!-- output: "42" -->

## Punkt wejścia i pętla po danych

Możesz wykonywać instrukcje na najwyższym poziomie pliku, tak jak w poprzednich przykładach, albo zebrać je w `fn main()`. AIM uruchamia `main` automatycznie. Ta procedura nie przyjmuje parametrów i nie zwraca wartości. Gdy definiujesz `main`, wszystkie instrukcje wykonywalne umieść w funkcjach. Na poziomie pliku pozostają deklaracje, importy i komentarze.

Pętlę `for b in input` umieść w `main` lub w programie głównym bez `main`. Zwykłe funkcje nie odczytują wejścia bezpośrednio. Możesz przekazać cały tekst jako parametr `s: text` i użyć `for b in s` w procedurze lub funkcji zwracającej liczbę albo flagę. Możesz również wywoływać funkcję w pętli i przekazywać jej bieżący bajt.

```aim
fn mark(code: u8) {
    let found = false
    if code == 65 {
        found = true
    }
    if found {
        print "A"
    } else {
        print "."
    }
}

fn main() {
    for b in input {
        mark(b)
    }
}
```
<!-- output: "A..A." -->
<!-- input: "ABCAB" -->

Po zapisaniu tego przykładu w `funkcje.aim` podaj tekst po nazwie modelu.

```powershell
.\aim.cmd build .\funkcje.aim
.\aim.cmd run .\funkcje.onnx ABCAB
```

Wynik to `A..A.`. Bajt 65 odpowiada literze `A`. Warunek `b == "A"` jest dostępny dla bieżącego bajtu pętli. W procedurze porównujesz parametr liczbowy `u8`, dlatego napisz `code == 65`. **Każde wywołanie zaczyna z nowymi wartościami początkowymi zmiennych lokalnych.** Po pierwszym `A` procedura ponownie ustawia `found` na `false`, dzięki czemu dla `B` wypisuje kropkę.

### Co wypisze `print` po przekazaniu argumentu

```aim
fn show_number(x: u8) {
    print x
}

for b in input {
    print b
    print "="
    show_number(b)
    print "\n"
}
```
<!-- output: "A=65\n1=49\n" -->
<!-- input: "A1" -->

W programie sekwencyjnym `print b` kopiuje bieżący bajt z pętli. W procedurze `x` jest już zwykłą liczbą typu `u8`, więc `print x` podaje jej wartość dziesiętną. W tej demonstracji użyj znaków ASCII. Przy literach takich jak `Ł` dopisywanie liczb między kolejnymi bajtami uszkodziłoby kodowanie UTF-8. Do wypisania całego tekstu służy `print input`.

## Co kompilator robi z wywołaniem

Kompilator rozwija ciało funkcji w każdym miejscu wywołania. Powstałe operacje zapisuje w wagach tego samego modelu co resztę programu. Dwa wywołania zapisane w osobnych miejscach mogą zwiększyć rozmiar sieci. Jedno wywołanie wewnątrz pętli korzysta z tych samych wag przy kolejnych bajtach.

Kompilator sprawdza także nieużywane definicje, ale nie dołącza ich do wag. Nie można wywołać funkcji bezpośrednio lub pośrednio z jej własnego ciała. Zagnieżdżenie wywołań jest ograniczone do 64 poziomów. Do limitu wliczają się również otaczające wywołanie bloki i zagnieżdżone wyrażenia.

## Typowe błędy

| Problem | Jak go poprawić |
|---|---|
| Liczba argumentów jest niezgodna z definicją | Dla `fn add(a: u8, b: u8) -> u9` podaj dokładnie dwa argumenty, np. `add(2, 3)`. |
| Brakuje dwukropka, typu lub przecinka w nagłówku `fn` | Dla każdego parametru podaj `nazwa: typ` i oddziel parametry przecinkiem bez końcowego przecinka przed `)`. |
| Argument nie mieści się w typie parametru | Porównaj cały zakres argumentu z typem parametru. Zmienna `u9` może przekroczyć 255, nawet gdy właśnie zapisano w niej 7. Rozważ szerszy parametr. |
| Wynik nie mieści się w zadeklarowanym typie | Poszerz typ po `->`. Jeśli celowo odrzucasz starsze bity, użyj `return wrap(...)`. |
| Brakuje wyniku na jednej ze ścieżek | Dodaj `return` w brakującej gałęzi albo za warunkiem. |
| Wartość zwrotna została zignorowana | Użyj wyniku w wyrażeniu, przypisaniu lub warunku. Liczbę możesz też wypisać przez `print`. |
| Procedura została użyta jako wartość | Zamiast `print show(42)` wywołaj samo `show(42)`. |
| Funkcja nie widzi zmiennej z programu głównego | Dodaj parametr i przekaż wartość podczas wywołania. |
| Program przekracza limit 32 768 neuronów | Ogranicz liczbę miejsc wywołania lub dobierz mniejsze typy, które nadal mieszczą wszystkie potrzebne wartości. |
