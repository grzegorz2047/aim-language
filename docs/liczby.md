# Liczby całkowite w AIM Language

## Pierwsze obliczenie

Zapisz poniższy program jako `wynik.aim` w katalogu projektu. Każdy przykład w tym przewodniku to osobny program.

```aim
let x: u8 = 10
let y = x + 20
print y
```
<!-- output: "30" -->

Po [instalacji zależności](cli.md) otwórz PowerShell w katalogu projektu.

```powershell
.\aim.cmd build .\wynik.aim
.\aim.cmd run .\wynik.onnx
.\aim.cmd run .\wynik.safetensors
```

Oba modele wypiszą `30`. Po zmianie kodu ponownie uruchom `build`. Polecenie `run` korzysta z ostatniego skompilowanego pliku. Instrukcja `print` wypisuje liczbę dziesiętnie i nie dodaje końca wiersza.

## Wybór typu

Litera `u` oznacza liczbę bez znaku, a `i` liczbę ze znakiem. Liczba po literze określa szerokość typu w bitach. Jawnie można zadeklarować typy od `u1` do `u64` oraz od `i2` do `i64`. Wartość bezwzględna literału dziesiętnego nie może przekraczać 18 446 744 073 709 551 615. W kodzie wpisuj cyfry bez spacji.

Wyniki działań i zmienne z typem dobranym przez kompilator mogą być szersze. Na przykład suma dwóch zmiennych `u64` otrzymuje 65 bitów. **Licznik deklaruj z jawnym typem.** Zarówno `let n = 0`, jak i `let n = 1` dają `u1` o zakresie 0…1. Zapis `n = wrap(n + 1)` przy takim typie na przemian daje 1 i 0. Po trzech krokach zobaczysz 1. [Przykład z limitem](#przykład-z-licznikiem) pokazuje, jak wykryć przepełnienie.

| Typ | Najmniejsza wartość | Największa wartość | Przykładowe zastosowanie |
|---|---:|---:|---|
| `u1` | 0 | 1 | pojedynczy bit liczby |
| `u8` | 0 | 255 | bajt |
| `u9` | 0 | 511 | suma dwóch bajtów |
| `i8` | −128 | 127 | temperatura |
| `i9` | −256 | 255 | różnica dwóch bajtów |

Deklaruj zmienne liczbowe za pomocą `let` poza pętlą i blokami warunkowymi. Później możesz nadawać im nowe wartości. W poniższym przykładzie program zapamiętuje drugi odczyt temperatury i wypisuje `-3`.

```aim
let temperatura: i8 = 5
temperatura = -3
print temperatura
```
<!-- output: "-3" -->

Możesz również wypisać ujemną liczbę bez deklarowania zmiennej.

```aim
print -42
```
<!-- output: "-42" -->

## Dodawanie i odejmowanie

`+` i `-` mają ten sam priorytet. AIM liczy od lewej do prawej. Wyrażenie `10 - 4 - 1` daje `5`. Nawiasy zmieniają kolejność działań i można je zagnieżdżać.

```aim
let x: u4 = 10
print x - (4 - (2 - 1))
```
<!-- output: "7" -->

Gdy pomijasz typ, kompilator wyznacza zakres wyniku. Dla zmiennej uwzględnia cały zakres jej typu, a dla literału konkretną zapisaną liczbę. W pierwszym przykładzie `x` może przyjąć każdą wartość od 0 do 255. Dodanie `20` daje zakres od 20 do 275, więc `y` otrzymuje typ `u9`.

Suma dwóch wartości `u8` mieści się w zakresie od 0 do 510. AIM rozszerza wynik do `u9`, dzięki czemu zachowuje także dziewiąty bit.

```aim
let a: u8 = 250
let b: u8 = 10
let suma = a + b
print suma
```
<!-- output: "260" -->

Różnica dwóch wartości `u8` może wynieść od −255 do 255. Kompilator wybiera `i9`, więc program może zwrócić wynik ujemny.

```aim
let a: u8 = 10
let b: u8 = 255
let roznica = a - b
print roznica
```
<!-- output: "-245" -->

Więcej przykładów znajdziesz w przewodniku [Mnożenie, dzielenie i warunki złożone](operatory.md).

## Co zrobić z przepełnieniem

Jeśli `x` ma typ `u8`, przypisanie `x = x + 1` może próbować zapisać `256`. Kompilator zgłosi błąd nawet wtedy, gdy początkowa wartość `x` jest mała. Masz dwie możliwości.

**Zachowaj pełny wynik.** Wypisz wyrażenie bezpośrednio lub przypisz je do nowej zmiennej przez `let wynik = x + 1`.

```aim
let x: u8 = 255
print x + 1
```
<!-- output: "256" -->

**Zawijaj licznik.** Jeśli świadomie chcesz wrócić do zera po 255, użyj `wrap`. AIM zachowa tylko najmłodsze bity mieszczące się w typie docelowym.

```aim
let x: u8 = 255
x = wrap(x + 1)
print x
```
<!-- output: "0" -->

`wrap(...)` może stanowić całą prawą stronę przypisania do istniejącej zmiennej liczbowej lub deklaracji `let` z jawnym typem. Od wersji 0.3 można też użyć [`return wrap(...)` w funkcji](funkcje.md#typ-wyniku-i-zakres-wartości). Typ docelowy określa liczbę zachowanych bitów. Przykładowo 17 po ograniczeniu do czterech bitów daje 1.

```aim
let pozycja: u4 = wrap(17)
print pozycja
```
<!-- output: "1" -->

W typach ze znakiem najwyższy zachowany bit określa znak. W typie `i8` liczba 128 zawija się do −128.

## Porównania i flagi

Operatory `==` i `!=` sprawdzają równość i nierówność. Do sprawdzania kolejności służą `<`, `<=`, `>` oraz `>=`. Wynik porównania możesz wykorzystać w `if` albo zapisać w istniejącej fladze logicznej.

```aim
let stan: u8 = 3
let malo = false
malo = stan < 5
if malo {
    print "Uzupełnij zapas"
} else {
    print "Zapas wystarczy"
}
```
<!-- output: "Uzupełnij zapas" -->

Flagi zachowują składnię `true`, `false` i `!`. Możesz też bezpośrednio porównać liczbę ujemną z zerem.

```aim
let saldo: i8 = -3
if saldo >= 0 {
    print "Bez długu"
} else {
    print "Dług"
}
```
<!-- output: "Dług" -->

Możesz od razu zapisać wynik porównania w zmiennej typu `bool`. Flaga zachowuje wartość obliczoną w chwili przypisania. Po zmianie liczb trzeba powtórzyć porównanie, aby ją odświeżyć.

```aim
let x: u8 = 9
let ok: bool = x == 9
x = 0
if ok { print "początkowo 9" }
```
<!-- output: "początkowo 9" -->

## Bajty wejściowe w obliczeniach

W pętli `for b in input` bieżący bajt `b` ma zakres `u8`. Samo `print b` kopiuje go bez zmian. W wyrażeniu liczbowym, takim jak `b + 1`, AIM liczy na wartości bajtu i wypisuje wynik dziesiętnie.

```aim
for b in input {
    print b
    print "="
    print b + 1
    print "\n"
}
```
<!-- output: "A=66\nB=67\nC=68\n" -->
<!-- input: "ABC" -->

Zapisz ten przykład w pliku `bajty.aim`. Wejście przekaż jako argument po nazwie modelu.

```powershell
.\aim.cmd build .\bajty.aim
.\aim.cmd run .\bajty.onnx ABC
```

Litera `A` ma wartość 65, więc w pierwszym wierszu zobaczysz `A=66`. Cyfra `1` przekazana jako tekst ma wartość bajtu 49. Do porównania z cyfrą wpisaną w polu tekstowym użyj `b == "1"`. Warunek `b == 1` pasuje do pojedynczego bajtu podanego przez `--bytes 1`. Znak `ą` w UTF-8 zajmuje dwa bajty. Dopisywanie liczb pomiędzy nimi uszkodziłoby tekst. Do próby powyżej wybierz znaki ASCII.

### Przekazywanie liczb z konsoli

Zapis `--bytes 7 5` podaje modelowi dwa bajty o wartościach 7 i 5. Możesz używać liczb od 0 do 255, oddzielonych spacjami. W jednym wywołaniu wybierz jeden sposób podania danych — argument tekstowy, `--stdin` albo `--bytes`.

Przykład [calc.aim](../examples/calc.aim) czyta pary bajtów. W każdym wierszu zwraca sumę i różnicę w kolejności pierwszy minus drugi. Dla ostatniego bajtu bez pary wypisuje komunikat o brakującym bajcie.

```powershell
.\aim.cmd build .\examples\calc.aim
.\aim.cmd run .\examples\calc.onnx --bytes 7 5 0 255
```

Wynik dla tych dwóch par

```text
12 2
255 -255
```

## Przykład z licznikiem

Ten program liczy wielkie litery `A`. Dla `BANANA` wynikiem jest `3`. Typ `u16` mieści do 65 535 wystąpień. Po przekroczeniu tej granicy program zgłosi problem zamiast podać błędny wynik.

```aim
let licznik: u16 = 0
let za_duzo = false
for b in input {
    if b == "A" {
        if licznik < 65535 {
            licznik = wrap(licznik + 1)
        } else {
            za_duzo = true
        }
    }
}
if za_duzo {
    print "Ponad 65535"
} else {
    print licznik
}
```
<!-- output: "3" -->
<!-- input: "BANANA" -->

Warunek `licznik < 65535` chroni przed utratą danych. Kompilator sprawdza cały zakres typu także wewnątrz `if`, więc bez `wrap` odrzuciłby przypisanie. W tej gałęzi suma zawsze mieści się w `u16`.

Dla porównania [gotowy licznik](../examples/count.aim) celowo używa `u8` i wraca do zera przy 256. wystąpieniu. Dla krótkiego słowa `BANANA` także wypisze `3`.

```powershell
.\aim.cmd run .\examples\count.onnx BANANA
```

## Rozwiązywanie problemów

| Objaw | Co sprawdzić |
|---|---|
| Wynik nie mieści się w typie | Wybierz szerszy typ docelowy lub pozwól kompilatorowi dobrać go przez `let`. Przed użyciem `wrap` upewnij się, że obliczony wynik zmieści się w typie lub że zamierzasz odrzucić starsze bity. |
| Po przekroczeniu `limit` znika wynik | Jeśli po ostatnim dozwolonym obrocie warunek [pętli `while`](pamiec.md#limit-pętli) pozostaje prawdziwy, wykonanie jednorazowe kończy się błędem i odrzuca także wcześniejszy wynik. |
| Błąd przy deklaracji w pętli | Przenieś `let` na najwyższy poziom programu. W pętli przypisuj nową wartość do istniejącej zmiennej. |
| Licznik przełącza się między 0 i 1 | Przy `let n = 0` AIM wnioskuje `u1`. Wyrażenie `wrap(n + 1)` zachowuje wtedy tylko najmłodszy bit. Wybierz np. `let n: u16 = 0` i sprawdź górną granicę przed zwiększeniem licznika. |
| Zamiast liczby pojawia się znak | `print b` i `print (b)` kopiują bieżący bajt pętli. Jego wartość dziesiętną wypiszesz przez `print b + 0`. |
| Zamiast znaku pojawia się liczba | Po zapisaniu bajtu w zmiennej lub tablicy albo przekazaniu go jako parametr `u8` wypisujesz liczbę. Aby skopiować bajt, użyj bezpośrednio `print b` w pętli. |
| Program przekracza limit 32 768 neuronów | Ogranicz szerokość typów do potrzebnego zakresu, zmniejsz liczbę działań lub podziel program na mniejsze przykłady. |
| Model nadal zwraca poprzedni wynik | Sprawdź, czy `build` zakończył się pomyślnie. Aby prześledzić wykonanie, wywołaj `.\aim.cmd run .\wynik.safetensors --trace`. |
