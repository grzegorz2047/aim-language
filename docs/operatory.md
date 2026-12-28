# Mnożenie, dzielenie i warunki złożone

Od AIM 1.4 możesz policzyć iloczyn, iloraz całkowity i resztę dwóch bajtów. W pętli po wejściu `b` jest bajtem. Własną liczbę w tym zakresie zadeklaruj jako `u8`.

```aim
let a: u8 = 17
let b: u8 = 5
let iloczyn = a * b
print iloczyn
print " "
print a / b
print " "
print a % b
```
<!-- output: "85 3 2" -->

## Kalkulator na parach bajtów

Po [instalacji](cli.md) uruchom [kalkulator](../examples/arithmetic/byte_ops.aim) na dwóch parach. Drugą liczbą z pary `7 0` jest zero. Program sprawdza dzielnik przed obliczeniem ilorazu i reszty.

```powershell
.\aim.cmd verify .\examples\arithmetic\byte_ops.aim --bytes 17 5 7 0
```

Otrzymasz dwa wiersze.

```text
85 3 2
0 brak dzielenia
```

## Typy i zakresy

W programie sekwencyjnym i w ramce `frame` z tablicą oba argumenty działania `*`, `/` lub `%` muszą mieścić się w zakresie 0…255 już podczas kompilacji. Dla zmiennej liczy się cały zakres typu. Przykładowo `let x: i8 = 5` dopuszcza liczby ujemne, więc `x * 3` zostanie odrzucone. Jeżeli dane są nieujemnymi bajtami, użyj `let x: u8 = 5`.

| Wyrażenie dla dwóch zmiennych `u8` | Zakres wyniku przy poprawnym wykonaniu | Typ dobrany przez `let` |
|---|---|---|
| `a * b` | 0…65 025 | `u16` |
| `a / b` | 0…255 | `u8` |
| `a % b` | 0…254 | `u8` |

Dla zakresów `[a,b]` i `[c,d]` iloczyn ma zakres `[a*c,b*d]`. Gdy `d > 0`, iloraz ma zakres od `floor(a/d)` do `floor(b/max(1,c))`. Reszta mieści się w `[0,min(b,d-1)]`. Dlatego np. `piksel % 16` mieści się w `u4`. Podczas dalszych działań kompilator uwzględnia zakres poprzedniego wyniku. `a * b / 2` dla dwóch `u8` wymaga dzielenia liczby szerszej niż bajt, więc jest błędem kompilacji. Używaj [`wrap`](liczby.md#co-zrobić-z-przepełnieniem) tylko wtedy, gdy chcesz odrzucić najstarsze bity.

**Uwaga na procenty.** Dla `a = 3` i `b = 7` wyrażenie `a / b * 100` da `0`, bo dzielenie całkowite odrzuca część ułamkową przed mnożeniem. Przy zmiennych `u8` kompilator sekwencyjny odrzuci też `a * 100 / b`, bo iloczyn może przekroczyć 255. W [ramce z rekordem](aim-6.0.md) obliczenie `x.a * 100 / x.b` dla tych samych pól jest dozwolone i daje `42`. Sprawdź najpierw, czy dzielnik jest dodatni.

W programie sekwencyjnym dzielenie lub modulo przez zero, także literał `0`, kończy **wykonanie** statusem modelu `3`. W trybie jednorazowym wynik jest wtedy pusty, nawet gdy wcześniejsze `print` wypisały dane. `aim run` kończy się kodem procesu 1. Osobny kod modelu sprawdzisz przez wyjście `status` w ONNX. W ramkach sprawdzaj status osobno dla każdego wiersza.

## Kiedy prawa strona się wykona

Jeśli pierwszy warunek przy `&&` jest fałszywy lub pierwszy przy `||` jest prawdziwy, AIM pomija całą prawą stronę. To obejmuje wywołania funkcji i odczyty z tablic. Kompilator zawsze sprawdza składnię i typy po obu stronach.

```aim
let n: u8 = 0
if n != 0 && 100 / n > 2 {
    print "duży iloraz"
} else {
    print "brak lub mały iloraz"
}
```
<!-- output: "brak lub mały iloraz" -->

```aim
let seen: [bool; 2] = [true, false]
for i in input {
    if i >= len(seen) || !seen[i] { print "?" }
}
```
<!-- output: "??" -->
<!-- input: "\u0000\u0001\u0002" -->

Zapisz ten przykład w pliku `indeksy.aim` i uruchom `aim verify indeksy.aim --bytes 0 1 2`. Wynik to `??`. Pod indeksem 0 jest `true`, więc pętla nic nie wypisuje. Pod indeksem 1 jest `false`, stąd pierwszy znak zapytania. Indeks 2 leży poza tablicą. Lewa strona `||` jest już prawdziwa, więc AIM wypisuje drugi znak zapytania bez odczytu `seen[2]`.

Tekst `012` to bajty 48, 49 i 50. Wszystkie trzy indeksy wykraczają poza tablicę, więc dla takiego wejścia dostaniesz `???`.

## Kolejność obliczeń

Kolejne wiersze mają malejący priorytet. Działania w jednym wierszu wykonują się od lewej do prawej. Nawiasy mogą grupować zarówno liczby, jak i warunki. Nowy wiersz nie kończy wyrażenia. Przy `x = 5` zapis `print x` z `-1` w następnym wierszu wypisze `4`. Aby wypisać dwie osobne liczby, dodaj drugą instrukcję `print -1` i wybrany separator.

| Operatory | Działanie |
|---|---|
| jednoargumentowe `-` | Zmiana znaku liczby |
| `*`, `/`, `%` | Działania na bajtach |
| `+`, `-` | Dodawanie i odejmowanie |
| `==`, `!=`, `<`, `>`, `<=`, `>=` | Jedno porównanie liczb |
| `!` | Negacja warunku, także całego porównania |
| `&&` | Oba warunki prawdziwe |
| `||` | Przynajmniej jeden warunek prawdziwy |

```aim
let a = 2 + 3 * 4 == 14 && !(true && false)
let b = true || false && false
if a && b { print "ok" }
```
<!-- output: "ok" -->

## Jak sprawdzić wagi

Mnożenie w [generatorze sieci](../network.py) sumuje iloczyny par bitów. Dzielenie porównuje kolejne przesunięcia dzielnika z bieżącą resztą i w razie potrzeby je odejmuje. Oba działania wykonuje ta sama komórka ReLU, której używają programy bez arytmetyki.

[Pełny test](../tests/verify_byte_ops.py) kompiluje trzy programy i uruchamia je w ONNX Runtime. Dla każdego operatora porównuje wszystkie 65 536 par wejściowych z wynikiem Pythona albo sprawdza status `3` i pusty wynik przy zerowym dzielniku. Może potrwać kilka minut.

```powershell
.\.venv\Scripts\python.exe tests\verify_byte_ops.py
```
