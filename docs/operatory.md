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

Program czyta pary bajtów i sprawdza dzielnik przed obliczeniem ilorazu i reszty. Zapisz go jako `dzialania.aim`.

```aim
# Wejście to pary bajtów. W każdej linii podaj iloczyn, iloraz i resztę.
let first: u8 = 0
let ready = false
for b in input {
    if ready {
        print first * b
        if b != 0 {
            print " "
            print first / b
            print " "
            print first % b
        } else {
            print " brak dzielenia"
        }
        print "\n"
    } else {
        first = b
    }
    ready = !ready
}
if ready { print "Brakuje drugiego bajtu\n" }
```
<!-- output: "85 3 2\n0 brak dzielenia\n" -->
<!-- input: "\u0011\u0005\u0007\u0000" -->

Po [instalacji](cli.md) uruchom program na dwóch parach. W parze `7 0` dzielnikiem jest zero.

```powershell
aim verify dzialania.aim --bytes 17 5 7 0
```

Otrzymasz dwa wiersze.

```text
85 3 2
0 brak dzielenia
```

## Jak sprawdzić wagi

Mnożenie w [generatorze sieci](../aim_lang/core/network.py) sumuje iloczyny par bitów. Dzielenie porównuje kolejne przesunięcia dzielnika z bieżącą resztą i w razie potrzeby je odejmuje. Oba działania wykonuje ta sama komórka ReLU, której używają programy bez arytmetyki.

[Pełny test](../tests/verify_byte_ops.py) kompiluje trzy programy i uruchamia je w ONNX Runtime. Dla każdego operatora porównuje wszystkie 65 536 par wejściowych z wynikiem Pythona albo sprawdza status `3` i pusty wynik przy zerowym dzielniku. Może potrwać kilka minut.

```powershell
.\.venv\Scripts\python.exe tests\verify_byte_ops.py
```
