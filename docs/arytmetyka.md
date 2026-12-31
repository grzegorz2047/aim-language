# Jak AIM oblicza wynik w wagach

Model [calc.onnx](../examples/calc.onnx) przyjmuje zwykły wektor bajtów. Dla pary `10 250` zwraca tekst `260 -240` i koniec wiersza. Poniższy skrypt używa bezpośrednio ONNX Runtime. Uruchom go w katalogu projektu po [instalacji zależności](cli.md).

```python
import numpy as np
import onnxruntime as ort

model = ort.InferenceSession("examples/calc.onnx", providers=["CPUExecutionProvider"])
data = np.array([10, 250], dtype=np.uint8)
output, = model.run(["output"], {"input": data})
assert output.tobytes() == b"260 -240\n"
```

Ten sam wynik uzyskasz z czterech tensorów przez funkcję `infer` w [aim_lang/core/runtime.py](../aim_lang/core/runtime.py).

```python
from safetensors.numpy import load_file
from aim_lang.core.runtime import infer

weights = load_file("examples/calc.safetensors")
assert infer(weights, bytes([10, 250])) == b"260 -240\n"
```

## Reprezentacja liczb

Każdy bit zajmuje jedną składową stanu. Dzięki temu nawet liczby 64-bitowe zachowują dokładność przy obliczeniach na wagach float32. Komórka operuje na małych liczbach całkowitych. Wartości ujemne używają kodu uzupełnień do dwóch.

```aim
let x: u64 = 18446744073709551615
print x + 1
```
<!-- output: "18446744073709551616" -->

[Kompilator](../aim_lang/core/compiler.py) wyznacza zakresy liczb. Dla dodawania dwóch przedziałów sumuje dolne i górne granice, a dla odejmowania uwzględnia najniższą i najwyższą możliwą różnicę. Analiza jest ostrożna. Na przykład dla zmiennej `x: u8` wyrażenie `x - x` otrzymuje zakres od −255 do 255, chociaż podczas wykonania wynik zawsze wyniesie zero.

## Dodawanie i odejmowanie

[Moduł liczb całkowitych](../aim_lang/core/integers.py) rozkłada działanie na kroki od najmłodszego bitu. Dla bitów `a`, `b` i przeniesienia `c` wartość `s = a + b + c` mieści się między 0 a 3. [Generator wag](../aim_lang/core/network.py) realizuje sumator za pomocą ReLU.

```text
nowe_przeniesienie = ReLU(s - 1) - ReLU(s - 2)
bit_wyniku = s - 2 * nowe_przeniesienie
```

| s | Bit wyniku | Nowe przeniesienie |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 1 | 0 |
| 2 | 0 | 1 |
| 3 | 1 | 1 |

Odejmowanie korzysta z tego samego sumatora. Kompilator odwraca bity drugiego składnika i ustawia pierwsze przeniesienie na jeden. W razie potrzeby rozszerza liczby ze znakiem przez powtórzenie bitu znaku.

## Porównania i wypisywanie

Porównania sprawdzają znak różnicy albo to, czy wszystkie jej bity są zerami. Wynik może sterować wyborem gałęzi albo zostać zapisany we fladze.

Przy wypisywaniu sieć emituje minus dla liczby ujemnej, a następnie przelicza wartość bezwzględną na cyfry. Zaczyna od najbardziej znaczącego bitu. Dla każdego nowego bitu podwaja dotychczasową liczbę dziesiętną i dodaje bit. Cyfry co najmniej równe 5 przed podwojeniem powodują przeniesienie do kolejnej pozycji. Na koniec sieć pomija zera wiodące i zwraca bajty ASCII cyfr. Liczba zero zawsze daje jeden znak.

## Sprawdzenie wyniku

Standardowy zestaw testów uruchamia programy w obu formatach, sprawdza diagnostykę kompilatora oraz przykłady z dokumentacji. Dodatkowy test wylicza wszystkie 65 536 par liczb ośmiobitowych w ONNX i porównuje dokładne bajty sum oraz różnic z wynikami Pythona.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\aim.cmd build .\examples\calc.aim
.\.venv\Scripts\python.exe tests\verify_u8.py
```

Test wyczerpujący dotyczy wejść `u8` przykładu `calc.aim`. Dla większych szerokości testy obejmują wybrane wartości graniczne.
