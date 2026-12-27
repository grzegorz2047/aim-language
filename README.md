# AIM Language 0.3

AIM to eksperymentalny język programowania, w którym **programem wynikowym jest sieć neuronowa**. Kompilator oblicza jej wagi bezpośrednio z kodu. Każdy warunek, zapis flagi i wypisanie bajtu ma dokładne odwzorowanie w macierzach. Kompilacja nie wymaga treningu.

Wersja 0.3 wprowadza [funkcje, argumenty i zwracanie wartości](docs/funkcje.md). W jednym modelu możesz połączyć kilka obliczeń, przekazywać wyniki między funkcjami i przetwarzać dane podane przy uruchomieniu. Nadal działają programy wykorzystujące [liczby i porównania z wersji 0.2](docs/liczby.md).

## Pierwszy program

Plik [examples/hello.aim](examples/hello.aim) zawiera jedną linię.

```aim
print "hello world"
```
<!-- output: "hello world" -->

W systemie Windows z zainstalowanym Pythonem otwórz PowerShell w katalogu sklonowanego repozytorium `aim-language`. Przykłady przetestowano na Pythonie 3.14. Przy pierwszym uruchomieniu utwórz środowisko i zainstaluj zależności z [requirements.txt](requirements.txt).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Skompiluj program i uruchom model. Skrypt `aim.cmd` korzysta z lokalnego środowiska `.venv`. Po aktywacji środowiska można też wywołać kompilator przez `python aim.py`.

```powershell
.\aim.cmd build .\examples\hello.aim
.\aim.cmd run .\examples\hello.onnx
```

Wynik to dokładnie `hello world`, bez dodatkowego znaku końca wiersza. Kompilacja zapisuje obok źródła dwa niezależne pliki i zastępuje ich poprzednie wersje.

| Plik | Zawartość | Wykonanie |
|---|---|---|
| [hello.safetensors](examples/hello.safetensors) | Cztery jawne tensory, 552 parametry float32 | Ogólna funkcja `infer` z [runtime.py](runtime.py) i NumPy |
| [hello.onnx](examples/hello.onnx) | Te same wagi, graf obliczeń i pętla wejścia/wyjścia | ONNX Runtime, jedno wywołanie |

Żaden z tych plików nie wymaga źródła, drugiego pliku ani dostępu do sieci. SafeTensors przechowuje wyłącznie liczby i opis tensorów. ONNX zawiera również sposób ich użycia. Oba formaty pozwalają odczytać i zmienić wagi.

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

Pełny przykład [functions.aim](examples/functions.aim) oblicza minimum, maksimum i rozstęp. Aby go uruchomić, wpisz w PowerShellu poniższe polecenia.

```powershell
.\aim.cmd build .\examples\functions.aim
.\aim.cmd run .\examples\functions.onnx --bytes 12 4 25 9
.\aim.cmd run .\examples\functions.safetensors --bytes 12 4 25 9
```

W obu przypadkach wynik to `min = 4, max = 25, rozstęp = 21`. [Przewodnik po funkcjach](docs/funkcje.md) pokazuje też argumenty logiczne, zmienne lokalne, procedury oraz obsługę błędów.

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

Gotowy [calc.aim](examples/calc.aim) czyta pary bajtów podczas wykonania. Skompiluj go raz i uruchom z różnymi liczbami.

```powershell
.\aim.cmd --version
.\aim.cmd build .\examples\calc.aim
.\aim.cmd run .\examples\calc.onnx --bytes 10 250           # 260 -240
.\aim.cmd run .\examples\calc.safetensors --bytes 255 1    # 256 254
```

Opcja `--bytes` przekazuje każdą liczbę od 0 do 255 jako jeden bajt. Argument tekstowy `10` przekazuje dwa bajty UTF-8 odpowiadające cyfrom `1` i `0`. Zobacz [przykłady obliczeń i obsługi przepełnienia](docs/liczby.md) oraz [opis działania układu arytmetycznego](docs/arytmetyka.md).

## Program z pamięcią

[parity.aim](examples/parity.aim) odpowiada na pytanie, czy w tekście wystąpiła nieparzysta liczba znaków `1`. Flaga zmienia wartość przy każdym takim znaku. Pozostałe bajty niczego w niej nie zmieniają.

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
| `seen = !seen` | Przypisuje wynik wyrażenia logicznego. |
| `if seen { … } else { … }` | Wybiera blok. Część `else` jest opcjonalna. Warunki można zagnieżdżać. |
| `for b in input { … }` | Przechodzi raz po bajtach wejścia. Dozwolona jest jedna taka pętla na najwyższym poziomie. |
| `print b` | Kopiuje bieżący bajt. Działa również dla danych binarnych. |
| `b == "1"`, `b != 49` | Porównuje bajt z jednobajtowym napisem lub liczbą 0–255. |
| `# komentarz` | Pomija resztę wiersza. Średniki po instrukcjach są opcjonalne. |

Teksty mogą zawierać dowolne znaki UTF-8, lecz pętla odczytuje po jednym bajcie. Na przykład `ą` ma dwa bajty, więc `print "ą"` jest poprawne, a `b == "ą"` powoduje błąd kompilacji.

## Jak kod staje się wagami

1. [Analizator składni](syntax.py) zbiera nagłówki funkcji. [Kompilator](compiler.py) rozwija każde wywołanie w miejscu użycia i rozkłada program na kroki. Każdy bajt literału ma własny krok, warunek wskazuje dwie możliwe kontynuacje, a pętla przechodzi do następnego bajtu. Na końcu jest krok STOP.
2. Wektor stanu `h` zawiera jedną aktywną pozycję programu, flagi, bity liczb i robocze cyfry dziesiętne. Wejście `x` to osiem bitów bieżącego bajtu od najmłodszego do najstarszego oraz znacznik końca wejścia.
3. W każdym kroku sieć liczy te same dwie warstwy. Symbol `@` oznacza mnożenie macierzowe, a `ReLU` zastępuje liczby ujemne zerem.

```text
h = h0
r = ReLU(concat(h, x) @ W + b)
z = r @ V
z = [następny stan h | 8 bitów bajtu | wypisz | przesuń wejście | stop]
```

Przykładowo neuron `ReLU(p + f - 1)` przyjmuje wartość 1 dokładnie wtedy, gdy aktywny jest krok `p` i ustawiona jest flaga `f`. Projekcja `V` kieruje wynik do odpowiedniej pozycji następnego stanu. Dla porównania bajtu neuron sprawdza jednocześnie osiem bitów. Wagi kodują również wyjście i zatrzymanie.

| Tensor | Kształt | Rola |
|---|---|---|
| `h0` | `[H]` | Początkowa pozycja i wartości flag |
| `W` | `[H + 9, R]` | Połączenia stanu i wejścia z neuronami ReLU |
| `b` | `[R]` | Przesunięcia progów |
| `V` | `[R, H + 11]` | Projekcja na następny stan, dane i trzy sygnały sterujące |

`H` oznacza długość stanu, a `R` liczbę neuronów warstwy ukrytej. W `hello.aim` obie wartości wynoszą 12. Model wykonuje 11 kroków wypisujących i jeden krok STOP. Dwie kolejne litery `l` powstają w różnych stanach. Wykonanie modelu nie wymaga parsera ani kodu źródłowego AIM. [Eksporter ONNX](onnx_export.py) umieszcza w grafie tę samą komórkę z obsługą wejścia i wyjścia.

## Uruchomienie modelu bez AIM

Skopiuj sam `hello.onnx` do katalogu z poniższym skryptem. Wystarczą NumPy i ONNX Runtime. Dla modelu z wejściem zamień `b""` na wybrane bajty.

```python
import numpy as np
import onnxruntime as ort

model = ort.InferenceSession("hello.onnx", providers=["CPUExecutionProvider"])
data = np.frombuffer(b"", dtype=np.uint8)
result, = model.run(["output"], {"input": data})
print(result.tobytes().decode("utf-8"))
```

## Eksperyment z wagami

Uruchom poniższy kod w katalogu repozytorium. Zmiana jednego współczynnika w pamięci zamienia pierwsze `h` (104) w `i` (105).

```python
from safetensors.numpy import load_file
from runtime import infer

w = load_file("examples/hello.safetensors")
print(infer(w))                        # b'hello world'
w["V"][0, w["h0"].size] = 1            # najmłodszy bit pierwszego bajtu
print(infer(w))                        # b'iello world'
```

## Granice prototypu

To deterministyczna sieć rekurencyjna realizująca automat ze skończoną pamięcią. Odtwarza dokładnie zapisane reguły. Nie uczy się z danych i nie jest modelem językowym. Wejście może mieć zmienną długość, ale rozmiar stanu jest ustalony przy kompilacji. Funkcje mają statycznie przydzielone miejsce w modelu. AIM nie obsługuje stosu, nieograniczonych liczników ani rekurencji.

Jedyny skok wstecz zużywa bajt wejścia. Dla `N` bajtów wykonanie zajmuje najwyżej `H × (N + 1)` kroków. Wersja ONNX gromadzi wyniki kroków przed odfiltrowaniem pustych. Oba wykonania buforują dane w pamięci. Gęste macierze zajmują miejsce rosnące w przybliżeniu kwadratowo z rozmiarem programu. Kompilator ogranicza szerokość warstwy do 2048 neuronów. To prototyp do badania kompilacji, a długie teksty są tańsze w zwykłym programie.

## Testy

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Testy porównują wykonanie modeli SafeTensors i ONNX, uruchamiają je po usunięciu tymczasowego źródła, sprawdzają każdy możliwy bajt i modyfikują wagi bez ponownej kompilacji. Bloki `aim` w tym pliku i w przewodnikach również są kompilowane i wykonywane w obu formatach.

Dłuższy test liczy sumy i różnice wszystkich 65 536 par bajtów w modelu ONNX. Po zmianie kompilatora należy najpierw przebudować model.

```powershell
.\aim.cmd build .\examples\calc.aim
.\.venv\Scripts\python.exe tests\verify_u8.py
```

### Dodawanie kolejnych funkcji

Do każdej nowej funkcji języka dołącz przykład użycia z oczekiwanym wynikiem, test poprawnego działania w obu formatach i testy przypadków granicznych. Jeśli zmiana wprowadza nowe błędy kompilacji, pokaż też, jak poprawić kod użytkownika.

W pliku README lub w przewodniku w `docs/` oznacz blok kodu jako `aim`. Bezpośrednio pod nim dopisz komentarz `<!-- output: "wynik" -->`, a dla programów z wejściem także `<!-- input: "tekst" -->`. Wartości są napisami JSON. Znak końca wiersza zapisuj jako `\n`. Testy dokumentacji wykonują każdy blok osobno i porównują dokładne bajty.
