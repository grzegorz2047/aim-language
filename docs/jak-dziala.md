# Jak działa model z AIM

[English](en/jak-dziala.md) · **Polski**

Ta strona pokazuje, co znajduje się w plikach utworzonych przez AIM i jak użyć ich bez AIM. Do pisania programów ta wiedza nie jest potrzebna.

## Najmniejszy program

Plik [examples/hello.aim](../examples/hello.aim) zawiera jedną linię.

```aim
print "hello world"
```
<!-- output: "hello world" -->

W systemie Windows z zainstalowanym Pythonem otwórz PowerShell w katalogu repozytorium lub rozpakowanej paczki, obok pliku `aim.cmd`. Przykłady przetestowano na Pythonie 3.14. Przy pierwszym uruchomieniu utwórz środowisko i zainstaluj zależności z [requirements.txt](../requirements.txt).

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
| [hello.safetensors](../examples/hello.safetensors) | Cztery jawne tensory, 552 parametry float32 | Ogólna funkcja `infer` z [aim_lang/core/runtime.py](../aim_lang/core/runtime.py) i NumPy |
| [hello.onnx](../examples/hello.onnx) | Te same wagi, graf obliczeń i pętla wejścia/wyjścia | ONNX Runtime, jedno wywołanie |

Żaden z tych plików nie wymaga źródła, drugiego pliku ani dostępu do sieci. SafeTensors przechowuje wyłącznie liczby i opis tensorów. ONNX zawiera również sposób ich użycia. Oba formaty pozwalają odczytać i zmienić wagi.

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

W modelach z pętlą `while` lub dynamicznym dostępem do tablic ONNX zwraca także kod `status`. Sprawdź go przed użyciem wyniku. Kod 0 oznacza sukces. [Instrukcja uruchomienia i lista błędów](pamiec.md#uruchamianie-modelu-poza-aim) zawiera też przykład dla ONNX Runtime. Polecenie `aim run` sprawdza kod automatycznie.

## Jak kod staje się wagami

1. [Analizator składni](../aim_lang/core/syntax.py) zbiera nagłówki funkcji. [Kompilator](../aim_lang/core/compiler.py) rozwija każde wywołanie w miejscu użycia i rozkłada program na kroki. Każdy bajt literału ma własny krok, a warunek wskazuje dwie możliwe kontynuacje. Pętla `for` przechodzi do następnego bajtu. Pętla `while` wraca do sprawdzenia warunku. Na końcu jest krok STOP.
2. Wektor stanu `h` zawiera jedną aktywną pozycję programu, flagi, bity liczb i tablic, liczniki pętli i robocze cyfry dziesiętne. Wejście `x` to osiem bitów bieżącego bajtu od najmłodszego do najstarszego oraz znacznik końca wejścia.
3. Gdy program wywołuje klasyfikator lub zespół, sieci wyliczają wyniki klas z argumentów. Bity numeru zwycięskiej klasy i opcjonalnie siedem bitów oceny trafiają na koniec `x`. W pozostałych krokach te miejsca zawierają zera.
4. W każdym kroku sieć liczy te same dwie warstwy sterujące. Symbol `@` oznacza mnożenie macierzowe, a `ReLU` zastępuje liczby ujemne zerem.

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
| `W` | `[H + 9 + P, R]` | Połączenia stanu, wejścia i predykcji z neuronami ReLU |
| `b` | `[R]` | Przesunięcia progów |
| `V` | `[R, H + 11]` | Projekcja na następny stan, dane i trzy sygnały sterujące |
| `steps_per_token` | skalar int64 | Opcjonalny budżet kroków dla modeli z pętlą `while` lub zmiennym indeksem |
| `model.i.layers.j.weight`, `model.i.layers.j.bias` | `[wyjścia, wejścia]`, `[wyjścia]` | Wagi i przesunięcia warstwy `j` klasyfikatora `i` |
| `model.i.steps`, `model.i.inputs` | `[K]`, `[K, cechy, 8]` | Pozycje `K` wywołań i adresy bitów ich argumentów |
| `model.i.members` | wektor int64 | Indeksy klasyfikatorów zespołu. Zespół i osobne wywołania tego samego klasyfikatora współdzielą wagi. |
| `model.i.percent` | skalar float64 | Skala 100 dla predykcji, które zwracają także ocenę procentową |

`H` oznacza długość stanu, a `R` liczbę neuronów warstwy ukrytej. `P` to łączna szerokość pól na numery klas i oceny wywoływanych modeli i zespołów. W `hello.aim` mamy `H = R = 12` oraz `P = 0`. Model wykonuje 11 kroków wypisujących i jeden krok STOP. Dwie kolejne litery `l` powstają w różnych stanach. Wykonanie modelu nie wymaga parsera ani kodu źródłowego AIM. [Eksporter ONNX](../aim_lang/core/onnx_export.py) umieszcza w grafie tę samą komórkę z obsługą wejścia i wyjścia.

## Eksperyment z wagami

Uruchom poniższy kod w katalogu repozytorium. Zmiana jednego współczynnika w pamięci zamienia pierwsze `h` (104) w `i` (105).

```python
from safetensors.numpy import load_file
from aim_lang.core.runtime import infer

w = load_file("examples/hello.safetensors")
print(infer(w))                        # b'hello world'
w["V"][0, w["h0"].size] = 1            # najmłodszy bit pierwszego bajtu
print(infer(w))                        # b'iello world'
```

## Granice wykonania

Część sterująca jest siecią rekurencyjną ze skończoną pamięcią. Wejście może mieć zmienną długość, ale rozmiar stanu jest ustalony przy kompilacji. Funkcje mają statycznie przydzielone miejsce w modelu. AIM nie obsługuje stosu, nieograniczonych liczników ani rekurencji.

Trening i import obejmują małe klasyfikatory o 1–8 warstwach w pełni połączonych z ReLU między warstwami. Dane wejściowe to liczby całkowite od 0 do 255. Klasyfikator może się mylić także po korekcie. Przy bardzo bliskich wynikach klas zaokrąglenia `float32` mogą wpłynąć na wybór klasy lub wynik procentowy. AIM nie obsługuje dowolnych grafów ONNX ani dużych modeli językowych.

Dla `N` bajtów wykonanie zajmuje najwyżej `B × (N + 1)` kroków. Wartość `B` to `steps_per_token`, a w modelach bez tego pola długość stanu `H`. Kompilator uwzględnia limity zagnieżdżonych pętli. ONNX gromadzi wyniki kroków przed odfiltrowaniem pustych. W [trybie strumieniowym](strumienie.md) dotyczy to jednej porcji. Kompilator może wygenerować do 32 768 neuronów przy zachowaniu [budżetów zasobów](skalowanie.md). Domyślnie powyżej 2048 neuronów przechodzi na zapis rzadki.

## Testy

[Zestawy zgodności 1.0 i 2.0](../conformance/README.md) oraz [zestaw 3.0](../conformance/3.0.md) obejmują łącznie 67 przypadków. Pliki [cases.json](../conformance/cases.json), [cases-2.0.json](../conformance/cases-2.0.json) i [cases-3.0.json](../conformance/cases-3.0.json) możesz wykorzystać przy tworzeniu własnego kompilatora lub środowiska wykonawczego AIM. Poniższe polecenie uruchamia ten zestaw wraz z pozostałymi testami.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Testy porównują wykonanie modeli SafeTensors i ONNX, uruchamiają je po usunięciu tymczasowego źródła i wag importowanych, sprawdzają każdy możliwy bajt i modyfikują wagi bez ponownej kompilacji. Obejmują też ponowny trening obu klasyfikatorów RGB w katalogu tymczasowym oraz porównanie decyzji zespołu z obliczeniami w NumPy. Bloki `aim` w tym pliku i w przewodnikach są kompilowane i wykonywane w obu formatach.

Dłuższe testy sprawdzają sumy i różnice wszystkich 65 536 par bajtów oraz sortowanie wszystkich 511 ciągów złożonych z wartości 0 i 255 o długości do ośmiu bajtów. Po zmianie kompilatora należy najpierw przebudować modele.

```powershell
.\aim.cmd build .\examples\calc.aim
.\.venv\Scripts\python.exe tests\verify_u8.py
.\aim.cmd build .\examples\sort.aim
.\.venv\Scripts\python.exe tests\verify_sort.py
```

### Dodawanie kolejnych funkcji

Do każdej nowej funkcji języka dołącz przykład użycia z oczekiwanym wynikiem, test poprawnego działania w obu formatach i testy przypadków granicznych. Jeśli zmiana wprowadza nowe błędy kompilacji, pokaż też, jak poprawić kod użytkownika.

W pliku README lub w przewodniku w `docs/` oznacz blok kodu jako `aim`. Bezpośrednio pod nim dopisz komentarz `<!-- output: "wynik" -->`, a dla programów z wejściem także `<!-- input: "tekst" -->`. Wartości są napisami JSON. Znak końca wiersza zapisuj jako `\n`. Testy dokumentacji wykonują każdy blok osobno i porównują dokładne bajty.
