# Ramki AIM • seria niezależnych decyzji

Dla każdego zapytania do [planisty drukarni](../examples/frames/press.aim) podaj dwa bajty. Pierwszy oznacza wielkość partii, drugi poziom ryzyka. Wyślij dowolną liczbę pełnych par w jednym wywołaniu. Każda odpowiedź zawiera liczbę stanowisk albo znak specjalny i koniec wiersza.

Po [instalacji](cli.md) w katalogu AIM uruchom w PowerShell poniższe polecenia. W systemie Linux albo macOS używaj `python aim.py` w aktywnym środowisku.

```powershell
.\aim.cmd check examples/frames/press.aim
.\aim.cmd build examples/frames/press.aim --target frames
.\aim.cmd run examples/frames/press.onnx --bytes 100 0 100 5 100 7 0 16
.\aim.cmd run examples/frames/press.safetensors --bytes 100 0 100 5 100 7 0 16
```

Obie wersje wypiszą te same cztery linie.

```text
2
4
0
?
```

Przy ryzyku 7 cztery stanowiska nie osiągają wymaganego poziomu 95% dla 100 zleceń, stąd wynik `0`. Znak `?` oznacza niepoprawne ryzyko, które program sprawdza jeszcze przed rozpoznaniem pustej kolejki. Pełny [opis obliczeń i założeń](laboratorium.md) dotyczy przykładowej drukarni.

## 3.2 • Deklaracja frame

```text
immutable model presses from "../lab/capacity.safetensors"

frame job: [u8; 2] output 2 {
    if job[1] > 15 {
        print "?\n"
    } else {
        if job[0] == 0 { print "-" } else { print presses(job) }
        print "\n"
    }
}
```

Ścieżka do klasyfikatora jest względna wobec pliku w `examples/frames`. Deklaracja `frame nazwa: [u8; F] output M` rozpoczyna opis pojedynczego wiersza. Szerokość wejścia F i górna granica długości odpowiedzi M wynoszą od 1 do 256 bajtów. Kompilator sprawdza obie gałęzie warunku. Do limitu wlicza bajty UTF-8, znak minus, cyfry i końce wierszy. Może wymagać większego limitu, gdy sam warunek ogranicza zakres wyrażenia. W takim przypadku powiększ `output` zgodnie z komunikatem.

- Czytaj stały indeks, np. `job[0]`, albo użyj `len(job)`, `min(job)` lub `max(job)`. Przekazuj całą ramkę lub pojedyncze wyrażenia, np. `presses(job[0], job[1])`. Klasyfikator przyjmuje bajty w kolejności zdefiniowanej przez jego autora.
- `let x = wyrażenie` i `let (id, score) = model(ramka)` wprowadzają nazwy dostępne do końca bloku. Możesz określić typ, np. `let x: u8 = job[0]`. Nazwane wartości są tylko do odczytu. Między wierszami nie ma stanu użytkownika.
- Używaj `+`, `-`, `*`, `/`, `%`, nawiasów, porównań całkowitych, `!`, `&&`, `||` i `if ... else`. Mnożenie, dzielenie i reszta wymagają operandów o zakresie 0…255. Inne liczby i wyniki muszą mieścić się w zakresie od −2 147 483 647 do 2 147 483 647. `print` wypisuje tekst lub dziesiętny zapis liczby. Koniec wiersza dodaj jawnie.
- Przed ramką podaj modele `model` lub `immutable model` i ewentualny `train`. Możesz je też zaimportować z pliku `.aim`. Obowiązuje jedna ramka, do 64 klasyfikatorów i do 4096 operacji w planie. Funkcje `fn`, pętle, zespoły `ensemble`, dynamiczne indeksy, `adaptive`, `learn` i `teach` są niedostępne w tym trybie. Dla reguł zależnych od historii wybierz [program sekwencyjny](strumienie.md).
- `aim check` sprawdza kod i zbiory bez treningu. Kompilacja samego pliku z ramką rozpoznaje ten tryb automatycznie. Opcje `-O`, `--layout` i `--stream` dotyczą modelu sekwencyjnego.

## 3.3 • Wiele wektorów cech naraz

[Odczyt sygnału](../examples/frames/signal.aim) uczy model na małym syntetycznym CSV. Weryfikacja oblicza odpowiedzi w obu formatach i porównuje także statusy. Dla poniższych pomiarów otrzymasz kolejno `0`, `0`, `1`, `1`.

```powershell
.\aim.cmd verify examples/frames/signal.aim --bytes 0 100 200 255
```

Jeżeli potrzebujesz samego klasyfikatora w formie ONNX na cztery pomiary, użyj bloku treningowego z [programu sekwencyjnego](../examples/adaptive/calibrate.aim).

```powershell
.\aim.cmd train examples/adaptive/calibrate.aim --batch 4
```

Otrzymasz `calibrate.sensor.batch4.onnx` z wejściem float32[4,1] i wyjściem float32[4,2] oraz te same warstwy w `calibrate.sensor.batch4.safetensors`. Są to surowe wyniki klas. Samodzielny klasyfikator nie zawiera programu przetwarzania bajtów. W Pythonie `frame_compiler.export_batch(layers, contract, None)` nada ONNX dynamiczny rozmiar B. Wariant SafeTensors ma informacyjny wpis metadanych `aim.batch`. Funkcja `run_batch(tensors, batch)` dopuszcza dowolne B od 0 do 65 536, bo układ samych wag jest niezależny od liczby próbek.

W pliku ramki możesz wykorzystać taki klasyfikator ze stałym rozmiarem partii. AIM sprawdza zgodność portów i odczytuje liniowy łańcuch warstw, w którym kolejne wiersze są niezależne. Na tej podstawie buduje nowy graf z dynamicznym B.

**Precyzja** · Wagi i wyniki poszczególnych warstw są float32. Domyślne `--precision f64` wykonuje mnożenie macierzowe i dodawanie przesunięcia w float64, po czym zaokrągla wynik do float32. `--precision f32` pozwala użyć szybszego mnożenia w float32. W obu wariantach remis rozstrzyga najniższy indeks. Ocena to największa wartość softmax w float64 pomnożona przez 100 i zaokrąglona do najbliższej liczby całkowitej, z połówkami w górę. To nie gwarantuje prawdopodobieństwa poprawnej odpowiedzi. Przy niemal równych wynikach klas lub blisko progu oceny różna kolejność sumowania może zmienić decyzję. Użyj `verify` dla docelowych danych i porównaj jakość przed zmianą precyzji.

## 3.4 • Uruchomienie poza AIM

Po pierwszej kompilacji drukarni wystarczą NumPy, ONNX Runtime i sam plik `press.onnx`. Graf używa standardowych operatorów ONNX, opsetu 17 i IR 8. Graf wykonuje macierzowe obliczenia bez pętli po bajtach i bez operatorów niestandardowych.

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("examples/frames/press.onnx",
                               providers=["CPUExecutionProvider"])
batch = np.array([[100, 5], [96, 7], [97, 7], [0, 0]], dtype=np.uint8)
output, length, status = session.run(["output", "length", "status"], {"input": batch})
for i, (n, code) in enumerate(zip(length, status)):
    if code:
        raise ValueError(f"Wiersz {i}, status {code}")
    print(output[i, :n].tobytes().decode("utf-8"), end="")
```

Otrzymasz cztery linie, `4`, `4`, `0` i `-`. Przed wykonaniem surowego ONNX sprawdź liczbę wierszy na podstawie `max_batch` z metadanych. W grafie wymiar B jest dynamiczny.

| Port | Typ i kształt | Znaczenie |
|---|---|---|
| `input` | uint8[B,F] | B kolejnych pełnych ramek |
| `output` | uint8[B,M] | Bajty odpowiedzi uzupełnione zerami do M |
| `length` | int64[B] | Liczba ważnych bajtów w każdym wierszu |
| `status` | int64[B] | 0 dla sukcesu albo numer błędu technicznego |

## 3.5 • Czytanie otwartych wag

Zamiast wywołania ONNX z poprzedniego przykładu możesz użyć poniższego fragmentu w katalogu AIM.

```python
from pathlib import Path
import numpy as np
from safetensors.numpy import load
from frame_compiler import prepare_frames, validate_frames

tensors = load(Path("examples/frames/press.safetensors").read_bytes())
info = validate_frames(tensors)
print(info["max_batch"])
predict = prepare_frames(tensors)
batch = np.array([[100, 5], [96, 7], [97, 7], [0, 0]], np.uint8)
output, length, status = predict(batch)
print([row[:n].tobytes() for row, n in zip(output, length)])
```

Pusty wsad wymaga kształtu [0,F] i zwraca zero wierszy. Funkcja `prepare_frames` weryfikuje układ i połączenia przed pierwszym użyciem. Nie zmieniaj tensorów podłączonych do działającego wykonawcy. Dla jednego wywołania równoważny zapis to `run_frames(tensors, batch)`.

W obu plikach `aim.format` ma wartość `4`, a `aim.kind` wartość `frames`. Obiekt JSON `aim.frames` opisuje `width`, `output`, `precision`, `max_batch` i nazwane `models`. Wagi modelu o numerze i to `model.i.layers.j.weight` oraz `model.i.layers.j.bias` w kolejności warstw j od 0. Zasady wymiany i ewentualne nazwy cech oraz klas znajdują się też w `aim.contract`.

W SafeTensors wektor uint8 `frame.plan` przechowuje opis połączeń w JSON UTF-8, w wersji 1. `ops` to lista operacji w kolejności wykonania. Argumenty wskazują wcześniejsze kolumny lub określają np. indeks bajtu w polu `field`. `const` o indeksie i pobiera liczbę int64 z jednoelementowego tensora `frame.c.i`. `slots` zawiera pary wskazań na bajt i warunek jego obecności. `failure` wskazuje kolumnę błędów. Wykonawca dopuszcza tylko znane operacje i sprawdza m.in. kształty, typy, indeksy i zakresy wyników przed utworzeniem buforów partii.

`max_batch` to mniejsza z wartości 65 536 i szacowanego limitu dla budżetu 256 MiB na bufory obliczeń. Oszacowanie uwzględnia szerokość wejścia, bufor odpowiedzi z maskami, liczbę operacji i rozmiary warstw. Pamięć całego procesu obejmuje również model, biblioteki i bufory wewnętrzne dostawcy wykonania. Przekazuj większe zestawy porcjami.

## 3.6 • Błędy wierszy i długości odpowiedzi

Sprawdź [program dzielący dwie liczby](../examples/frames/ratio.aim).

```powershell
.\aim.cmd verify examples/frames/ratio.aim --rows-json --bytes 8 2 8 0 0 0 10 3
```

| Wiersz | Wejście | Odpowiedź | Długość | Status |
|---:|---|---|---:|---:|
| 0 | 8 i 2 | `4` i LF | 2 | 0 |
| 1 | 8 i 0 | brak | 0 | 3 |
| 2 | 0 i 0 | brak | 0 | 0 |
| 3 | 10 i 3 | `3` i LF | 2 | 0 |

W drugim wierszu wystąpiło dzielenie przez zero, więc cały jego wynik jest wyzerowany. W trzecim warunek pomija dzielenie. Tak samo działa krótka ocena `&&` i `||`. Wartość technicznego dzielnika w grafie zawsze wynosi co najmniej 1, a osobna maska zapisuje błąd tylko dla aktywnych wyrażeń. Kolumny odpowiedzi są pakowane z zachowaniem kolejności. Używaj `length` nawet wtedy, gdy wypisujesz bajty o wartości zero.

W trybie `--rows-json` otrzymasz osobny obiekt JSON dla każdego wiersza. Po błędzie status procesu wynosi 1. Domyślny tryb tekstowy wstrzymuje całe wyjście przy błędzie. Niepełny wiersz na końcu wejścia jest błędem rozmiaru sygnalizowanym przez odbiorcę, bo model przyjmuje wyłącznie pełne rekordy.

## Przykład odręcznych cyfr

[Czytnik cyfr](../examples/frames/digits.aim) przyjmuje po 64 bajty o wartościach 0…16 i zawsze wybiera jedną cyfrę. [Wariant z weryfikacją](../examples/frames/review.aim) dodatkowo sprawdza zakres i puste pole oraz kieruje do kontroli wyniki z oceną poniżej 90. Aby je porównać, uruchom z katalogu repozytorium poniższe polecenia w Pythonie.

```python
from pathlib import Path
from safetensors.numpy import load
from examples.lab2.demo import pixels
from frame_compiler import compile_frames, run_frames

fields = pixels(Path("examples/lab2/year.txt").read_text("utf-8")).astype("uint8")
for name in ("digits", "review"):
    path = Path("examples/frames") / (name + ".aim")
    safe, _ = compile_frames(path.read_text("utf-8"), path.parent)
    data, sizes, codes = run_frames(load(safe), fields)
    assert not codes.any()
    print(b"".join(row[:n].tobytes() for row, n in zip(data, sizes)))
```

Pierwszy program wypisze `b'2026'`. Drugi da `b'2\n?\n2\n6\n'`. Oba używają tych samych [wag z AIM Lab 02](../examples/lab2/fields.batch4.onnx). Dane treningowe pochodzą ze zbioru E. Alpaydin i C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49), licencja [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Opis treningu i podziału danych](laboratorium-2.md) zawiera też wskazówki do porównań.

## Testy etapów

[Zestaw testów](../tests/test_frame_compiler.py) zawiera oddzielne klasy `Syntax32Tests`, `Batch33Tests`, `Graph34Tests`, `Safe35Tests` i `Rows36Tests`. Wykonuje też przegląd wszystkich 65 536 par wejścia drukarni dla obu precyzji i formatów, porównując wyniki z dokładnym rachunkiem. Uruchom go w aktywnym środowisku Pythona.

```sh
python -m unittest tests.test_frame_compiler -v
```
