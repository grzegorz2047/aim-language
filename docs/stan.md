# AIM 2.5 • Trwały stan strumienia

Metody `Stream.save_state(path)` i `Stream.load_state(path)` w [streaming.py](../streaming.py) pozwalają zatrzymać strumień, zapisać jego stan na dysku w formacie SafeTensors i wznowić przetwarzanie w nowym procesie — bez utraty pozycji w ramce, flag ani liczników pętli.

## Szybkie użycie w Pythonie

Po [instalacji](cli.md) wykonaj `python aim.py build -O --stream examples/hybrid.aim` w katalogu AIM. W tym samym katalogu uruchom kod w Pythonie. Poniższy przykład zapisuje stan po dwóch bajtach pierwszego piksela RGB, zamyka strumień, otwiera model ponownie i kończy przetwarzanie z wynikiem zgodnym z uruchomieniem wsadowym.

```python
from streaming import Stream

s = Stream.open("examples/hybrid.opt.stream.onnx")
first = s.feed(bytes([230, 32]))
s.save_state("stan.safetensors")

resumed = Stream.open("examples/hybrid.opt.stream.onnx")
resumed.load_state("stan.safetensors")
rest = resumed.feed(bytes([55, 42, 71, 238]), final=True)
print((first + rest).decode("utf-8"), end="")
```

Jeśli współdzielisz jedną sesję ONNX między wieloma logicznymi strumieniami, przekaż `program_hash` oraz `program_format`.

```python
worker = Stream(s.session, program_hash=s.program_hash, program_format=s.program_format)
worker.load_state("stan.safetensors")
```

## Przykład programu ze stanem

Ten prosty detektor parzystości utrzymuje jednobitową flagę `odd` między porcjami wejścia.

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

## Format pliku stanu (SafeTensors)

Zapis nie narzuca stałego rozszerzenia pliku (np. `.safetensors` lub `.aimstate`). Zawiera dokładnie dwa tensory i cztery pola metadanych.

| Element | Typ / wartość | Znaczenie |
|---|---|---|
| `state` | `float32[H]` | Pełny wektor stanu sieci (wyłącznie skończone wartości). |
| `halted` | skalar `bool` | Czy program wysłał już sygnał STOP (np. po `final=True` lub wczesnym `return`). |
| `aim.state` | `"1"` | Wersja schematu pliku stanu. |
| `aim.program_sha256` | 64 znaki hex | Skrót SHA-256 dokładnych bajtów pliku programu otwartego przez `Stream.open()`. |
| `aim.program_format` | `"onnx"` lub `"safetensors"` | Format programu źródłowego. |
| `aim.width` | liczba całkowita jako napis | Oczekiwana długość wektora stanu `H`. |

## Gwarancje i odrzucane błędy

- Zapis powstaje najpierw w katalogu tymczasowym obok pliku docelowego. Po zapisaniu danych operacja `replace` zastępuje poprzedni plik. W API Pythona wybieraj ścieżkę przeznaczoną na stan. `save_state` odrzuci próbę nadpisania pliku używanego programu.
- Jeśli po kompilacji albo wymianie wag zmieniły się bajty pliku, rozpocznij nowy strumień. Skrót pozwala rozpoznać wersję programu. Sam zapis stanu musi pochodzić z zaufanego źródła.
- Po błędzie `save_state` zgłasza `ValueError`. Poprawne `load_state` odtwarza wcześniejszy stan i czyści flagę `failed`. Odtworzenie zatrzymanego strumienia ustawia `halted = True`, a kolejne wywołania `feed()` zwracają `b""`.
- Przed zmianą stanu w pamięci `load_state` sprawdza rozmiar, metadane, zgodność z programem, typy, kształty i skończoność liczb. W razie błędu dotychczasowe dane pozostają w pamięci.
- Do zapisu i odczytu używaj `Stream.open`. Obiekty utworzone bezpośrednio przez `Stream(weights)` i `Stream(session)` wymagają przekazania `program_hash` obliczonego z dokładnych bajtów programu.

[Jak wznawiać program w terminalu](wznawianie.md)

## Testy

```powershell
.\.venv\Scripts\python.exe -m unittest tests/test_persistence.py -v
```
