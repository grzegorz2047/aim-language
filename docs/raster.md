# Ogólny raster AIM 7 (`aim_lang/records/raster.py`)

Moduł [`aim_lang/records/raster.py`](../aim_lang/records/raster.py) kompiluje program pikselowy bezpośrednio do natywnej tablicy `uint8[H, W]`. W przeciwieństwie do eksperymentalnego [`examples/lab4/raster.py`](../examples/lab4/raster.py) obsługuje dowolny dozwolony rozmiar obrazu, dowolną liczbę parametrów bajtowych `uint8[N-2]` (w tym `0`) oraz **oba formaty**: samodzielny ONNX i SafeTensors z ogólnym wykonawcą NumPy.

## Składnia źródła

```text
raster pixel: [u8; N] size W H {
    let x = pixel[0]
    let y = pixel[1]
    ...
    emit wyrażenie
}
```

- `pixel[0]` to kolumna `x` z zakresu `0…W-1`, a `pixel[1]` to wiersz `y` z zakresu `0…H-1`.
- Pola `pixel[2]` … `pixel[N-1]` to parametry wejściowe `uint8[N-2]` przekazywane w porcie `input`.
- Każda ścieżka wykonania musi kończyć się dokładnie jednym `emit wyrażenie`, którego wartość kompilator udowadnia w przedziale `0…255`.
- Operatory `/` i `%` wymagają nieujemnej dzielnej i **dodatniego dzielnika na każdej ścieżce**, także w nieaktywnej gałęzi warunku.
- Wewnątrz bloku dozwolone są `let` (z opcjonalnym typem), przypisanie do istniejącej zmiennej, `if` / `else` oraz `emit`.

## Przykłady

| Plik | Rozmiar | Parametry `input` | Opis |
|---|---:|---|---|
| [`examples/raster/north_raster.aim`](../examples/raster/north_raster.aim) | `192 × 108` | `[faza, ziarno]` (`2 B`) | Krajobraz zorzy zgodny piksel w piksel z [AIM Lab 04](laboratorium-4.md) |
| [`examples/raster/load_chart.aim`](../examples/raster/load_chart.aim) | `192 × 108` | `[load_a, load_b, deadline, verdict]` (`4 B`) | Wykres obciążenia dwóch drukarek z linią terminu i paskiem statusu |

Uruchomienie pokazu w aktywnym środowisku Pythona:

```sh
python examples/raster/demo.py north --phase 64 --seed 73 --png polnoc.png
python examples/raster/demo.py chart --load-a 120 --load-b 160 --deadline 140 --verdict 1 --png wykres.png
python examples/raster/demo.py chart --backend safetensors
```

## Interfejs Pythona i porty

```python
from pathlib import Path
from aim_lang.records.raster import RasterProgram, compile_raster

source = Path("examples/raster/load_chart.aim").read_text(encoding="utf-8")
safe_bytes, onnx_bytes = compile_raster(source)

program = RasterProgram(onnx_bytes, ".onnx")  # albo (safe_bytes, ".safetensors")
indices = program.run([120, 160, 140, 1])     # np.ndarray uint8[108, 192]
```

| Właściwość | Wartość |
|---|---|
| Wejście ONNX | `input: uint8[N-2]` (pusta tablica `uint8[0]` gdy `N = 2`) |
| Wyjście ONNX | `output: uint8[H, W]` |
| Metadane | `aim.kind = "raster"`, `aim.format = "7"`, `aim.raster` (JSON), `source.sha256` |
| Standard ONNX | opset 17, IR 8, brak zewnętrznych danych, brak `Loop`/`If`/`Scan` |
| SafeTensors | `raster.plan` (JSON `uint8`) + stałe `raster.c.*` (`int64[1]`), walidowane przed wykonaniem |

## Limity bezpieczeństwa

- Szerokość i wysokość: `1…512`, łączna liczba pikseli: do `262 144`.
- Liczba pól rekordu `N`: `2…64` (do 62 bajtów parametrów).
- Maksymalnie `4096` operacji w grafie po eliminacji martwych węzłów, maksymalne zagnieżdżenie bloków `48` i wyrażeń `64`.
- Analiza, przycinanie DAG, walidacja i wykonanie są **w pełni iteracyjne** — długi łańcuch np. 500 zależnych instrukcji `let` nie powoduje `RecursionError`.
- Budżet roboczej pamięci tablic pośrednich: `128 MiB` (sprawdzany przed alokacją).

## Testy

```sh
python -m unittest tests.test_raster -v
```

Zestaw sprawdza zgodność `north_raster.aim` piksel w piksel z `examples/lab4/raster.onnx`, wykres `load_chart.aim` z niezależnym odniesieniem Pythona, niestandardowe rozmiary (`1×1`, `16×8`, `320×180`), brak parametrów (`N=2`), dwa niezależne warunki `if` (w tym regresję `#421.7c` w `examples/lab4/raster.py`), łańcuch 500 zależnych `let` (`#421.7d`), odrzucenie potencjalnego dzielenia przez zero oraz zmodyfikowanych plików SafeTensors.
