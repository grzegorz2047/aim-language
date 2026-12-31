# Mniejsze modele AIM

Przełącznik `--optimize` (w skrócie `-O`) zmniejsza rozmiar programu na dysku. Wybierz go, gdy chcesz przesłać gotowy plik lub przechowywać wiele wersji. Uruchomienie nadal wymaga pamięci na macierze obliczeniowe `float32`. Czas działania zależy od środowiska i programu.

## Porównanie dwóch wersji

Po [instalacji zależności](cli.md) otwórz PowerShell w katalogu repozytorium i skompiluj [sortowanie](../examples/sort.aim) na dwa sposoby.

```powershell
.\aim.cmd build .\examples\sort.aim
.\aim.cmd build --optimize .\examples\sort.aim
Get-ChildItem .\examples\sort.* | Select-Object Name, Length
.\aim.cmd run .\examples\sort.opt.onnx --bytes 7 0 2 255 3 80 7 1
.\aim.cmd run .\examples\sort.opt.safetensors --bytes 7 0 2 255 3 80 7 1
```

Oba polecenia zwracają `0 1 2 3 7 7 80 255`. Liczba neuronów w warstwie ReLU zmalała z 1110 do 1108. Największą oszczędność daje zapis dokładnych współczynników w mniejszej liczbie bajtów.

| Przykład | SafeTensors w bajtach | SafeTensors z `-O` | ONNX w bajtach | ONNX z `-O` |
|---|---:|---:|---:|---:|
| hello | 2 464 | 836 | 3 707 | 2 198 |
| calc | 551 716 | 136 968 | 552 952 | 138 331 |
| sort | 2 430 092 | 607 472 | 2 431 485 | 608 991 |
| hybrid | 1 838 116 | 460 605 | 1 845 078 | 467 726 |

Tabela podaje pomiary całych plików. Kompilator pokazuje sumę bajtów samych tensorów, bez nagłówków i grafu. Wynik może zależeć od wersji bibliotek. Dodatkowe operacje grafu zajmują miejsce, więc dla bardzo małych programów sprawdź oba rozmiary.

## Co się zmienia

1. Kompilator usuwa neurony, które zawsze zwracają zero lub których wyjść program nie używa.
2. Łączy neurony ReLU z takimi samymi wagami wejść i przesunięciem, sumując ich wkłady w macierzy wyjściowej.
3. Dla każdej z macierzy sterujących `W`, `V` i wektora `b` sprawdza, czy konwersja do `int8` lub `int16` i z powrotem zachowuje wszystkie wartości. W razie potrzeby zostawia `float32`.

Stan początkowy, liczniki, adresy, budżet kroków i parametry klasyfikatorów pozostają takie same. AIM odtwarza współczynniki w `float32` raz przed pętlą. Samodzielny graf ONNX wykonuje tę operację przez `Cast`. Uruchamiaj nowe pliki SafeTensors w AIM 0.8 lub nowszym.

Optymalizacja dotyczy macierzy sterujących wygenerowanych przez kompilator. Po ręcznej edycji tych macierzy mogą przestać obowiązywać założenia o zakresach aktywacji. Ponowne łączenie neuronów po takiej edycji może zmienić wynik zaokrągleń.

Jeśli w źródle występuje `train`, kompilator nadal uczy klasyfikator. Jego osobne pliki mają te same nazwy co przy zwykłym `build`. Użyj innej nazwy modelu niż `opt`, aby uniknąć kolizji z nazwą programu po optymalizacji.

## Z poziomu Pythona

W katalogu repozytorium możesz też skompilować program bez zapisywania pliku.

```python
from aim_lang.core.compiler import compile_source
from aim_lang.core.runtime import infer

weights = compile_source('print "hello world"', optimize=True)
print(infer(weights).decode("utf-8"))
```

Do sprawdzenia śladu kroków użyj `aim run examples/sort.opt.safetensors --bytes 2 1 --trace`. Zwykła i zoptymalizowana wersja tego samego programu zachowują kolejność kroków, wyjście i obsługę błędów.
