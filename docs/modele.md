# Wytrenowane klasyfikatory w AIM Language

W AIM możesz połączyć wytrenowaną sieć z własnymi regułami. Klasyfikator wybiera kategorię danych, a kod AIM decyduje, co zrobić z wynikiem. W tym przewodniku użyjemy małej sieci rozpoznającej sześć kolorów na podstawie wartości czerwieni, zieleni i błękitu.

## Pierwsze wywołanie

Zapisz poniższy program jako `piksel.aim` w głównym katalogu repozytorium. Każdy blok AIM w tym przewodniku to osobny program.

```aim
model color from "examples/models/color.safetensors"

print color(255, 0, 0)
```
<!-- output: "2" -->

Po [instalacji zależności](../README.md#pierwszy-program) uruchom w PowerShellu poniższe polecenia.

```powershell
.\aim.cmd inspect .\examples\models\color.safetensors
.\aim.cmd build .\piksel.aim
.\aim.cmd run .\piksel.onnx
```

`inspect` pozwala sprawdzić wymiary warstw i liczbę klas. Klasyfikator RGB ma trzy wejścia i sześć klas. Wywołanie dla czystej czerwieni zwraca `2`. Znaczenie numerów wynika z kolejności klas przyjętej podczas treningu.

| Numer klasy | Kolor | Przykładowe RGB |
|---:|---|---|
| 0 | czarny | 9, 13, 24 |
| 1 | biały | 233, 245, 226 |
| 2 | czerwony | 230, 32, 55 |
| 3 | zielony | 36, 210, 48 |
| 4 | niebieski | 42, 71, 238 |
| 5 | żółty | 240, 211, 45 |

Deklarację `model` umieść na poziomie pliku, poza funkcjami. Ścieżka jest względna wobec pliku `.aim`. Jeśli przeniesiesz `piksel.aim` do katalogu `examples`, zmień ścieżkę na `"models/color.safetensors"`.

Kompilator dołącza wagi wywoływanego klasyfikatora do programu wynikowego. Wszystkie wywołania tego samego modelu współdzielą jedną kopię wag. Do uruchomienia wystarczy skompilowany plik `piksel.onnx` lub `piksel.safetensors` i odpowiednie środowisko wykonawcze. Po zmianie wag ponownie wykonaj `build`.

Polecenie `inspect` służy do sprawdzania klasyfikatora przed importem. Nadawaj plikowi źródłowemu inną nazwę niż plikowi importowanemu lub umieść je w różnych katalogach. Na przykład próba kompilacji `color.aim`, który importuje sąsiedni plik `color.onnx`, zakończy się błędem chroniącym wagi przed nadpisaniem.

## Decyzja na podstawie klasy

Możesz również zaimportować [ten sam klasyfikator w formacie ONNX](../examples/models/color.onnx). Poniższy program rozpoznaje odcień niebieskiego i wypisuje własny komunikat.

```aim
model color from "examples/models/color.onnx"

let label = color(42, 71, 238)
if label == 4 {
    print "niebieski"
} else {
    print "inny kolor"
}
```
<!-- output: "niebieski" -->

Każdy argument musi mieścić się w zakresie 0–255. Kompilator sprawdza cały możliwy zakres wyrażenia. Na przykład suma dwóch zmiennych `u8` może wynieść 510, więc nie można przekazać jej bezpośrednio jako jednego kanału.

Sieć zwraca po jednej liczbie dla każdej klasy. Te surowe wyniki nazywamy logitami. AIM wybiera indeks największej wartości. Dla `C` klas otrzymasz liczbę od 0 do `C − 1`. Przy dokładnym remisie wygrywa niższy indeks. Jeśli dwa wyniki są bardzo bliskie, różnice zaokrągleń `float32` między środowiskami wykonawczymi mogą zmienić decyzję.

Jeśli potrzebujesz również oceny procentowej, użyj zapisu `let (label, score) = color(42, 71, 238)`. [Przewodnik po decyzjach hybrydowych](hybrydy.md) pokazuje, jak połączyć modele i ustawić próg odpowiedzi.

## Własne dane bez ponownej kompilacji

Gotowy program [color.aim](../examples/color.aim) czyta bajty trójkami w kolejności R, G, B. Skompiluj go raz, a następnie zmieniaj liczby po `--bytes`.

```powershell
.\aim.cmd build .\examples\color.aim
.\aim.cmd run .\examples\color.onnx --bytes 230 32 55 42 71 238
```

Wynik zawiera po jednym kolorze w wierszu.

```text
czerwony
niebieski
```

Puste wejście daje pusty wynik. Gdy na końcu zostanie jeden lub dwa bajty, program wypisze `Brakuje składowych RGB` i znak końca wiersza. Opcja `--bytes` przekazuje liczby jako wartości bajtów. W zwykłym argumencie tekstowym `255` to trzy osobne znaki.

## Skąd pochodzą wagi

[Skrypt treningowy](../examples/models/train_color.py) korzysta z NumPy na CPU i stałych ziaren generatora liczb losowych. Generuje 128 próbek dla każdego z sześciu wzorców RGB. W każdej próbce przesuwa każdy kanał o 1–80 jednostek w stronę środka skali.

Sieć ma trzy wejścia, 12 neuronów z aktywacją ReLU i sześć wyjść. Skrypt dopasowuje 126 parametrów w 250 krokach spadku gradientowego, za każdym razem licząc entropię krzyżową dla wszystkich 768 próbek. Przeskalowanie wejścia jest zapisane w pierwszej warstwie, więc wywołanie w AIM przyjmuje zwykłe wartości RGB.

W walidacji model poprawnie sklasyfikował 768 z 768 osobnych próbek syntetycznych. W każdej z nich co najmniej jeden kanał różnił się od wzorca o ponad 80 jednostek. **Model zawsze wybiera jeden z sześciu kolorów.** Przykładowo szarość `128, 128, 128` przypisuje do klasy niebieskiej. Wynik walidacji dotyczy tylko próbek podobnych do przyjętych wzorców.

Żeby powtórzyć trening bez nadpisywania dołączonych plików, wskaż osobny katalog.

```powershell
.\.venv\Scripts\python.exe .\examples\models\train_color.py --output-dir .\moje-modele
.\aim.cmd inspect .\moje-modele\color.onnx
```

## Jak przygotować własny klasyfikator

Plik może mieć do 8 MiB. AIM obsługuje od 1 do 8 warstw w pełni połączonych. Każda warstwa ma od 1 do 256 wejść i wyjść, a ostatnia musi zwracać od 2 do 256 logitów. Między warstwami działa ReLU. Ostatnia warstwa zwraca surowe wyniki bez aktywacji. Uwzględnij w wagach ewentualne przeskalowanie danych z zakresu 0–255.

**SafeTensors.** Zapisz macierz `weight` o wymiarach `[wyjścia, wejścia]` i wektor `bias` o wymiarze `[wyjścia]`, oba w `float32`. Dla sieci wielowarstwowej ponumeruj pary kolejno od zera, np. `layers.0.weight`, `layers.0.bias`, `layers.1.weight`, `layers.1.bias`.

Poniższy przykład w Pythonie zapisuje prosty klasyfikator z ręcznie dobranymi wagami. Dla jednego bajtu wybiera klasę 0 poniżej 128 i klasę 1 od 128 wzwyż.

```python
import numpy as np
from safetensors.numpy import save_file

save_file({
    "weight": np.array([[0], [1]], dtype=np.float32),
    "bias": np.array([0, -127.5], dtype=np.float32),
}, "prog.safetensors")
```

Po umieszczeniu pliku obok źródła deklaruj go jako `model prog from "prog.safetensors"`. Wywołanie `prog(127)` zwróci `0`, a `prog(128)` zwróci `1`.

**ONNX.** Użyj standardowych operatorów ONNX od wersji zestawu 11, jednego wejścia i jednego wyjścia typu `float32` o kształtach `[1, liczba cech]` i `[1, liczba klas]`. Pierwszy wymiar może też być dynamiczny. Wagi umieść wewnątrz pliku. Graf ma tworzyć jeden łańcuch bez rozgałęzień.

- Każdą warstwę zapisz jako `Gemm` z `transB=0` lub `transB=1` albo jako `MatMul` z opcjonalnym `Add` dla stałego przesunięcia. W `Gemm` pozostaw `alpha=1`, `beta=1` i `transA=0`. Przesunięcie może mieć kształt `[wyjścia]` lub `[1, wyjścia]`. Przy braku przesunięcia AIM wstawi zera.
- Pomiędzy kolejnymi warstwami umieść `Relu`. Zakończ graf na logitach. AIM sam wybiera zwycięską klasę, więc usuń końcowe `Softmax` i `ArgMax`.
- Przed użyciem pliku sprawdź go przez `.\aim.cmd inspect`. Przykład eksportu znajdziesz w funkcji `export_onnx` w [train_color.py](../examples/models/train_color.py).
