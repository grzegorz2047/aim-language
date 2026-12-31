# Planista AIM 5.0 • Dwie drukarki i do 24 zleceń

Podaj czas każdego zlecenia w minutach. Program zwróci przydział prac, obciążenie obu drukarek i najkrótszy możliwy czas ukończenia partii. Zakładamy dwie identyczne drukarki dostępne od początku, wszystkie zlecenia gotowe, bez przerywania prac ani kosztów przezbrojenia. Na każdej drukarce wykonuj przydzielone prace w kolejności z wejścia. Gwarancja dotyczy przekazanych czasów.

## Pierwsze uruchomienie

Po [instalacji](cli.md) w głównym katalogu projektu wykonaj poniższy kod w Pythonie. Zbudujesz oba formaty bez potrzeby treningu. W przykładzie drukarka A wykona trzy prace po 2 minuty, a B dwie po 3 minuty.

```python
import numpy as np
import onnxruntime as ort
from safetensors.numpy import load
from aim_lang.planning.graph import build_plan, run_plan

safe, graph = build_plan(mode="exact")
record = np.zeros(27, np.uint8)
record[:6] = [5, 3, 3, 2, 2, 2]
record[25:] = [255, 255]

output, path, status = run_plan(load(safe), record)
print(output.tolist(), int(path), int(status))  # [1, 28, 6, 6, 6] 3 0

session = ort.InferenceSession(graph, providers=["CPUExecutionProvider"])
result = session.run(["output", "path", "status"], {"input": record})
print(result[0].tolist())  # [1, 28, 6, 6, 6]
```

Wartości `safe` i `graph` to kompletne bajty dwóch alternatywnych plików. Użyj np. `Path("jobs.onnx").write_bytes(graph)` po imporcie `from pathlib import Path`. Sam plik ONNX działa w ONNX Runtime na CPU, ze standardowym zestawem operatorów 17. Możesz przekazać do `InferenceSession` ścieżkę zamiast bajtów. W wersji SafeTensors do wykonania wystarczą [aim_lang/planning/graph.py](../aim_lang/planning/graph.py), NumPy i SafeTensors.

## 4.1 • Rekord i wynik

Port `input` przyjmuje wektor `uint8[27]`. Pozycja 0 podaje liczbę prac od 0 do 24, pozycje 1…24 zawierają ich czasy od 1 do 255 i zera na nieużywanych miejscach. Dwa ostatnie bajty oznaczają termin w minutach, młodszy bajt pierwszy. Termin 300 zapisz jako `[44, 1]`, brak terminu jako `[255, 255]`. Pusta kolejka jest poprawna.

- Najpierw odczytaj skalar `status` typu `int64`. Wartość 1 oznacza błędną liczbę prac, czas równy zero wewnątrz kolejki lub niezerowe dopełnienie. Wtedy wynik i droga są zerowe. Popraw format i spróbuj ponownie. Zły typ lub kształt portu odrzuca samo środowisko wykonawcze.
- Przy `status = 0` wektor `output` typu `int64[5]` zawiera kolejno werdykt, maskę, obciążenie A, obciążenie B i czas partii. Werdykt 1 oznacza `OPTIMAL`, 2 oznacza `INFEASIBLE` dla podanego terminu, a 0 oznacza `UNKNOWN`. Tylko przy werdykcie 1 można użyć przydziału. W pozostałych przypadkach cztery końcowe pola są zerowe.
- Bit i maski od najmłodszego oznacza przydział zlecenia i do A, zero kieruje je do B. Pierwsze zlecenie ma numer 0. Maska 28 to bity 2, 3 i 4. Maska 3 zamienia drukarki i daje tu ten sam czas.
- Skalar `path` typu `int64` wskazuje sposób rozstrzygnięcia opisany poniżej.

## 4.2 • Arytmetyka i dolne ograniczenie

Suma czasów S wynosi najwyżej 6120. Dla niepustej kolejki oznaczmy najdłuższy czas przez p, a największy wspólny dzielnik wszystkich czasów przez g. Każda drukarka kończy pracę po wielokrotności g minut, dłuższe obciążenie wynosi co najmniej połowę S i co najmniej p. Stąd dolne ograniczenie `L = max(p, g × ceil(S / (2 × g)))`. Dla pustej kolejki L wynosi 0. Przy kolejkach `3, 3, 3` i `255, 1, 1` granice wynoszą odpowiednio 6 i 255.

Graf oblicza sumy, maski i testy terminu w `int64`. Porównania przy wyborze indeksów przez `TopK` i `ArgMin` dotyczą małych liczb całkowitych dokładnie reprezentowalnych w `float32`. Przy równej ocenie wcześniej rozpatrywana jest praca z niższym indeksem, a przy równych obciążeniach zlecenie trafia do A.

## 4.3 • Budżet i odtwarzanie przydziału

W tabeli sum uwzględniamy pozycje od 0 do `floor(S / 2)`. Zamiana drukarek pozwala zawsze uznać lżejszą za A w tej metodzie. Wystarczą **3061 pozycji**. Argument `budget` w `build_plan` podaje liczbę dozwolonych pozycji. Warianty `reference` i `exact` wymagają co najmniej 3061, także gdy konkretne wejście jest krótsze. Większy budżet nie powiększa tabeli. Dla `fast` można podać 0.

Każde pole przechowuje 0 dla nieosiągalnej sumy albo maskę powiększoną o 1. Początkowo tylko suma 0 jest osiągalna. Krok dla pracy i o czasie t przenosi maskę z pozycji s − t na pustą pozycję s, dodając bit i. Krok odczytuje poprzednią tabelę, więc nie użyje dwa razy tej samej pracy. Przy remisie zachowuje wcześniejszy podział. Potrzeba najwyżej 24 takich przejść. Logiczny stan pętli ONNX to 3061 wartości `int64`, czyli 24 488 bajtów. Dochodzą do tego pośrednie tensory, stałe, bufory i pamięć środowiska. Każde wywołanie zaczyna od nowa.

## 4.4 • Wynik odniesienia

Wywołaj `build_plan(mode="reference")`, aby wyłączyć wszystkie propozycje przydziału. Gdy termin jest krótszy niż L, wynik jest od razu niewykonalny. W pozostałych przypadkach po ostatnim kroku tabeli wybieramy największą osiągalną sumę do połowy S. Im jest większa, tym krócej pracuje bardziej obciążona drukarka. Odczytana maska wyznacza optimum. Dla kolejki `3, 3, 2, 2, 2` ta metoda podaje maskę 3 i 6 minut.

## 4.6 • Jak sprawdzić propozycję

Dla `fast` i `exact` pierwsza propozycja przydziela najdłuższą pozostałą pracę do lżej obciążonej drukarki (LPT). Druga sprawdza poprawę przez przeniesienie jednej pracy lub zamianę dwóch prac między drukarkami. Wybiera największą ścisłą poprawę. Przy remisie liczy się niższy indeks pracy po cięższej stronie, następnie przeniesienie przed zamianą i niższy indeks pracy po lżejszej stronie.

Opcjonalne `proposal={"proposer.weight": w}` dodaje osiem równoległych propozycji. Wymagany jest tensor `float32[8,24]` z całkowitymi wartościami 0…255. Ocena pozycji to `ReLU(czas + w)`. Każdy wiersz ustala kolejność prac od najwyższej oceny, po czym następują przydział i jedna próba poprawy. Pola poza kolejką są pomijane. Tylko `proposer.weight` zawiera parametry propozycji. Zmiany pozostałych tensorów i grafu zmieniają sam algorytm.

Weryfikator korzysta z rekordu wejściowego i samych masek. Dla każdej maski sprawdza zakres bitów, liczy od nowa obciążenia obu drukarek i potwierdza osiągnięcie L w terminie. Wygrywa pierwsza potwierdzona propozycja. Weryfikator nie przyjmuje czasu deklarowanego przez model.

```python
from aim_lang.planning.graph import build_verifier, verify_masks
masks = np.array([3, 28, 1, -1, 32], np.int64)
print(verify_masks(record, masks).tolist())  # [True, True, False, False, False]
check = ort.InferenceSession(build_verifier(), providers=["CPUExecutionProvider"])
flags, = check.run(["verified"], {"input": record, "masks": masks})
```

Wynik `False` oznacza brak takiego potwierdzenia. Optimum może przekraczać L, jak dla kolejki `3, 3, 4`.

## 4.7 • Wybór drogi i trybu

| Droga | Znaczenie |
|---:|---|
| 0 | Brak potwierdzenia w trybie szybkim lub niepoprawne wejście. Sprawdź `status`. |
| 1 | Dolne ograniczenie przekracza termin. |
| 2 | LPT osiąga dolne ograniczenie. |
| 3 | Pomaga jedna poprawka LPT. |
| 4 | Potwierdzono propozycję jednego z ośmiu wierszy sieci. |
| 5 | Użyto tabeli sum osiągalnych. |

Tryb `fast` może zwrócić `UNKNOWN`. Jeśli potrzebujesz rozstrzygnięcia, przekaż identyczny rekord do `exact` albo `reference`. Dla `3, 3, 4` granica wynosi 5, ale najkrótszy czas to 6. Przy terminie 5 wynik `fast` to `UNKNOWN`, a `exact` to `INFEASIBLE`. Przy terminie 6 wynik `exact` to `OPTIMAL`.

W trybie `exact` operator `If` pomija pętlę tabeli po potwierdzeniu propozycji. Możesz to sprawdzić testem profilu ONNX Runtime w [zestawie testów](../tests/test_planner_graph.py). Po aktywacji środowiska wykonaj `python -m unittest tests.test_planner_graph -v`. Testy obejmują pełny przegląd podziałów dla małych kolejek i niezależną [metodę bitową](../examples/roadmap/balance.py), a także błędy wejścia i zgodność masek w obu formatach.
