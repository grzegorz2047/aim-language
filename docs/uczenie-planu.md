# AIM 4.5 • Uczenie propozycji podziału zleceń

W [planowaniu dwóch drukarek](planista-graf.md) najszybciej można potwierdzić przydział osiągający dolne ograniczenie czasu. Jeśli kolejność od najdłuższej pracy (LPT) i jedna poprawka nie wystarczą, warto spróbować kilku innych kolejności. AIM uczy się, które osiem wierszy przesunięć priorytetów wybrać. Sprawdzanie sum i terminu pozostaje wspólne dla wszystkich wierszy.

## Użyj gotowych wag

Pobierz projekt i [zainstaluj zależności](cli.md). W katalogu głównym uruchom w Pythonie poniższy kod. Zbuduje on samodzielny graf ONNX z [zapisanymi wagami](../examples/planning/proposer.safetensors) i sprawdzi przykładową kolejkę.

```python
from pathlib import Path
import numpy as np
import onnxruntime as ort
from aim_lang.planning.training import load_proposer
from aim_lang.planning.graph import build_plan

weights = load_proposer(Path("examples/planning/proposer.safetensors").read_bytes())
safe, graph = build_plan(mode="exact", proposal=weights)
session = ort.InferenceSession(graph, providers=["CPUExecutionProvider"])
row = np.zeros(27, np.uint8)
row[:7] = [6, 1, 3, 3, 3, 5, 5]
row[25:] = [255, 255]
output, path, status = session.run(None, {"input": row})
print(output.tolist(), int(path), int(status))
```

Łącznie mamy 20 minut pracy. Najlepszy przydział to dwie prace po 5 minut na jednej drukarce i cztery krótsze na drugiej. Oczekuj werdyktu 1, obciążeń 10 i 10 oraz statusu 0. Z dołączonymi wagami otrzymasz `[1, 15, 10, 10, 10] 4 0`. Maska 48 po zamianie drukarek także daje optymalny czas.

**Zanim udostępnisz plik propozycji** · Pole `train_groups` zawiera skróty SHA-256 kolejek treningowych. Pozwala wykryć powtórzenia w walidacji, ale krótkie kolejki można z niego odtworzyć przez sprawdzenie wszystkich możliwości. W naszej próbie kolejki po trzy prace odczytaliśmy w kilka sekund. Jeśli czasy zleceń są poufne, traktuj ten plik jak dane treningowe. Gotowy program `plan` zawiera same wagi, bez tych skrótów.

## Powtórz trening

W aktywnym środowisku Pythona wykonaj następujące polecenia. [Skrypt](../examples/planning/train.py) zapisuje nowy plik z pojedynczym tensorem `proposer.weight` typu `float32[8,24]` i wypisuje raport JSON. Jeśli nazwa wyjścia jest już zajęta, wybierz nową przez `-o`.

```sh
python examples/planning/train.py --train examples/planning/train.csv --valid examples/planning/valid.csv --seed 42 -o weights.safetensors
python examples/planning/benchmark.py --proposal weights.safetensors --count 24 --timed 12
```

Każdy wiersz CSV oznacza jedną kolejkę. Wpisz od 1 do 24 całkowitych czasów po 1…255 minut, bez nagłówka, zer dopełnienia ani etykiety. Ilustracją formatu są trzy poniższe kolejki.

```csv
3,3,2,2,2
1,3,3,3,5,5
3,3,4
```

Trening i walidacja muszą zawierać różne grupy. Grupę tworzą wszystkie permutacje tej samej kolejki. Na przykład `4,3,3` i `3,3,4` należą do jednej grupy. W ramach zbioru każda obserwacja ma taki sam wpływ, więc częstsze kolejki mają większy łączny wpływ. Nie podawaj do treningu końcowego zbioru testowego.

## Jak powstają wagi

1. Nauczyciel bitowy rozwiązuje każdą kolejkę dokładnie. Porównanie różnych przydziałów opiera się na czasie zakończenia partii. Zamiana drukarek nie zmienia jakości wyniku.
2. Jeśli granica jest nieosiągalna, żadna propozycja nie może jej spełnić. Jeśli osiągnęło ją już LPT z jedną poprawką, dodatkowe propozycje są zbędne dla tej kolejki. Uczenie skupia się na pozostałych przykładach.
3. Z ustalonym ziarnem NumPy tworzy pulę 128 wektorów przesunięć po 24 wartości od 0 do 255. Dla każdej trudnej kolejki sprawdzamy, które wektory po jednej poprawce dają potwierdzone optimum.
4. Najpierw wybieramy wiersz dający najwięcej potwierdzeń. Kolejny ma rozwiązać jak najwięcej jeszcze niepokrytych kolejek. Przy remisie liczy się łączna liczba trafień w puli trudnych kolejek, a następnie niższy indeks. Powtarzamy wybór do ośmiu różnych indeksów. To zachłanne wyszukiwanie w ograniczonej puli. Nie gwarantuje najlepszego zestawu spośród wszystkich możliwych wag.
5. Wybrane wagi są oceniane na oddzielnej walidacji. Jej wyniki nie wpływają na wybór wierszy. Gdy na treningu nie uzyskano żadnego dodatkowego potwierdzenia, pole `warnings` zawiera sugestię doboru trudniejszych kolejek.

## Dane i wyniki przykładu

[Trening](../examples/planning/train.csv) i [walidacja](../examples/planning/valid.csv) są syntetyczne. Powstały odpowiednio z `random.Random(4125)` oraz `random.Random(4126)`. Dla wiersza i liczonego od zera wybieramy `9 + (i // 4) % 15` prac, jeśli i jest podzielne przez 4, w pozostałych wierszach 24 prace. Czas każdej pracy pochodzi z `randint(1, 255)`.

| Liczba kolejek | Trening | Walidacja |
|---|---:|---:|
| Wszystkie | 1024 | 256 |
| Z osiągalną dolną granicą | 1004 | 249 |
| Potwierdzone przez samo LPT | 164 | 37 |
| Potwierdzone przez LPT z poprawką | 618 | 154 |
| Potwierdzone po dodaniu ośmiu wybranych propozycji | 1001 | 245 |
| Wymagające dokładnego obliczenia lub `UNKNOWN` | 23 | 11 |

Dla ziarna 42 indeksy wierszy `chosen` wyniosły `[8,124,46,65,118,97,17,68]`. Ich kolejne przyrosty pokrycia `gains` wyniosły `[193,89,46,24,14,9,5,3]`, łącznie 383 kolejki treningowe. Na walidacji uzyskano 91 dodatkowych potwierdzeń. Do sprawdzenia, jaka część zysku wynika z doboru wag, użyj [porównania z ośmioma losowymi propozycjami](pomiar-planu.md).

## Kontrola danych i wyniku

Interfejs [aim_lang/planning/training.py](../aim_lang/planning/training.py) udostępnia `train_proposer(train_path, valid_path, seed)`, które zwraca bajty pliku i słownik raportu. Funkcja `score_proposer(weights, valid_path)` ocenia wagi na podanym CSV, a przy `weights=None` sprawdza samo LPT z poprawką. Pole `confirmed_rows` podaje numery potwierdzonych wierszy, zaczynając od 1. Aby porównać dwie wersje na tym samym zbiorze, sprawdź zgodność `sha256`, a potem policz różnicę zbiorów potwierdzonych wierszy. Pole `regressions` odnosi się do LPT z poprawką. W pliku wag metadane `aim.proposer` zawierają ziarno, skrót pliku treningowego, skróty SHA-256 posortowanych czasów podzielonych przez największy wspólny dzielnik w każdej grupie (po jednym bajcie na pracę), rozmiar puli oraz indeksy wybranych wierszy.

[Testy](../tests/test_planner_training.py) sprawdzają rozłączność obu CSV i głównej próby 10 000 kolejek z ziarnem 501, powtarzalność treningu i zgodność wyników walidacji z planistą. Uruchom je przez `python -m unittest tests.test_planner_training`.
