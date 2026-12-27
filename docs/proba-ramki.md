# Czy pełne ramki da się obsłużyć szybciej?

To ręcznie przygotowane studium do [przykładu drukarni](laboratorium.md). Sprawdzamy, ile może dać przetwarzanie wielu niezależnych zapytań jednym grafem ONNX. **Kompilator AIM 3.0 nie generuje tego grafu.** Eksperyment służy planowaniu dalszych prac.

## Uruchom próbę

Po [instalacji zależności](cli.md) otwórz PowerShell w katalogu AIM. Skrypt tworzy model w pamięci, sprawdza jego odpowiedzi i wypisuje JSON. Nie zmienia plików. W systemie Linux albo macOS użyj `python` w aktywnym środowisku.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
.\.venv\Scripts\python.exe examples/roadmap/frames.py
.\.venv\Scripts\python.exe -m unittest tests.test_roadmap_frames -v
```

Przy krótkiej próbie dodaj do pierwszego wywołania Pythona `--repeats 8`. Pełna kontrola odpowiedzi działa przy każdej liczbie powtórzeń. Aby sprawdzić własne zapytania, wykonaj poniższy kod w Pythonie uruchomionym z katalogu AIM.

```python
from examples.roadmap.frames import graph_bytes, open_graph, predict

model = open_graph(graph_bytes())
print(predict(model, bytes([100, 5, 96, 7, 97, 7, 0, 0, 0, 16])))
```

Oczekiwany wynik to `b'4\n4\n0\n-\n?\n'`. W każdej parze pierwszy bajt podaje liczbę zleceń, drugi ryzyko od 0 do 15. Odpowiedź to minimalna liczba stanowisk od 1 do 4, `0` przy braku rozwiązania, `-` przy pustej kolejce albo `?` przy błędnym ryzyku. Błędne ryzyko ma pierwszeństwo. Każdej odpowiedzi towarzyszy bajt LF.

## Co się zmieniło

[Pełny program AIM](../examples/lab/press.aim) odczytuje strumień po bajcie i może otrzymać drugą połowę pary w następnym wywołaniu. Dla pary 100 i 5 wykonuje 36 kroków komórki rekurencyjnej. Każdy krok oblicza dwie warstwy sterujące. W [ręcznym grafie](../examples/roadmap/frames.py) 18 standardowych operatorów ONNX obsługuje całą partię bez pętli. Dwie operacje `Gemm` korzystają z tych samych [wag klasyfikatora](../examples/lab/capacity.safetensors). `ArgMax` wybiera klasę, a `Where` uwzględnia puste kolejki i błędne ryzyko.

Ograniczenia prototypu są istotne przy wyborze formatu.

- Podawaj kompletne pary. Dla nieparzystej liczby bajtów funkcja `predict` zgłasza `ValueError`. Pełny AIM potrafi zaczekać na brakujący bajt, a przy końcu wejścia wypisać `!\n`. Dla pustej partii funkcja zwraca pusty wynik bez wywołania grafu.
- Graf ma tylko wejście `input` i wyjście `output` typu uint8. Obsługuje ten jeden algorytm i stałą długość odpowiedzi. Nie oferuje portów stanu, uczenia, audytu aktualizacji ani obsługi częściowych ramek.
- Wszystkie rekordy w partii są niezależne. Gdy kolejne decyzje zależą od poprzednich odczytów lub korekt `learn`, takie zrównoleglenie może zmieniać odpowiedzi.

## Jak sprawdzono poprawność

Skrypt porównuje odpowiedzi ręcznego grafu i obu metod tablicowych dla wszystkich **65 536 par bajtów** z odniesieniem wyznaczonym niezależnie od wag i zapisanych progów. Dla 4080 poprawnych niepustych zleceń funkcja `exact_reference` oblicza wybór stanowisk z dokładnych rozkładów planisty. Pozostałe kombinacje sprawdzają puste kolejki i błędne ryzyko. Żadna odpowiedź się nie różniła. Pełny program AIM 3.0 sprawdzono na wycinku ośmiu par granicznych oraz pojedynczych parach z pomiaru i rozgrzewki.

Tablica wyników powstaje osobno z 64 progów drukarni. Dla indeksu `liczba_zleceń + 256 × ryzyko` przechowuje dwa bajty gotowej odpowiedzi. Python wycina odpowiednie fragmenty tych bajtów. NumPy pobiera wiele wierszy w jednym wywołaniu z widoku tej samej tablicy. Pełna tablica wymaga **131 072 B** bez narzutu obiektów Pythona. Dla tego zadania można też [posłużyć się samymi 64 progami](laboratorium.md), co zmniejsza pamięć potrzebną na dane.

## Pomiar lokalny

Windows 11 x64, Intel Family 6 Model 189, Python 3.14.6, NumPy 2.5.5 i ONNX Runtime 1.32.0, jeden wątek obliczeń. Użyto tych samych pseudolosowych partii dla wszystkich metod danego rozmiaru. Ziarno 42, zlecenia 1–255, ryzyko 0–15. Po 20 partiach rozgrzewki mierzono 130 partii. Czas obejmuje przyjęcie bajtów, wywołanie i zwrócenie wyniku jako bajtów. Przygotowanie danych i kontrola odpowiedzi wypadają poza pomiarem. Pełny program uruchomiono przez `Stream.feed` z zachowaniem stanu tylko dla pojedynczych par.

W każdej komórce podano **medianę / 95. percentyl w µs na całą partię**. W raporcie JSON pole `p50_us_per_pair` dzieli medianę przez wielkość partii.

| Metoda | 1 para | 32 pary | 1024 pary |
|---|---:|---:|---:|
| AIM 3.0, strumień ONNX | 1359,95 / 2840,59 | brak pomiaru | brak pomiaru |
| Ręczny graf ONNX | 27,15 / 35,42 | 23,20 / 40,57 | 139,70 / 339,44 |
| Python z gotowymi bajtami | 0,30 / 0,50 | 4,25 / 4,60 | 131,25 / 143,90 |
| NumPy z tablicą wyników | 2,40 / 2,60 | 1,80 / 2,06 | 11,50 / 12,26 |

Ręczny graf zajmował 1572 B, pełny graf AIM 8568 B. Utworzenie i sprawdzenie ręcznego grafu z gotowych wag trwało 27,99 ms. Otwarcie sesji zajęło 7,48 ms dla ręcznego grafu i 46,18 ms dla pełnego programu. Wyliczenie tablicy od podstaw zajęło 176,68 ms, a osobne obliczenie wyników kontrolnych 1245,83 ms. Pomiar przygotowania grafu zaczyna się od gotowego klasyfikatora i pomija koszt wyliczenia jego pierwotnych wag.

Dla pojedynczej pary mediana ręcznego grafu była około 50 razy mniejsza niż pełnego AIM. Zysk okupiono rezygnacją z obsługi strumienia. **Python z przygotowanymi odpowiedziami miał mniejszą medianę w każdej mierzonej wielkości partii.** Przy 1024 parach najszybsze było wyszukiwanie w NumPy. Te krótkie pomiary zależą od obciążenia komputera. Różnice rzędu mikrosekund i odwrócenie kolejności czasów dla 1 i 32 par wymagają powtórzeń na docelowym urządzeniu.
