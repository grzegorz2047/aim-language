# Lab 07 • Jedna litera w jednym bajcie

W aplikacji [Ogonek](../examples/lab7/ogonek.py) klasyfikator ogląda literę i po czterech sąsiadów z każdej strony. W zwykłym [marks.aim](../examples/lab7/marks.aim) każda pozycja zajmuje 27 bajtów. Pojedyncza jedynka wskazuje literę albo granicę wyrazu, pozostałe bajty są równe zero. Do przekazania tej samej informacji wystarczy numer z zakresu 0…26.

[compact.onnx](../examples/lab7/compact.onnx) to osobny eksperyment dla tego klasyfikatora. Przyjmuje 9 bajtów zamiast 243 na okno. Używa tych samych wyuczonych wag i oddaje te same propozycje, również błędne. AIM 7.0 nadal kompiluje `marks.aim` z wejściem o szerokości 243. Prototyp zbudowano [osobnym skryptem](../examples/lab7/compact.py).

## Sprawdź propozycje

Po [instalacji](cli.md) uruchom poniższy kod w Pythonie z katalogu projektu. Wypisze pozycję w napisie od zera, literę i podpowiedź modelu. Użytkownik nadal decyduje, które podpowiedzi przyjąć.

```python
import onnxruntime as ort
from examples.lab7 import ogonek
from examples.lab7.compact import HERE, checked

text = "Zazolc gesla jazn."
rows, positions = ogonek.encode_indices(text)
model = ort.InferenceSession(str(HERE / "compact.onnx"),
                             providers=["CPUExecutionProvider"])
for start in range(0, len(rows), 1024):
    x = checked(rows[start:start+1024])
    out, length, status = model.run(None, {"input": x})
    for i, label in enumerate(out[:, 0]):
        if status[i] != 0 or length[i] != 1:
            raise ValueError("Nie udało się odczytać podpowiedzi.")
        pos = positions[start+i]
        print(pos, text[pos], ogonek.restore_char(text[pos], int(label)))
```

Dla dołączonych wag zobaczysz m.in. `2 z ż` oraz `5 c c`. Model trafnie proponuje „ż”, lecz pomija „ć” na końcu słowa „zażółć”. Zgodność z pierwotnym modelem można sprawdzić oddzielnie od jakości jego podpowiedzi.

`encode_indices` od razu tworzy tablicę `uint8[B,9]`. Litery a…z mają numery 0…25, granica słowa ma numer 26. Środkowa litera leży w kolumnie 4. Jeżeli masz już rekordy `uint8[B,243]`, użyj `pack(rows)` z modułu `compact`. Sprawdza każdą grupę przed konwersją. Grupa z samymi zerami albo z kilkoma jedynkami nie ma odpowiednika w tej reprezentacji.

**Warunek wejścia** obowiązuje także podczas pomiaru w C. Przed wywołaniem sprawdź przez `checked`, czy partia zawiera co najmniej jeden rekord oraz czy wszystkie wartości są w zakresie 0…26. Przy braku kandydatów pomiń wywołanie. Sam graf zakłada poprawne dane. Przekroczenie zakresu może wybrać wiersz sąsiedniej tablicy bez sygnału błędu. Porty `length` i `status` mają typ `int64[B]` i stałe wartości 1 i 0. Port `output` typu `uint8[B,1]` zwraca 0 dla pozostawienia litery, 1 dla typowego znaku diakrytycznego i 2 dla ź.

## Dwa warianty i ich koszt

| Model | Bajty wejścia na okno | Rozmiar ONNX z przykładu | Wektory pobierane z tablicy na okno |
|---|---:|---:|---:|
| Oryginalny marks.onnx | 243 | 68 320 B | warstwa gęsta |
| Pojedyncze symbole | 9 | 63 729 B | 9 |
| Pary i ostatni symbol | 9 | 754 980 B | 5 |

W pierwszej warstwie mnożenie macierzy przez dziewięć grup z jedną jedynką wybiera po jednej kolumnie wag dla każdej pozycji. Graf pobiera wektory przez `Gather` i dodaje je przez `ReduceSum`. Każdy wektor pierwszej pozycji zawiera już przesunięcie pierwszej warstwy. Dalej pracują `Relu`, `Gemm` i `ArgMax`. Remis wygrywa niższy indeks. Wszystkie operatory są standardowe dla ONNX opset 17.

W drugim wariancie cztery pary mają po 729 możliwych sum kolumn. `MatMulInteger` oblicza ich numery jako `27*a+b`. Ostatnia pozycja nadal korzysta z 27 wektorów. Skraca to odczyt do pięciu wektorów, lecz powiększa sam model. Również wariant pojedynczy ma koszt pamięci. Wynik `Gather` dla 1024 okien ma 1024 × 9 × 64 elementów float32, czyli 2,25 MiB. Wariant z parami wymaga dla tego tensora 1,25 MiB. Dziel długi tekst na partie.

Zmniejszenie wejścia 27 razy **nie oznacza 27-krotnego przyspieszenia**. Porównuj model z C dla tych samych 9 bajtów i identycznych trzech portów wyjściowych. Koszt rozpoznania słów i nałożenia poprawek na tekst należy policzyć osobno, gdy oceniasz czas działania całej aplikacji.

W [pomiarze Lab 07](laboratorium-7-pomiar.md) szybsze było C. Poniżej mediana 25 prób całej partii 2048 okien, na jednym wątku CPU. W obu wierszach porównano wyłącznie warianty przyjmujące indeksy.

| Źródło okien | ONNX pojedyncze | ONNX pary | C pojedyncze | C pary |
|---|---:|---:|---:|---:|
| 790 okien tekstu powtarzanych cyklicznie | 759,7 µs | 640,1 µs | 31,0 µs | 30,9 µs |
| Próby z 10 000 losowych okien | 1188,7 µs | 802,7 µs | 42,0 µs | 56,9 µs |

W C różnica 0,1 µs dla tekstu jest zbyt mała, by polecać większą tablicę. Przy losowych oknach wariant bez par był szybszy. W ONNX pary zmniejszyły medianę w obu próbach. Jeżeli ważniejsze są rozmiar pliku i prostota wdrożenia, wybierz pojedyncze indeksy.

## Odtworzenie i kontrola zgodności

Wybierz nowe nazwy plików. Domyślne wagi pochodzą z `examples/lab7/weights.safetensors`.

```sh
python examples/lab7/compact.py -o indeksy.onnx
python examples/lab7/compact.py --paired -o pary.onnx
python -m unittest tests.test_lab7_compact -v
```

Wersja z parami może powstać też w pamięci przez `compact(paired=True)`. Prototyp wymaga dwóch warstw 243 → 64 → 3 o całkowitych wartościach zapisanych w float32. Dopuszczalne moduły wag i pierwszego przesunięcia wynoszą najwyżej 127, drugiego przesunięcia najwyżej 8192. Największa suma przed ReLU ma moduł 10 × 127 = 1270. Dla każdej klasy granica wynosi 64 × 1270 × 127 + 8192 = 10 330 752. Wszystkie takie liczby całkowite mieszczą się w zakresie dokładnej reprezentacji float32. Zmiana kolejności dodawania nie zmienia decyzji. Dla dowolnych ułamkowych wag takiej gwarancji nie ma.

[Testy](../tests/test_lab7_compact.py) porównują trzy porty z oryginalnym grafem, a wyniki przed wyborem klasy z oddzielnym obliczeniem całkowitoliczbowym. Obejmują każdą z 729 par na każdej z czterech pozycji, wszystkie 27 ostatnich symboli, 2048 okien z ziarnem 707, tekst kontrolny, remisy i górną granicę wyniku. Sprawdzają też odrzucanie niepoprawnych wejść, niezgodnej kolejności cech i wag spoza zakresu. Nie jest to przegląd wszystkich 27⁹ okien. Równoważność wynika z wyboru jednej kolumny na grupę i dokładnej arytmetyki w podanym zakresie.
