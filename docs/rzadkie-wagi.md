# AIM 1.2 • Rzadkie wagi sterujące

Kiedy przez większość macierzy `W` i `V` przebiegają zera, można zapisać tylko położenie i wartość każdego aktywnego połączenia. Opcja `--layout` wybiera sposób przechowywania i wykonywania tej części programu. Wyuczone klasyfikatory zachowują własne wagi.

## Jak zbudować mniejszy model

Po [instalacji](cli.md) otwórz PowerShell w katalogu AIM. Poniższe polecenie wybiera mniejszy plik osobno dla każdego formatu. Opcja `-O` dodatkowo pakuje współczynniki całkowite.

```powershell
.\aim.cmd build -O --layout auto examples\sort.aim
.\aim.cmd run examples\sort.opt.safetensors --bytes 7 0 2 255 3 80 7 1
.\aim.cmd run examples\sort.opt.onnx --bytes 7 0 2 255 3 80 7 1
```

Oba pliki wypiszą `0 1 2 3 7 7 80 255` i koniec wiersza. Opcja `--layout` nie zmienia nazw plików. Kolejna kompilacja z tą samą wartością `-O` zastąpi poprzednie wersje. Aby sprawdzić wynik bez zapisu, użyj polecenia weryfikacji.

```powershell
.\aim.cmd verify --layout sparse examples\sort.aim --bytes 7 0 2 255 3 80 7 1
```

| Ustawienie | Co wybierasz |
|---|---|
| `--layout dense` | Pełne macierze. Przydatne dla małych modeli i zgodności z wykonawcą SafeTensors 1.0. |
| `--layout sparse` | Listy połączeń, również w małych modelach. Do wykonania SafeTensors potrzebujesz AIM od 1.2. |
| `--layout auto` | Mniejszy z wygenerowanych plików każdego typu. Przy tym samym rozmiarze wygrywa zapis gęsty. |

Dla programów mieszczących się w [budżecie małych modeli](skalowanie.md) pominięcie opcji zachowuje dotychczasowy zapis gęsty. Dla `hello.aim` same indeksy i nagłówki kosztują więcej niż zapis zer. Dla `sort.aim` w próbie z `-O` plik SafeTensors zmalał z 607 472 B do 30 421 B. Plik ONNX z rzadkimi wagami zajął 32 258 B. Liczby zależą od wersji kompilatora i bibliotek. Wybór `auto` porównuje rozmiary, więc przed wdrożeniem warto zmierzyć również czas wykonania na docelowym CPU.

## Jak odczytać plik

W [formacie modelu](format.md) każdą z dwóch macierzy sterujących zastępują trzy równoległe wektory w układzie współrzędnych COO. Dla `W` są to `W.row`, `W.col`, `W.values`. Element o indeksie `i` mówi, że pod adresem `[W.row[i], W.col[i]]` znajduje się `W.values[i]`. Dalej obowiązują rozmiary logiczne `W = [H + 9 + P, R]` i `V = [R, H + 11]`. Brak wpisu oznacza zero, dzięki czemu wiersz może być pusty.

- Wiersze i kolumny mają indeksy od zera zapisane w `int16` lub `int32`. Pary są unikalne, uporządkowane według wiersza i kolejno kolumny. Po ręcznej edycji sprawdź długości wektorów i zakres indeksów. Błędne położenia odrzucą wykonawca SafeTensors i eksporter ONNX.
- Współczynniki mogą mieć typ `float32`, `int8` lub `int16`. Rozpakowanie dotyczy tylko wpisanych wartości. Dla programów z kompilatora sumy sterujące są całkowite. Ręczna zmiana wartości na ułamki może spowodować różnice wynikające z kolejności i precyzji dodawania.
- W ONNX operatory `Gather`, `Mul` i `ScatterElements` z redukcją `add` wybierają sygnały, mnożą je przez współczynniki i sumują wkłady w kolumnach. Do wykonania wystarcza ONNX Runtime. Oba wykonania unikają odtwarzania pełnych macierzy.

W Pythonie wywołaj `compile_source(source, optimize=True, layout="sparse")` dla wag rzadkich. Funkcja `aim_lang.core.sparse.output_pair(weights, "auto")` porównuje warianty, gdy przekażesz do niej gęste wagi. Zwraca kolejno bajty SafeTensors i ONNX.

## Sprawdzenie instalacji

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_sparse -v
```

Testy odtwarzają macierze, porównują pełne przebiegi obliczeń z wariantem gęstym i sprawdzają integralność wyjścia po błędach indeksu i limitu pętli.
