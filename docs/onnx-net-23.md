# Od pliku ONNX do programu AIM 23.0

Masz działający klasyfikator i chcesz zmienić jedną warstwę. `aim convert` przepisuje kolejne operacje na kod `net`. Wagi zachowują typ, dokładność i współdzielenie. Jeśli operacja wymaga zachowania fragmentu ONNX, w programie zobaczysz deklarację `graph` i miejsce wywołania. Opcja `--strict` wymaga zapisania wszystkich operacji w kodzie.

## Pierwsza konwersja

Użyj polecenia `aim` z tej wersji projektu. W katalogu repozytorium wykonaj poniższe polecenia w PowerShell lub Bash. Możesz zamienić `aim` na `python aim.py`.

```sh
mkdir proba23
aim convert examples/models/color.onnx -o proba23/kolor.aim --strict
aim check proba23/kolor.aim
aim run proba23/kolor.aim --tensor '[[255,0,0]]' --json
aim build proba23/kolor.aim
aim inspect proba23/kolor.onnx
aim run proba23/kolor.safetensors --tensor '[[255,0,0]]' --json
```

Otwórz `proba23/kolor.aim`. Po deklaracjach wag zobaczysz trzy działania.

```aim-net
net kolor(input: [f32; 1, 3]) -> [f32; 1, 6] {
    let hidden = gemm(input, layers_0_weight, layers_0_bias, transB=1)
    let active = relu(hidden)
    let output = gemm(active, layers_1_weight, layers_1_bias, transB=1)
    return output
}
```

Pierwszy `gemm` mnoży wejście przez transponowaną macierz i dodaje przesunięcie. `relu` zeruje wartości ujemne. Drugi `gemm` wylicza sześć ocen. Zachowanie pojedynczego `gemm` ma znaczenie przy zaokrągleniach. Rozbicie go na mnożenie i dodawanie mogłoby zmienić ostatnie bity wyniku.

### Sprawdź własną poprawkę

Zmień `relu(hidden)` na `identity(hidden)` i porównaj program z pierwotnym plikiem.

```sh
aim verify proba23/kolor.aim --against examples/models/color.onnx --json
```

Polecenie zakończy się kodem 1. W `structure.first_mismatch` znajdziesz numer warstwy 1 i przyczynę `operator`. Numeracja warstw i przykładów zaczyna się od zera. W `verification.first_mismatch` odczytasz pierwszą wykrytą różnicę wartości, jej pozycję i numer wejścia. Po przywróceniu `relu` to samo polecenie powinno zwrócić kod 0.

## Co zabrać na drugi komputer

| Plik | Rola |
|---|---|
| `kolor.aim` | Kod źródłowy, deklaracje typów i skróty SHA-256 zależności |
| `kolor.weights.safetensors` | Tablice liczb odczytywane przy budowaniu, o ile model ma wagi |
| `*.conv1.onnx` i podobne | Wyłącznie wskazane instrukcje hybrydowe, jeśli są potrzebne |
| `kolor.report.json` | Raport z konwersji. Zachowaj go do porównań |
| `kolor.onnx` | Samodzielny graf po `aim build`, także dla innych wykonawców ONNX |
| `kolor.safetensors` | Samodzielny pakiet AIM z kodem i dokładnymi bajtami zależności |

Do dalszej edycji weź źródło i pliki wymienione w jego nagłówku. Do wykonania po zbudowaniu wystarczy jeden z dwóch ostatnich plików. Obie ścieżki w AIM używają ONNX Runtime na CPU. Plik wag z członem `.weights` służy wyłącznie do budowania. Oryginał zachowaj jako wzorzec do `verify`.

Bez `-o` powstaje `MODEL-net.aim` obok wzorca. Konwersja i budowanie sieci wymagają wolnych nazw plików wynikowych. Przy kolejnym eksperymencie wybierz nową nazwę źródła lub skopiuj źródło wraz z zależnościami do nowego katalogu. Zmiana bajtu wagi lub fragmentu bez aktualizacji skrótu powoduje odmowę. Sam skrót nie dowodzi zgodności z pierwotnym modelem.

## Jak czytać i pisać net

[Przykład energia.aim](../examples/net/energia.aim) nie wymaga pliku wag. Wywołanie `aim run examples/net/energia.aim --tensor '[[3,4,0]]' --json` daje `output` równe `[[25.0]]`.

- Nagłówek `opset 17 ir 8` określa wersję operacji i formatu ONNX. Zachowaj wartości z oryginału.
- Typ `[f32; 1, 64]` oznacza jeden wiersz 64 liczb. `[f32]` to skalar. Dostępne są `f16`, `f32`, `f64`, `bool` oraz `i8`, `i16`, `i32`, `i64` i ich odpowiedniki `u`. Wykonawca musi obsługiwać konkretne połączenie typu z operacją.
- Każde `let` nadaje nową nazwę wynikowi jednego działania. Kolejne kroki mogą wielokrotnie używać tej nazwy. `return` wskazuje wynik. `#` i `//` zaczynają komentarz.
- `f32(x)` jawnie zmienia typ bez skalowania. `@` mnoży macierze. `+`, `-`, `*` i `/` działają element po elemencie z regułami rozszerzania wymiarów ONNX. Dzielenie wymaga liczb zmiennoprzecinkowych.
- Funkcje takie jak `gemm`, `relu`, `reshape`, `transpose`, `flatten`, `softmax` i `argmax` zachowują semantykę danego opsetu. Atrybuty podaje się po argumentach, np. `transpose(x, perm=[1, 0])`. Pełna lista znajduje się w [OPS i GRAPH_OPS](../aim_lang/net/build.py).
- W `--tensor` podaj zagnieżdżoną tablicę JSON o dokładnie wymaganym kształcie lub `@plik.json`. Dla liczb całkowitych wartość musi mieścić się w zakresie typu.

## Co zostaje w hybrydzie

Dla sieci cyfr z pięcioma operacjami wynik może wyglądać tak. To fragment programu po deklaracjach wag i `graph`.

```aim-net
net cyfry_splot(x: [f32; 1, 64]) -> [f32; 1, 10] {
    let o = reshape(x, ks)
    let c = conv1(o, f, fb)
    let r = relu(c)
    let p = flatten(r)
    let y = gemm(p, W, b, transB=1)
    return y
}
```

Numer w nazwie `conv1` liczy fragmenty tego samego rodzaju. Pozycję wśród wszystkich działań podaje `fragments[].step` w raporcie. `graph conv1(...)` podaje typy argumentów i wyniku, plik oraz skrót SHA-256. Fragment zawiera pojedynczą operację `Conv`. Filtr `f` i przesunięcie `fb` pozostają w jednym pliku wag z resztą sieci. Przy kompilacji operacja trafia do grafu wynikowego. Nie ma progu pewności ani warunkowego wywołania oryginału.

W 23.0 przez `graph` można zachować `Conv`, `MaxPool`, `AveragePool`, `GlobalMaxPool`, `GlobalAveragePool` i `BatchNormalization` w trybie wnioskowania. Jeżeli cały graf wymaga zachowania, konwersja kończy się odmową. Dodanie samego `Identity` albo stałej nie wystarczy do przyjęcia takiego grafu.

## Jak ocenić wynik

Użyj własnych wejść, także blisko granicy decyzji. Plik NumPy `.npy` musi mieć typ wejścia modelu i dodatkowy wymiar N na początku. Dla kolorów można przygotować go w Pythonie.

```python
import numpy as np
np.save("kolory.npy", np.array([[[255, 0, 0]], [[0, 0, 255]]], dtype=np.float32))
```

```sh
aim verify proba23/kolor.aim --against examples/models/color.onnx --cases kolory.npy --json
```

Takie same opcje `--cases` i `--json` przyjmuje `convert`. Bez danych AIM generuje 16 powtarzalnych prób. Jeśli podasz `--cases`, sprawdzi wyłącznie Twój zestaw. Dla logarytmu wybierz np. różne dodatnie liczby, aby pozostać w dziedzinie funkcji. Opcja `--with-probes` dołącza 16 prób automatycznych po danych użytkownika. Uwzględnij co najmniej dwa przykłady, na których wzorzec daje różne wyniki.

### Jak ustalić, co dokładnie sprawdzono

W raportach `verify --json` i `convert --json` pole `files` zawiera nazwę, rozmiar w bajtach i SHA-256 każdego pliku badanego programu. Dla źródła AIM obejmuje kod, wagi i wszystkie fragmenty `graph`. Dla samodzielnego SafeTensors wystarczy jeden plik. Przy modelu ONNX z zewnętrznymi wagami są też skróty całych plików wag, nawet gdy graf używa tylko części ich zawartości. Jeden plik wskazany wielokrotnie pod tą samą nazwą występuje raz.

Skróty powstają z tych samych bajtów, których użyto do obliczeń. Pole `reference.files` opisuje wzorzec, a `cases_sha256` identyfikuje dane użytkownika. Przy porównywaniu dwóch raportów zwróć uwagę na te pola. Sama ścieżka `program` może wskazywać plik edytowany po pomiarze. Nawet dodanie komentarza do programu zmienia jego skrót, choć obliczenia mogą pozostać takie same.

### Co sprawdzić przed podmianą modelu w aplikacji

`convert` zachowuje nazwy wejścia i wyjścia, jeśli da się je zapisać w AIM. Nazwa zawierająca na przykład kropkę, jak `input.1`, oraz słowo zastrzeżone, jak `net`, dostaje zamiennik. `convert` i `verify` wypisują wtedy starą i nową nazwę, a w raporcie JSON podają je w polu `renamed_ports`. Użyj nowej nazwy w kodzie, który uruchamia model.

Program `net` nie przechowuje metadanych modelu, takich jak nazwy klas w `metadata_props`, opis czy wersja. Brakujące lub inne pozycje modelu, grafu, wejścia i wyjścia są wypisane i zapisane w `missing_metadata`. Kontrola nie obejmuje nazwy producenta ani nazw i opisów poszczególnych węzłów. Obie informacje są ostrzeżeniami i nie zmieniają wyniku porównania.

Jeśli aplikacja potrzebuje metadanych, zachowaj oryginalny model. Oryginalne nazwy i metadane odtwarza też [`convert --multi`](multi-net-25.md), o ile przyjmie dany model. Odrzuca na przykład modele z opisami wejść, wyjść lub węzłów.

### Jak interpretować porównanie

1. **Czy obliczenia są zapisane tak samo?** `structure` sprawdza wersje, typy i kształty wejścia i wyjścia, kolejność i argumenty operacji, atrybuty, połączenia, współdzielenie i bajty używanych wag. Różnice nazw nie wpływają na wynik tej kontroli. Równoważne przekształcenie algebraiczne może nie spełnić tego ścisłego warunku.
2. **Czy wyniki są identyczne?** `verification.layers` porównuje każdą warstwę bez optymalizacji, `verification.final` cały model w osobnych sesjach z optymalizacjami. Jeśli po edycji warstw nie da się zestawić parami, `layers_compared` ma wartość `false`. Nadal można sprawdzić wynik końcowy. `exact` wymaga identycznych bajtów. Tolerancja `atol=1e-6`, `rtol=1e-5` i różnice pierwszego maksimum dla wyjść wektorowych są raportowane osobno. Stały wynik wzorca, NaN, nieskończoność albo wyjście poza dziedzinę na którejkolwiek próbie uniemożliwiają zaliczenie.
3. **Ile grafu udało się przepisać?** W raporcie konwersji `native_ops` liczy operacje zapisane w `net`, a `total_ops` obejmuje też operacje w `graph`. Oba liczniki pomijają `Constant` i `Identity`. Te kroki liczone są osobno w `auxiliary_ops` i nadal sprawdzane w oryginalnej kolejności. Pole `fragments` wymienia zachowane fragmenty.

Jeśli wyjście ma dokładnie jeden wymiar większy od 1, `classes_checked` ma wartość `true`, a `class_mismatches` podaje liczbę różnych decyzji. Zero oznacza zgodność porównanych klas. W pozostałych przypadkach `classes_checked` ma wartość `false`, a `class_mismatches` wynosi `null`.

Pole `native_weights_bytes` liczy wagi używane przez obliczenia AIM. Filtr trafiający wyłącznie do `Conv` pozostaje przypisany do fragmentu, nawet po zmianie kształtu przez `Reshape`. Parametr kształtu zużywa samo `Reshape` w AIM. Wagi używane po obu stronach są wliczone do `native_weights_bytes` raz, a ich łączny rozmiar podaje `shared_weights_bytes`. Porównaj `program_bytes` z `reference.bytes`, aby ocenić rozmiar programu z zależnościami. Dla małych modeli nagłówki mogą zwiększyć rozmiar.

Kod 0 oznacza zaliczenie obu kontroli. Kod 1 sygnalizuje różnicę. Kod 2 oznacza odmowę lub nieprawidłowe wywołanie `convert` albo `verify --against`. Przy odmowie konwersja nie zapisuje produktów. Porównanie próbek dotyczy wskazanego wykonawcy i zbadanych danych. Nie jest formalnym dowodem równoważności na każdym sprzęcie.

## Zakres wersji 23.0

Program `net` jest samodzielny. Obsługuje jedno wejście i jedno wyjście o stałych wymiarach, po jednym wyniku na krok, standardową domenę ONNX od opsetu 13 i IR 7, domyślnie do 2048 działań i 64 MiB grafu z wagami ([jak zwiększyć limity](#większe-sieci)). Zewnętrzne gęste wagi muszą mieścić się w katalogu modelu. Pliki zależności kodu AIM muszą leżeć obok źródła. Używaj zaufanych modeli.

Konwerter odrzuca m.in. nieznane operatory, pętle, własne funkcje, operacje losowe, wagi rzadkie i nieustalone wymiary. Nie rozwija po cichu sieci kwantyzowanych do f32. Zapis odsłania wyuczone obliczenia i ich parametry. Interpretacja, za co odpowiada konkretny neuron, wymaga dodatkowego eksperymentu.

### Większe sieci

Domyślne limity chronią przed plikiem, który zająłby całą pamięć. Jeśli znasz program i masz dość RAM, podaj większe:

```sh
aim build siec.aim --max-weights 512MiB --max-steps 8192
```

| Opcja | Czego dotyczy | Domyślnie | Najwięcej |
|---|---|---:|---:|
| `--max-weights` | Wagi razem z grafem. Pojedynczy tensor może mieć tyle liczb, ile f32 mieści się w tym limicie. | `64MiB` | `2047MiB` |
| `--max-steps` | Działania po rozwinięciu funkcji `fn`. Wag może być najwyżej dwa razy tyle. | `2048` | `65536` |

- Obie opcje mają `check`, `build`, `convert`, `verify`, `inspect` i `run`. Podaj je w każdym poleceniu, które czyta większy program, także gotowy `.onnx` lub `.safetensors`. Po przekroczeniu limitu AIM wypisuje potrzebny rozmiar, jeśli go zna, i nazwę opcji.
- Limitu nie da się ustawić w pliku `.aim`. Cudzy program nie może więc sam go podnieść.
- Pozostałe kontrole działają bez zmian: sumy SHA-256, typy, wymiary i odrzucanie NaN.
- Tryb `multi` ma [własne limity](multi-net-25.md) i nie przyjmuje tych opcji.
- Górna granica wynika z formatu ONNX. Pojedynczy plik nie może mieć 2 GiB.

**Każde polecenie potrzebuje więcej RAM niż same wagi.** Szczyt w naszych próbach:

| System | Wagi | `check` | `run` z ONNX | `build` | `verify` | `convert` |
|---|---:|---:|---:|---:|---:|---:|
| Windows | 56 MiB | 255 MiB | 254 MiB | 312 MiB | – | – |
| Windows | 64 MiB | – | – | – | 414 MiB | 472 MiB |
| Windows | 128 MiB | 472 MiB | 470 MiB | 600 MiB | – | – |
| Windows | 256 MiB | 856 MiB | 855 MiB | 1112 MiB | – | – |
| Linux | 128 MiB | 478 MiB | 471 MiB | 615 MiB | 760 MiB | 942 MiB |
| Linux | 256 MiB | 862 MiB | 855 MiB | 1140 MiB | 1432 MiB | 1663 MiB |
| Linux | 513 MiB | 1639 MiB | 1628 MiB | 2349 MiB | 2685 MiB | 3137 MiB |

- To sztuczne wagi f32 i Python 3.14. Na Windows są to pojedyncze pomiary, a na Linuksie środkowy wynik z trzech. Kreska oznacza brak pomiaru.
- Na każdy dodany 1 MiB wag szczyt rósł o około 3 MiB dla `check` i `run` oraz 4–5 dla `build`. Dla `verify` było to na Linuksie około 5, a dla `convert` 6.
- Gdy `verify` znajdzie różnicę, potrzebuje znacznie więcej: 799 MiB przy 64 MiB wag na Windows i 6182 MiB przy 513 MiB na Linuksie.
- Duże wagi `i64` też kosztują więcej. Przy 128 MiB na Linuksie `check` potrzebował 853 MiB, a `build` 1109 MiB.
- Większych wag nie mierzyliśmy.

Limity rozmiaru nie ograniczają czasu wykonania. Nawet mały graf z dużym oknem splotu lub łączenia wartości (`Conv`, `MaxPool`, `AveragePool`) może liczyć jedną próbkę bardzo długo. Przed weryfikacją dużego zbioru sprawdź czas na kilku reprezentatywnych wejściach. Dla automatycznych zadań ustaw limit czasu i pamięci procesu w środowisku uruchomieniowym.
