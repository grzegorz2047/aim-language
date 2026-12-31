# Format i wykonanie modelu AIM

[English](en/format.md) · **Polski**

**Tablice od etapu 18.1** · Przy [ograniczeniu elementu](jezyk-18-1.md) wpis w `aim.measures` opisuje jeden wspólny zakres całkowity dla wszystkich elementów danego pola. W planie v3 każde wystąpienie elementu w kolejności bajtów ma własne `bound`, także gdy program nie odczytuje tej pozycji. `aim inspect` wskazuje minimalną wersję czytnika miar w `minimum_reader`.

**Rekordy z zakresami od 18.0** · `aim.format=18` dodaje do niezmienionego `aim.layout` mapę `aim.measures`. Każde ograniczone pole ma całkowite granice `low` i `high` włącznie. Przy skali mapa zawiera też `scale`, `unit` oraz `units` z przelicznikami mnożącymi. W SafeTensors plan v3 zawiera operację `bound` dla każdego takiego pola. ONNX ma równoważne porównania w grafie. Wiersz poza zakresem zwraca status 1, długość 0 i zerowy bufor. Błąd ma pierwszeństwo przed statusem 3. Pozostałe wiersze działają niezależnie. Opis jednostek służy do kodowania wejścia. Nie potwierdza pochodzenia grafu. Zobacz [przykłady](miary-18.md).

Opcjonalne `aim.teacher` na zwykłym rekordzie wskazuje lokalnego nauczyciela. Sam graf nie ładuje dodatkowych modeli i nie otwiera sieci. [Uruchamianie i import](nauka-18.md).

**Rekordy od 15.2** · Liczba `i16le` zajmuje dwa bajty w kodzie uzupełnień do dwóch, od najmniej znaczącego bajtu. Zakres to −32 768…32 767. Bajty `233 255` oznaczają −23. Umowną skalę ustala [plik ustawień](rest-16.md). Przy dzieleniu, mnożeniu i reszcie pracuj na wartości bezwzględnej `abs(x)`, a znak obsłuż osobnym warunkiem. Pola akcji i pola z dziedziną do uzupełniania wymagają typów bez znaku.

**Odczyty od 16.0** · Pole `aim.action` w formacie 15 dla [odczytu](../demos/spacer/README.md) ma dodatkowy atrybut `"effect":"reads"`. Czytnik 15.0 odrzuci ten wariant z powodu dodatkowego pola. Rekordy z `changes` zachowują dotychczasowe metadane bez `effect`. Kod propozycji nie upoważnia do połączenia.

**Format 15** · [Rekord z działaniem](schemat.md) ma `aim.kind=record`, `aim.format=15` i pole `aim.action` z nazwą oraz uporządkowanymi parametrami i zakresami. Starszy czytnik odrzuci ten format. Wyjście o długości jednego bajtu z kodem 1 oznacza propozycję, a kody od 2 wskazują kolejne parametry do uzupełnienia. Model sam niczego nie wykonuje. Zgodę na lokalny wpis obsługuje `aim action`. Rekord bez działania zachowuje format 6. Skalar `u24le` zajmuje trzy bajty, najmniej znaczący pierwszy.

**Format 7** · W [pipeline](aim-7.0.md) siedem portów obejmuje raport, tekst i obraz. [Generator](generowanie.md) ma osobne porty dla bajtów, długości, statusu i ścieżki. [Raster](raster.md) przyjmuje `uint8[N]` i zwraca `uint8[H,W]`. Wybór wykonawcy zależy od rozszerzenia pliku, wybór rodzaju od `aim.kind`.

**Format 6** · `aim.kind` rozróżnia `record`, `decide` i `recognize`. [Układ pól i porty decyzji](aim-6.0.md) oraz [wejście i porty czytnika](odczyt.md) obowiązują dla ONNX i SafeTensors. Pole `aim.layout` opisuje układ rekordu. Każdy program przyjmuje `uint8[B,W]`. Ograniczenia partii odczytaj przez `aim inspect`.

**Format 5** · Program z `aim.kind=plan` przechowuje `aim.mode`, stałe ograniczeń i opcjonalnie `proposer.weight`. [Opis portów i reguły rozstrzygania](planista-graf.md) oraz [weryfikacja zmian](aim-5.0.md) obowiązują dla obu reprezentacji. Osobny graf kontrolny `aim.kind=verifier` służy wyłącznie do sprawdzenia dolnej granicy w ONNX Runtime.

**Format 4** · Program z deklaracją `frame nazwa: [u8; F] output M { ... }` ma niezależne rekordy. Obowiązują [reguły ramek](ramki.md) i [obsługa porcji danych](aim-4.0.md). Poniższe rozdziały opisują programy sekwencyjne.

Kompilator tworzy po jednym pliku ONNX i SafeTensors dla programu. Oba zawierają komplet potrzebnych wag. Plik ONNX zawiera również graf wykonania. Do uruchomienia wersji SafeTensors służy funkcja `infer` z [aim_lang/core/runtime.py](../aim_lang/core/runtime.py), która korzysta z NumPy. Każde wywołanie zaczyna od stanu początkowego.

## Jak rozpoznać pliki

| Przykładowy plik | Wejście | Wyjście |
|---|---|---|
| [hello.onnx](../examples/hello.onnx) | `input` jako wektor bajtów | `output` jako wektor bajtów |
| [sort.opt.onnx](../examples/sort.opt.onnx) | `input` jako wektor bajtów | `output` i skalar `status` |
| [train.onnx](../examples/train.onnx) | `input` jako wektor bajtów RGB | `output` i skalar `status` |
| [train.classifier.onnx](../examples/train.classifier.onnx) | Jedna próbka, `float32[1,3]` | Surowe wyniki sześciu klas, `float32[1,6]` |

Ostatni wiersz opisuje sam klasyfikator, który można [zaimportować do innego programu](modele.md). Skompilowany program zawiera także reguły wejścia, decyzje i formatowanie odpowiedzi.

## Samodzielne uruchomienie ONNX

W katalogu repozytorium wykonaj poniższy skrypt w Pythonie z NumPy i ONNX Runtime. Możesz też skopiować sam `hybrid.onnx` i dostosować ścieżkę. Program korzysta z obu wbudowanych klasyfikatorów.

```python
import numpy as np
import onnxruntime as ort

model = ort.InferenceSession("examples/hybrid.onnx", providers=["CPUExecutionProvider"])
pixels = bytes([230, 32, 55, 128, 128, 128])
output, *status = model.run(None, {"input": np.frombuffer(pixels, dtype=np.uint8)})
if status and status[0].item() != 0:
    raise ValueError(f"Błąd AIM, kod {status[0].item()}")
print(output.tobytes().decode("utf-8"), end="")
```

Wynikiem są wiersze `czerwony 98%` i `nie wiem 33%`. Dla wyjścia binarnego zachowaj `output.tobytes()` bez dekodowania. Graf używa standardowych operatorów ONNX, zestawu 17 i IR 8. Środowisko wykonawcze musi obsługiwać m.in. `Loop` i `Compress`, a dla programów z klasyfikatorami także `If`. W obliczeniach ocen wykorzystywane są operacje `float64`. Przykłady sprawdzono na CPU.

Program przyjmuje `uint8[N]` dla N ≥ 0. Zwraca `uint8[M]` dla M ≥ 0. Programy z pętlą `while`, dzieleniem, resztą, indeksem dynamicznym lub uczeniem w trakcie wykonania zwracają także `status` typu `int64` o kształcie skalarnym. W przypadku błędu cały wynik bajtowy jest pusty. Poprawny program też może niczego nie wypisać.

| Status | Znaczenie |
|---:|---|
| 0 | Sukces |
| 1 | Indeks poza zakresem |
| 2 | Warunek pętli nadal jest prawdziwy po wyczerpaniu limitu |
| 3 | Dzielenie lub reszta z dzielenia przez zero |
| 4 | Etykieta `learn` spoza dostępnych klas |
| 5 | Uczona sieć wygenerowała wynik spoza zakresu `float32`. Wróć do poprawnego stanu. |
| −1 | Sieć nie wykonała STOP przed końcem budżetu kroków |

## Samodzielne uruchomienie SafeTensors

Dla układu gęstego wystarczy plik programu, [aim_lang/core/runtime.py](../aim_lang/core/runtime.py) i biblioteki NumPy oraz SafeTensors. Dla układu rzadkiego skopiuj też plik [aim_lang/core/sparse.py](../aim_lang/core/sparse.py). Zachowaj foldery `aim_lang/core`. Funkcja `infer` zwraca bajty albo zgłasza `ValueError` przy błędzie wykonania.

```python
from safetensors.numpy import load_file
from aim_lang.core.runtime import infer

weights = load_file("examples/hybrid.safetensors")
pixels = bytes([230, 32, 55, 128, 128, 128])
print(infer(weights, pixels).decode("utf-8"), end="")
```

### Jeden krok sieci

1. Ustaw stan `h` na `h0` i kursor wejścia na 0. Dla każdego kroku odczytaj bajt pod kursorem. Na końcu danych użyj wartości 256. Wektor `x` zawiera jej dziewięć bitów od najmłodszego.
2. Wylicz pola predykcji `p` opisane poniżej. Dla programu bez klasyfikatorów wektor jest pusty.
3. Oblicz `r = ReLU(concat(h, x, p) @ W + b)` i `z = r @ V`. Współczynniki sterujące zapisane jako `int8` lub `int16` zamień przed pętlą na `float32`. Mnożenie i dodawanie w komórce odbywa się w `float32`.
4. Pierwsze H liczb z `z` to nowy stan. Kolejne osiem koduje bajt od najmłodszego bitu. Ostatnie trzy liczby to sygnały wypisania bajtu, przesunięcia kursora o jeden i zatrzymania.
5. Jeśli sygnał zatrzymania wynosi 0, rozpocznij następny krok. W przeciwnym razie wartość sygnału pomniejszona o 1 daje status. Jeżeli zabraknie kroków, zwróć status −1. Buforuj wynik aż do pomyślnego zakończenia.

H jest długością `h0`, a R długością `b`. Kształty macierzy to `W[H + 9 + P, R]` i `V[R, H + 11]`, gdzie P oznacza długość `p`. Limit kroków to `B × (N + 1)`. B bierze się ze skalarnego tensora `steps_per_token` typu `int64`, a przy jego braku wynosi H.

### Klasyfikatory w programie

Nazwy tensorów zaczynają się od `model.i.` z kolejnymi numerami od 0. Warstwa `j` ma parę `layers.j.weight` o kształcie `[wyjścia, wejścia]` oraz `layers.j.bias` o kształcie `[wyjścia]`. Obie tablice są typu `float32`. Zespół zamiast własnych warstw ma wektor `members` typu `int64` z indeksami sieci.

Każdy bezpośrednio wywoływany model lub zespół ma wektor `steps` zawierający K pozycji w stanie `h` oraz `inputs[K, liczba cech, 8]`. Oba tensory są typu `int64`. Sieci użyte wyłącznie jako członkowie zespołu nie mają osobnych wywołań.

Pola w `p` występują w kolejności indeksów modeli z `steps`. Na każdą klasę wynikową wystarcza numer zapisany na `ceil(log2(C))` bitach, gdzie C to liczba klas. Obecność skalaru `percent` typu `float64` o wartości 100 oznacza dodatkowe siedem bitów na ocenę. W kroku bez aktywnego wywołania całe pole jest zerowe.

Gdy `h[steps[k]]` jest aktywne, `inputs[k]` wskazuje adresy bitów w `concat(h, x, [0, 1])`. Złóż każdą cechę z ośmiu bitów od najmłodszego. Podaj cechy sieci lub wszystkim członkom zespołu. Zastosuj [reguły predykcji](specyfikacja.md#7-klasyfikatory-zespoły-i-trening) i zapisz numer klasy, a następnie ewentualną ocenę. Obie liczby są zapisane od najmłodszego bitu.

## Format programu 2

Program bez nowych deklaracji modeli zachowuje pole tekstowe `aim.format` o wartości `2` w metadanych SafeTensors i w ONNX `metadata_props`. To wersja formatu programu. Wersję kompilatora odczytasz przez `aim --version`. Wcześniejsze pliki bez oznaczenia nadal można uruchamiać. Pole `format_version` raportu `inspect --json` ma wtedy wartość `null`.

- W wariancie gęstym obowiązują macierze W i V opisane powyżej. W wariancie rzadkim trzy wektory `.row`, `.col`, `.values` zastępują każdą macierz zgodnie z [opisem współrzędnych COO](rzadkie-wagi.md#jak-odczytać-plik). ONNX wykorzystuje wtedy również `ScatterElements` z sumowaniem.
- ONNX z opcją `--stream` zawiera [porty do przekazywania stanu](strumienie.md#protokół-onnx-bez-aim). Zakończenie porcji bez flagi końca wejścia wstrzymuje wykonanie. Zwykłe uruchomienie nadal przetwarza całe wejście w jednym wywołaniu.
- Pole `aim.contract` to opcjonalny opis modeli w programie. Zapisujemy JSON UTF-8 jako wektor uint8 w SafeTensors oraz jako tekst w metadanych ONNX. W formacie 2 schemat opisu ma własną wersję 1. Dla programu zawiera listę `models` z elementami `index`, `name` i `schema`. W `schema` znajdują się `input` o wartości `u8`, uporządkowane listy `features` i `classes`. Numer modelu wskazuje prefiks `model.i.layers.`. Obowiązują [reguły zgodności nazw i kolejności](ocena.md). Wymiana nie modyfikuje struktury programu ani tego opisu.

## Format programu 3

Zapis `aim.format = "3"` obowiązuje po użyciu w programie klasyfikatora oznaczonego jako `adaptive` albo `immutable`. Wystarczy wywołać taki klasyfikator, nawet bez nauki. Pozostałe programy nadal generują format 2. Kompilator 3.0 potrafi odczytać wcześniejsze pliki. Do programu formatu 3 używaj nowego środowiska AIM lub samodzielnego ONNX Runtime. Sprawdź model przez `aim inspect program.onnx --json`.

- Wersja 2 opisu `aim.contract` dodaje do każdego wpisu modelu pole `policy`, które przyjmuje `replaceable`, `immutable` lub `adaptive`. Wpis z ograniczeniami i bez nazw cech lub klas ma wartość `schema: null`. Takiej sieci nie można przenosić przez `promote`. Samodzielne klasyfikatory przeznaczone do importu pozostają w schemacie opisu 1.
- Instrukcje `learn` i `teach` wprowadzają tensor `model.i.teach` typu `int64[K,9]` dla każdego ucznia. Każdy wiersz odpowiada jednemu z K wywołań modelu. Pierwsza kolumna jest flagą 0 dla odczytu albo 1 dla korekty. Kolejnych osiem kolumn wskazuje adresy bitów etykiety, od najmłodszego, w tym samym wektorze źródłowym co `inputs`. Przy odczycie ich zawartość jest pomijana.
- Stan zaczyna się od H elementów sterowania, po których występują aktywne parametry ostatnich warstw uczniów. [Kolejność i porty ONNX](onnx-uczenie.md) są zgodne z [regułą aktualizacji](algorytm-uczenia.md). `inspect` wypisuje osobno `control_state` i `learning_state`. Długość pamięci uczenia nie zwiększa budżetu kroków. W wersji strumieniowej program uczący się po błędzie zwraca pusty wynik, niezerowy status i stan z początku porcji.
- [Plik stanu](stan.md) ma osobne oznaczenie `aim.state = "1"`. Jest przypisany do pliku programu i zawiera także pozycję wykonania. Polecenie [promote](promocja.md) przenosi tylko wybrane parametry do nowego programu.

## Zgodność wersji

Kryterium zgodności języka to zachowanie opisane w [specyfikacji](specyfikacja.md) i sprawdzane przez [przypadki testowe](../conformance/README.md). Dwie implementacje mogą mieć inne rozmiary sieci i układy wag. [Migracja z 1.0 do 2.0](migracja.md) opisuje wprowadzenie wcześniejszego formatu. Oprogramowanie korzystające wyłącznie z wejść i wyjść ONNX nie musi znać tego układu.
