# Modele AIM dla statycznej strony

Z każdego pliku `examples/**/*.aim` powstaje jeden samodzielny graf ONNX.
Przeglądarka wykonuje go lokalnie przez ONNX Runtime Web z WebAssembly.
Użytkownik może zmieniać dane wejściowe. Zmiana samego kodu AIM wymaga
ponownej kompilacji.

## Przygotowanie katalogu

Po [instalacji zależności](cli.md) w aktywnym środowisku Pythona uruchom
z katalogu repozytorium poniższe polecenia.

```sh
python tools/pages_compile.py --out dist/compiled-pages
python -m unittest tools.pages_compile_test
```

Pierwsze polecenie odtwarza układ katalogów. Przykładowo
`examples/decisions/crate.aim` daje `dist/compiled-pages/decisions/crate.onnx`.
Budowanie nie wymaga sieci, nie zapisuje modeli obok źródeł i nie potrzebuje
danych z lokalnych eksperymentów. Wskaż pusty katalog na wyniki, jeśli
wcześniej usunięto jakiś przykład. Narzędzie nie usuwa starych plików.
W razie błędu któregokolwiek modelu polecenie kończy się kodem różnym od zera.
Do publikacji należy użyć wyłącznie wyniku udanego przebiegu.

Drugie polecenie sprawdza kompletność katalogu i otwiera każdy model
w ONNX Runtime. Sprawdza też czytniki, zachowanie po korekcie klasyfikatora,
programy złożone z modułów, wyniki treningu, sortowanie 32 bajtów i odmowę
przy przekroczeniu rozmiaru. Sprawdzenie w przeglądarce to oddzielny krok.

## API do budowania witryny

```python
from tools.pages_compile import compile_example, iter_examples

paths = list(iter_examples())
raw = compile_example("decisions/crate.aim")
print(len(paths), len(raw))
```

`iter_examples()` zwraca posortowane ścieżki ze znakami `/` względem `examples/`.
`compile_example(path)` przyjmuje jedną z tych ścieżek i zwraca `bytes`.
Wszystkie stałe grafu i parametry sieci są wewnątrz pliku. Porty zależą
od rodzaju programu. W szczególności `batch/palette.aim` wymaga także portu
`shared`, a `text9/context.aim` przyjmuje identyfikatory `int32[B,12]`.
Przy odczycie wyników uwzględnij `status` i `length`, jeśli występują.
W przeglądarce wybierz `executionProviders: ["wasm"]` i
`graphOptimizationLevel: "disabled"`. Zapobiega to m.in. łączeniu dzielenia
całkowitego z mnożeniem, które może zmienić wynik po zaokrągleniu.

## Jak uruchamiane są szczególne źródła

| Źródło | Wykonywany program |
|---|---|
| `modules/decision.aim`, `modules/frame.aim` | Obie biblioteki uruchamia importujący je `modules/reader.aim`. Wejście to kolejne trójki RGB. |
| `symbols/decision.aim` | Funkcję rozpoznawania znaku wywołuje `symbols/reader.aim`. |
| `symbols/reader.aim`, `symbols/improve.aim` | Generator `examples/symbols/prepare.py` odtwarza dane w katalogu tymczasowym. Ulepszony klasyfikator pracuje w tym samym czytniku 64-bajtowych pól, dzięki czemu można porównać obie sieci. Samo źródło treningowe `improve.aim` wypisuje `ok`. |
| `tuning/signal.aim` | Do samej deklaracji treningowej dodajemy `for b in input { print signal(b) }`. To klasyfikator o architekturze zadeklarowanej przez autora. |
| `tuning/read.aim` | Przed kompilacją czytnika wykonujemy [dobór architektury](dobor.md) z `--hidden 0 4 8` w katalogu tymczasowym. |
| `hello.aim`, `quality/evaluate.aim` | Pierwszy program wypisuje stały tekst. Drugi bada konkretny kolor RGB 230, 32, 55 wpisany w kod. W obu zmiana wejścia nie zmienia odpowiedzi. |
| `lab2/fields.aim` | Warstwy sieci pochodzą z gotowego `fields.batch4.onnx`. Oryginalny program AIM przetwarza strumień bajtów, gromadzi po 64 piksele i obsługuje niepełne pole. |
| `lab3/shoal.frame.aim` | Precyzja `f32` jak w modelu opublikowanym w [Lab 03](laboratorium-3.md). Pozostałe klasyczne ramki używają domyślnej `f64`. |
| `large/sort32.aim` | Wszystkie programy sekwencyjne używają `-O --layout sparse`. Sortowanie wykonuje sieć AIM. Przy 32 odwrotnie uporządkowanych bajtach obliczenia są zauważalnie dłuższe niż dla krótkich próbek. |
| `planning/fit.aim` | Wynik uczenia odpowiada gotowemu `planning/shop.onnx`. Inne źródła typu `plan` kompiluje publiczne API planisty. |
| `text9/context.aim` | Wynikiem jest `text9/model/language.onnx`. Graf ocenia ośmiu kandydatów przy czterech słowach kontekstu. Tokenizacja i wybór kandydatów należą do aplikacji. |

Dla `planning/fit.aim` i `text9/context.aim` ponownie wykorzystujemy graf
tylko wtedy, gdy zgadza się wspólny skrót źródła, danych treningowych,
danych walidacyjnych i ONNX w `TRAINED`. Pliki tekstowe czytamy jako UTF-8
z końcami wierszy LF. Obliczamy SHA-256 z połączenia czterech binarnych
skrótów SHA-256 w tej kolejności. Zmiana pliku lub brak grafu uruchamia
trening. Test kontrolny porównuje gotowe grafy z ponowną kompilacją.
Przy porównywaniu różnych wdrożeń zachowaj wersje NumPy i ONNX.
To samo ziarno nie gwarantuje identycznej serializacji w różnych środowiskach.

## Odtworzenie wag cyfr

Opublikowane parametry [czytnika](../site/weights/reader.safetensors) i
[wersji adaptacyjnej](../site/weights/adaptive.safetensors) pozwalają budować
stronę bez dołączania obrazów. Programy `digits/*.aim` są kompilowane z tymi
parametrami. Zachowują reguły sprawdzania wejścia i instrukcje `learn`.
Wynik nauki w jednym wywołaniu wersji adaptacyjnej jest widoczny dla
kolejnych pól w tym samym strumieniu. Nowe wywołanie zaczyna od wag bazowych.

Do odtworzenia klasyfikatorów pobierz archiwum zgodnie z [instrukcją](cyfry.md)
i użyj nowego katalogu dla każdej próby.

```sh
python examples/digits/prepare.py uci-digits.zip
python tools/pages_compile_digits.py dist/digits/train.csv --out dist/new-weights
```

Czytnik uczy się na 3823 polach. Wersja adaptacyjna uczy się na pierwszych
3567 polach. Ostatnie 256 pozostaje do późniejszych korekt zgodnie z
[eksperymentem](../tests/verify_adaptive_digits.py). Zbiór testowy nie
uczestniczy w treningu. Wagi przechowują metadane pochodzenia i skrót
źródła. Po zmianie deklaracji ponów trening, sprawdź wynik, zastąp odpowiedni
plik w `site/weights/` i wykonaj test katalogu. Zmiana starszego klasyfikatora
[Lab 02](laboratorium-2.md) wymaga osobnego sprawdzenia źródła i wag, a następnie
aktualizacji obu skrótów w `_digit`.

Źródłem danych jest zbiór E. Alpaydina i C. Kaynaka (1998)
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49),
UCI Machine Learning Repository, na licencji [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Przekształcenia obejmowały konwersję do CSV, wybór podzbioru dla wariantu
adaptacyjnego i trening klasyfikatorów AIM.
