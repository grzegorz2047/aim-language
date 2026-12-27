# Próba odczytu sześciocyfrowego numeru

Ten eksperyment do [planu AIM 6.0](plan-6.0.md) sprawdza pomysł Claude’a na rozpoznawanie cyfr z kontrolą poprawności. [Samodzielny graf ONNX](../examples/roadmap/number.onnx) i [wersja NumPy](../examples/roadmap/propose.py) działają poza kompilatorem. Składnia `propose` i `check` pozostaje propozycją.

## Sprawdź odczyt bez pobierania danych

Po [instalacji](cli.md) w katalogu repozytorium i aktywnym środowisku Pythona wykonaj poniższe polecenia. Demonstracja korzysta z [czterech rysunków z Lab 02](../examples/lab2/year.txt). W drugim wierszu wybraliśmy specjalnie przypadek, w którym dodatkowy piksel w zerze zmienia przewidywanie sieci.

```sh
python examples/roadmap/propose.py demo
python -m unittest tests.test_roadmap_propose -v
```

| Rysunek | Najwyższe klasy | Wynik grafu | Powód |
|---|---|---|---|
| 202622 | 202622 | 202622 | Zgodny numer |
| 202622 z kropką | 292622 | 202622 | Pierwsza zgodna propozycja przechodzi próg |
| 202620 | 202620 | brak | Żadna z ośmiu propozycji nie spełnia reguły |
| 200006 | 200006 | brak | Ocena poniżej progu |
| Puste drugie pole | 252622 | brak | Błędne wejście |

To ilustracja różnych decyzji. Jakość mierzymy osobno. Odczyt zgodny z sumą kontrolną może nadal być pomyłką.

## Podaj własne obrazy

Przygotuj sześć oddzielnych obrazów 8 × 8. W każdym zapisz piksele kolejno wierszami, od 0 dla pustego miejsca do 16 dla pełnego śladu. Połącz sześć pól w 384 bajty. Ostatnie pole to cyfra kontrolna. Graf nie wyszukuje pól na fotografii. W pierwszej próbie możesz zastąpić własne dane funkcją `demo_rows()`.

```python
import onnxruntime as ort
from examples.roadmap.propose import demo_rows

session = ort.InferenceSession("examples/roadmap/number.onnx",
                               providers=["CPUExecutionProvider"])
batch = demo_rows()
text, length, reason, score = session.run(
    ["output", "length", "reason", "confidence"], {"input": batch})
for i, code in enumerate(reason):
    if code == 0:
        print(i, bytes(text[i, :length[i]]).decode("ascii"), round(score[i], 4))
    else:
        print(i, "odmowa", int(code))
```

| Port | Typ | Znaczenie |
|---|---|---|
| `input` | uint8[B,384] | Po jednym formularzu w wierszu |
| `output` | uint8[B,6] | Sześć cyfr ASCII, z zachowaniem początkowych zer |
| `length` | int64[B] | 6 przy przyjęciu, 0 w pozostałych przypadkach |
| `reason` | int64[B] | 0 przyjęto, 1 brak zgodnego numeru, 2 zbyt słabe poparcie, 3 błędny obraz |
| `confidence` | float64[B] | Ocena wyboru. Przy błędnym wejściu pomiń tę wartość |

Piksel powyżej 16 albo choć jedno całkiem puste pole powoduje kod 3. Przy kodach 1–3 wyjściowe bajty i długość są zerowe. Błąd dotyczy tylko danego wiersza. Pusta partia `uint8[0,384]` daje poprawne kształty `[0,6]` oraz trzy razy `[0]`. Funkcja pomocnicza `decide` używana w pomiarze operuje na ocenach sieci i może zwrócić wewnętrznego kandydata również przy odmowie. Do odczytu formularzy stosuj graf lub `run(weights(), batch, 8, threshold)` z progiem z raportu.

Zacznij od partii do 256 formularzy. Dla każdej z 138 kombinacji rang graf może utworzyć tabelę sześciu wartości float64 albo int64 na wiersz. Pojedyncza taka tabela zajmuje przy 256 wierszach około 1,62 MiB, a dla 6000 około 37,9 MiB. Dochodzą pozostałe tabele, warstwy sieci i pamięć wykonawcy. Kod NumPy dzieli formularze przy odczycie i wyznaczaniu propozycji na porcje do 256. Bezpośredni użytkownik ONNX sam dobiera wielkość partii.

## Jak powstaje odpowiedź

1. [Sieć z Lab 02](../examples/lab2/fields.batch4.onnx) oblicza po dziesięć ocen dla każdego z sześciu pól. Warstwy liczą sumy w float64, wynik każdej zaokrąglają do float32. Numer otrzymuje sumę strat względem najlepszych klas. Najmniejsza strata wygrywa.
2. Przy ośmiu propozycjach wystarczy 138 układów rang. Jeśli ranga liczona od zera wynosi r, w tym polu jest r + 1 wyborów co najmniej tak dobrych. Gdy iloczyn tych liczb przekracza osiem, dany układ można pominąć. Przy remisie klas wygrywa mniejszy indeks, przy remisie numerów wcześniejszy układ według sumy rang i kolejno rang od pierwszego pola. [Test](../tests/test_roadmap_propose.py) porównuje osiem najmniejszych kosztów z pełnym milionem kombinacji, przetwarzając po 10 000 kosztów naraz.
3. Dla sześciu cyfr reguła Luhna podwaja pierwszą, trzecią i piątą od lewej. Od iloczynów większych niż 9 odejmuje 9. Suma przekształconych oraz pozostałych cyfr musi być podzielna przez 10. Graf wybiera pierwszą zgodną propozycję. Dziewiątej nie sprawdzi.
4. Masą numeru jest iloczyn sześciu wartości softmax obliczonych na wszystkich dziesięciu klasach. Wynik `confidence` dzieli masę wybranego numeru przez sumę mas zgodnych numerów w puli powiększoną o jedną dziesiątą masy poza pulą. Współczynnik 1/10 wynika z częstości spełnienia reguły przez równomiernie losowane numery. Rzeczywiste błędy sieci mogą mieć inne proporcje. **Ocena nie jest skalibrowanym prawdopodobieństwem poprawności.**
5. Pierwsza wersja przy skrajnych ocenach traciła dokładność, odejmując sumę mas od jedynki. Na 269 sztucznych formularzach z szumem NumPy i ONNX podjęły trzy różne decyzje. W publikowanym wariancie oba wykonania odmawiają z kodem 2 i oceną 0, gdy masa wybranej zgodnej propozycji jest mniejsza od 10⁻⁷. Ten konserwatywny warunek obowiązuje także bez progu oceny. Po zmianie wszystkie 269 decyzji w teście było zgodnych. Nadal sprawdzaj decyzje blisko progów na docelowym sprzęcie.

## Wyniki na syntetycznych formularzach

W [raporcie](../examples/roadmap/number-results.json) każda trójka `correct` lub `wrong` oznacza medianę, minimum i maksimum odsetka **wszystkich** formularzy. Błędny odczyt to przyjęty numer różniący się od wylosowanego. Pozostałe formularze to odmowy. Mediany dla poszczególnych kolumn wyliczono niezależnie.

Claude przeprowadził doświadczenie z 20 podziałami 1797 obrazów testowych. Ziarna 1000…1019 wyznaczają dwie rozłączne części po 898 i 899 obrazów. Dla każdej części wylosowano z powtórzeniami po 6000 numerów z pięciu losowych cyfr i wyliczonej szóstej, a do ich cyfr dobrano obrazy. Dla każdej metody próg dobrano jedynie na pierwszej części. Wyniki dotyczą drugiej. Po korekcie warunku małych mas powtórzono oba doświadczenia. Wartości dla sieci Lab 02 pozostały takie same.

### Wspólny budżet błędów na pierwszej części

W tej próbie budżet wyznaczyła jedna propozycja z sumą kontrolną bez progu oceny. Dla ośmiu propozycji szukamy najniższego progu, przy którym odsetek błędnych odczytów pierwszej części mieści się w tym budżecie. Remisów na granicy nie rozdzielamy. Użycie tego samego budżetu przy ustalaniu progu **nie gwarantuje identycznego błędu na innych danych**.

| Metoda | Poprawne, mediana i zakres | Błędne, mediana i zakres |
|---|---:|---:|
| Jedna propozycja z regułą | 72,18% (67,20–75,77) | 0,37% (0,25–0,58) |
| Osiem propozycji z regułą | 81,28% (73,25–83,85) | 0,41% (0,25–0,75) |
| Osiem propozycji z najwyżej trzema klasami na pole | 79,99% (71,15–83,50) | 0,35% (0,28–0,83) |

Przy przejściu od jednej do ośmiu propozycji mediana różnicy w parach wyniosła **8,62 punktu procentowego poprawnych odczytów** (zakres od +5,33 do +13,55). Dla błędnych wyniosła **+0,075 punktu** (od −0,267 do +0,283). Obliczenia w parach porównują wyniki metod na tym samym podziale obrazów.

Próba z samą przewagą nad drugim zgodnym kandydatem skończyła się odmową dla wszystkich formularzy. Wariant ten przy braku konkurenta przypisuje najwyższą możliwą przewagę. Tylko jeden zgodny kandydat w puli występował często, a przyjmowanie takich numerów bez dodatkowego filtra prowadziło do mediany 1,85% błędnych odczytów wszystkich formularzy. Samą przewagą nie da się rozróżnić przypadków w tej grupie.

### Budżet 0,5% na pierwszej części

| Metoda | Poprawne, mediana | Błędne, mediana |
|---|---:|---:|
| Najwyższa klasa w każdym polu bez weryfikacji | 72,175% | 27,825% |
| Próg najsłabszego pola | 13,275% | 0,583% |
| Jedna propozycja, reguła i próg | 72,175% | 0,358% |
| Dwie propozycje, reguła i próg | 76,825% | 0,433% |
| Cztery propozycje, reguła i próg | 80,525% | 0,508% |
| Osiem propozycji, reguła i próg | 82,900% | 0,492% |
| Osiem propozycji i reguła bez progu oceny | 94,367% | 3,883% |

Mimo celu 0,5% w części pomiarowej odsetek błędnych odczytów dla ośmiu propozycji z progiem dochodził do **1,10%**. W samodzielnym `number.onnx` zapisano medianę dwudziestu progów dla tej metody, około 0,944529. Tabele dotyczą każdorazowego doboru progów na osobnej części obrazów. Wynik przy jednym zamrożonym progu na nowych formularzach pozostaje do zmierzenia.

**Granice próby** · Te same 1797 obrazów powraca w różnych podziałach i formularzach, dlatego podane zakresy nie są przedziałami ufności. Nie sprawdziliśmy nowych autorów pisma poza dotychczasowym podziałem UCI ani prawdziwych formularzy. Każdy numer w pomiarze ma prawidłową sumę kontrolną. Na prawdziwym druku z omyłką w samej cyfrze kontrolnej wyszukiwanie zgodnego odczytu może zmienić prawidłowo rozpoznaną cyfrę.

W próbie z dziesięcioma losowymi zestawami wag dwie sieci odmawiały zawsze, a jedna przyjęła 12,72% formularzy. Wszystkie przyjęte w tym doświadczeniu odpowiedzi były błędne, choć spełniały sumę kontrolną. Funkcja `audit` porównuje strukturę eksportów po pominięciu zawartości wag czytnika. Sama zgodność struktury nie mierzy jakości odczytu. Po zmianie sieci sprawdź błędy i odmowy na niezależnych danych.

## Powtórzenie eksportu i pomiaru

Sam eksport potrzebuje wag Lab 02 i zapisanego raportu. Wskaż nową nazwę pliku.

```sh
python examples/roadmap/propose.py build -o moj-numer.onnx
```

Pełny pomiar korzysta wyłącznie z lokalnego archiwum `dist/uci-digits.zip`, z pliku `optdigits.tes`. Skrypt niczego nie pobiera. Jeśli masz archiwum, wykonaj poniższe polecenia. Opcja `--equal` dodaje do raportu pole `equal_budget`. Bez tej opcji otrzymasz pomiar dla celu 0,5% i kontrolę z losowymi wagami. Istniejące pliki są chronione przed nadpisaniem.

```sh
python examples/roadmap/propose.py measure --count 6000 --splits 20 --equal -o moje-wyniki.json
python examples/roadmap/propose.py build --report moje-wyniki.json -o drugi-numer.onnx
```

Źródłem algorytmu, pierwotnego grafu, testów i obu doświadczeń jest prototyp Claude’a przygotowany dla AIM. Integracja dodaje m.in. demonstrację bez danych zewnętrznych, pracę porcjami i wspólną obsługę bardzo małych mas w ONNX oraz NumPy. [Opis treningu Lab 02](laboratorium-2.md) wyjaśnia pochodzenie wag. Dane pochodzą ze zbioru E. Alpaydin i C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49), licencja [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Do próby składamy istniejące obrazy pojedynczych cyfr w syntetyczne formularze.
