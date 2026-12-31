# Odczyt numerów z kontrolą w AIM 6.0

Masz sześć obrazów cyfr i numer zlecenia kończący się cyfrą kontrolną. [Program podstawowy](../examples/recognition/number.aim) sprawdza numer z najlepszych klas. [Wariant do przeglądu](../examples/recognition/review.aim) rozpatruje do ośmiu propozycji i oddziela sugestię zmiany od odczytu.

**Zostaw człowiekowi decyzję o przyjęciu zlecenia.** `MATCH` oznacza zgodność najlepszego odczytu z regułą i progiem. Zdjęcie może zawierać pomyłkę w druku albo w ogóle nie zawierać cyfr. W [pomiarze](odczyt-pomiar.md) nawet program podstawowy zwrócił `MATCH` dla 193 z 2048 formularzy z losowego szumu. Osiem propozycji nie spełniło kryterium przewagi nad jedną. Domyślna liczba propozycji wynosi 1.

## Pierwsze uruchomienie

Po [instalacji](cli.md) w katalogu repozytorium i aktywnym środowisku Pythona wykonaj następujące polecenia. Do demonstracji wystarczą pliki z repozytorium.

```sh
python aim.py reader demo examples/recognition/number.onnx
python aim.py reader demo examples/recognition/review.safetensors
python aim.py run examples/recognition/review.onnx --rows examples/recognition/one.csv --json
python aim.py test examples/recognition/review.aim examples/recognition/review.test.csv
```

W drugiej próbie zobaczysz wiersz, decyzję, najlepsze klasy, tekst, sugestię i ocenę. Znak `-` oznacza puste pole.

```text
0 MATCH 202622 202622 - 999827
1 CORRECTED 292622 - 202622 998503
2 NO_MATCH 202620 - - 0
3 LOW_SCORE 200006 - - 862901
4 BAD_INPUT - - - 0
```

W wierszu 1 zmieniliśmy jeden piksel w zerze. Sieć wybrała dziewiątkę. Program podstawowy zgłasza `NO_MATCH`. Wariant z ośmioma propozycjami zwraca pusty tekst i osobną sugestię `202622`. Pokaż operatorowi oba numery oraz obraz. Do obiektu JSON z pełnym rankingiem służy `reader demo … --json`.

| Kod | Decyzja | Znaczenie |
|---:|---|---|
| 0 | `MATCH` | Najlepsze klasy spełniają regułę i warunki oceny. Tylko tu tekst jest niepusty. |
| 1 | `CORRECTED` | Inny kandydat spełnia warunki. Sugestia wymaga sprawdzenia. |
| 2 | `NO_MATCH` | W sprawdzonej puli żaden numer nie przeszedł kontroli. |
| 3 | `LOW_SCORE` | Za mała masa numeru lub ocena poniżej progu. |
| 4 | `BAD_INPUT` | Pole całkiem puste albo bajt obrazu powyżej 16. |
| 5 | `AMBIGUOUS` | Przy zgodnym kandydacie jest remis najlepszych klas pola lub dwóch najlepszych zgodnych numerów. |
| 6 | `NUMERIC_ERROR` | Wartość po skalowaniu poza zakresem. Sprawdź model. |

W `run` użyj `--json`, aby obejrzeć wszystkie wiersze z rozróżnieniem decyzji. Przy niezerowym statusie któregokolwiek wiersza polecenie kończy się kodem 1. Bez JSON wstrzymuje tekst. `reader demo` i `reader report` mogą zakończyć się kodem 0 również przy odmowach, ponieważ służą do oglądania wyników. `aim test` przyjmuje oczekiwane kody `!1`…`!6` w [plikach przypadków](../examples/recognition/review.test.csv).

## 5.3 • Własny czytnik i ranking

Skopiuj [review.aim](../examples/recognition/review.aim) pod nową nazwą w tym samym katalogu. Ścieżka do modelu jest względna wobec źródła.

```text
recognize review {
    fields 6
    model reader from "../lab2/fields.batch4.onnx"
    top(reader, 8) scale 256
    propose limit 8
    table twice = [0,2,4,6,8,1,3,5,7,9]
    check sum(twice, identity, twice, identity, twice, identity) % 10 == 0
    threshold 940000
}
```

`fields` wybiera od 1 do 8 pól po 64 bajty. Każde pole to odrębny obraz 8 × 8 w kolejności wierszy, gdzie 0 oznacza tło i 16 pełny ślad. Przygotuj wycięte pola. Wyszukiwanie cyfr w całym skanie pozostaje po stronie aplikacji. Zapisuj zera wiodące.

`model` importuje klasyfikator SafeTensors albo ONNX zgodny z AIM. Wymaga 64 wejść, od 1 do 8 warstw liniowych i 10 wyjść odpowiadających cyfrom 0…9. Pomiędzy warstwami działa ReLU. Dla modelu z opisem nazw obowiązuje kolejność `r0c0`…`r7c7` i klas `0`…`9`. Dla wag bez opisu potwierdź kolejność samodzielnie. Trening własnego klasyfikatora opisano w [Lab 02](laboratorium-2.md). Blok `recognize` wczytuje gotowe wagi.

Wybierz `top(reader, k)` dla 1…10 klas na pole. Przy `scale 256` ocena 1,5 daje 384. Zakres skali to 1…1024. Sieć mnoży i dodaje w float64, zaokrąglając wynik warstwy do float32. Surowe oceny mnożymy przez skalę, połówki zaokrąglamy do parzystej. Moduł wyniku przed zaokrągleniem nie może przekraczać 2²⁸. Równe oceny porządkujemy według indeksu cyfry. Ranking i dalsze decyzje są deterministyczne dla tych samych ocen całkowitych. Na granicy zaokrąglenia różne implementacje działań zmiennoprzecinkowych mogą dać inne oceny. Sprawdź obie reprezentacje na docelowych danych.

## 5.5 • Własna reguła i sugestia

W przykładzie reguła Luhna podwaja cyfry na pozycjach 0, 2 i 4. Gdy wynik jest większy od 9, odejmuje 9. Tabela `twice` zawiera gotowe wyniki dla kolejnych cyfr. Wbudowana `identity` pozostawia cyfrę bez zmian. `check` sumuje po jednej wartości z każdej tabeli i sprawdza resztę z dzielenia. Dopuszczalne wartości tabeli to 0…65 535, moduł 2…65 535, reszta od zera do modułu pomniejszonego o jeden. Kompilator odrzuca regułę, której nie spełnia żaden numer. W `check` można odwołać się wyłącznie do tabel. Sieć nie może zmienić modułu, wybrać reguły ani przekazać jej dodatkowego argumentu.

Dla numeru dwucyfrowego, w którym trzykrotność pierwszej cyfry i druga cyfra mają dać resztę 4 po dzieleniu przez 7, użyj `fields 2` i zamień wiersze `table` oraz `check` na poniższe.

```text
table triple = [0,3,6,9,12,15,18,21,24,27]
check sum(triple, identity) % 7 == 4
```

Usuń `propose limit 8`, aby sprawdzać wyłącznie najlepsze klasy. Jawny limit K wynosi od 1 do 8 i nie może przekraczać liczby kombinacji. Kandydatów porządkuje suma strat względem najlepszych ocen. Przy remisie rozstrzyga niższa suma rang, następnie kolejność leksykograficzna rang od lewej. Dla sześciu pól i K = 8 wystarcza 138 układów. Jeśli iloczyn wartości „ranga od zera + 1” przekracza K, przed danym układem musi wystąpić co najmniej K innych. Dla pełnego wyboru K najlepszych ze wszystkich klas użyj `top` przynajmniej K. Obniżając `top`, świadomie ograniczasz pulę.

Program sprawdza regułę dla całej wybranej puli, ale próg stosuje wyłącznie do pierwszego zgodnego numeru. Po odmowie nie szuka dalej. Dziewiąty numer może spełniać regułę i pozostać niezauważony.

### Jak czytać ocenę

`threshold` to liczba całkowita od 0 do 1 000 000. **Ocena nie jest skalibrowanym prawdopodobieństwem poprawności.** Zmiana liczby propozycji zmienia również ocenę tego samego numeru. Progu nie należy dobierać na danych odbiorowych.

Dla każdego pola obliczamy przybliżony softmax ze wszystkich dziesięciu klas, nawet gdy pokazujemy tylko trzy. Współczynniki wykładnicze i udziały są przechowywane jako liczby całkowite w miliardowych. Masa numeru to iloczyn udziałów jego cyfr, zaokrąglany po każdym kroku. Masa mniejsza niż 100 miliardowych powoduje odmowę także przy `threshold 0`.

Mianownik oceny sumuje masy zgodnych propozycji i szacowaną masę zgodnych numerów poza pulą. Dla tej drugiej części mnożymy pozostałą nieujemną masę przez odsetek wszystkich możliwych numerów spełniających regułę. Kompilator wylicza odsetek z tabel, zliczając kolejne reszty. Dla Luhna to 1/10. Rzeczywiste błędy sieci mogą mieć inny rozkład. Ocena jest ilorazem masy pierwszego zgodnego numeru i tak uzyskanego mianownika, wyrażonym w milionowych z zaokrągleniem w dół.

## 5.7 • Kompilacja i uruchomienie poza AIM

```sh
python aim.py check examples/recognition/review.aim
python aim.py build examples/recognition/review.aim
python aim.py inspect examples/recognition/review.onnx --json
python aim.py reader audit examples/recognition/review.onnx examples/recognition/review.safetensors
```

`build` zapisuje dwa modele obok pliku źródłowego. Zachowaj poprzednią kompilację osobno, jeżeli będzie potrzebna. Do użycia ONNX wystarczy skopiować sam plik. Graf ma standardowe operacje zestawu 17 i IR 8. Poniższy przykład działa w katalogu repozytorium z [jednym formularzem](../examples/recognition/one.csv).

```python
import numpy as np
import onnxruntime as ort

rows = np.loadtxt("examples/recognition/one.csv", dtype=np.uint8, delimiter=",", ndmin=2)
session = ort.InferenceSession("examples/recognition/review.onnx",
                               providers=["CPUExecutionProvider"])
values = session.run(None, {"input": rows})
for text, n, status, original, suggestion in zip(*values[:5]):
    if status == 0:
        print("Do sprawdzenia", text[:n].tobytes().decode("ascii"))
    elif status == 1:
        print("Porównaj z obrazem", bytes(original), bytes(suggestion))
    else:
        print("Odmowa", int(status))
```

Dla wersji SafeTensors użyj zamiast sesji poniższych dwóch wierszy. Wykonanie korzysta z otwartych wag i operatorów NumPy.

```python
from aim_lang.recognition.program import Reader
values = Reader.open("examples/recognition/review.safetensors").run(rows)
```

Wymiar B to liczba formularzy. Wykonawca AIM dopuszcza 0…1024 wierszy naraz. W bezpośrednim ONNX pilnuj rozmiaru partii przed wywołaniem, bo model ma dynamiczny wymiar B. F oznacza liczbę pól, k liczbę klas z `top`.

| Port | Typ i kształt | Zawartość |
|---|---|---|
| `input` | uint8[B,64·F] | Połączone obrazy od lewej do prawej |
| `output` | uint8[B,F] | Cyfry ASCII tylko dla `MATCH`. Poza tym zera. |
| `length` | int64[B] | F przy `MATCH`, w innych przypadkach 0 |
| `status` | int64[B] | Decyzja dla każdego wiersza |
| `original` | uint8[B,F] | Najwyższe klasy ASCII przed kontrolą |
| `suggestion` | uint8[B,F] | Propozycja ASCII tylko dla `CORRECTED` |
| `confidence` | int64[B] | Ocena pierwszego zgodnego numeru w milionowych |
| `checked`, `valid` | int64[B] | Liczba propozycji sprawdzonych i zgodnych |
| `margin` | int64[B] | Różnica kosztów dwóch najlepszych zgodnych na skali programu, −1 przy mniej niż dwóch |
| `top_ids` | uint8[B,F,k] | Indeksy klas od 0 do 9 |
| `top_scores` | int64[B,F,k] | Surowe oceny klas po skalowaniu i zaokrągleniu |

Przy błędach wejściowych i liczbowych wszystkie dane diagnostyczne są wyzerowane z wyjątkiem `margin = -1`. Zera w buforze oznaczają bajt 0, a cyfra `0` w numerze ma kod 48. W trybie JSON `run` używa pól `status` i `decision` dla kodu i nazwy. `reader demo --json` przekazuje je jako `code` i `status`.

## 5.8 • Walidacja i wymiana sieci

Przygotuj [CSV z etykietami](../examples/recognition/demo.csv) z nagłówkiem `group,label,pixels`. Umieść identyfikator autora albo grupy wzorców, oczekiwane cyfry z zerami wiodącymi i wszystkie bajty obrazów oddzielone spacjami. Znak `-` w kolumnie `label` oznacza oczekiwaną odmowę, np. dla formularza z nieprawidłową sumą. Każdy `MATCH` dla tej etykiety liczy się jako błąd, każda sugestia jako mylna. Nie duplikuj całych formularzy. Do `run --rows` stosuj inny układ, bez nagłówka i bez etykiet, po jednej kolumnie na bajt jak w `one.csv`.

```sh
python aim.py reader report examples/recognition/review.onnx --data examples/recognition/demo.csv --json
```

Wszystkie obrazy demonstracji pochodzą z jednego rysunku roku. Nadają się do sprawdzenia odczytu. Do dopuszczenia zmienionych wag przygotuj więcej niezależnych grup. Zachowaj oryginalny model. Dla własnego czytnika z takim samym układem warstw i własnych plików treningowych oraz walidacyjnych użyj poleceń poniżej.

```sh
python aim.py reader update examples/recognition/number.onnx kandydat.safetensors --training trening.csv --validate walidacja.csv -o nowy.onnx --json
python aim.py reader audit examples/recognition/number.onnx nowy.onnx --require-change --json
```

Oba pliki CSV w tym poleceniu używają formatu formularzy z nagłówkiem `group,label,pixels`. `--training` służy wyłącznie do porównania grup i obrazów pól z walidacją. Wspólny identyfikator grupy lub identyczny niepusty obraz między zbiorami powoduje odmowę. Pominięcie `--training` wywołuje ostrzeżenie o niezweryfikowanej rozłączności. Sam program nie ustali, czy zdjęcia pochodzą od tej samej osoby. Przypisz identyfikatory według pochodzenia danych.

Wymiana wymaga domyślnie co najmniej ośmiu grup walidacji (`--min-groups`, minimum 2). Musi wzrosnąć liczba poprawnych dopasowań bez utraty wcześniejszych i bez nowych błędnych dopasowań ani mylnych sugestii. Przy odrzuceniu sprawdź listy `regressions`, `new_errors` i `new_wrong_suggestions`. Numery wierszy danych zaczynają się od zera. Komenda sprawdza oba formaty po zmianie i zapisuje nowy plik tego samego typu. Odmawia nadpisania istniejącego pliku. Powrót polega na ponownym otwarciu poprzedniego programu.

Audyt sprawdza strukturę, tabele, skalę, próg i pozostałe stałe. Dopuszcza zmianę wartości parametrów warstw `model.reader.layers.*` przy tym samym układzie. Nazwa `reader` w prefiksie tensorów jest stała także przy innej nazwie modelu w źródle. Przy ONNX porównanie wymaga zgodności z grafem wygenerowanym przez kompilator. Zachowaj pierwotny eksport przed użyciem zewnętrznych optymalizatorów. Sam audyt nie potwierdza jakości rozpoznawania.

## 5.9 i 6.0 • Ocena i przeniesienie

[Raport](odczyt-pomiar.md) podaje wyniki dla poprawnych druków, błędnej cyfry, przesuniętych obrazów i szumu. Testy po instalacji możesz uruchomić bez archiwum UCI. Obejmują [ranking, propozycje i eksport](../tests/test_recognition.py), [wymianę](../tests/test_recognition_report.py) i [odtwarzanie demonstracji](../tests/test_recognition_study.py).

```sh
python -m unittest tests.test_recognition tests.test_recognition_report tests.test_recognition_study -v
```

Przy migracji z [prototypu Claude’a](proba-numeru.md) skompiluj nową deklarację. Prototyp ma inne porty i oceny float64. Nowe programy mają metadane `aim.kind = recognize`, `aim.format = 6` i `aim.recognize` z opisem reguły. Odczytuj zawsze `status` i `length`. Nigdy nie zastępuj pustej odpowiedzi zawartością `suggestion` bez decyzji operatora.
