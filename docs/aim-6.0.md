# AIM 6.0 • Rekordy, własne reguły i decyzje

[English](en/aim-6.0.md) · **Polski**

W 6.0 możesz zbudować program podejmujący decyzje dla własnego zadania, zmienić same ograniczenia i ponownie skompilować go bez zmian w Pythonie. Jeden wynikowy ONNX działa offline. Druga postać programu to SafeTensors z wykonawcą AIM. [Plan 6.0](plan-6.0.md) pokazuje pierwotne założenia.

## Pierwsze trzy minuty

Po [instalacji](cli.md) w katalogu projektu zacznij od zlecenia. Sześć cyfr ASCII to numer, `45 1` oznacza 301 minut w dwóch bajtach.

```sh
python aim.py check examples/decisions/order.aim
python aim.py verify examples/decisions/order.aim --bytes 48 48 49 50 51 52 45 1
python aim.py test examples/decisions/order.aim examples/decisions/order.test.csv
```

Otrzymasz `001234  5 h 1 min`. Teraz [spakuj skrzynię](../examples/decisions/crate.aim). W [pliku](../examples/decisions/crate.csv) są dwa zamówienia z identycznym wyposażeniem i różną minimalną liczbą punktów.

```sh
python aim.py build examples/decisions/crate.aim
python aim.py run examples/decisions/crate.onnx --rows examples/decisions/crate.csv --json
python aim.py verify examples/decisions/crate.aim --rows examples/decisions/crate.csv
python aim.py inspect examples/decisions/crate.safetensors --json
```

Pierwszy wynik `OPTIMAL 6 8` wybiera drugą i trzecią rzecz, razem 8 punktów. Druga skrzynia wymaga przynajmniej 9. Wynik `INFEASIBLE` pochodzi z pełnego przeliczenia. Zmień liczbę po pierwszych dwóch przecinkach w kopii CSV i sprawdź, kiedy wynik się zmieni.

## 5.1 • Układ rekordu

```text
record Ticket { number: [u8; 6], minutes: u16le }
frame t: Ticket output 40 {
    for i in 0..6 { emit t.number[i] }
    print "  "
    print t.minutes / 60
    print " h "
    print t.minutes % 60
    print " min\n"
}
```

Zapisz ten przykład w pliku `czas.aim`. Pole `number` zajmuje bajty 0–5, `minutes` bajty 6–7. Pola leżą jedno za drugim, bez wyrównania. `u16le` ma zakres 0…65535 i młodszy bajt jako pierwszy. `emit` zwraca bajt 0…255, `print` zapisuje tekst UTF-8 lub dziesiętny zapis liczby. Odpowiedź może mieć do 256 bajtów. Aby zobaczyć również niewidoczne bajty, użyj `python aim.py verify examples/decisions/order.aim --bytes 0 0 0 0 0 0 45 1 --json`. W `inspect` odczytasz przesunięcia, szerokości i maksymalną wielkość partii.

Rekord ma 1…4096 bajtów. Tablice mają do czterech wymiarów i stałe rozmiary. `cells: [[u8; 64]; 6]` zajmuje 384 bajty. `f.cells[2]` to 64 piksele trzeciego pola, `f.cells[2][63]` to ostatni piksel. `f.cells[2][0:8]` wybiera pierwszy rząd. Wyrażenie tablicowe bez pełnego indeksu spłaszcza bajty w kolejności wierszy. Pola `u16le` odczytujemy po pełnym indeksowaniu.

## 5.2 • Funkcje i ograniczone pętle

W [programie zlecenia](../examples/decisions/order.aim) obliczenie godzin przenieśliśmy do `immutable fn hours(minutes: u16) -> u16`. Funkcje zawierają lokalne deklaracje `let` oraz jeden końcowy `return`. Używają jawnych argumentów. Tablica przekazywana jako argument funkcji musi być wektorem do 256 bajtów.

- `for i in 0..6` rozwija sześć kopii ciała z indeksami od 0 do 5. W `sum(i in 0..8, items[i] * bit(mask, i))` dodawane są wartości wybranych pozycji. `bit(n, i)` odczytuje bit i od najmłodszego, indeks 0…30. Własnej funkcji lub modelowi nadaj inną nazwę, bo wyrażenie `bit(…)` zgłosi wtedy błąd.
- Przedział ma od 1 do 256 kroków. Rekurencja jest zabroniona. Rozwinięcie ma budżet 65 536 tokenów, 16 poziomów wywołań i 4096 operacji. Po przekroczeniu budżetu podziel zadanie.
- `*`, `/` i `%` w rekordach obsługują nieujemne liczby spoza zakresu bajtu. Dzielenie zaokrągla w dół. Kompilator sprawdza, czy przedziały wyników mieszczą się między −2147483647 a 2147483647. Wykonane dzielenie przez zero zwraca status 3 i zeruje odpowiedź tego wiersza. Pominięta gałąź nie powoduje błędu. W zwykłym trybie tekstowym `aim verify` wstrzymuje wynik całej partii po błędzie jednego wiersza. Dodaj `--rows-json`, żeby odczytać status każdego wiersza i odpowiedzi z poprawnych wierszy.

## 5.3–5.5 • Propozycje i niezmienne reguły

```text
record Offers { price: [u8; 3] cap: u8 }
immutable fn fits(price: u8, cap: u8) -> bool {
    return price <= cap
}
decide r: Offers {
    propose amount from 0..256
    check fits(amount, r.cap) && count(r.price, amount) > 0
    maximize amount
    else infeasible
}
```

Zapisz jako `oferty.aim` i uruchom `python aim.py verify oferty.aim --bytes 20 85 43 50`. Otrzymasz `OPTIMAL 43 43`. Celem jest największa z trzech cen mieszcząca się w limicie. Własne zadanie zdefiniujesz przez zmianę pól, warunku i celu. Dostępne są trzy źródła propozycji.

| Zapis po `propose m from` | Znaczenie |
|---|---|
| `0..256` | Cała zadeklarowana dziedzina 0…255. Koniec od 1 do 256. |
| `r.picks limit 2` | Pierwsze dwie wartości z osobnej tablicy `picks: [u8; 2]`. Limit 1…8. Powtórzenie nie daje dowodu kompletności. |
| `top(net(r.data), 3)` | Trzy klasy o największych surowych ocenach modelu zadeklarowanego po rekordzie przez `model net from "net.safetensors"`. Pole bajtowe ma długość wejścia sieci. Remis wygrywa mniejszy indeks klasy. |

### Wybór oferty po indeksie

Od AIM 25.0 kandydat z `propose i from 0..K` może wskazywać element jednowymiarowej tablicy rekordu. Każda indeksowana tablica musi mieć co najmniej K elementów. W [przykładzie dostawy](../examples/decisions/delivery-index.aim) sprawdzamy trzy możliwości i wybieramy najtańszą z tych, które dotrą na czas.

```text
record Delivery { price: [u8; 3] days: [u8; 3] deadline: u8 }
decide d: Delivery {
    propose i from 0..3
    check d.days[i] <= d.deadline
    maximize 255 - d.price[i]
    else infeasible
}
```

Dla cen 40, 20, 30 i terminów 1, 4, 2 dni przy limicie dwóch dni odpada oferta za 20. Wynik `OPTIMAL 2 225` oznacza indeks 2 i 255 − 30 punktów. Przy remisie wygrywa najmniejszy indeks. Przy zmianie programu z maski na indeks dostosuj też odbiorcę wyniku. Trzecia oferta ma indeks 2 i maskę 4.

Jeśli odbiorca potrzebuje ceny, użyj `minimize d.price[i]`. Wtedy ten sam wybór daje `OPTIMAL 2 30`. Zmienna `i` jest dostępna w `check` i w celu, od 0 do K − 1. K może wynosić od 1 do 256. Gdy tablica jest dłuższa, w wyborze biorą udział tylko pierwsze K elementów. W `require` sprawdzamy całe wejście przed wyborem kandydata.

Bezpośredni zapis wymaga samej zmiennej `i` w nawiasach. Limit na liczbę propozycji z listy albo z `top` nie ogranicza wartości ich identyfikatorów. W takich przypadkach sprawdź zakres w `check`, a element wybierz np. przez `sum(j in 0..3, if i == j { d.price[j] } else { 0 })`. Kompilator szacuje zakres całej sumy, więc przy nagradzaniu niskiej ceny przenieś odejmowanie do wybranej gałęzi. Dla maski wybierającej dokładnie jedną ofertę działa też `sum(j in 0..3, (255 - d.price[j]) * bit(m, j))`.

### Warunki i wynik decyzji

**Starsze pliki ONNX z dużym kosztem.** W ONNX Runtime 1.24.4 na CPU `ReduceMax` może wskazać niewłaściwego zwycięzcę, gdy przetwarzasz wiele rekordów naraz. Od AIM 24.0.1 kompilator zapisuje bezpieczny graf, jeśli górna granica kosztu przekracza 8 388 607 albo koszt składa się z osobnych bajtów. Porównuje wtedy klucze w typie `DOUBLE`, w którym wszystkie ich wartości są dokładne. Wynik pozostaje całkowity. Pliki ONNX z wcześniejszych wersji zbuduj ponownie albo uruchamiaj w sprawdzonym środowisku, np. ONNX Runtime 1.32.0 na CPU. Plików SafeTensors nie trzeba zmieniać.

Przy pustej partii danych AIM zwraca puste wyniki dla `decide` z `top` oraz `recognize` po sprawdzeniu typu i wymiarów wejścia. W zewnętrznej aplikacji uruchamiającej ONNX bezpośrednio pomiń wywołanie dla zera rekordów. W pakiecie `onnxruntime-directml` 1.24.4 wykonanie `TopK` na CPU dla takiego wejścia może zakończyć proces.

`require` po `propose` to opcjonalny warunek poprawności wejścia. Fałsz sygnalizuje status 1. `check` sprawdza każdą propozycję. `maximize` albo `minimize` oblicza całkowity, nieujemny cel na podstawie faktów z wejścia i identyfikatora propozycji. W remisie wybieramy najmniejszy identyfikator. Klasyfikator nie może podać kosztu ani limitu, wywołać się w regule lub przekazać wyniku przez argument funkcji niezmiennej. Pole z listą sugestii jest niedostępne dla reguły. W zwykłym programie `frame` gwarancja jest węższa. Model nie może podać argumentu funkcji `immutable`, ale warunek zależny od modelu może wybrać, którą regułę wywołać, albo ją pominąć. Jeśli decyzja musi zawsze przejść kontrolę, użyj `decide`. Dane podstawowe, np. masa, muszą pochodzić z wiarygodnego źródła w aplikacji.

Drugi rodzaj zadania, [odczyt numerów](odczyt.md), używa `recognize`. Tam wiele pól ma własne rankingi i sprawdzamy łączny wynik. Zmiana odczytu trafia do osobnego pola sugestii. Nawet zgodny numer może być pomyłką.

## 5.6 • Kiedy wynik jest optymalny

[Pełna skrzynia](../examples/decisions/crate.aim) otrzymuje 28 bajtów. Pierwsze dwa to limity w kilogramach i litrach. Kolejne dwa to minimalna suma punktów w `u16le`. Dalej podaj po osiem mas, objętości i punktów. Masa 0 oznacza pustą pozycję. Nie da się jej wybrać. Program odrzuca maskę, gdy dla którejś zaznaczonej pozycji `1 / (masa + 1)` wynosi 1. W pozostałych przypadkach wynik tego dzielenia jest zerem.

[Krótka lista propozycji](../examples/decisions/short.aim) dodaje na początku dwa bajty z maskami. Każdy bit wskazuje jedną rzecz. W tej wersji decyzja może być jedynie dopuszczalna lub nierozstrzygnięta.

```sh
python aim.py run examples/decisions/short.safetensors --rows examples/decisions/short.csv
python aim.py test examples/decisions/crate.aim examples/decisions/crate.test.csv
```

| Wynik | Co można z nim zrobić |
|---|---|
| `FEASIBLE 1 7` | Zrealizować wariant za 7 punktów albo poszukać lepszego. |
| `UNKNOWN` | Żadna propozycja nie przeszła. Uruchomić pełny przegląd. |
| `FEASIBLE 6 8` | Wariant za 8 punktów jest dopuszczalny. Samo podanie go na liście nie dowodzi optimum. |

Wymagane zakończenie krótkiej listy to `else unknown`. Pełny zakres wymaga `else infeasible` i uprawnia do `OPTIMAL` albo `INFEASIBLE` **wyłącznie w zadeklarowanej dziedzinie**. To autor odpowiada za objęcie zakresem wszystkich potrzebnych rozwiązań.

## 5.7 • Porty programu

Dane wejściowe w obu formatach to `input` typu `uint8[B,W]`, B wierszy o szerokości W. `record` z `frame` zwraca `output` typu `uint8[B,N]` i dwa wektory `length` oraz `status` typu int64. Odczytuj tylko pierwsze `length` bajtów każdego wiersza. `decide` ma `output` typu `int64[B,3]` oraz `status` typu `int64[B]`. Trójka oznacza werdykt (0 UNKNOWN, 1 FEASIBLE, 2 OPTIMAL, 3 INFEASIBLE), wybór oraz cel. Ostatnie dwa pola mają znaczenie tylko dla werdyktów 1 i 2. Status różny od zera wyłącza cały wynik danego wiersza.

```python
from aim_lang.records.extensions import Artifact
import numpy as np

program = Artifact.open("examples/decisions/crate.safetensors")
rows = np.loadtxt("examples/decisions/crate.csv", delimiter=",", dtype=np.uint8)
output, status = program.run(rows)
print(output.tolist(), status.tolist())
```

Zastąp rozszerzenie przez `.onnx` i porównaj. Bez AIM możesz uruchomić ONNX bezpośrednio w ONNX Runtime. Dane dziel zgodnie z `program.limit`. W CLI `--rows` oznacza CSV bez nagłówka. `--json` zwraca jeden obiekt na wiersz, z `row` od zera i numerem linii CSV `line` od 1. `verify` porównuje także pola diagnostyczne. Gdy `--stdin --json` kończy się niepełnym rekordem, otrzymasz wszystkie ukończone wiersze, obiekt `{"ok": false, …}` z numerem brakującego rekordu i kod 1. Z `--rows-json` ten błąd trafia na stderr. Puste wejście daje zero wierszy i kod 0.

## 5.8–6.0 • Wdrożenie i ograniczenia

1. Przy wymianie czytnika stosuj [audyt i walidację](odczyt.md). Oceniaj osobno błędne odczyty, odmowy i podpowiedzi. Nie uruchamiaj automatycznych działań na podstawie statusu `CORRECTED`.
2. [Porównanie skrzyni z C](pomiar-skrzyni.md) potwierdziło zgodność wyników dla 1024 przypadków. Dla tej wielkości zadania zoptymalizowane C jest szybsze. Wybierz krótszą listę tylko wtedy, gdy możesz zaakceptować brak dowodu.
3. [Testy zgodności i przenoszenie](../conformance/6.0.md) pokazują, co skopiować na inną maszynę. Programy z AIM 5.0 zachowują wcześniejsze reguły. Żeby włączyć szerszą arytmetykę i większe wejście w swojej ramce, zadeklaruj `record` i zastąp indeksy nazwanymi polami. Wczytywanie starszych ramkowych modeli pozostaje dostępne.
