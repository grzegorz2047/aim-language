# Kiedy warto dopytać o brakujące dane

Pytajnik po typie oznacza, że użytkownik może pozostawić pole puste.
`u8? in 15..121` dopuszcza minuty od 15 do 120 włącznie.
Górna granica zapisu `..` jest **wyłączna**. To samo ograniczenie obowiązuje
po podaniu konkretnej liczby.

## Posiłki i brakujący czas

Zapisz poniższy program jako `posilki.aim`. Są trzy dania o numerach 0, 1 i 2.
Czas przygotowania wynosi odpowiednio 15, 30 i 45 minut. Osoba gotująca
najwyżej ocenia danie 2. Danie 1 wymaga piekarnika.

```aim-decide
record Meal {
    minutes: u8? in 15..121
    oven: u8? in 0..2
}
decide r: Meal {
    propose i from 0..3
    check (i == 0 && r.minutes >= 15) ||
          (i == 1 && r.minutes >= 30 && r.oven == 1) ||
          (i == 2 && r.minutes >= 45)
    maximize i
    else infeasible
}
```

W aktywnym środowisku [po instalacji](cli.md) wykonaj poniższe polecenia.
Możesz też używać `python aim.py` z katalogu repozytorium.

```sh
aim resolve posilki.aim --values '{"minutes":50}'
aim resolve posilki.aim --values '{"oven":0,"minutes":null}'
aim resolve posilki.aim --values '{"oven":1}'
aim resolve posilki.aim --values '{}' --variants --json
```

- Przy 50 minutach wynik `SURE` wskazuje danie 2 niezależnie od piekarnika.
- Bez piekarnika wynik `SPLIT` wskazuje danie 0 dla 15–44 minut i danie 2
  dla 45–120 minut. W JSON `threshold` wynosi 45.
- Z piekarnikiem są trzy różne zalecenia. Wynik `ASK` zawiera pytanie o czas.
- Gdy brakuje obu pól, próg jednej zmiennej musi działać dla każdej
  dopuszczalnej wartości drugiej. Tu trzeba dopytać o czas. `--variants`
  pozwala obejrzeć wszystkie 212 dopuszczalnych wierszy bez zgadywania.

Zamiast pojedynczego argumentu JSON można zapisać obiekt do pliku UTF-8
i podać `--values @dane.json`. Przy znanej liczbie wpisz liczbę całkowitą,
przy niewiadomej użyj `null` lub pomiń pole. Wartość `0` oznacza zero.
Tablice trzeba podać w całości z zachowaniem wymiarów i kolejności indeksów.
Zła nazwa, powtórzenie pola, tekst zamiast liczby albo brak zwykłego pola
powodują błąd.

## Przerwa przez północ

[Wcześniejsza demonstracja](nocna-zmiana.md) rozpoznawała brak przez umówiony
bajt. W tej wersji wybór 1 oznacza pracę z przerwą, wybór 0 pracę bez niej.
Zapisz poniższy kod jako `noc.aim`. Początek i koniec zmiany oraz początek
przerwy są minutami od północy pierwszego dnia. `end_clock` jest minutą dnia,
`day` numerem dnia zakończenia przerwy (0 albo 1), a `taken` informacją,
czy przerwa się odbyła. Zmiana jest krótsza od doby, a zegar nie zmienia
przesunięcia względem UTC.

```aim-decide
record Shift {
    start: u16le, finish: u16le, pause_start: u16le, end_clock: u16le,
    day: u8? in 0..2, taken: u8? in 0..2
}
decide b: Shift {
    propose x from 0..2
    require b.start < 1440 && b.finish > b.start && b.finish < b.start + 1440 &&
            b.pause_start < 2880 && b.end_clock < 1440 &&
            (b.taken == 0 || (b.start <= b.pause_start &&
             b.pause_start < b.end_clock + 1440 * b.day &&
             b.end_clock + 1440 * b.day <= b.finish))
    check x == b.taken
    minimize (b.finish + 2880 - b.start % 1440 -
              bit(x, 0) * ((b.end_clock + 1440 - b.pause_start % 1440) % 1440)) % 1440
    else infeasible
}
```

```sh
aim resolve noc.aim --values '{"start":1320,"finish":1800,"pause_start":1425,"end_clock":15,"taken":1}'
aim resolve noc.aim --values '{"start":1320,"finish":1800,"pause_start":1425,"end_clock":15}' --variants
```

W pierwszym wywołaniu potwierdzono przerwę. Dzień 0 odpada przez `require`,
bo godzina 00:15 wypada wtedy przed 23:45. Pozostaje `SURE` z wynikiem 450 minut.
W drugim wywołaniu pozostają trzy warianty. Dwa z nich opisują 480 minut
bez przerwy, jeden 450 minut z przerwą. `SPLIT` rozdziela je według `taken`.
Można pokazać oba wyniki od razu.

## Jak odczytać wynik

| `status` raportu | Interpretacja |
|---|---|
| `SURE` | Co najmniej jeden kandydat jest najlepszy w każdym dopuszczalnym wariancie. |
| `INFEASIBLE` | Każdy dopuszczalny wariant ma pusty zbiór rozwiązań. |
| `SPLIT` | Dwa przedziały jednego pola wystarczają. Jeden z nich może oznaczać brak rozwiązania. |
| `ASK` | Potrzeba więcej rozróżnień. `field` i `question` wskazują jedno pytanie. |

`choice` jest najmniejszym wspólnym numerem, a `choices` zawiera cały zbiór
wspólnych zwycięzców. Jeżeli dla jednej wartości wygrywają 0 i 1, a dla drugiej
wyłącznie 1, wynik to `SURE` z wyborem 1. `cost_min` i `cost_max` opisują zakres
optymalnej wartości celu wśród wariantów z rozwiązaniem. Przy maksymalizacji
mogą to być punkty. Brak wyniku liczbowego oznaczamy `null`.

`intervals` ma przy `SPLIT` dwie pozycje z **domkniętymi** końcami `low`, `high`.
Wszystkie zalecenia dotyczą tylko wartości dopuszczonych przez `require`.
Dla kilku możliwych progów program wybiera pierwsze pole w kolejności deklaracji
i najdłuższy pierwszy przedział. Przy `ASK` pierwszeństwo mają pola mogące
zmienić wybór przy ustalonych pozostałych danych. Gdy `require` wiąże pola tak,
że żadne z osobna nie może się zmienić, program uwzględnia też zależności
pośrednie. Wśród równorzędnych pytań wybiera to, które w najgorszym przypadku
pozostawi najmniej uzupełnień (`largest_group`). Remis rozstrzyga kolejność deklaracji.
`accepted` i `excluded` liczą uzupełnienia przyjęte i odrzucone.
`variants` zawiera tylko przyjęte uzupełnienia.

Gdy `require` odrzuci wszystko, program zgłasza sprzeczność danych.
Błąd arytmetyczny dla dopuszczonego wariantu zatrzymuje analizę i wskazuje
uzupełnienie. Nie pomijamy błędu w celu uzyskania wyniku.

## Granice i formaty

Obsługiwane są pojedyncze pola `u8?` i `u16le?` w pełnym `decide` z
`propose ... from 0..K` i `else infeasible`. Lista i `top` pozostają przy
dotychczasowym `else unknown` i wymagają kompletnych pól.
Przed kompilacją mnożymy rozmiary **wszystkich** zadeklarowanych dziedzin
przez liczbę kandydatów. Limit wynosi 65 536 par nawet wtedy, gdy później
uzupełnisz część pól. Dodatkowo obowiązuje limit 32 MiB na szacowane bufory
rozwinięcia rekordu i osobny limit na dużą tabelę `--variants`.
Wykonawcy przetwarzają wiersze partiami zgodnie z `max_batch`.

```sh
aim build noc.aim
aim inspect noc.onnx --json
aim verify noc.aim --bytes 40 5 8 7 145 5 15 0 1 1 --json
aim run noc.safetensors --bytes 40 5 8 7 145 5 15 0 1 1 --json
aim why noc.aim --bytes 40 5 8 7 145 5 15 0 0 1 --json
```

`build` tworzy samodzielny graf ONNX i wagi SafeTensors. `run`, `verify`
i `why` czytają **kompletne** rekordy w bajtach. Pole `u16le` ma młodszy bajt
pierwszy. Niewiadome istnieją na poziomie `resolve`. Żadna wartość bajtu
nie jest zarezerwowana na brak. Przy wejściu `uint8[B,W]` oba modele zwracają
`output` typu `int64[B,3]` (werdykt, wybrany kandydat i wartość celu),
`status` typu `int64[B]` (0 sukces, 1 poza dziedziną lub odrzucone przez
`require`, 3 błąd arytmetyczny) oraz `ties` typu `uint8[B,K]`. Jedynka
w kolumnie k oznacza optymalnego kandydata k. Dotychczasowy `decide`
bez `?` zachowuje dwa porty wyjściowe.

`resolve` buduje pełne rekordy, wysyła partie do modelu, a następnie oblicza
przecięcia zbiorów i progi w Pythonie. Domyślne `--backend both` porównuje
każdy port. Można wybrać `--backend onnx` albo `--backend safetensors`.
Do wielu pytań o ten sam program warto raz utworzyć obiekt `Resolver`.

```python
from pathlib import Path
from aim_lang.records.resolve import Resolver

path = Path("posilki.aim")
engine = Resolver(path.read_text("utf-8-sig"), path.parent)
print(engine.resolve({"minutes": 50})["choice"])
print(engine.resolve({"oven": 0})["threshold"])
```

[Test porównawczy](../tests/test_resolve.py) uruchom poleceniem
`python -m unittest tests.test_resolve`. Obejmuje również osiem dań
i 256 masek, oba typy pól, remisy, wartości graniczne oraz zgodność
z niezależnym wyliczeniem wyników i progów.
