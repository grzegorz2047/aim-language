# Jedna paczka czy 500 gramów?

W [zgłoszeniu Grocy](https://github.com/grocy/grocy/issues/2865) pojawia się rozróżnienie między jednostką zakupową a magazynową. W [ćwiczeniu](../demos/grocy/) mamy fikcyjną dostawę i lokalny dziennik. Człowiek zna przelicznik dla tego produktu. Jeśli go zabraknie, aplikacja zapyta. Nie ma połączenia z Grocy.

## Zacznij od jednego rekordu

Program [dostawa.aim](../demos/grocy/dostawa.aim) czyta ilość w gramach.

```aim-record
record Delivery { quantity: u24le }
action receive(quantity: 1..=16777215) changes
frame delivery: Delivery output 1 {
    if delivery.quantity == 0 { ask quantity }
    else { propose receive(delivery.quantity) }
}
```

Plik [units.json](../demos/grocy/units.json) przypisuje jednostkę do nazwy pola. Użyj takiego przelicznika tylko dla produktów, dla których jest prawdziwy.

```json
{"quantity":{"base":"g","conversions":{"pack":500,"kg":1000}}}
```

W katalogu repozytorium utwórz pliki poleceniami poniżej. Jeśli korzystasz z kodu źródłowego, zastąp `aim` przez `python aim.py`. Pliki docelowe muszą być nowe.

```sh
aim schema demos/grocy/dostawa.aim --units demos/grocy/units.json -o dostawa.schema.json
aim schema demos/grocy/dostawa.aim --units demos/grocy/units.json --format gbnf -o dostawa.gbnf
aim schema demos/grocy/dostawa.aim --units demos/grocy/units.json --format form -o dostawa.html
```

Otwórz `dostawa.html` bez sieci. Wpisz `1`, wybierz `pack` i kliknij **Przelicz na bajty**. Otrzymasz `244 1 0` i kopię JSON. Formularz koduje dane. Propozycję oblicza osobno model. Sprawdź równoważne wejścia w terminalu.

```sh
aim schema demos/grocy/dostawa.aim --units demos/grocy/units.json --values "@demos/grocy/pack.json"
aim schema demos/grocy/dostawa.aim --units demos/grocy/units.json --csv demos/grocy/dostawa.csv
aim schema demos/grocy/dostawa.aim --units demos/grocy/units.json --values "@demos/grocy/unknown.json"
```

Pierwsze wywołanie zwraca `bytes` równe `[244,1,0]`. Drugie zwraca dwie identyczne pozycje w `rows`. Oto oba opisy dostawy.

```csv
quantity,quantity_unit
1,pack
500,g
```

Trzecie wywołanie zwraca `ASK`. W danych widnieje `carton`. Sprawdź liczbę gramów na opakowaniu i podaj ilość w znanej jednostce lub świadomie dodaj przelicznik. Sprawdź też odmowę po przekroczeniu zakresu. W formularzu wpisz `33555` paczek. Dla tej ilości potrzeba 16 777 500 g, więc pole `u24le` już nie wystarczy.

## Dane według nazw pól

Od 17.3 można wykonać zbudowany model bezpośrednio poleceniem `aim run --values`. Używa ono tego samego kodera co `aim schema --values`. Pierwsze polecenie odtwarza układ pól z wag i wylicza wynik. Drugie korzysta ze źródła i pokazuje zakodowane bajty wejściowe.

```sh
aim build demos/grocy/dostawa.aim
aim run demos/grocy/dostawa.onnx --units demos/grocy/units.json --values "@demos/grocy/pack.json" --json
```

Porównaj z poleceniem `aim schema` powyżej. Model dostaje `244 1 0` i zwraca jeden bajt `1`. Gdy brakuje danych, `aim schema --values` zwraca obiekt `ASK` z kodem procesu 0. [Polecenie run](cli.md#jeden-rekord-z-nazwami-pól) zgłasza `ASK` z kodem 3. W obu przypadkach uzupełnij pole wskazane w `field`.

## Propozycja i jednorazowa zgoda

```sh
aim action demos/grocy/dostawa.aim --units demos/grocy/units.json --values "@demos/grocy/pack.json" --state dostawy.db --json
```

Sprawdź `status` równy `PROPOSE`, czynność `receive`, parametr `quantity` równy 500 i jednostkę `g`. Pole `id` oznacza tę jedną próbę. Dopiero jeśli chcesz zapisać ten wpis w lokalnym dzienniku, zastąp `ID_PROBY` wydanym identyfikatorem i wykonaj drugie polecenie.

```sh
aim action demos/grocy/dostawa.aim --units demos/grocy/units.json --values "@demos/grocy/pack.json" --state dostawy.db --confirm ID_PROBY --json
```

- `RECORDED` i `replayed: false` oznaczają pierwszy zapis. Po przerwaniu odpowiedzi ponów komendę z tym samym identyfikatorem. Przy istniejącym wpisie zobaczysz `replayed: true` bez drugiego zapisu.
- Sprawdź unieważnienie na nowej próbie. Wydaj propozycję, a przy zgodzie podaj `unknown.json` zamiast `pack.json`. Zmienione dane powodują odmowę. Powrót do poprzednich wartości wymaga nowej propozycji. Dotyczy to również zamiany jednej paczki na 500 g, mimo identycznych bajtów.
- Używaj osobnego pliku SQLite dla jednego projektu i operatora. Każde nowe wywołanie bez `--confirm` zastępuje poprzednią oczekującą próbę, również gdy nowe dane wywołają pytanie. Do zgody potrzebne są ten sam dziennik, odpowiednie `id`, dane, opis pól, przeliczniki, źródło i modele. Nie łącz ani nie modyfikuj tych plików ręcznie. Kopia dziennika to osobna historia.
- Dziennik przechowuje identyfikatory, skróty, stany oraz zatwierdzone parametry z jednostkami. Sam wpis jest jedynym skutkiem. Formularz i wagi nie aktualizują magazynu. Mechanizm nie potwierdza tożsamości operatora i nie zapewnia jednorazowego działania w zewnętrznym systemie.

## Co sprawdzają wagi i co sprawdza aplikacja

**Od AIM 16.0.** [Program proponujący odczyt](../demos/spacer/zapytaj.aim) może użyć `reads` zamiast `changes`. Taki rekord obsługuje [aim tool](../demos/spacer/README.md). Polecenie `aim action` odrzuci go przed utworzeniem dziennika. Poniższe zasady dotyczą wpisów lokalnych w 15.0.

`action` występuje po deklaracji rekordu, przed ewentualnymi modelami i funkcjami. Wymaga `changes` i `frame … output 1`. Dopuszczalna jest jedna czynność z 1–32 różnymi polami skalarnymi rekordu, z obustronnie domkniętymi granicami `min..=max`. W `propose` podaj te same pola we wskazanej kolejności. Zamiana parametrów lub próba podstawienia stałej jest błędem kompilacji. `ask` wymaga nazwy jednego z parametrów. `print` i `emit` są w takiej ramce niedostępne.

Model sprawdza zakresy także przy bezpośrednim `propose`. Kod `1` oznacza propozycję, `2` pytanie o pierwszy parametr, `3` o drugi itd. Przy kilku błędach pierwszeństwo ma pierwszy parametr poza zakresem. Brak wyniku lub błąd ramki kończy się `REFUSE`. Aplikacja porównuje porty ONNX i SafeTensors, ponownie sprawdza zakresy, odczytuje dokładne argumenty z rekordu, a zgodę i wpis wiąże w jednej transakcji.

`aim schema` obsługuje niższy poziom, czyli wartości możliwe do zakodowania w rekordzie. Zero mieści się w `u24le`, ale `receive` wymaga co najmniej jednego grama. Dlatego zero przechodzi przez formularz, a następnie wywołuje `ASK` w modelu.

## Miary zapisane w modelu

W AIM 18.0 można zadeklarować przelicznik w programie. Zapisz przykład jako `towar.aim`. Pole `masa` przechowuje od 1 do 10 000 gramów, a `sztuki` od 1 do 10 000 sztuk.

```text
record Towar {
    masa: u16le scale 1000 unit "kg" also "g" 1 in 0.001..=10.000,
    sztuki: u16le in 1..=10000
}
frame r: Towar output 32 {
    print raw(r.masa) print " g x " print r.sztuki
}
```

Zapisz w `dane.json` jeden obiekt.

```json
{"sztuki":7,"masa":{"value":"0.750","unit":"kg"}}
```

```sh
aim schema towar.aim --values "@dane.json"
aim build towar.aim
aim run towar.onnx --values "@dane.json"
aim run towar.safetensors --values "@dane.json"
```

Najpierw zobaczysz bajty wejściowe `[238,2,7,0]`. Oba modele wypiszą `750 g x 7`. Zmień masę na `{"value":"750","unit":"g"}` i ponów uruchomienie. Otrzymasz ten sam wynik. Funkcja `raw` zwraca liczbę całkowitą po przeliczeniu, tutaj liczbę gramów.

- Dla pola ze skalą zapisuj wartość jako **tekst** z kropką dziesiętną, do 64 znaków. Tekst `"750"` również jest poprawny. Unikaj wykładników, dodatkowych zer przed liczbą, przecinka i spacji. Pole bez skali, takie jak `sztuki`, wymaga liczby całkowitej JSON bez cudzysłowów.
- Przeliczenie musi być dokładne. Masa `"0.7501"` kg wymagałaby części grama, więc AIM ją odrzuci. Granice podane w `in` są domknięte. Jeśli jednostki brakuje lub nie ma jej w deklaracji, AIM zgłosi `ASK`.
- Model z zakresem `in` lub skalą przechowuje reguły w wagach. Pomiń `--units` nawet wtedy, gdy podajesz pusty plik konfiguracyjny. Tej opcji użyjesz ze starszymi rekordami bez takich deklaracji.
- Użyj `schema --values`, `run --values` albo [testów z rekordami](test-programu.md#rekordy-z-nazwami-pól-w-pliku-testowym). Od etapu 18.1 eksport JSON Schema, GBNF, formularz HTML i `schema --csv` obsługują również pola ze skalą. W CSV dołącz osobną kolumnę z jednostką, np. `masa_unit`. Zobacz [działający przykład z dwiema ofertami wysyłki](jezyk-18-1.md#uzyskaj-format-danych-dla-innych-narzędzi).

Więcej przykładów znajdziesz w [przewodniku po miarach](miary-18.md).

## Rekordy bez skali i plik --units

- `record` z polami `u8`, `u16le`, `u24le` i [`i16le`](rest-16.md), stałymi tablicami i jawnymi dziedzinami `decide`. W tym narzędziu wszystkie pola są wymagane. Do analizy wielu możliwych uzupełnień służy [`resolve`](braki.md).
- JSON Schema 2020-12 używa obiektów o dokładnej liście kluczy, całkowitych zakresów, stałej długości tablic, `oneOf` oraz `const`. Do `--values` można podać JSON lub `@plik.json`. Używaj liczb całkowitych zapisanych cyframi, bez ułamków i wykładników. Powtórzenie klucza jest błędem. Sam walidator JSON Schema może akceptować więcej sposobów zapisu liczb niż czytnik AIM.
- Gramatyka GBNF generuje pełny JSON w kolejności pól rekordu. Przy jednostkach używa kolejności `value`, `unit`. Wpisane w CSV lub formularzu `007` zostanie odczytane jako liczba 7. W JSON zapisuj `7`. Kody identyfikacyjne z zerami wiodącymi zachowuj jako [tekstowy klucz CSV](kolumny.md).
- Pole z jednostką wymaga obiektu `{"value":1,"unit":"pack"}`, a w CSV dwóch kolumn `quantity` i `quantity_unit`. Wielkość liter ma znaczenie. Obowiązują wyłącznie dodatnie całkowite mnożniki do jednostki bazowej, do 31 przeliczników na skalar. Przelicznik bez dopuszczalnej wartości w dziedzinie powoduje błąd konfiguracji. Przy tablicach podaj zagnieżdżony JSON, w CSV jako poprawnie cytowaną komórkę. Brak jednostki w konfiguracji danego pola oznacza surową liczbę.
- Reguły dotyczą danych strukturalnych. Program nie wyciąga poleceń ze swobodnego tekstu. Gramatyka ogranicza format wejścia i nie zastępuje sprawdzenia wyniku oraz zgody.

## Testy

```sh
python -m unittest tests.test_schema14 tests.test_values173 tests.test_cases174 tests.test_values18
```

Do wykonania testu skryptu formularza potrzebny jest Node.js. Pozostałe próby obejmują m.in. kodowanie, puste dziedziny jednostek, pytanie, odmowę, zamianę parametrów, zmianę danych, ponowienie po restarcie i dwa równoczesne potwierdzenia.
