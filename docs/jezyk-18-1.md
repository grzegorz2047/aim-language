# AIM 18.1 • Użyj jednej reguły w wielu programach

Chcesz sprawdzić, ile kosztuje wysyłka paczki. Masz dwie oferty, każda z własnym limitem masy. [Pobierz pliki przykładu](../demos/jezyk181/) lub otwórz katalog główny repozytorium po [instalacji CLI](cli.md).

## Wypróbuj wycenę

```sh
aim check demos/jezyk181/wysylka.aim
aim test demos/jezyk181/wysylka.aim demos/jezyk181/wysylka.test.csv
aim build demos/jezyk181/wysylka.aim
aim run demos/jezyk181/wysylka.safetensors --values "@demos/jezyk181/paczka.json"
aim run demos/jezyk181/wysylka.onnx --values "@demos/jezyk181/paczka.json"
```

Pierwszy przewoźnik żąda 950 groszy za paczkę do 750 g. Drugi przyjmuje do 2000 g za 1200 groszy. [Paczka](../demos/jezyk181/paczka.json) waży 0,751 kg, więc w obu modelach tekst odpowiedzi to `1200 gr`. Zmień `"0.751"` na `"0.750"` w pliku JSON. Po ponownym uruchomieniu wynik wyniesie `950 gr`. Możesz także wpisać `{"value":"750","unit":"g"}`.

W [pięciu testach](../demos/jezyk181/wysylka.test.csv) sprawdzamy m.in. oba limity, zmianę kolejności przewoźników i zbyt ciężką paczkę. Dołóż wiersz z własnym przykładem, uruchom `aim test` i sprawdź komunikat przy błędnej wycenie.

## Przenieś obliczenia do osobnego pliku

Zapisz w [taryfy.aim](../demos/jezyk181/taryfy.aim) funkcję, która przyjmuje masę i limity w gramach oraz ceny w groszach. Kwoty w rekordzie są dodatnie, więc zero może oznaczać brak oferty.

```aim-module
immutable fn najtansza(gramy:u16, limit_a:u16, limit_b:u16, cena_a:u16, cena_b:u16) -> u16 {
    let obie = gramy <= min(limit_a, limit_b)
    let jedna = if gramy <= limit_a { cena_a } else { cena_b }
    return if gramy > max(limit_a, limit_b) { 0 } else {
        if obie { min(cena_a, cena_b) } else { jedna }
    }
}
```

W pliku [wysylka.aim](../demos/jezyk181/wysylka.aim) nadaj modułowi nazwę `taryfy`. Użyj jej przed kropką przy każdym wywołaniu.

```aim-module
import "taryfy.aim" as taryfy

record Paczka {
    masa: u16le scale 1000 unit "kg" also "g" 1 in 0.001..=50.000,
    limity_g: [u16le in 1..=50000; 2],
    ceny_gr: [u16le in 1..=50000; 2]
}

frame p: Paczka output 20 {
    let cena = taryfy.najtansza(raw(p.masa), p.limity_g[0], p.limity_g[1],
                                p.ceny_gr[0], p.ceny_gr[1])
    if cena == 0 { print "Brak oferty" }
    else { print cena print " gr" }
}
```

### Reguły wyrażeń

- `if warunek { a } else { b }` zwraca jedną z wartości. Warunek musi mieć typ `bool`. Obie gałęzie zwracają liczby całkowite albo obie zwracają `bool`. Kompilator sprawdza typy obu gałęzi. Dzielenie przez zero powoduje błąd wykonania tylko w wybranej gałęzi.
- `min(a,b)` i `max(a,b)` porównują dwie liczby całkowite. Nadal możesz wybrać najmniejszy lub największy bajt jednego wektora przez `min(wektor)` lub `max(wektor)`.
- `[u16le in 1..=50000; 2]` to dwa elementy. Każdy musi być w podanym przedziale, łącznie z granicami. Zakres podaj **wewnątrz** nawiasów przy typie liczby. Możesz zagnieżdżać tablice, np. `[[u8 in 0..=127; 2]; 2]`. Nawet pominięty w obliczeniach element przechodzi kontrolę. Nieprawidłowy surowy rekord daje status 1 bez wyniku.
- Zakresy działają w zwykłym `record` z `frame`. Deklaracje `scale` nadal dotyczą wyłącznie pól skalarnych. Każdy element ze wskazanym zakresem wymaga osobnego sprawdzenia w modelu. Duże tablice mogą przekroczyć limit 4096 operacji na ramkę.

### Reguły importów

Moduł zawiera definicje `immutable fn` z typami i może zaczynać się od kolejnych importów plików `.aim`. Przekazuj odczytane wartości przez argumenty funkcji. Moduł nie ma bezpośredniego dostępu do rekordu wywołującego ani do modeli, narzędzi czy sieci. Wywołania funkcji są rozwijane przy kompilacji, a oba modele wynikowe działają po przeniesieniu na inny komputer bez pliku `taryfy.aim`.

Ścieżka liczy się względem pliku importującego. Trzymaj moduły w jego katalogu lub podkatalogach i rozdzielaj katalogi przez `/`. Ścieżki bezwzględne, `..`, adresy URL, wyjście poza katalog projektu i cykle importów są odrzucane. Limit to 64 pliki modułów, łącznie 1 MiB i 16 poziomów. Nadaj każdemu modułowi własny alias. Przed ponowną kompilacją nie zmieniaj rozszerzenia modułu na `.safetensors`. Ten rodzaj importu służy do [podłączania klasyfikatora](nauka-18.md).

W `aim serve` i `aim tool` używaj samodzielnych programów bez importów. Możesz przenieść potrzebną funkcję do pliku głównego po deklaracji rekordu, a przed `frame`, i usunąć prefiks `taryfy.`.

## Uzyskaj format danych dla innych narzędzi

```sh
aim schema demos/jezyk181/wysylka.aim --format json -o wysylka.schema.json
aim schema demos/jezyk181/wysylka.aim --format gbnf -o wysylka.gbnf
aim schema demos/jezyk181/wysylka.aim --format form -o wysylka.html
aim schema demos/jezyk181/wysylka.aim --csv demos/jezyk181/paczki.csv
```

Podawaj nowe nazwy plików wyjściowych, aby nie nadpisać wcześniejszych wyników.

- **JSON Schema** opisuje każdą jednostkę oddzielnie. `value` jest napisem do 64 znaków. Wzorzec weryfikuje ograniczenia po przeliczeniu, również dla liczb ujemnych. Przy bardzo rozbudowanym schemacie obowiązuje limit 4 MiB samych wzorców.
- **GBNF** podpowiada modelowi jeden poprawny zapis każdej wartości. Dla kilogramów w tym przykładzie gramatyka wymaga trzech cyfr po kropce, np. `"0.751"`. Dla gramów wymaga liczby bez kropki, np. `"751"`. Zachowaj kolejność pól z rekordu, a w obiekcie miary podaj najpierw `value`, potem `unit`.
- **Formularz** działa offline. Wpisz masę, wybierz jednostkę i podaj tablice w składni JSON, np. `[750,2000]`. Po kliknięciu „Przelicz na bajty” możesz skopiować gotowy obiekt. Formularz przygotowuje dane. Jeśli chcesz też wykonać model w przeglądarce, użyj [aim pack](pakowanie-html.md).
- **CSV** wymaga osobnej kolumny jednostki, np. `masa_unit`. W [paczki.csv](../demos/jezyk181/paczki.csv) dwa wiersze z różnymi jednostkami dają identyczne dane. Do liczb ze skalą używaj kropki. W CSV oddzielanym przecinkami otocz tablice podwójnymi cudzysłowami.

## Migracja

`aim inspect demos/jezyk181/wysylka.safetensors` pokazuje `format_version` oraz `minimum_reader` dla rekordów z miarami. Model używa `aim.format=18`. Rekordy z zakresami elementów tablic wymagają czytnika od etapu 18.1. Jeżeli starsza instalacja zgłasza nieobsługiwany format lub zakres na polu tablicowym, uaktualnij AIM i ponownie uruchom `aim inspect`. Dla dotychczasowych skalarnych zakresów i skal sam format pozostaje czytelny od wersji 18.0. Zmiany kodu lub reguł w module wymagają ponownego zbudowania wag.

Testy implementacji uruchomisz poleceniem `python -m unittest tests.test_jezyk181 tests.test_values18`.
