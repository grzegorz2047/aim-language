# AIM 13.1 • Co naprawdę się zmieni w CSV?

Ustaw kolumny do odczytu i do zmiany, zanim zaczniesz poprawiać stany. Ćwiczenie nawiązuje do [opisu użytkownika Shopify](https://community.shopify.com/t/inventory-import-via-csv-file-does-not-update-quantities-no-errors/15315/20). [Dane](../demos/shopify/) są fikcyjne. Polecenie porównuje lokalne pliki i niczego nie wysyła do sklepu.

## 1. Rozpoznaj pomyłkę w kolumnie

W katalogu repozytorium wykonaj polecenie. W instalacji z kodu źródłowego możesz zamienić `aim` na `python aim.py`.

```sh
aim csv-check demos/shopify/przed.csv demos/shopify/odczyt.csv --key SKU --read Stan --write Nowy
```

Wiersz `000154` zawiera teraz 3 w polu `Stan`. Wynik to **Zero zmian**. Podpowiedź wskazuje kolumnę `Nowy`. Oznaczenie `read` wyjaśnia, dlaczego poprawka w polu odczytu nie będzie uwzględniona. Sprawdź nagłówki i dopiero wtedy wprowadź nową ilość w odpowiedniej komórce.

```sh
aim csv-check demos/shopify/przed.csv demos/shopify/poprawka.csv --key SKU --read Stan --write Nowy --json
```

Wynik zawiera jedną zmianę dla `000154`. Wiersz `154` ma tę samą ilość początkową, ale pozostał nietknięty. Przestawienie kolejności wierszy niczego nie zmienia. Jeśli zniknęły zera wiodące, ponownie zaimportuj kolumnę SKU w arkuszu jako tekst.

## 2. Zastosuj do własnego pliku

- Porównaj oryginał i kopię po edycji. Nazwa kolumny `--key` musi oznaczać unikalny niepusty identyfikator w obu plikach. Zachowaj dokładną pisownię. Usunięcia i dopisania wierszy wymagają osobnego sprawdzenia.
- Powtórz `--read` lub `--write` dla dodatkowych kolumn. Klucz i role muszą być rozłączne. Wskaż co najmniej jedną kolumnę do zmiany. Różnice poza wybranymi kolumnami mają oznaczenie `other`. Wyczyszczenie pola lub wpisanie wyłącznie spacji daje `empty`. Wpisane `0` jest wartością.
- Użyj UTF-8 z nagłówkiem. Domyślnym separatorem jest przecinek. Działają też `--delimiter ";"` i `--delimiter tab`. Obowiązuje 8 MiB na plik, do 256 kolumn, 100 000 wierszy danych, miliona komórek i 100 000 różnic. Wymagany jest ten sam zestaw nagłówków i kluczy.
- `changed` zlicza zmienione komórki dozwolone przez wskazane role, `changed_rows` liczy ich wiersze. `changes` pokazuje wartości przed i po, `ignored` wszystkie pominięcia. `revision` zależy od obu plików, separatora i konfiguracji. Po zmianie któregokolwiek elementu powtórz podgląd. Wyjście JSON może zawierać dane prywatne.

To porównanie **tekstowe**. `3` i `03` są różnymi zapisami. Podgląd nie interpretuje wzorów, nie sprawdza poprawności stanu magazynowego ani nie modyfikuje plików. Python czyta CSV i dobiera pary na podstawie klucza. Dopiero przekazane liczby ocenia model AIM.

## 3. Zapisz reguły w AIM

[zmiana.aim](../demos/shopify/zmiana.aim) przyjmuje dwa stany liczbowe i zwraca bajt oznaczający równość, spadek lub wzrost.

```aim-record
record Change { current: u24le, proposed: u24le }
frame r: Change output 1 {
    if r.current == r.proposed { emit 0 }
    else if r.current > r.proposed { emit 1 }
    else { emit 2 }
}
```

`else if` jest skrótem `else { if … }` w programach sekwencyjnych, zwykłych ramkach i ramkach rekordów. Obowiązuje ten sam limit zagnieżdżenia i ten sam budżet wyjścia. Po całym łańcuchu można dodać dalsze instrukcje. Dla 8 i 3 model dostaje sześć bajtów `8 0 0 3 0 0` i odpowiada `1`.

`u24le` zajmuje trzy bajty, najmniej znaczący pierwszy. Działa w rekordach również w tablicach, w `decide` i w ograniczonych dziedzinach `resolve`, np. `q: u24le? in 65535..65538`. Górna granica `in` jest wyłączna. Obowiązują [limity liczby uzupełnień](braki.md). Przy porównywaniu wag przez `diff` warto wybrać małą dziedzinę obejmującą próg.

| Liczba | Bajty wejściowe |
|---:|---|
| 255 | 255 0 0 |
| 256 | 0 1 0 |
| 65 535 | 255 255 0 |
| 65 536 | 0 0 1 |
| 16 777 215 | 255 255 255 |
| 16 777 216 | odmowa kodowania |

Do kodowania liczb i odmowy przy przepełnieniu służy [`aim schema`](schemat.md). Sam model przyjmuje już przygotowane bajty, dlatego nie wykryje wcześniejszego obcięcia liczby w innym programie.

## Testy

```sh
python -m unittest tests.test_records14
```

Testy porównują pełny bufor, długość i status dla wszystkich 256 wartości wejścia w ONNX i SafeTensors. Obejmują też granice `u24le`, wybór dziedziny w `diff`, `resolve` i przypadki błędnego przypisania kolumn.
