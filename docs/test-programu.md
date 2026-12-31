# Testy jednostkowe i testy całego programu AIM

[English](en/test-programu.md) · **Polski**

Wybierz test jednostkowy, gdy chcesz sprawdzić wartość zwracaną przez funkcję. Użyj pliku CSV, gdy ważny jest cały wynik programu, w tym spacje i końce wierszy. Polecenie `aim test` sprawdza **SafeTensors i ONNX**. Każda próba zaczyna się od stanu początkowego i liczy się raz, nawet jeśli oba formaty zwrócą błędny wynik.

## Uruchom gotowe testy

Po [instalacji AIM](cli.md) otwórz terminal w katalogu repozytorium. Jeśli pracujesz bez zainstalowanego polecenia `aim`, zastąp je przez `python aim.py` w aktywnym środowisku lub przez `.\.venv\Scripts\python.exe aim.py` w PowerShell.

[Przykład z numerem zamówienia](https://grzegorz2047.pl/aim-language/kurs.html#numer-zamowienia) usuwa odstępy po skopiowaniu numeru z PDF. Wypróbuj kolejno trzy polecenia.

```sh
aim test demos/tekst172
aim test demos/tekst172 -k numery
aim test demos/tekst172/numer-zamowienia.aim demos/tekst172/numer-zamowienia.test.csv
```

| Wynik | Co sprawdzasz |
|---|---|
| `12/12 zgodne, pominięte zestawy: 1` | [Testy funkcji](../demos/tekst172/numery.test.aim) importują [moduł z funkcją scal_numer](../demos/tekst172/numery.aim). Pierwszy blok sprawdza pięć par danych po dwa razy. Drugi dodaje dwie asercje. |
| `10/10 zgodne, pominięte zestawy: 1` | Do wzorca `numery` pasuje tylko nazwa pierwszego bloku. |
| `6/6 zgodne` | [Program](../demos/tekst172/numer-zamowienia.aim) wypisuje dokładnie oczekiwany tekst na wszystkich [sześciu wejściach z CSV](../demos/tekst172/numer-zamowienia.test.csv). |

Aby zobaczyć raport po błędzie, skopiuj katalog `demos/tekst172` do nowego katalogu `proba`. W kopii `numery.test.aim` zmień pierwszy oczekiwany wynik z `"ZAM-0073/Ł"` na `"BŁĄD"`. Uruchom `aim test proba`. W raporcie znajdziesz nazwę testu, pozycję asercji, numer wiersza danych oraz oczekiwaną i otrzymaną wartość. Pozostałe asercje także się wykonają. Sprawdź przez `aim test proba --json`, czy `passed` wynosi 11, a `failed` wynosi 1.

Gdy dwa wyniki wyglądają identycznie, sprawdź pozycję pierwszej różnicy. Komunikat `pozycja 3, oczekiwano U+0020, otrzymano U+00A0` oznacza, że zamiast zwykłej spacji pojawiła się twarda spacja. AIM liczy punkty kodowe Unicode od jednego. `koniec tekstu` wskazuje, że jeden napis skończył się wcześniej.

## Testy jednostkowe funkcji

W nowym pliku `kod.test.aim` zaimportuj [bibliotekę filtrów](std-text.md). W bloku `test` opisz zachowanie, którego oczekujesz. Każdy `assert` to osobne sprawdzenie, czyli asercja.

```aim-test
import "std:text"

test "usuń tylko zwykłe spacje" {
    assert remove_spaces("A 1 2") == "A12"
    assert remove_spaces("A\t B") == "A\tB"
}
```

Uruchom `aim test kod.test.aim`. Otrzymasz `2/2 zgodne`. Druga asercja wykryje przypadkowe usuwanie tabulatorów.

### Sprawdź własną funkcję

Oddziel regułę od programu, który pobiera dane i wypisuje odpowiedź. Zapisz te funkcje w module `paczka.aim` bez `main` i bez wywołań na poziomie pliku.

```aim
fn pasuje(dlugosc: u8, limit: u8) -> bool {
    return dlugosc <= limit
}

fn iloraz(a: u8, b: u8) -> u8 {
    return a / b
}
```
<!-- output: "" -->

Obok utwórz `paczka.test.aim`. Dwie pierwsze asercje sprawdzają granicę długości paczki. Trzecia oczekuje, że próba dzielenia przez zero zwróci status `!3`.

```aim-test
import "paczka.aim"

test "długość paczki" {
    assert pasuje(40, 40) == true
    assert pasuje(41, 40) == false
}

test "zerowa pojemność" {
    assert iloraz(5, 0) == !3
}
```

Uruchom `aim test paczka.test.aim`. Otrzymasz `3/3 zgodne`. Zmień w module `<=` na `<` i sprawdź, czy pierwszy przypadek zgłosi różnicę. Potem przywróć `<=`. Ten sam moduł możesz importować do właściwego programu. Pliki z blokami `test` uruchamia polecenie `aim test`. Asercje pozostają poza wagami programu.

### Powtórz sprawdzenia dla wielu wejść

Zapisz poniższy zestaw jako `kody.test.aim`. W każdym wierszu danych pierwsza wartość trafia do `kopia`, a druga do `wynik`. Pierwsza asercja łączy dwie funkcje. Druga sprawdza, czy gotowy kod można bezpiecznie przetworzyć ponownie.

```aim-test
import "std:text"

test "kody z kilku wierszy" (kopia, wynik) in [
    ("ZAM-00\n 73/Ł", "ZAM-0073/Ł"),
    (" R/00\t9 - B ", "R/009-B"),
    ("", ""),
] {
    assert remove_spaces(normalize_spaces(kopia)) == wynik
    assert remove_spaces(normalize_spaces(wynik)) == wynik
}
```

Uruchom `aim test kody.test.aim`. Trzy wiersze po dwie asercje dają `6/6 zgodne`. Gdy oczekiwany wynik jest taki sam dla każdego wejścia, wystarczy jedna kolumna, np. `test "puste" (s) in ["", "  ", "\t\n"] { assert normalize_spaces(s) == "" }`. Możesz też zapisać nazwę kolumny i każdy wiersz jako jednoelementową krotkę z przecinkiem, np. `(s,) in [("",), ("  ",), ("\t\n",)]`.

### Co można sprawdzać

- Umieść importy na początku pliku. Nadaj testom unikalne, niepuste nazwy. AIM porównuje je w obrębie pliku po normalizacji Unicode do NFC, z uwzględnieniem wielkości liter. Każdy blok wymaga co najmniej jednej asercji.
- W tabeli podaj co najmniej jeden wiersz i po jednej wartości na kolumnę. Nazwy kolumn muszą być różne. Użyj każdej z nich w co najmniej jednej asercji.
- Po lewej stronie `==` wywołaj funkcję. Możesz zagnieżdżać wywołania. Gdy argument funkcji zwracającej tekst wymaga pętli po tekście, sprawdź wynik pętli osobną asercją i przekaż oczekiwaną wartość do kolejnej. Obliczenia takie jak `x + 1` umieść w funkcji. Po prawej podaj oczekiwany literał, status lub kolumnę danych. Porównanie tekstu przez `==` w asercji należy do składni testów.
- Argumenty i wyniki mogą być tekstem, liczbami całkowitymi i wartościami logicznymi. Zachowaj typ i zakres zadeklarowany w funkcji. Tekst `"1"`, liczba `1` i `true` są różnymi wartościami. Status błędu może być jedynie wynikiem oczekiwanym.
- Jeśli po lewej stronie asercji podajesz tekst, AIM wykonuje po jednym przebiegu dla każdego argumentu tekstowego, także pustego lub zagnieżdżonego w innym wywołaniu. W każdym przebiegu inny argument trafia do modelu przez `input`, a pozostałe są literałami. Przy trzech takich argumentach wszystkie trzy przebiegi muszą dać oczekiwany wynik w obu formatach. Raport liczy jedną asercję.
- W każdym przebiegu możesz odczytać strumień tylko raz. Jeśli funkcja czyta ten sam parametr w dwóch pętlach, może działać dla stałego napisu i nie przejść testu jednostkowego. Test sprawdza też użycie z `input`. W takiej sytuacji połącz obie operacje w jednej pętli. Jeśli pętla `for` przechodzi po literale tekstowym, jego długość nie może przekroczyć 256 bajtów UTF-8. Limit dotyczy też argumentu, który w danym przebiegu jest literałem.
- Funkcja zwracająca `text` opisuje wynik przez `return` i nie może go wypisywać przez `print`. W funkcji zwracającej liczbę lub `bool` asercja sprawdza wartość `return` niezależnie od wydruku. Procedury bez wyniku, argumenty tablicowe i moduły z treningiem sprawdzaj przez test całego programu.

## Uruchom katalog i odczytaj raport

```sh
aim test
aim test demos/tekst172/numery.test.aim -k numery
aim test demos/tekst172 --json
```

`aim test` zaczyna w bieżącym katalogu. Możesz podać inną ścieżkę. AIM przeszukuje podkatalogi i uruchamia pliki `*.test.aim` w kolejności ścieżek. Pomija nazwy zaczynające się kropką, dowiązania symboliczne, punkty połączenia Windows i katalogi `build`, `dist`, `venv`, `node_modules`, `__pycache__` oraz `*.egg-info`. **Pliki CSV uruchamiaj osobno** razem z programem, którego dotyczą.

Dla pary `X.aim` i `X.test.csv` AIM pokaże polecenie sprawdzające cały program. Zobacz, [jak rozpoznać pominięte zestawy i wskazówki](aim-222.md). Gdy w katalogu jest tylko para z CSV, samo `aim test` zwraca kod 1, bo nie wykonało żadnych testów jednostkowych.

Opcja `-k` wybiera bloki po fragmencie nazwy testu. Wielkość liter nie ma znaczenia. AIM uwzględnia równoważne zapisy znaków Unicode. Filtr dotyczy testów jednostkowych. Błąd składni w pliku może uniemożliwić wykonanie bloku, ale pozostałe pliki nadal zostaną sprawdzone.

| Kod zakończenia | Znaczenie |
|---|---|
| `0` | Wszystkie wybrane sprawdzenia zakończyły się powodzeniem. |
| `1` | Wystąpił błąd albo nie znaleziono testów. Dotyczy też pustego katalogu i braku dopasowań `-k`. |
| `2` | Niepoprawne argumenty polecenia, np. użycie `-k` razem z plikiem CSV. |

Zwykły raport wypisuje wynik sukcesu na standardowe wyjście, a błędy, ostrzeżenia i podpowiedzi na strumień diagnostyczny. Ostrzeżenie kompilatora samo nie zmienia kodu zakończenia. W skryptach i CI użyj `--json`. Na standardowym wyjściu otrzymasz jeden obiekt z polami `ok`, `passed`, `failed`, `total`, `errors`, `warnings` i listą `files` z wynikami poszczególnych plików. W każdym elemencie listy pole `path` używa separatora `/` również w Windows.

Od 22.2 raport zawiera też `skipped` (pominięte zestawy) i `hints` (wskazówki). Obie listy pozostają widoczne przy `-k`. Pole `args` to argumenty do przekazania bezpośrednio procesowi lub `null`, jeśli trzeba uzupełnić dane. Przy podaniu wprost pliku testów lub programu z plikiem CSV obie listy są puste. [Testy wiązań](testy-wiazan-221.md) i [rozmów](aim-21.md) mają osobne raporty.

**Sprawdzaj `ok` lub kod zakończenia.** Liczniki dotyczą asercji albo wierszy CSV. Przy błędzie składni całego pliku liczba nieudanych asercji `failed` może wynosić zero. Przyczynę znajdziesz wtedy w `errors`, a `ok` będzie miało wartość `false`.

### Kilka ścieżek w jednym uruchomieniu

Od 17.3 możesz łączyć katalogi i pliki testowe. Przykład poniżej sprawdza dwa zestawy testów.

```sh
aim test demos/tekst17/tekst.test.aim demos/tekst172 --json
```

AIM rozpoznaje też końcówkę `.Test.aim`. Jeśli tę samą ścieżkę podasz osobno i przez katalog, plik wykona się raz. Brak pliku oznacza błąd całego wywołania, a pozostałe ścieżki nadal zostaną sprawdzone. Ostrzeżenia kompilatora zobaczysz również w raportach z plików CSV, w tym w `warnings` wyniku `--json`.

## Test całego programu z plikiem CSV

W katalogu repozytorium wykonaj polecenie

```sh
aim test demos/tekst17/filtr.aim demos/tekst17/filtr.test.csv
```

Otrzymasz `8/8 zgodne`. AIM kompiluje program w pamięci, sprawdza każdą parę danych w obu formatach i zbiera błędy z kolejnych wierszy. Istniejące pliki z wagami pozostają bez zmian.

W [lekcji o filtrze](https://grzegorz2047.pl/aim-language/kurs.html#filtr) wybierz **Sprawdź 8 przypadków**. Strona uruchomi bieżący kod w ONNX na tych samych wejściach. Podmień program na `print input`, sprawdź różnice, a następnie wybierz **Przywróć**. Testy nie zmieniają tekstu wpisanego w polu wejścia.

Pierwsze cztery wiersze [filtr.test.csv](../demos/tekst17/filtr.test.csv) wyglądają tak.

```text
"A 1 2","A12"
"  Ł ó d ź  🚲  ","Łódź🚲"
"A, \"B C\"","A,\"BC\""
"A \t B \n","A\tB\n"
```

Zapisz plik w UTF-8 bez nagłówka i bez pustych wierszy. Po nazwie programu możesz podać plik `.csv` lub `.txt` o tej samej składni. Każda para mieści się w jednym fizycznym wierszu. Użyj dwóch napisów JSON oddzielonych przecinkiem. Wewnątrz napisu przecinek pozostaje częścią tekstu. Cudzysłów zapisz jako `\"`, tabulator jako `\t`, a koniec wiersza jako `\n`. Pusty tekst to `""`. Zwykły eksport z arkusza może podwoić cudzysłowy, dlatego sprawdź zapis w edytorze tekstu.

## Rekordy z nazwami pól w pliku testowym

Od 17.4 w pierwszej kolumnie możesz zapisać jeden obiekt JSON. W [programie o myciu auta](../demos/mycie/mycie.aim) temperatura jest podana w dziesiątych częściach stopnia, a poryw w dziesiątych częściach km/h. Dla −7,4 °C i 18 km/h wpisz odpowiednio `-74` i `180`. Zapisz w katalogu repozytorium plik `pogoda.test.csv` w UTF-8.

```text
{"poryw":180,"temperatura":-74},"-7,4 °C · Nie myj, woda może zamarznąć."
182 255 180 0,"-7,4 °C · Nie myj, woda może zamarznąć."
{"temperatura":601,"poryw":400},""
```

```sh
aim test demos/mycie/mycie.aim pogoda.test.csv
```

Wynik to `3/3 zgodne`. Pierwszy i drugi wiersz przekazują te same dane do obu modeli. Pierwszy łatwiej przeczytać, a drugi sprawdza dokładny układ bajtów. Ostatni test sprawdza, że ten program milczy przy 60,1 °C.

Przecinek rozdzielający wejście od wyniku występuje dopiero po całym obiekcie. Możesz zmienić kolejność kluczy i użyć tablic, np. `{"odczyty":[10,20]}` dla pola `odczyty:[u8;2]`. Obiekt działa z `record`, także z `action` lub `decide` z opisem pól. Podaj komplet danych. Plik testowy nie korzysta z zewnętrznego `--units`. Jeśli wpiszesz błędne pole, AIM wskaże wiersz i zgłosi błąd danych jeszcze przed wykonaniem modelu. Oczekiwany status `!1` nie zaliczy takiego wiersza.

### Testy z jednostkami i zakresami

Dla [pliku towar.aim](schemat.md#miary-zapisane-w-modelu) zapisz poniższe przypadki jako `towar.test.csv` i wykonaj `aim test towar.aim towar.test.csv`. Otrzymasz `4/4 zgodne`.

```text
{"sztuki":7,"masa":{"value":"0.750","unit":"kg"}},"750 g x 7"
{"masa":{"unit":"g","value":"750"},"sztuki":7},"750 g x 7"
238 2 7 0,"750 g x 7"
0 0 7 0,!1
```

Trzy pierwsze wiersze sprawdzają równoważne zapisy. W ostatnim surowe bajty oznaczają zerową masę, więc model zwraca status `1`. Zapisanie zera w polu z nazwą zatrzymałoby test wcześniej na etapie sprawdzania danych. Użyj bajtów, gdy chcesz przetestować samą reakcję wag na wyjście poza zakres.

## Liczby i statusy

[Przykładowy plik](../examples/frames/ratio.test.csv) zawiera pięć sprawdzeń [ramki dzielącej dwie liczby](../examples/frames/ratio.aim).

```sh
aim test examples/frames/ratio.aim examples/frames/ratio.test.csv
```

```text
8 2,"4\n"
8 0,!3
0 0,""
255 1,"255\n"
1 2,"0\n"
```

- **Wejście binarne** zapisz jako dziesiętne bajty od 0 do 255 rozdzielone spacjami. Zapis `8 2` oznacza dwa bajty, a `"8 2"` oznacza tekst o długości trzech bajtów. Dla `frame` długość musi odpowiadać jednej ramce. Dla programu sekwencyjnego możesz zostawić pole puste, np. `,"Hello world"`.
- **Oczekiwany tekst** to napis JSON. Porównanie obejmuje wszystkie bajty UTF-8, również spacje i końcowy znak nowego wiersza. Zapis `"4\n"` oznacza cyfrę 4 oraz LF.
- **Oczekiwane dane binarne** zapisz jako tablicę bajtów JSON. Wiersz `1,[0,255,128]` sprawdza dokładnie trzy bajty, w tym dwa, których nie da się samodzielnie odczytać jako tekst UTF-8. Zapis `[]` oznacza wyjście długości zero.
- **Oczekiwany status** zapisz bez cudzysłowów. Wiersz `8 0,!3` wymaga zgłoszenia dzielenia przez zero. Zapis `"!3"` sprawdza dosłowny tekst złożony z wykrzyknika i cyfry.

| Status | Znaczenie |
|---|---|
| `!1` | Indeks tablicy poza zakresem lub wartość pola poza zakresem `in` |
| `!2` | Przekroczony limit pętli |
| `!3` | Dzielenie lub reszta z dzielenia przez zero |
| `!4` | Etykieta uczenia poza zakresem klas |
| `!5` | Przekroczony zakres liczbowy modelu adaptacyjnego |
| `!-1` | Brak sygnału zakończenia w limicie kroków |

Tych statusów możesz oczekiwać po prawej stronie `assert` albo w kolumnie wyników. Dostępne statusy zależą od rodzaju programu. W CSV dla [odczytu](odczyt.md) sprawdzisz też kod `!6`. W przypadku [decyzji](aim-6.0.md) spodziewanym wynikiem jest pełny wiersz tekstu z werdyktem, wraz z końcowym LF. Polecenie nie obsługuje programów `plan`.

## Wywołanie z Pythona

Funkcje `aim_lang.core.program_tests.run_units(path, match=None)` i `aim_lang.core.program_tests.run_program(source_path, csv_path)` zwracają trójkę `(passed, total, errors)`. Do `run_units` i `run_program` możesz dodatkowo przekazać listę przez `warnings=lista`, aby zebrać ostrzeżenia kompilatora. W starszym interfejsie `test_units` i `test_program` wynik to liczba zaliczonych sprawdzeń lub wyjątek `ValueError`. Funkcja `test_program` zatrzymuje się przy pierwszym błędzie CSV.
