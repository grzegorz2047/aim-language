# Testy jednostkowe i testy całego programu AIM

## Testy jednostkowe funkcji

W osobnym pliku `kod.test.aim` zaimportuj moduł i nazwij przypadek. W każdym bloku `test` umieść jedną asercję. Po lewej stronie `==` wywołujesz funkcję. Po prawej podajesz oczekiwaną wartość.

```aim-test
import "std:text"

test "kod produktu bez spacji" {
    assert remove_spaces("A 1 2") == "A12"
}

test "tabulator zostaje" {
    assert remove_spaces("A\t B") == "A\tB"
}
```

Uruchom `aim test kod.test.aim`. Otrzymasz `2/2 zgodne`. Zmień pierwszy oczekiwany wynik na `"A 12"` i uruchom test ponownie. Raport wskaże plik, pozycję, nazwę testu, oczekiwanie i faktyczne wyniki. Błąd kończy polecenie kodem 1, więc w CI wystarczy sprawdzić kod zakończenia. Przywróć poprawny wynik.

### Sprawdź własną funkcję

Oddziel regułę od programu, który pobiera dane i wypisuje odpowiedź. Zapisz funkcję w module `paczka.aim` bez `main` i bez wywołań na poziomie pliku.

```aim
fn pasuje(dlugosc: u8, limit: u8) -> bool {
    return dlugosc <= limit
}
```
<!-- output: "" -->

Obok utwórz `paczka.test.aim`. Pierwszy test chroni dokładną granicę. Drugi wykryje przyjęcie paczki dłuższej już o centymetr.

```aim-test
import "paczka.aim"

test "mieści się dokładnie" {
    assert pasuje(40, 40) == true
}

test "o centymetr za długa" {
    assert pasuje(41, 40) == false
}
```

Uruchom `aim test paczka.test.aim`. Po zmianie `<=` na `<` pierwszy test powinien wskazać błąd. Kod produkcyjny i testy mogą importować ten sam moduł. Bloki `test` i `assert` rozpoznaje wyłącznie polecenie `aim test` bez pliku CSV. Nie trafiają do wag programu.

**Gotowy zestaw w repozytorium** obejmuje [osiem testów](../demos/tekst17/tekst.test.aim) filtrów oraz dwóch [własnych funkcji](../demos/tekst17/paczka.aim). Po [instalacji](cli.md) uruchom w katalogu repozytorium w PowerShell

```powershell
.\.venv\Scripts\python.exe aim.py test demos/tekst17/tekst.test.aim
```

Wynik `8/8 zgodne` oznacza, że każda asercja przeszła w **SafeTensors i ONNX**. Gdy testujesz filtr, AIM podaje tekst jako rzeczywiste wejście modelu. Dla własnych funkcji porównuje wynik `return` niezależnie od dodatkowego `print`. Aby sprawdzić całą wypisaną odpowiedź, użyj przypadków CSV poniżej.

W AIM 17.1 w jednym pliku testów możesz umieścić importy, a po nich bloki o unikalnych, niepustych nazwach. Asercja obsługuje jedno wywołanie funkcji z argumentami zapisanymi dosłownie. Wbudowane filtry przyjmują tekst. Własne funkcje przyjmują liczby całkowite i wartości logiczne oraz zwracają liczbę albo `bool`. Sprawdzaj wartości zgodne z zadeklarowanymi typami. Moduły z treningiem, argumenty tablicowe i procedury bez wyniku wymagają osobnego programu testowego. Polecenie zatrzymuje się na pierwszym błędzie.

## Test całego programu z plikiem CSV

Po [instalacji](cli.md) otwórz PowerShell w katalogu repozytorium i uruchom testy [filtra usuwającego zwykłe spacje](std-text.md).

```powershell
.\.venv\Scripts\python.exe aim.py test demos/tekst17/filtr.aim demos/tekst17/filtr.test.csv
```

W aktywnym środowisku użyj `python aim.py test demos/tekst17/filtr.aim demos/tekst17/filtr.test.csv`. Otrzymasz `8/8 zgodne`. Polecenie kompiluje program w pamięci, przygotowuje wersje SafeTensors i ONNX, a następnie sprawdza każdą z nich na tych samych wejściach. Nie zapisuje modeli ani nie zmienia istniejących plików. Każdy wiersz zaczyna od stanu początkowego programu.

W [lekcji o filtrze](https://grzegorz2047.pl/aim-language/kurs.html#filtr) wybierz **Sprawdź 8 przypadków**. Strona uruchomi bieżący kod na tych samych wejściach w ONNX i pokaże wyniki obok oczekiwań. Podmień program na `print input`, sprawdź różnice, a następnie wybierz **Przywróć**. Testy nie zmieniają tekstu wpisanego w polu wejścia.

Od AIM 17.1 możesz zapisać zarówno wejście, jak i oczekiwany wynik jako tekst. Pierwsze cztery wiersze [filtr.test.csv](../demos/tekst17/filtr.test.csv) wyglądają tak.

```text
"A 1 2","A12"
"  Ł ó d ź  🚲  ","Łódź🚲"
"A, \"B C\"","A,\"BC\""
"A \t B \n","A\tB\n"
```

Zapisz plik w UTF-8 bez nagłówka i bez pustych wierszy. Każda para mieści się w jednym fizycznym wierszu. Użyj dwóch napisów JSON oddzielonych przecinkiem. Wewnątrz napisu przecinek pozostaje częścią tekstu. Cudzysłów zapisz jako `\"`, tabulator jako `\t`, a koniec wiersza jako `\n`. Pusty tekst to `""`. Zwykły eksport z arkusza może podwoić cudzysłowy, dlatego sprawdź zapis w edytorze tekstu.

## Liczby i statusy

```sh
python aim.py test examples/frames/ratio.aim examples/frames/ratio.test.csv
```

[Przykładowy plik](../examples/frames/ratio.test.csv) zawiera pięć sprawdzeń [ramki dzielącej dwie liczby](../examples/frames/ratio.aim).

```text
8 2,"4\n"
8 0,!3
0 0,""
255 1,"255\n"
1 2,"0\n"
```

W tym przykładzie po lewej stronie przecinka podajesz liczby. Pole `8 2` oznacza dwa bajty o wartościach 8 i 2. Zapis `"8 2"` oznacza tekst o długości trzech bajtów.

- **Wejście binarne** to dziesiętne bajty od 0 do 255 rozdzielone spacjami. Dla `frame` liczba bajtów musi odpowiadać jednej ramce. Dla programu sekwencyjnego możesz zostawić pole puste, np. `,"Hello world"`.
- **Oczekiwany tekst** to napis JSON w cudzysłowach. Porównanie obejmuje wszystkie bajty UTF-8, również spacje i końcowy znak nowego wiersza. Zapis `"4\n"` oznacza cyfrę 4 oraz LF, a `""` oznacza sukces bez żadnego bajtu. Przecinek w napisie nie wymaga dodatkowego cytowania. Cudzysłów w tekście zapisz jako `\"`.
- **Oczekiwane dane binarne** zapisz jako tablicę bajtów JSON. Wiersz `1,[0,255,128]` sprawdza dokładnie trzy bajty, w tym dwa, których nie da się samodzielnie odczytać jako tekst UTF-8. Zapis `[]` oznacza wyjście długości zero.
- **Oczekiwany status** zapisz bez cudzysłowów. Wiersz `8 0,!3` wymaga zgłoszenia dzielenia przez zero. Zapis `"!3"` sprawdza dosłowny tekst złożony z wykrzyknika i cyfry.

| Zapis | Znaczenie |
| --- | --- |
| `!1` | Indeks tablicy poza zakresem |
| `!2` | Przekroczony limit pętli |
| `!3` | Dzielenie lub reszta z dzielenia przez zero |
| `!4` | Etykieta uczenia poza zakresem klas |
| `!5` | Przekroczony zakres liczbowy modelu adaptacyjnego |
| `!-1` | Brak sygnału zakończenia w limicie kroków |

Tabela dotyczy programów sekwencyjnych. Dostępne statusy zależą od rodzaju programu. Dla [odczytu](odczyt.md) sprawdzisz też kod `!6`. W przypadku [decyzji](aim-6.0.md) spodziewanym wynikiem jest pełny wiersz tekstu z werdyktem, wraz z końcowym LF. Te same przypadki można uruchomić dla programu sekwencyjnego i ramkowego, jeśli przyjmują te same wejścia i mają zwracać te same odpowiedzi. Polecenie nie obsługuje programów `plan`.

## Odczytaj wynik

Kod zakończenia 0 oznacza, że oba formaty spełniły wszystkie oczekiwania. Przy pierwszej różnicy polecenie kończy się kodem 1 i podaje numer wiersza, oczekiwany wynik oraz rzeczywisty wynik dla każdego niezgodnego formatu. Wypróbuj to, zmieniając w kopii pliku pierwszy wynik z `"4\n"` na `"5\n"`. Pusty plik, zły bajt i błędna długość ramki również kończą test błędem.

W Pythonie wywołaj `program_tests.test_program(source_path, csv_path)`. Funkcja zwraca liczbę zgodnych przypadków lub zgłasza `ValueError` przy błędzie przypadku.
