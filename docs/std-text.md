# Filtry tekstowe z `std:text`

[English](en/std-text.md) · **Polski**

W [lekcji o filtrze](https://grzegorz2047.pl/aim-language/kurs.html#filtr) wpisz `A 1 2` w polu **Tekst wejściowy**. Wybierz **Wypróbuj kod**. Otrzymasz `A12`.

```aim
import "std:text"

let kod = remove_spaces(input)
print kod
```
<!-- output: "A12" -->
<!-- input: "A 1 2" -->

1. `import "std:text"` udostępnia funkcje wbudowane w kompilator. Nie musisz pobierać modułu.
2. `input` oznacza wejście programu. `remove_spaces(input)` opisuje, jak usunąć zwykłe spacje. `let kod` nadaje nazwę wynikowi.
3. `print kod` odczytuje strumień, stosuje filtr i wypisuje wynik. Nie dopisuje końca wiersza.

Wybierz **Edytuj kod** i zastąp ostatni wiersz instrukcją `print "Gotowe"`. Zobaczysz tylko `Gotowe`. Nieużyty filtr nie pobierze danych. Kompilator może zgłosić ostrzeżenie o nieużytym tekście.

Kliknij **Sprawdź 8 przypadków**, aby porównać swój program z oczekiwaniami dla ośmiu wejść w ONNX. Panel wyświetli też tabulatory, podziały wierszy i puste napisy. Użyj **Przywróć**, aby wrócić do początkowego przykładu.

## Wybierz operację

| Funkcja | Przykład wywołania | Wynik |
|---|---|---|
| [Usuń zwykłe spacje](https://grzegorz2047.pl/aim-language/kurs.html#filtr) | `remove_spaces("Ł ó d ź")` | `Łódź` |
| [Uporządkuj odstępy](https://grzegorz2047.pl/aim-language/kurs.html#odstepy) | `normalize_spaces("  ul.\n Długa   2 ")` | `ul. Długa 2` |
| [Wyodrębnij cyfry](https://grzegorz2047.pl/aim-language/kurs.html#cyfry) | `digits_only("PL-007 42")` | `00742` |

- `remove_spaces` usuwa wyłącznie spację U+0020. Zachowuje tabulatory, końce wierszy i twarde spacje.
- `normalize_spaces` pomija białe znaki ASCII na brzegach. W środku każdą grupę zastępuje jedną spacją. Rozpoznaje spację i znaki o kodach 9–13. Zachowuje twarde spacje.
- `digits_only` zachowuje wyłącznie cyfry ASCII od `0` do `9`, również zera na początku. Uważaj przy kwotach. Z `-12,50` zostanie `1250`.

## Złóż filtry i wybierz, co wypisać

Poniższy program usuwa zwykłe spacje, po czym zamienia podział wierszy na pojedynczą spację. Wynik otacza nawiasami.

```aim
import "std:text"

let kod = remove_spaces(input)
let wiersz = normalize_spaces(kod)
print "["
print wiersz
print "]"
```
<!-- output: "[A1 B2]" -->
<!-- input: " A 1\n B 2 " -->

Zamień kolejność filtrów. Dla tego samego wejścia `remove_spaces(normalize_spaces(input))` zwróci `A1B2`. Pierwszy krok zamienił koniec wiersza w spację, a drugi usunął wszystkie spacje.

## Jak przekazać i zwrócić tekst

Gdy numer zamówienia skopiowany z PDF łamie się w połowie, połącz części bez usuwania liter, zer i ukośników. [Uruchom przykład w przeglądarce](https://grzegorz2047.pl/aim-language/kurs.html#numer-zamowienia).

```aim
import "std:text"

fn scal_numer(kopia: text) -> text {
    return remove_spaces(normalize_spaces(kopia))
}

let numer: text = scal_numer(input)
print numer
```
<!-- output: "ZAM-0073/Ł" -->
<!-- input: "ZAM-00\n 73/Ł" -->

Parametr `kopia` otrzymuje tekst. Funkcja wybiera wynik przez `return`. Dopiero `print` wysyła go na wyjście. Gdy usuniesz tę instrukcję, model niczego nie wypisze. Zapis `let numer = scal_numer(input)` daje ten sam typ. Twarda spacja pozostanie w numerze, bo oba filtry ją zachowują.

W [module](../demos/tekst172/numery.aim) zostaw import i definicję funkcji. W [osobnym pliku](../demos/tekst172/numery.test.aim) sprawdzisz wynik bez instrukcji `print`. Z katalogu repozytorium wykonaj `aim test demos/tekst172`. Otrzymasz `12/12 zgodne`. [Przejdź do instrukcji pisania testów](test-programu.md).

## Jak zbadać zawartość tekstu

Funkcja z parametrem `text` może zwrócić także liczbę lub flagę. Poniżej szuka litery X w numerze i kończy pracę po jej znalezieniu.

```aim
fn zawiera_x(numer: text) -> bool {
    for b in numer {
        if b == "X" { return true }
    }
    return false
}

if zawiera_x(input) { print "tak" } else { print "nie" }
```
<!-- output: "tak" -->
<!-- input: "Ł-7X" -->

`for b in numer` przechodzi po bajtach UTF-8. Na przykład `Ł` zajmuje dwa bajty. Taka pętla przydaje się przy sprawdzaniu separatora ASCII, ale liczba obrotów nie odpowiada liczbie liter. W pętli po literale limit wynosi 256 bajtów po zastosowaniu filtrów. Dłuższy tekst podaj przez `input`.

## Kiedy można powtórzyć wynik

Napis w cudzysłowach jest znany podczas kompilacji. Możesz używać go wielokrotnie, także obok danych podanych przy uruchomieniu.

```aim
import "std:text"

let znak = remove_spaces(" * ")
print znak
print digits_only(input)
print znak
```
<!-- output: "*00742*" -->
<!-- input: "PL-007 42" -->

`input` jest jednym strumieniem. Możesz złożyć kilka filtrów i nadać wynikom nazwy. W całym programie wybierz jedno miejsce, które zużyje wejście. Może to być `print input`, `print` tekstu zależnego od wejścia albo pętla `for b in input`. Odczyt może też nastąpić wewnątrz funkcji, do której jawnie przekażesz tekst. Umieść odczyt lub wywołanie tej funkcji bezpośrednio na poziomie pliku lub w `fn main()`. Drugie odczytanie wejścia powoduje błąd kompilacji, również przez inną nazwę.

Nazwa nadana tekstowi przez `let` jest niezmienna. Możesz przekazać go do dowolnej liczby filtrów i własnych funkcji. Przekazywanie tekstu nie kopiuje strumienia. Funkcja z wynikiem `-> text` nie może go czytać w pętli ani wykonywać `print`, `learn` czy `teach`, również pośrednio. Operatory dodawania i porównania tekstów nie są dostępne w kodzie programu.

We wczesnym przykładzie na stronie wywołanie `remove_spaces()` samo czytało i wypisywało tekst. Ta pisownia pozostaje dostępna z ostrzeżeniem. Zastąp ją przez `print remove_spaces(input)` albo rozdziel obliczenie i wypisanie jak w pierwszym przykładzie. Tak samo zmień dwa pozostałe filtry.

## Jak działa print

Dla wejścia `A` poniższe zapisy dają różne wyniki.

| Fragment | Wynik | Dlaczego |
|---|---|---|
| `print input` | `A` | Kopiuje cały strumień. |
| `for b in input { print b }` | `A` | Sam bieżący bajt pętli trafia na wyjście bez przeliczania. |
| `for b in input { print b + 0 }` | `65` | Działanie daje liczbę, którą `print` zapisuje dziesiętnie. |
| `fn f(b: u8) { print b }` wywołana przez `for b in input { f(b) }` | `65` | Parametr funkcji jest zwykłą liczbą, nawet jeśli ma tę samą nazwę co bajt pętli. |

W kursie edytuj pole pod kodem. Zmiana tekstu podczas uruchamiania przerywa poprzednią próbę. Wybierz **Uruchom** ponownie. Wariant **Bajty** pozwala obejrzeć kodowanie. Przy ryzyku utraty danych edytor pozostawi dotychczasowy format. W przykładach liczbowych wybierz **Pola**. Na przykład w [termometrze](https://grzegorz2047.pl/aim-language/kurs.html#liczby-ujemne) podajesz `-2,3`. Po zmianie typów rekordu w kodzie wbudowany formularz nadal odpowiada pierwotnej lekcji.

## Uruchom i przetestuj lokalnie

Po [instalacji](cli.md) otwórz PowerShell w katalogu repozytorium. Skorzystaj z [filtr.aim](../demos/tekst17/filtr.aim), [odstepy.aim](../demos/tekst17/odstepy.aim) i [cyfry.aim](../demos/tekst17/cyfry.aim).

```powershell
.\.venv\Scripts\python.exe aim.py verify demos/tekst17/filtr.aim "A 1 2"
.\.venv\Scripts\python.exe aim.py test demos/tekst17/tekst.test.aim
.\.venv\Scripts\python.exe aim.py test demos/tekst17/filtr.aim demos/tekst17/filtr.test.csv
```

Pierwsze polecenie sprawdzi wynik `A12` w obu formatach z optymalizacją i bez niej. Następne dwa sprawdzą [funkcje i cały program](test-programu.md). Każde z nich powinno wypisać `8/8 zgodne`.

Aby zapisać model, uruchom poniższe polecenia. `build` zapisuje pliki obok źródła i zastępuje wcześniejsze wagi o tych samych nazwach. Kolejne wywołania `run` korzystają z gotowego modelu.

```powershell
.\.venv\Scripts\python.exe aim.py build demos/tekst17/filtr.aim
.\.venv\Scripts\python.exe aim.py run demos/tekst17/filtr.onnx "Ł ó d ź"
.\.venv\Scripts\python.exe aim.py run demos/tekst17/filtr.safetensors "Ł ó d ź"
```

Obie wersje zwrócą `Łódź`. Dla tekstu zawierającego np. `&`, `>` lub `%` pozostań przy bezpośrednim wywołaniu Pythona w PowerShell. [Skrypt aim.cmd](cli.md) dodatkowo przekazuje argumenty do powłoki Windows.
