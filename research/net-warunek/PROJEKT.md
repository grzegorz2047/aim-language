# Projekt: warunek `if` w programie `net`

Prototyp na gałęzi `claude/net-warunek`, od `main` = `4662387`. Bez PR i wydania.

## Po co

Mała sieć często zna odpowiedź już po kilku warstwach. Dziś trzeba wtedy trzech programów
i skryptu, który wybiera następny. Z `if` cała decyzja jest w jednym pliku `.aim` i jednym `.onnx`,
a ONNX Runtime liczy tylko wybraną gałąź.

## Składnia

```
let y = if pewnosc > prog { stan } else { reszta(stan) }

let z = if pewnosc >= prog {
    stan
} else {
    let a = matmul(stan, w)
    relu(a)
}
```

- Warunek to zawsze jedno porównanie dwóch nazw: `>` `>=` `<` `<=` `==`. Oba argumenty mają ten sam
  typ, a wynik jest jedną wartością bool. Próg zapisuje się wcześniej, na przykład
  `let prog = vector_f32(values=[0.9])`, albo jako wagę.
- Gałąź to zero lub więcej `let` i na końcu wynik: nazwa albo jedno działanie. Bez `return`, bo
  `return` kończy cały program.
- Jeśli gałąź ma `let`, zwraca ostatni z nich albo jedno działanie po nich. Sama nazwa z zewnątrz
  (`{ stan }`) też jest dozwolona. ONNX wymaga, żeby gałąź coś policzyła, więc powstaje `Identity`.
- `else` jest obowiązkowe. Bez niego nie byłoby wiadomo, co zwrócić.
- Każda nazwa w `net` występuje raz, także między gałęziami. To mocniejsze niż trzeba, ale
  wyklucza cieniowanie i łatwo to później złagodzić.

### Dlaczego nie psuje starych programów

`if` nie zostaje słowem zastrzeżonym. Dziś po `let y = if` może stać tylko `(`, `.` lub
`@ + - * /`. Nowy warunek zaczyna się od `if` i **nazwy**, a taki zapis był dotąd zawsze błędem.
`else` ma znaczenie tylko zaraz za `}` pierwszej gałęzi. Porównania nie dostają nazw działań
(nie ma `greater(a, b)`), bo zajęłyby nazwy istniejących funkcji `fn`. Reguły podziału tekstu na
znaki pozostają bez zmian, `>=` to `>` i `=` bez odstępu.

## Zapis w ONNX

Jeden `if` to dwa sąsiednie działania w głównym grafie: porównanie (`Greater`, `GreaterOrEqual`,
`Less`, `LessOrEqual`, `Equal`) i `If`. Wagi są wyłącznie w głównym grafie, gałęzie sięgają po nie
po nazwie. Nazwy tworzone przez AIM to `y__if`, `y__then`, `y__else`.

## Kontrola modelu

Pomysł przewodni: zanim cokolwiek policzymy, graf z `If` zostaje **spłaszczony**. Działania obu
gałęzi trafiają po kolei na jedną listę. Dzięki temu te same, istniejące kontrole obejmują je bez
wyjątków: jeden licznik działań, jedna suma rozmiarów, te same reguły dla `Conv`, `Gemm`, `Div`
i `Clip`, i to samo pytanie „czy ten wynik na coś wpływa”.

1. Budowa `If`: dokładnie `then_branch` i `else_branch`, jedno wejście (warunek), jedno wyjście.
   W gałęzi wolno mieć tylko działania, jedno wyjście i opisy typów. Wagi, `Constant`, wejścia,
   drugi `If` i pola nieznane są odrzucane.
2. Zakres nazw: gałąź widzi wejście, wagi, wcześniejsze wyniki i swoje własne. Odwołanie w przód,
   do drugiej gałęzi i powtórzona nazwa są odrzucane.
3. Kształty ustala ONNX na spłaszczonym grafie, z którego usunięto deklaracje. Deklaracje
   z pliku są potem tylko porównywane. Obie gałęzie muszą dać ten sam typ i wymiary.
4. Spłaszczenie jest poprawne tylko dlatego, że wcześniej sprawdzono punkt 2.

Porównanie bez `If` zaraz po nim jest nadal odrzucane tym samym komunikatem co dziś.

## `verify`

Struktura: ten sam spłaszczony porządek, a źródła argumentów ustalane w głąb, razem z nazwami
i wagami przechwyconymi w gałęziach. To wykrywa zmianę wagi z `else`, choćby żadna próba tam nie weszła.

Liczby, osobno dla wzorca i programu:

| Sesja | Co pokazuje |
|---|---|
| Kopia diagnostyczna z `If`, bez optymalizacji | wyniki działań głównych, warunek jako bool, znacznik wybranej gałęzi |
| Osobny graf bez `If` na każdą gałąź | wszystkie działania gałęzi, także niewybranej |
| Ten sam graf z samym wynikiem | potwierdzenie, że graf pomocniczy odtwarza prawdziwą gałąź |
| Kopia ze znacznikiem, pełna optymalizacja | gałąź wybrana w zwykłym użyciu |
| Niezmieniony graf, pełna optymalizacja | końcowy wynik, jak w zwykłym użyciu |

Znacznik to druga wartość zwracana przez `If` w kopii: prawda z `then`, fałsz z `else`. Musi być równy
warunkowi, a wynik `If` musi być równy wynikowi grafu pomocniczego wybranej gałęzi. Próba, w której
optymalizacja zmienia wybór (wartość tuż przy progu), nie jest zaliczana żadnej gałęzi.

- NaN w operandzie warunku zatrzymuje `verify` osobnym komunikatem. `run` zachowuje zasadę ONNX:
  każde porównanie z NaN jest fałszywe, więc sieć idzie w `else`.
- Gałąź policzona na siłę może dać NaN, nieskończoność albo błąd. To jest liczone osobno
  (`forced_undefined`) i nie jest błędem. W wybranej gałęzi obowiązuje dotychczasowa zasada: stop.
- Raport podaje liczbę prób w każdej gałęzi. Zero oznacza `complete: false` i zdanie o braku
  pełnego pokrycia.

## `convert`

Rozpoznaje dokładnie ten zapis: porównanie, zaraz po nim `If`. Dla programu z `if` nie wydziela
funkcji `fn`, a `--names` i `--names-template` odmawia. Bilans aktywacji liczy obie gałęzie, więc
jest górną granicą i raport to zaznacza.

## Odmowa zamiast zgadywania

`if` w `if`, `if` w `fn`, stała w gałęzi, liczba wprost w warunku, warunek złożony, `If` z warunkiem
innym niż porównanie, kilka wyników `If`, tryb `multi` (bez zmian, ma własne zasady).

## Pamięć

Bez `If` wszystko idzie dotychczasową drogą. Z `If` `verify` tworzy sesje jedna po drugiej: kopia
diagnostyczna, gałęzie, kopia ze znacznikami i zwykła sieć, najpierw dla wzorca, potem dla programu.
Każda sesja liczy od razu całą porcję prób i znika przed następną. Naraz istnieje więc najwyżej
jedna kopia wag gałęzi.

- **Kolejność błędów.** Próby są porównywane po kolei dopiero po policzeniu porcji. Sesja przerywa
  na pierwszej próbie z błędem, a następne liczą już tylko wcześniejsze próby. Zgłaszany błąd jest
  więc ten sam co przy liczeniu próba po próbie.
- **Zachowane wyniki to kopie.** Tablica z ONNX Runtime jest oknem na pamięć sesji i trzymałaby
  kopię wag także po usunięciu sesji.
- **Wielkość porcji.** Wyniki prób mieszczą się w największej z trzech wartości: 32 MiB, rozmiar wag
  sieci, suma kopii wag w gałęziach (licząc najwyżej 1 GiB). Dawniej te kopie i tak istniały naraz.
  Porcja ma też co najmniej 16 prób, o ile zmieszczą się w 256 MiB, a zawsze co najmniej jedną.
- **Limity.** Największa gałąź może użyć 1 GiB wag. Suma kopii we wszystkich porcjach to najwyżej
  64 GiB, a najmniejsza sesja liczy się jak 1 MiB. Gdy jedna porcja
  kopiuje ponad 1 GiB, liczą się wszystkie próby, a w pozostałych przypadkach najwyżej 16. Wszystko,
  co przyjmował dawny limit (1 GiB łącznie i 256 warunków), nadal przechodzi. Wyjątek to małe liczby
  całkowite zapisane w pliku oszczędniej niż w pamięci, bo liczy się teraz ich prawdziwy rozmiar.
- **Czego limit nie obejmuje.** Liczy kopie wag gałęzi, a nie czas tworzenia całej sieci. Plik z
  tysiącami drobnych wag w gałęziach i ogromnymi wynikami pośrednimi może liczyć się wiele minut,
  podobnie jak złośliwa sieć bez `if`.

`verify --require-branches` kończy się kodem 2, gdy któraś gałąź nie miała żadnej próby. Różnica
między sieciami ma pierwszeństwo i daje kod 1. Bez opcji brak pokrycia nie zmienia kodu.
