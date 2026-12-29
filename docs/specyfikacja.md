# AIM Language 24.0 — specyfikacja języka

[English](en/specyfikacja.md) · **Polski**

Ta specyfikacja opisuje programy, które czytają i wypisują bajty. Ich składnia i formaty modeli pozostają takie jak w 22.1. Programy `net` z wejściami tensorowymi mają osobny opis. [Składnia `net` i konwersja ONNX](onnx-net-23.md) pochodzą z 23.0, a [stałe `vector_f32` i archiwa GGUF](gguf-24.md) z 24.0. [Zmiany 22.2](aim-222.md) obejmują raportowanie testów i komunikaty kompilatora.

[Zmiany 22.1](aim-221.md) · [Wybór i pominięcia](wybor-221.md) · [Aktualizacja źródeł](aktualizacja-221.md) · [Dzień i miesiąc](daty-221.md) · [Minuty, testy i kontrola źródeł](testy-wiazan-221.md) · [Formularz offline](pakowanie-221.md)

Wersja schematu wiązania pozostaje równa 22, manifestu 19. Pole użytkownika typu `integer` przyjmuje również jednostkę `min` w skali 1. Pole `minute` oznacza godzinę w danym dniu i strefie. Pole wiązania może mieć `label` z niepustym podpisem dla formularza HTML.

[Wiązanie faktów z polami rekordu](paczka-22.md) · [Aktualizacja źródeł i lekcje](odswiez-22.md)

[Asystent i cele fact](fakty-21.md) · [Stan rozmowy i daty](rozmowa-21.md) · [Test rozmów oraz eksport](aim-21.md)

[Zakresy, skale i raw](miary-18.md) · [Import klasyfikatora i nauczyciela](nauka-18.md) · [Etapy 17.3–18.0](aim-18.md)

[Wejście, tekst i wypisywanie](std-text.md) · [Testy funkcji oraz programu](test-programu.md) · [Narzędzia i nauka z korekt](aim-17.md)

[Reguły i reprezentacja u24le](kolumny.md) · [Schemat, action, propose i ask](schemat.md) · [Profile decyzji](ewolucja.md)

W sekwencji i ramce `else if warunek { ... }` odpowiada zagnieżdżeniu `else { if warunek { ... } }`. Skalar rekordu `u24le` zajmuje trzy bajty o kolejnych wagach 1, 256 i 65 536. Opcjonalna deklaracja `action nazwa(pole: minimum..=maksimum) changes` wiąże 1–32 parametry skalarne z polami rekordu. W ramce `output 1` użyj `propose nazwa(r.pole)` lub `ask pole`. Potwierdzeniem zarządza aplikacja poza modelem.

[Operacje w rekordach AIM 11.2–12.0](adaptery.md) · [Deklaracja generation dla pakowania w AIM 13.0](pokolenia.md)


**AIM 7.0** · Plik rozpoczyna się od [pipeline](aim-7.0.md), [generate](generowanie.md) lub [raster](raster.md), jeśli tworzysz odpowiednio połączenie kroków, ograniczony generator lub tablicę pikseli. Wcześniejsze rodzaje programów działają bez zmian.

**AIM 6.0** · [Rekordy, funkcje, pętle i reguły wyboru](aim-6.0.md) oraz [rozpoznawanie z regułą kontrolną](odczyt.md) wprowadzają osobne rodzaje programów. Zacznij plik odpowiednio od `record` lub `recognize`.

**Format 5** · [Deklaracja planowania](aim-5.0.md) wypełnia cały plik. Poniżej zapis kolejności klauzul. Każdy średnik w klauzulach oraz po końcowym nawiasie jest opcjonalny. `nat` w tej deklaracji składa się z najwyżej dziesięciu cyfr ASCII o wartości do 4 294 967 295. Limit `workspace` w trybach `reference` i `exact` musi wynosić co najmniej 3061. Tryb `reference` nie przyjmuje propozycji.

```text
plan-program = "plan" id "{" "jobs" "24" [";"] "machines" "2" [";"]
               "minimize" "makespan" [";"] "mode" ("fast" | "reference" | "exact") [";"]
               "workspace" nat [";"] [proposal [";"]] "}" [";"] .
proposal     = "proposer" "from" string
             | "train" "proposer" "from" string "validate" string "seed" nat .
```

**Format 4** · Program z deklaracją `frame nazwa: [u8; F] output M { ... }` ma niezależne rekordy. Obowiązują [reguły ramek](ramki.md) i [obsługa porcji danych](aim-4.0.md). Poniższe rozdziały opisują programy sekwencyjne.

Program AIM przyjmuje ciąg bajtów i zwraca ciąg bajtów albo błąd. Kompilator koduje instrukcje w wagach sieci neuronowej. Może dołączyć klasyfikatory wczytane z plików lub wytrenowane na danych CSV. Podczas wykonania zmienia się stan programu. Od wersji 2.6 może on zawierać także parametry ostatniej warstwy uczonych klasyfikatorów. Wagi sterowania pozostają stałe.

Poniższe reguły określają zachowanie programu niezależnie od formatu wag. [Format modelu](format.md) opisuje wykonanie w SafeTensors i ONNX. Każdy przykład w tym dokumencie jest samodzielnym plikiem `.aim` w głównym katalogu projektu. Uruchom go przez `.\aim.cmd verify plik.aim` po [instalacji](cli.md). Dla przykładu z filtrem podaj także tekst, np. `.\aim.cmd verify plik.aim "A 1 2"`.

Od wersji 2.1 kompilator podaje też [ostrzeżenia o zapisie cyfr i dokładniejsze błędy parametrów](sprawdzanie.md). Pliki korzystające z nowych deklaracji modeli mają format 3.

## 1. Zapis źródła

Plik ma kodowanie UTF-8 z opcjonalnym BOM. Wielkość liter ma znaczenie. Białe znaki rozdzielają tokeny. Poza napisem znak `#` rozpoczyna komentarz do końca wiersza. Nowy wiersz nie kończy wyrażenia. Przy `let x = 5` wiersz `print x` i następujący po nim wiersz `-1` wypiszą `4`. Aby wypisać dwie liczby, użyj dwóch instrukcji `print`. Po instrukcji, imporcie lub deklaracji można dopisać średnik.

| Symbol | Znaczenie |
|---|---|
| `id` | Nazwa zaczynająca się od litery Unicode lub `_`. Dalej dopuszczalne są litery, cyfry i `_`. Przykłady to `licznik`, `żółty` i `_x2`. Nazwy porównuje się bez normalizacji tekstu. |
| `nat` | Co najmniej jedna cyfra dziesiętna ASCII `0–9` lub inna cyfra dziesiętna Unicode. Od 2.1 cyfry spoza ASCII powodują ostrzeżenie. W wyrażeniu liczbowym wartość literału przed zastosowaniem minusa wynosi najwyżej 2⁶⁴ − 1. |
| `napis` | Napis w podwójnych cudzysłowach z regułami ucieczki JSON, np. `"A\n"`. Po odkodowaniu musi być poprawnym tekstem UTF-8. |
| `typ` | `bool`, `u1`…`u64` lub `i2`…`i64`. |

Nazwy `let`, `true`, `false`, `if`, `else`, `for`, `in`, `input` i `print` są zastrzeżone. Inne słowa składniowe są rozpoznawane w kontekście. Unikaj ich jako nazw. Funkcja nie może nazywać się `fn`, `return` ani `wrap`. Dla modeli i zespołów zastrzeżone są również `main`, `while` i `len`.

## 2. Struktura programu i moduły

W gramatyce EBNF cudzysłowy oznaczają dosłowne tokeny, nawiasy kwadratowe część opcjonalną, klamry dowolną liczbę powtórzeń, a pionowa kreska wybór. Reguły typów i miejsc użycia zawężają tę gramatykę.

```ebnf
plik        = { ( definicja | instrukcja ) [ ";" ] }
modul       = { definicja [ ";" ] }
definicja   = "import" napis | funkcja | model | zespol | trening
funkcja     = [ "immutable" ] "fn" id "(" [ parametr { "," parametr } ] ")" [ "->" typWyniku ] blok
typWyniku   = typ | "text"
parametr    = id ":" ( typWyniku | typTablicy )
typTablicy  = "[" typ ";" nat "]"
blok        = "{" { instrukcja [ ";" ] } "}"
instrukcja  = "let" ( id [ ":" typ ] "=" wartosc | tablica | para )
            | id [ "[" liczba "]" ] "=" wartosc
            | para | wywolanie | "return" [ wartosc | tekst ]
            | "let" id [ ":" "text" ] "=" tekst
            | "print" ( tekst | liczba )
            | "if" warunek blok [ "else" blok ]
            | "while" warunek [ "limit" nat ] blok
            | "for" id "in" tekst blok
            | "learn" wywolanie "=" liczba
            | "teach" id "from" wywolanie "threshold" nat
tekst       = napis | "input" | id | wywolanie | "(" tekst ")"
para        = "(" id "," id ")" "=" wywolanie
tablica     = id ":" typTablicy "=" "[" wartosc ( ";" nat | { "," wartosc } ) "]"
```

**Punkt wejścia.** Wykonanie zaczyna się od pierwszej instrukcji na poziomie pliku głównego. Zamiast takich instrukcji można zdefiniować `fn main() { … }`. Wtedy AIM automatycznie wywołuje tę procedurę raz, a na poziomie pliku dopuszcza wyłącznie definicje. Jawne wywołanie `main` jest błędem.

**Tekst.** W programie sekwencyjnym `import "std:text"` udostępnia trzy [filtry tekstowe](std-text.md). Każdy przyjmuje jeden tekst i zwraca tekst. `let` wiąże niezmienną nazwę z tekstem bez odczytu ani wypisania. Literały tekstowe można wykorzystać wielokrotnie. Gdy wyrażenie zależy od `input`, kompilator łączy filtry w pojedynczą pętlę w miejscu odczytu. Drugi odczyt tego samego strumienia jest błędem. Od 17.2 `text` można podać jako typ parametru, wyniku funkcji i nazwy w `let`. Tablica tekstów jest niedozwolona. Prefiks `std:` zarezerwowano dla wbudowanych modułów.

```aim
import "std:text"

let kod = remove_spaces(input)
print kod
```
<!-- output: "A12" -->
<!-- input: "A 1 2" -->

**Zgodność.** Stary samodzielny zapis bez argumentu, np. `remove_spaces()`, jest przestarzały. Z ostrzeżeniem kompiluje się jak `print remove_spaces(input)`.

**Testy funkcji.** [Osobny plik testów](test-programu.md) przekazuje się poleceniu `aim test` bez CSV. Składa się z importów, po których występuje co najmniej jeden nazwany test. Reguła `test` w gramatyce warunków poniżej dotyczy wyłącznie warunków programu.

```ebnf
zestaw      = { "import" napis [ ";" ] } przypadek { przypadek }
przypadek   = "test" napis [ tabela ] "{" asercja { asercja } "}" [ ";" ]
tabela      = "(" id ( [ "," ] | "," id { "," id } ) ")" "in"
              "[" wiersz { "," wiersz } [ "," ] "]"
wiersz      = literal | "(" literal ( [ "," ] | "," literal { "," literal } ) ")"
asercja     = "assert" proba "==" ( literal | id ) [ ";" ]
proba       = id "(" [ dane { "," dane } ] ")"
dane        = literal | id | proba
literal     = napis | "true" | "false" | [ "-" ] nat | status
status      = "!" ( "-1" | "1" | "2" | "3" | "4" | "5" )
```

Wiersz musi mieć dokładnie tyle wartości, ile jest kolumn. Sam literał bez nawiasów jest dozwolony dla pojedynczej kolumny. Każda kolumna musi wystąpić w asercji. Status jest dozwolony tylko jako oczekiwany wynik, również poprzez kolumnę. Przy kilku argumentach tekstowych każda pozycja kolejno trafia na wejście modelu, a pozostałe są literałami. Wszystkie przebiegi jednej asercji w danym wierszu składają się na jedno sprawdzenie.

**Import.** `import "lib/pixels.aim"` włącza definicje z lokalnego [modułu](moduly.md) oraz jego zależności. Moduł ma rozszerzenie `.aim` i nie może zawierać `main` ani instrukcji na poziomie pliku. Ścieżki względne do modułów, modeli i danych CSV liczą się od katalogu pliku zawierającego daną ścieżkę. Są to niepuste napisy bez znaków sterujących. Używaj separatora `/` lub `\\`. Ten sam moduł po rozwiązaniu ścieżki jest włączany tylko raz. Cykl importów jest błędem.

**Nazwy.** Funkcje, modele i zespoły mają wspólną przestrzeń nazw obejmującą wszystkie włączone pliki. Ich definicje mogą występować w dowolnej kolejności, wyłącznie na poziomie pliku. Zmienna wymaga inicjalizacji przy deklaracji i jest widoczna od deklaracji w swoim programie głównym lub funkcji. `let` jest dozwolone bezpośrednio na poziomie pliku głównego lub w ciele funkcji, poza blokami warunków i pętli. W tym samym zakresie nazwy parametrów i zmiennych muszą być unikalne.

```aim
import "examples/modules/frame.aim"
import "examples/modules/decision.aim"

fn main() {
    let pixel: [u8; 3] = [230, 32, 55]
    if complete(pixel, 3) { decide(pixel) }
}
```
<!-- output: "2\n" -->

Dla tych danych `complete` sprawdza, czy tablica zawiera trzy składowe. `decide` wypisuje numer klasy `2` i koniec wiersza. [Przewodnik po modułach](moduly.md) wyjaśnia działanie obu funkcji i progu 80.

## 3. Wyrażenia i typy

```ebnf
wartosc     = liczba | warunek | "wrap" "(" liczba ")"
liczba      = iloczyn { ( "+" | "-" ) iloczyn }
iloczyn     = atom { ( "*" | "/" | "%" ) atom }
atom        = nat | "-" atom | "(" liczba ")" | "len" "(" id ")"
            | id [ "[" liczba "]" ] | wywolanie
warunek     = koniunkcja { "||" koniunkcja }
koniunkcja  = test { "&&" test }
test        = [ "!" ] ( "true" | "false" | id [ "[" liczba "]" ] | wywolanie
            | "(" warunek ")" | liczba porownanie ( liczba | napis ) )
porownanie  = "==" | "!=" | "<" | "<=" | ">" | ">="
wywolanie   = id "(" [ argument { "," argument } ] ")"
argument    = liczba | warunek | id | tekst
```

**Liczby.** Typ `uN` obejmuje od 0 do 2ᴺ − 1. Typ `iN` obejmuje od −2ᴺ⁻¹ do 2ᴺ⁻¹ − 1. Nawiasy grupują liczby lub warunki. Kolejność wiązania od najsilniejszego to minus jednoargumentowy, `* / %`, `+ -`, jedno porównanie, negacja `!`, `&&`, `||`. Działania dwuargumentowe o równym priorytecie są wykonywane od lewej do prawej. Zapis `!x < y` znaczy `!(x < y)`.

**Zakresy.** Kompilator przyjmuje dokładną wartość literału i pełny zakres typu zmiennej. Warunek `if` nie zawęża statycznego zakresu. Poniższe reguły dotyczą lewego argumentu `[a,b]` i prawego `[c,d]`. W tabeli `floor` oznacza zaokrąglenie w dół.

| Działanie | Zakres wyniku | Ograniczenia |
|---|---|---|
| `+` | `[a+c, b+d]` | Oba argumenty są całkowite. |
| `-` | `[a-d, b-c]` | Jednoargumentowe `-x` działa jak `0-x`. |
| `*` | `[a*c, b*d]` | Oba zakresy muszą się mieścić w 0…255. |
| `/` | `[floor(a/d), floor(b/max(1,c))]` dla `d > 0` | Oba zakresy muszą się mieścić w 0…255. Wynik to iloraz całkowity. |
| `%` | `[0, min(b,d-1)]` dla `d > 0` | Oba zakresy muszą się mieścić w 0…255. Wynik to reszta z dzielenia. |

Podczas wykonania `/` i `%` przy zerowym dzielniku zwracają błąd ze statusem 3. Dotyczy to także literału `0`. Gdy `d = 0`, kompilator używa do sprawdzenia typów zakresu `[0,b]` dla ilorazu i `[0,0]` dla reszty. Żadna z tych operacji nie może wtedy zakończyć się sukcesem, lecz jej wykonanie może zostać pominięte przez warunek.

```aim
let a: u8 = 17
let b: u8 = 5
let iloczyn = a * b
if b != 0 && a % b > 0 {
    print iloczyn
    print " "
    print a / b
    print " "
    print a % b
}
```
<!-- output: "85 3 2" -->

**Przypisanie liczby.** Przy `let` bez typu kompilator wybiera najmniejszą szerokość mieszczącą cały zakres, ze znakiem, jeśli dolna granica jest ujemna. Wynik może mieć więcej niż 64 bity. Przykładowo dla dwóch `u8` suma wymaga `u9`, różnica `i9`, a iloczyn `u16`. Kolejne działanie podlega tym samym regułom. Przykładowo `a * b / 2` dla zmiennych `u8` jest błędem kompilacji, ponieważ zakres iloczynu wykracza poza 0…255.

Cały zakres źródła musi mieścić się w typie celu, także dla argumentu liczbowego i wyniku funkcji. Jawne `wrap(e)` zachowuje najmłodsze N bitów wartości `e`. Dla `iN` interpretuje je w kodzie uzupełnień do dwóch. `wrap` może stanowić całą prawą stronę zapisu do liczby o znanym typie, w tym inicjalizator elementu tablicy, albo cały wynik liczbowego `return`.

```aim
let x: i8 = 127
x = wrap(x + 1)
print x
```
<!-- output: "-128" -->

**Logika.** Warunek ma typ `bool`. Liczba wymaga jawnego porównania. Nie ma niejawnej konwersji między `bool` i liczbą. Po lewej stronie `&&` wartość `false` kończy obliczanie tej koniunkcji. Po lewej stronie `||` wartość `true` kończy obliczanie tej alternatywy. Pominięta część przechodzi kontrolę składni i typów. Nie wykonuje się w niej żadne wywołanie funkcji, sprawdzenie dynamicznego indeksu ani dzielenie. [Przewodnik po operatorach](operatory.md) pokazuje więcej przykładów.

```aim
let n: u8 = 0
if n == 0 || 100 / n > 10 { print "ok" }
```
<!-- output: "ok" -->

## 4. Funkcje i sterowanie

- Argumenty są obliczane od lewej do prawej. Liczby i flagi są przekazywane przez wartość, tablice przez dostęp do odczytu. Teksty zachowują powiązanie ze źródłem i opisem filtrów. Liczba argumentów i ich typy muszą odpowiadać parametrom. Funkcje nie widzą zmiennych programu głównego. Każde wywołanie ponownie inicjalizuje zmienne lokalne. Rekurencja bezpośrednia i pośrednia jest zabroniona, również między modułami.
- Wybór gałęzi `return` dla wyniku `text` następuje w chwili wywołania. Funkcja z takim wynikiem oraz wyrażenia obliczające jej argumenty nie mogą wypisywać, wykonywać `learn` ani `teach` czy zużywać wejścia. Ciało funkcji zwracającej tekst nie może też iterować po tekście. Wyrażenie wyniku może zawierać do 256 wariantów po rozwinięciu zagnieżdżonych wywołań.
- Funkcja z `-> typWyniku` musi zwrócić wartość zgodną z deklaracją na każdej ścieżce i jej wynik musi zostać użyty. `return` natychmiast kończy wywołanie. Samo wystąpienie `return` w pętli nie wystarcza do zapewnienia wyniku. Procedurę bez `->` wywołuje się jako instrukcję. Kończy ją koniec ciała albo `return` bez wartości, po którym należy zamknąć blok lub użyć średnika.
- `if` wykonuje blok dla prawdziwego warunku lub opcjonalny blok `else` dla fałszywego.
- `while` sprawdza warunek przed każdym wykonaniem ciała. Domyślny limit wynosi 256, jawny `limit K` dopuszcza 0…65535. Po K obrotach kolejny prawdziwy warunek powoduje błąd. Fałszywy kończy pętlę normalnie. Pętle `while` można zagnieżdżać.

## 5. Tablice

Tablica ma od 1 do 256 elementów jednego typu skalarnego. Inicjalizator podaje dokładnie tyle wartości lub jedną wartość i liczbę powtórzeń. W zapisie `[e; N]` wyrażenie `e` jest obliczane raz. `len(a)` jest stałą równą długości tablicy. Funkcja użytkownika `len` z jednym parametrem tablicowym jest zabroniona.

Parametr `a: [typ; N]` wymaga nazwy całej tablicy o dokładnie tym typie elementów i długości. Funkcja może odczytywać bieżące elementy i przekazywać tablicę dalej. Zapis do parametru tablicowego jest błędem kompilacji. Pojedynczy element `a[i]` można przekazać jako argument skalarny. Funkcja nie może zwracać tablicy.

Indeks musi być liczbą całkowitą z zakresu od zera do `len(a) - 1`. Odczyt i zapis używają tych samych granic. Niepoprawny indeks o wartości znanej statycznie jest błędem kompilacji. Dla indeksu dynamicznego sprawdzenie następuje podczas wykonania.

```aim
fn first_positive(a: [u4; 3]) -> u4 {
    let i: u2 = 0
    while i < len(a) limit 3 {
        if a[i] > 0 { return a[i] }
        i = wrap(i + 1)
    }
    return 0
}

let values: [u4; 3] = [0, 7, 5]
print first_positive(values)
```
<!-- output: "7" -->

## 6. Wejście i wyjście

`print input` kopiuje całe wejście. Ta instrukcja i `print` wyniku filtra zależnego od `input` podlegają temu samemu ograniczeniu co `for b in input`. Dozwolony jest tylko jeden odczyt w programie głównym.

Własna funkcja otrzymuje tekst przez parametr, np. `s: text`. `for b in s` lub `print s` może odczytać przekazany strumień, jeśli wywołanie znajduje się poza pętlą i blokiem warunkowym. Kompilator liczy takie odczyty również przy przekazywaniu tekstu przez kolejne funkcje. `for` po literale lub wyniku jego filtrowania ma limit 256 bajtów UTF-8. Obowiązuje ten sam zakres `u8` niezależnie od treści napisu. Zmienna pętli jest widoczna dopiero w jej ciele. Wyrażenie po `in` nie może się do niej odwoływać.

Pętla `for b in input` jest opcjonalna. Może wystąpić tylko raz, bezpośrednio na poziomie programu głównego lub w `main`. Przechodzi po bajtach w kolejności wejściowej. Dla pustego wejścia pomija ciało. Bieżący bajt `b` jest dostępny tylko wewnątrz pętli i ma zakres `u8`. Po lewej stronie porównania pozwala użyć po prawej napisu kodującego dokładnie jeden bajt, np. `b == "A"`. Dla `b == stała` i `b != stała` literał liczbowy musi mieścić się w zakresie 0…255.

`print` dopisuje wynik bez separatora i bez końca wiersza. Napis daje bajty UTF-8, liczba daje cyfry dziesiętne ASCII z ewentualnym minusem, a sam bieżący bajt pętli daje jeden surowy bajt. `print b + 0` wypisuje wartość liczbową. Zwykła zmienna lub parametr `u8` też jest liczbą, więc po przekazaniu bajtu `A` do `fn f(b: u8) { print b }` wynikiem będzie `65`. Aby wypisać flagę, wybierz napis za pomocą `if`.

```aim
for b in input {
    print b
    print "="
    print b + 0
    print "\n"
}
```
<!-- output: "A=65\nB=66\n" -->
<!-- input: "AB" -->

### Przetwarzanie porcjami

Każde niezależne uruchomienie zaczyna się od stanu początkowego. W [trybie strumieniowym](strumienie.md) kolejne porcje jednego wejścia współdzielą stan. Granica porcji nie kończy pętli po wejściu. Pusta porcja bez znacznika końca nie wykonuje kroku. Po przekazaniu wszystkich bajtów należy oznaczyć koniec wejścia przez `final = true`, także gdy ostatnia porcja jest pusta. Program może się wcześniej zatrzymać, np. przez `return` z `main`.

Dla tego samego modelu i tych samych bajtów pomyślne wykonanie daje ten sam połączony wynik przy dowolnym podziale na porcje. Status 0 przy `halted = false` oznacza oczekiwanie na dalsze dane, przy `halted = true` zakończenie sukcesem. Po błędzie lub zatrzymaniu kolejny niezależny strumień wymaga ponownego stanu początkowego. Stanów nie należy przenosić między różnymi modelami ani wersjami wag.

SafeTensors zachowuje te same tensory dla obu trybów. Eksport ONNX z `--stream` dodaje wejścia `state` i `final` oraz wyjścia `state_out` i `halted`. [Interfejs ONNX](strumienie.md#protokół-onnx-bez-aim) opisuje przekazywanie stanu i obsługę końca wejścia.

## 7. Klasyfikatory, zespoły i trening

```ebnf
model       = [ "immutable" | "adaptive" ] "model" id ( "from" napis | "{" "input" nat [ ";" ]
              { "hidden" nat "relu" [ ";" ] } "output" nat [ ";" ] "}" )
zespol      = "ensemble" id "=" "[" id "," id { "," id } "]"
trening     = "train" id "from" napis "{" { opcja [ ";" ] } "}"
opcja       = "epochs" nat | "learning_rate" nat [ "." nat ]
            | "seed" nat | "validate" napis
            | "classes" "[" napis "," napis { "," napis } "]"
```

**Model.** `model … from` ładuje lokalny klasyfikator SafeTensors lub ONNX. Akceptowany jest [łańcuch warstw gęstych](modele.md#jak-przygotować-własny-klasyfikator) z wagami `float32`, aktywacją ReLU między warstwami i surowymi wynikami klas na wyjściu. Dopuszczalne są 1…256 wejść i 2…256 klas wyjściowych. Można pominąć warstwy ukryte lub podać do siedmiu, każdą o szerokości 1…256. Obowiązuje to także dla modeli deklarowanych lokalnie.

**Wywołanie.** Dla N wejść przekaż N wyrażeń liczbowych o zakresach mieszczących się w 0…255 albo jedną tablicę typu `[u8; N]`. Elementy tablicy odpowiadają cechom w kolejności indeksów od zera. Kolejność cech ustala autor modelu. Nazwy zmiennych i parametrów funkcji nie przestawiają automatycznie argumentów.

**Predykcja.** Wynik to indeks klasy od 0 do `C - 1` dla C klas. Wygrywa największy wynik, a przy remisie najniższy indeks. Zapis `let (id, p) = modelName(...)` zwraca dodatkowo ocenę 0…100 w typie `u7`. Bez `let` obie zmienne liczbowe muszą już istnieć, mieć różne nazwy i mieścić odpowiednie zakresy wyników.

**Zespół.** `ensemble` wymaga co najmniej dwóch różnych nazw modeli o tej samej liczbie wejść i klas. Zagnieżdżanie zespołów jest zabronione. Wszystkie modele zespołu mają identyczne opisy cech i klas, łącznie z kolejnością, albo wszystkie są bez opisu. W drugim przypadku zgodność znaczenia i kolejności danych zapewnia autor programu.

Pojedyncza sieć wybiera klasę na podstawie logitów. Zespół uśrednia rozkłady softmax wszystkich członków po klasach, z równymi wagami. Ocena to `floor(100 × p + 0,5)` dla największej wartości rozkładu pojedynczej sieci lub średniej zespołu. Softmax jest obliczany w `float64` po odjęciu maksimum. Różnice zaokrągleń logitów `float32` mogą wpływać na decyzje blisko granicy klas. Wartość oceny nie gwarantuje określonej trafności na nowych danych.

```aim
model a from "examples/models/color.safetensors"
model b from "examples/models/color_alt.safetensors"
ensemble mix = [a, b]
let rgb: [u8; 3] = [128, 128, 128]
let (label, score) = mix(rgb)
if score >= 80 { print label } else { print "nie wiem" }
```
<!-- output: "nie wiem" -->

**Uczenie.** Lokalna definicja architektury wymaga dokładnie jednego bloku `train` o tej samej nazwie. Importowanego klasyfikatora i zespołu nie można trenować. Opcje podaje się w dowolnej kolejności, każdą najwyżej raz. Trening kończy się przed wykonaniem programu.

| Opcja | Dopuszczalne wartości |
|---|---|
| `epochs` | Wymagana liczba całkowita 1…100 000. |
| `learning_rate` | Wymagana liczba większa od zera i nie większa niż 1. Część ułamkową oddziela kropka. |
| `seed` | Liczba całkowita 0…2³² − 1, domyślnie 42. |
| `validate` | Ścieżka do innego pliku CSV, używanego tylko do oceny. |
| `classes` | Lista dokładnie C nazw klas w kolejności od klasy 0 do `C - 1`. Wymaga nagłówka CSV. |

[Dane treningowe](trening.md#przygotowanie-własnych-plików-csv) to 1…100 000 rekordów CSV w UTF-8. Każdy rekord zawiera N wartości wejść 0…255 i numer klasy w ostatniej kolumnie. Separatorem jest przecinek. Opcjonalny nagłówek wymaga unikalnych, niepustych nazw i ostatniego pola `label`. Trening wymaga próbek wszystkich klas. Walidacja ma ten sam układ kolumn i taki sam nagłówek lub oba pliki go pomijają. Zbiór walidacyjny może pomijać klasy.

```aim
model rgb { input 3 hidden 12 relu output 6 }
train rgb from "examples/data/colors.csv" {
    epochs 250
    learning_rate 0.5
    classes ["czarny", "biały", "czerwony", "zielony", "niebieski", "żółty"]
    validate "examples/data/colors_test.csv"
}
print rgb(42, 71, 238)
```
<!-- output: "4" -->

**Opis cech i klas.** Gdy podano `classes`, kompilator dołącza nazwy cech z nagłówka treningowego CSV oraz nazwy klas z kodu. Każda nazwa musi zawierać 1…128 znaków drukowalnych, bez białych znaków na początku i końcu. Nazwy muszą być unikalne w obrębie swojej listy. Nazwa `label` jest zastrzeżona dla ostatniej kolumny CSV. Bez `classes` lokalnie trenowany klasyfikator pozostaje bez opisu, nawet jeśli CSV zawiera nagłówek. Import z pliku zachowuje opis, gdy jest obecny.

Opis pozwala [ocenić](ocena.md) konkretną sieć w programie i [wymienić jej wagi](wymiana.md) w nowym pliku bez przebudowy logiki. Wymiana wymaga zgodności nazw i kolejności cech oraz klas, typów i rozmiarów wszystkich warstw. Dotyczy wszystkich odwołań do tej samej sieci, również w zespołach. Sprawdź ponownie działanie reguł korzystających z jej wyników.

**Trening referencyjny.** Kompilator standaryzuje cechy na danych treningowych i wykonuje jeden krok spadku gradientowego na epokę dla średniej entropii krzyżowej. Standaryzacja jest włączona w pierwszą warstwę. Ziarno ułatwia powtarzanie treningu, lecz nie gwarantuje identycznych bitowo wag na różnych platformach.

## 8. Błędy i limity

Błędy składni, nieznane nazwy, niezgodność typów lub zakresów, nieprawidłowe zależności i przekroczenie limitów kompilacji zatrzymują tworzenie programu. Kompilator sprawdza również nieużywane definicje funkcji. Niewywoływane funkcje nie powiększają sieci ani jej budżetu kroków.

| Status wykonania | Znaczenie |
|---:|---|
| 0 | Sukces albo oczekiwanie na kolejną porcję. Dopuszczalny jest pusty wynik. |
| 1 | Indeks dynamiczny poza tablicą. |
| 2 | Warunek `while` nadal prawdziwy po wyczerpaniu limitu. |
| 3 | Dzielenie lub modulo przez zero. |
| 4 | Błędna etykieta przekazana do `learn`. |
| 5 | Uczona sieć wygenerowała wynik poza zakresem `float32`. |
| −1 | Wyczerpany budżet kroków bez wymaganego zatrzymania albo przejścia do kolejnej porcji. |

Przy wykonaniu jednorazowym i domyślnym wykonaniu porcjami w CLI błąd unieważnia cały wynik, także bajty wypisane wcześniej. Przy `--live` oraz bezpośrednim odbieraniu kolejnych porcji z modelu błąd unieważnia bieżącą porcję. Odbiorca może już mieć bajty z wcześniejszych udanych porcji.

Zwykły graf ONNX bez `while`, dynamicznego indeksowania, dzielenia i modulo może nie mieć osobnego wyjścia statusu. Graf strumieniowy zwraca status zawsze. Status modelu i kod zakończenia procesu to odrębne wartości. Polecenie `aim run` zwraca kod procesu 1 przy błędzie wykonania programu.

### Limity kompilatora referencyjnego

| Zasób | Maksimum |
|---|---:|
| Głębokość łańcucha importów | 64 |
| Zagnieżdżenie bloków i wyrażeń | Po 64 poziomy |
| Stan programu `H` | 8192 elementy |
| Warstwa ReLU sterująca programem `R` | 32 768 neuronów |
| Składniki połączeń `W` i `V` przed sumowaniem powtórzeń | 1 000 000 |
| Gęste tensory `h0`, `W`, `b`, `V` liczone jako `float32` | 32 MiB |
| Adresy argumentów i miejsca wywołań klasyfikatorów | 32 MiB |
| Plik pojedynczego importowanego klasyfikatora | 8 MiB |
| Budżet kroków na bajt lub znacznik końca wejścia | 10 000 000 |

Przy rozwijaniu wywołania funkcji kompilator uwzględnia otaczające bloki, wyrażenia i wywołania w limicie zagnieżdżenia. Sprawdza strukturę sieci przed optymalizacją i treningiem. [Przewodnik po większych programach](skalowanie.md) pokazuje, jak zmniejszyć liczbę połączeń i rozmiar stanu.

Budżet `B` jest zapisany w `steps_per_token`, a gdy tego pola nie ma, wynosi `H`. Dla N bajtów granica wykonania jednorazowego to `B × (N + 1)`. Dla porcji N bajtów granica wynosi `B × N`, powiększone o `B` tylko przy znaczniku końca wejścia. Kompilator uwzględnia limity pętli zagnieżdżonych.

## 9. Uczenie w trakcie wykonania i reguły aktualizacji

- Przed `model` można umieścić `adaptive` albo `immutable`. Program może uczyć wyłącznie modelu `adaptive`. Instrukcja `learn nazwa(argumenty) = etykieta` przyjmuje te same argumenty co zwykła predykcja, w tym cały wektor. Etykieta jest wyrażeniem o zakresie mieszczącym się w 0…255. Stała spoza zbioru klas jest błędem kompilacji. Dla pozostałych błędnych etykiet następuje zatrzymanie ze statusem 4.
- Każde wykonanie instrukcji koryguje błędną decyzję według [reguły aktualizacji ostatniej warstwy](algorytm-uczenia.md). Następne wywołania tego modelu, również w zespołach, korzystają z nowych wag. Polecenie nie wypisuje wyniku. Stan poszczególnych strumieni pozostaje rozdzielony. Nieprawidłowy wynik liczbowy uczonej warstwy zatrzymuje program ze statusem 5.
- Instrukcja `teach uczeń from nauczyciel(argumenty) threshold N` oblicza argumenty raz i wykonuje predykcję nauczyciela. Jeśli ocena po zaokrągleniu jest co najmniej równa N, ten sam wektor i numer klasy trafiają do `learn`. N jest stałą całkowitą z zakresu 0…100. Nauczyciel może być zespołem. Uczeń nie może należeć do niego ani uczyć sam siebie. Wszyscy uczestnicy wymagają zgodnego opisu cech i klas.
- `immutable fn` wyklucza bezpośrednie i pośrednie zależności od modeli innych niż `immutable`, w tym aktualizacje. Argumenty wywołującego pozostają danymi wejściowymi. Reguła dotyczy też importowanych definicji. [Przewodnik](niezmienne.md) opisuje stosowanie ograniczeń przy wymianie wag.
- Odczyt samych predykcji nie powoduje korekt. Program startuje z wagami w pliku, chyba że podano zapisany stan. Po zakończeniu bieżący stan można zachować przez API. Zmiana początkowych parametrów w nowej kopii wymaga osobnego kroku, np. [promote](promocja.md).

## 10. Zgodność z AIM 1.0

- Programy w [składni AIM 1.0](https://github.com/grzegorz2047/aim-language/blob/v1.0/docs/specyfikacja.md) zachowują reguły obliczeń i obsługi wejścia. Bez nowych opcji dotychczasowe wywołania skalarne i modele bez opisów klas pozostają dozwolone. [Testy zgodności](../conformance/README.md) porównują bajty wyjścia i statusy.
- Wykonawca 2.0 czyta programy SafeTensors i ONNX z wersji 1.0. Plik SafeTensors można przekazywać do wykonawcy strumieniowego. Dla porcjowania wejścia przez ONNX zbuduj graf ponownie z `--stream`.
- Dla programów do 2048 neuronów ReLU mieszczących się w budżecie gęstych tensorów kompilator domyślnie zachowuje gęsty zapis. Po przekroczeniu któregoś progu domyślnie stosuje [zapis rzadki](rzadkie-wagi.md). Opcja `--layout auto` porównuje rozmiary dostępnych reprezentacji osobno dla obu formatów. Wymuszenie `--layout dense` podlega limitowi 32 MiB.
- Wykonawca 1.0 nie obsługuje rzadkich tensorów SafeTensors ani interfejsu strumieniowego. Do wdrożenia nowych programów używaj wykonawcy zgodnego z wersją ich formatu. Zgodność wyników nie wymaga identycznego układu ani liczby wag.
