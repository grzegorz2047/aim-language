# AIM Language 1.0 — specyfikacja języka

Program AIM przyjmuje skończony ciąg bajtów i zwraca ciąg bajtów albo błąd. Kompilator zamienia kod na model neuronowy. Może przy tym dołączyć gotowe klasyfikatory lub wytrenować je z danych. Każde uruchomienie zaczyna się od początkowego stanu programu. Wykonanie nie zmienia wag.

Poniższe reguły określają składnię i zachowanie programu. Limity kompilatora referencyjnego opisano osobno na końcu. Każdy przykład jest samodzielnym plikiem `.aim` w głównym katalogu repozytorium.

## 1. Zapis źródła

Plik ma kodowanie UTF-8 z opcjonalnym BOM. Wielkość liter ma znaczenie. Białe znaki rozdzielają tokeny. Poza napisem znak `#` rozpoczyna komentarz do końca wiersza. Nowy wiersz nie kończy wyrażenia. Po instrukcji lub deklaracji można dopisać średnik.

| Symbol | Znaczenie |
|---|---|
| `id` | Nazwa zaczynająca się od litery Unicode lub `_`. Dalej dopuszczalne są litery, cyfry i `_`. Przykłady to `licznik`, `żółty` i `_x2`. Nazwy porównuje się bez normalizacji tekstu. |
| `nat` | Co najmniej jedna cyfra dziesiętna. W wyrażeniu liczbowym wartość literału przed zastosowaniem minusa wynosi najwyżej 2⁶⁴ − 1. |
| `napis` | Napis w podwójnych cudzysłowach z regułami ucieczki JSON, np. `"A\n"`. Po odkodowaniu musi być poprawnym tekstem UTF-8. |
| `typ` | `bool`, `u1`…`u64` lub `i2`…`i64`. |

Nazwy `let`, `true`, `false`, `if`, `else`, `for`, `in`, `input` i `print` są zastrzeżone. Inne słowa składniowe są rozpoznawane w kontekście. Unikaj ich jako nazw. Funkcja nie może nazywać się `fn`, `return` ani `wrap`. Dla modeli i zespołów zastrzeżone są również `main`, `while` i `len`.

## 2. Struktura programu

W skróconej gramatyce EBNF cudzysłowy oznaczają dosłowne tokeny, nawiasy kwadratowe część opcjonalną, klamry dowolną liczbę powtórzeń, a pionowa kreska wybór. Reguły typów i miejsc użycia zawężają tę gramatykę.

```ebnf
plik        = { definicja [ ";" ] | instrukcja [ ";" ] }
definicja   = funkcja | model | zespol | trening
funkcja     = "fn" id "(" [ parametr { "," parametr } ] ")" [ "->" typ ] blok
parametr    = id ":" typ
blok        = "{" { instrukcja [ ";" ] } "}"
instrukcja  = "let" ( id [ ":" typ ] "=" wartosc | tablica | para )
            | id [ "[" liczba "]" ] "=" wartosc
            | para | wywolanie | "return" [ wartosc ]
            | "print" ( napis | liczba )
            | "if" warunek blok [ "else" blok ]
            | "while" warunek [ "limit" nat ] blok
            | "for" id "in" "input" blok
para        = "(" id "," id ")" "=" wywolanie
tablica     = id ":" "[" typ ";" nat "]" "=" "[" wartosc ( ";" nat | { "," wartosc } ) "]"
```

Wykonanie zaczyna się od pierwszej instrukcji na poziomie pliku. Zamiast takich instrukcji można zdefiniować `fn main() { … }`. Wtedy AIM automatycznie wywołuje tę procedurę raz, a na poziomie pliku dopuszcza wyłącznie definicje. Jawne wywołanie `main` jest błędem.

Funkcje, modele i zespoły mają wspólną przestrzeń nazw. Ich definicje mogą występować w dowolnej kolejności, wyłącznie na poziomie pliku. Zmienna wymaga inicjalizacji przy deklaracji i jest widoczna od deklaracji w swoim programie głównym lub funkcji. `let` jest dozwolone bezpośrednio na poziomie pliku lub w ciele funkcji, poza blokami warunków i pętli. W tym samym zakresie nazwy parametrów i zmiennych muszą być unikalne.

## 3. Wyrażenia i typy

```ebnf
wartosc     = liczba | warunek | "wrap" "(" liczba ")"
liczba      = atom { ( "+" | "-" ) atom }
atom        = nat | "-" atom | "(" liczba ")" | "len" "(" id ")"
            | id [ "[" liczba "]" ] | wywolanie
warunek     = [ "!" ] ( "true" | "false" | id [ "[" liczba "]" ]
            | wywolanie | liczba porownanie ( liczba | napis ) )
porownanie  = "==" | "!=" | "<" | "<=" | ">" | ">="
wywolanie   = id "(" [ argument { "," argument } ] ")"
argument    = liczba | warunek
```

**Liczby.** Typ `uN` obejmuje od 0 do 2ᴺ − 1. Typ `iN` obejmuje od −2ᴺ⁻¹ do 2ᴺ⁻¹ − 1. Minus jednoargumentowy wiąże silniej niż dodawanie i odejmowanie. Działania dwuargumentowe mają równy priorytet i są wykonywane od lewej do prawej. Nawiasy grupują wyrażenia liczbowe.

**Zakresy.** Kompilator przyjmuje dokładną wartość literału i pełny zakres typu zmiennej. Dla przedziałów `[a,b]` i `[c,d]` zakres sumy to `[a+c,b+d]`, a różnicy `[a-d,b-c]`. Warunek `if` nie zawęża statycznego zakresu. Przy `let` bez typu kompilator wybiera najmniejszą szerokość mieszczącą cały zakres, ze znakiem, jeśli dolna granica jest ujemna. Wynik obliczenia może mieć więcej niż 64 bity. Przykładowo suma dwóch `u8` wymaga `u9`, a różnica `i9`.

**Przypisanie.** Cały zakres źródła musi mieścić się w typie celu, także dla argumentu i wyniku funkcji. Jawne `wrap(e)` zachowuje najmłodsze N bitów wartości `e`. Dla `iN` interpretuje je w kodzie uzupełnień do dwóch. `wrap` może stanowić całą prawą stronę zapisu do liczby o znanym typie, w tym inicjalizator elementu tablicy, albo cały wynik liczbowego `return`.

```aim
let x: i8 = 127
x = wrap(x + 1)
print x
```
<!-- output: "-128" -->

**Logika.** Warunek ma typ `bool`. Może być stałą, flagą, elementem logicznym tablicy, wynikiem funkcji logicznej lub jednym porównaniem liczbowym. Pojedynczy prefiks `!` odwraca cały warunek. Liczba wymaga jawnego porównania. Nie ma niejawnej konwersji między `bool` i liczbą.

## 4. Funkcje i sterowanie

- Argumenty są obliczane od lewej do prawej i przekazywane przez wartość. Liczba argumentów i ich typy muszą odpowiadać parametrom. Funkcje nie widzą zmiennych programu głównego. Każde wywołanie ponownie inicjalizuje zmienne lokalne. Rekurencja bezpośrednia i pośrednia jest zabroniona.
- Funkcja z `-> typ` musi zwrócić wartość na każdej ścieżce i jej wynik musi zostać użyty. `return` natychmiast kończy wywołanie. Samo wystąpienie `return` w pętli nie wystarcza do zapewnienia wyniku. Procedurę bez `->` wywołuje się jako instrukcję. Kończy ją koniec ciała albo `return` bez wartości, po którym należy zamknąć blok lub użyć średnika.
- `if` wykonuje blok dla prawdziwego warunku lub opcjonalny blok `else` dla fałszywego.
- `while` sprawdza warunek przed każdym wykonaniem ciała. Domyślny limit wynosi 256, jawny `limit K` dopuszcza 0…65535. Po K obrotach kolejny prawdziwy warunek powoduje błąd. Fałszywy kończy pętlę normalnie. Pętle `while` można zagnieżdżać.

## 5. Tablice

Tablica ma od 1 do 256 elementów jednego typu skalarnego. Inicjalizator podaje dokładnie tyle wartości lub jedną wartość i liczbę powtórzeń. W zapisie `[e; N]` wyrażenie `e` jest obliczane raz. `len(a)` jest stałą równą długości tablicy. Można przekazać do funkcji pojedynczy element. Cała tablica nie jest argumentem ani wynikiem funkcji.

Indeks musi być liczbą całkowitą z zakresu od zera do `len(a) - 1`. Odczyt i zapis używają tych samych granic. Niepoprawny indeks o wartości znanej statycznie jest błędem kompilacji. Dla indeksu dynamicznego sprawdzenie następuje podczas wykonania.

```aim
fn first_positive() -> u4 {
    let a: [u4; 3] = [0, 7, 5]
    let i: u2 = 0
    while i < len(a) limit 3 {
        if a[i] > 0 { return a[i] }
        i = wrap(i + 1)
    }
    return 0
}
print first_positive()
```
<!-- output: "7" -->

## 6. Bajty wejścia i wyjścia

Pętla `for b in input` jest opcjonalna. Może wystąpić tylko raz, bezpośrednio na poziomie programu głównego lub w `main`. Przechodzi po bajtach w kolejności wejściowej. Dla pustego wejścia pomija ciało. Bieżący bajt `b` jest dostępny tylko wewnątrz pętli i ma zakres `u8`. Po lewej stronie porównania pozwala użyć po prawej napisu kodującego dokładnie jeden bajt, np. `b == "A"`. Dla `b == stała` i `b != stała` literał liczbowy musi mieścić się w zakresie 0…255.

`print` dopisuje wynik bez separatora i bez końca wiersza. Napis daje bajty UTF-8, liczba daje cyfry dziesiętne ASCII z ewentualnym minusem, a sam bieżący bajt pętli daje jeden surowy bajt. `print b + 0` wypisuje wartość liczbową. Aby wypisać flagę, wybierz napis za pomocą `if`.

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

## 7. Klasyfikatory, zespoły i trening

```ebnf
model       = "model" id ( "from" napis | "{" "input" nat [ ";" ]
              { "hidden" nat "relu" [ ";" ] } "output" nat [ ";" ] "}" )
zespol      = "ensemble" id "=" "[" id "," id { "," id } "]"
trening     = "train" id "from" napis "{" { opcja [ ";" ] } "}"
opcja       = "epochs" nat | "learning_rate" nat [ "." nat ]
            | "seed" nat | "validate" napis
```

**Import.** Ścieżki względne odnoszą się do katalogu źródła. `model … from` ładuje lokalny klasyfikator SafeTensors lub ONNX. Akceptowany jest [łańcuch warstw gęstych](modele.md#jak-przygotować-własny-klasyfikator) z wagami `float32`, aktywacją ReLU między warstwami i surowymi wynikami klas na wyjściu. Liczba wejść wynosi 1…256, liczba warstw ukrytych 0…7, szerokość każdej 1…256, liczba klas 2…256.

**Predykcja.** Wywołanie wymaga po jednej liczbie o zakresie mieszczącym się w 0…255 na każde wejście. Wynik jest indeksem klasy od 0 do `C - 1` dla C klas. Wygrywa największy wynik, a przy remisie najniższy indeks. Zapis `let (id, p) = modelName(...)` zwraca dodatkowo ocenę 0…100 w typie `u7`. Bez `let` obie zmienne liczbowe muszą już istnieć i mieć różne nazwy.

**Zespół.** `ensemble` wymaga co najmniej dwóch różnych nazw modeli o tej samej liczbie wejść i klas. Ich kolejność i znaczenie uzgadnia autor programu. Zagnieżdżanie zespołów jest zabronione. Pojedyncza sieć wybiera klasę na podstawie logitów. Zespół uśrednia rozkłady softmax wszystkich członków po klasach, z równymi wagami. Ocena to `floor(100 × p + 0,5)` dla największej wartości rozkładu pojedynczej sieci lub średniej zespołu. Softmax jest obliczany w `float64` po odjęciu maksimum. Różnice zaokrągleń logitów `float32` mogą wpływać na decyzje blisko granicy klas.

```aim
model a from "examples/models/color.safetensors"
model b from "examples/models/color_alt.safetensors"
ensemble mix = [a, b]
let (label, score) = mix(128, 128, 128)
if score >= 80 { print label } else { print "nie wiem" }
```
<!-- output: "nie wiem" -->

**Uczenie.** Lokalna definicja architektury wymaga dokładnie jednego bloku `train` o tej samej nazwie. Importowanego modelu i zespołu nie można trenować. Opcje podaje się w dowolnej kolejności, każdą najwyżej raz. Trening kończy się przed wykonaniem programu.

| Opcja | Dopuszczalne wartości |
|---|---|
| `epochs` | Wymagana liczba całkowita 1…100 000. |
| `learning_rate` | Wymagana liczba większa od zera i nie większa od 1. Część ułamkową oddziela kropka. |
| `seed` | Liczba całkowita 0…2³² − 1, domyślnie 42. |
| `validate` | Ścieżka do innego pliku CSV, używanego tylko do oceny. |

[Dane treningowe](trening.md#przygotowanie-własnych-plików-csv) to 1…100 000 rekordów CSV w UTF-8. Każdy rekord zawiera wartości wejść 0…255 i numer klasy w ostatniej kolumnie. Separatorem jest przecinek. Opcjonalny nagłówek wymaga unikalnych, niepustych nazw i ostatniego pola `label`. Trening wymaga próbek wszystkich klas. Walidacja ma ten sam układ kolumn i taki sam nagłówek lub oba pliki go pomijają.

Implementacja referencyjna standaryzuje cechy na danych treningowych i wykonuje jeden krok spadku gradientowego na epokę dla średniej entropii krzyżowej. Standaryzacja jest włączona w pierwszą warstwę. Ziarno ułatwia powtarzanie treningu, lecz nie gwarantuje identycznych bitowo wag na różnych platformach.

```aim
model rgb { input 3 output 6 }
train rgb from "examples/data/colors.csv" {
    epochs 250
    learning_rate 0.5
}
print rgb(42, 71, 238)
```
<!-- output: "4" -->

## 8. Błędy i limity

Błędy składni, nieznane nazwy, niezgodność typów lub zakresów, nieprawidłowe zależności i przekroczenie limitów kompilacji zatrzymują tworzenie programu. Kompilator sprawdza również nieużywane definicje funkcji. Podczas wykonania błąd unieważnia cały wynik, także bajty wypisane wcześniej.

| Status wykonania | Znaczenie |
|---:|---|
| 0 | Prawidłowe zakończenie, dopuszczalny jest pusty wynik. |
| 1 | Indeks dynamiczny poza tablicą. |
| 2 | Warunek `while` nadal prawdziwy po wyczerpaniu limitu. |
| −1 | Wyczerpany budżet kroków bez sygnału zatrzymania. |

Programy bez dynamicznych dostępów do tablic i bez `while` mogą nie mieć osobnego wyjścia statusu. Status modelu i kod zakończenia procesu to odrębne wartości.

Kompilator referencyjny sprawdza głębokość bloków i głębokość wyrażeń osobno, do 64 poziomów każda. Przy rozwijaniu wywołania funkcji uwzględnia dodatkowo otaczające bloki, wyrażenia i wywołania. Szerokość warstwy wykonującej program jest ograniczona do 2048 neuronów przed optymalizacją, a rozmiar pojedynczego importowanego klasyfikatora do 8 MiB.

Oszacowany budżet wygenerowanej sieci nie może przekroczyć 10 000 000 kroków na bajt lub znacznik końca wejścia. Dla N bajtów granica wykonania wynosi `budżet × (N + 1)`. Rozwijanie wywołań funkcji, pamięć tablic i zagnieżdżone pętle wliczają się do ograniczeń rozmiaru lub liczby kroków. Niewywoływane funkcje są sprawdzane składniowo i typowo, lecz nie powiększają sieci ani jej budżetu.
