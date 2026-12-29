# AIM Playground • od kodu do otwartych wag

[English](en/playground.md) · **Polski**

[Otwórz Playground](https://grzegorz2047.pl/aim-language/playground.html#hello.aim). W tej karcie napiszesz program, skompilujesz go do ONNX i SafeTensors oraz sprawdzisz wynik na własnych danych. Wystarczy aktualna przeglądarka obsługująca moduły JavaScript, Web Workers i WebAssembly SIMD. Pierwsze otwarcie wymaga sieci. Nie potrzebujesz konta ani lokalnej instalacji Pythona.

## Pierwszy program

1. W przykładzie **Hello world** zastąp tekst w cudzysłowie własnym, np. `print "Dzień dobry!"`. Pozostaw puste **Dane wejściowe**.
2. Naciśnij **Kompiluj i uruchom** albo **Ctrl + Enter** na komputerze lub **⌘ + Enter** na Macu. Pierwsza kompilacja ładuje dodatkowe pliki. W polu **Wynik** zobaczysz `Dzień dobry!`.
3. Kliknij **Zapisz kod**. To pobierze plik `hello.aim`. W sekcji **Gotowy model** wybierz osobno **ONNX** i **SafeTensors**, aby zachować obie wersje programu. Każdy przycisk pobiera jeden plik.

Cudzysłowy w `print "Dzień dobry!"` oznaczają stały napis. Jeśli chcesz wypisać tekst z pola **Dane wejściowe**, użyj `print input`. Zapis `print "input"` wypisze dosłownie słowo `input`.

W [lekcji o wejściu](https://grzegorz2047.pl/aim-language/kurs.html#wejscie) możesz od razu zastąpić `Ola` własnym imieniem w polu **Tekst wejściowy**. Wpisz `Ewa` i wybierz **Wypróbuj kod**. Otrzymasz `[Ewa]`. Przyciskiem **Edytuj kod** możesz też zmienić sam program przed uruchomieniem.

## Ten sam model, różne odpowiedzi

Wybierz [Powitanie](https://grzegorz2047.pl/aim-language/playground.html#greet.aim). W polu **Dane wejściowe** pozostaw tryb **Tekst UTF-8**. Wpisz `Łucjo 🌍` i skompiluj. Otrzymasz `Cześć, Łucjo 🌍!`. Zastąp dane słowem `Anno` i wybierz **Uruchom ponownie**. Teraz ten sam model odpowie `Cześć, Anno!`.

Zmień kod na poniższy, pozostawiając `Anno` w polu danych.

```aim
print "AIM → "
print input
print "!"
```
<!-- output: "AIM → Anno!" -->
<!-- input: "Anno" -->

Edycja kodu unieważnia poprzednie modele. Skompiluj ponownie. Wynik to `AIM → Anno!`. Instrukcja `print input` kopiuje całe wejście w jednym przebiegu, zachowując także wielobajtowe znaki UTF-8.

**Opcjonalnie** sprawdź kodowanie. Zmień tryb na **Bajty**. Pole pokaże `65 110 110 111`. Zastąp te liczby przez `197 129` i wybierz **Uruchom ponownie**. Zobaczysz `AIM → Ł!`. Po powrocie do **Tekst UTF-8** w polu danych pojawi się `Ł`.

Jeśli pobierzesz oba modele po tej zmianie, po [instalacji AIM](cli.md) możesz sprawdzić je także z terminala. Dostosuj nazwy do plików zapisanych przez przeglądarkę.

```sh
aim run greet.onnx Test
aim run greet.safetensors Test
```

Oba powinny odpowiedzieć `AIM → Test!`. Sam graf ONNX można wykonać także przez ONNX Runtime. Plik SafeTensors zawiera wagi i opis obliczeń odczytywany przez AIM.

## Jak wpisywać dane

Wybierz **Własny program** z listy przykładów. Otrzymasz pętlę kopiującą wejście. Wpisz `Ola` i uruchom. W trybie **Tekst UTF-8** piszesz zwyczajnie. Spacje na początku i końcu, tabulatory oraz nowe wiersze trafiają do programu. Licznik pod polem pokazuje rozmiar w bajtach. Dla `Ola` to 3 B, dla `Ł` to 2 B.

Widoki przedstawiają te same dane. Tekst `65` to dwa znaki, czyli bajty `54 53`. Pojedynczy bajt `65` to litera `A`. Zmiana widoku zachowuje nawet początkowy znacznik UTF-8 BOM. Wpisz w trybie **Bajty** wartość `255` i spróbuj przełączyć widok. Ten bajt samodzielnie nie tworzy poprawnego UTF-8. Pole zachowa wartość i poprzedni tryb. Podobnie działa ochrona znaku CR (`13`), który pole tekstowe przeglądarki zamieniłoby na nowy wiersz LF (`10`). Dane z końcami wierszy CRLF podawaj jako bajty `13 10`.

Przykłady tekstowe i własne pliki sekwencyjne zaczynają w widoku tekstu. Przykłady z liczbami, ramkami lub rekordami otwierają się w bajtach. Gdy w edytorze zastępujesz kod i w polu są już dane, ich format zostaje zachowany. Dla własnego programu czytającego liczby wybierz **Bajty** przed ich wpisaniem.

## Zmień tekst przed wypisaniem

W trybie **Tekst UTF-8** wpisz `PL-007 42`. Zastąp kod w edytorze poniższym programem i wybierz **Kompiluj i uruchom**.

```aim
import "std:text"

let numer = digits_only(input)
print "Numer "
print numer
```
<!-- output: "Numer 00742" -->
<!-- input: "PL-007 42" -->

Wynik to `Numer 00742`. Funkcja `digits_only` zachowuje cyfry od `0` do `9`, w tym zera na początku. Jeśli usuniesz ostatnie `print numer`, zobaczysz tylko napis `Numer ` z końcową spacją. [Biblioteka tekstowa](std-text.md) jest częścią kompilatora. Do tego importu nie dołączasz żadnego pliku.

## Co wybrać do kolejnej próby

Do porównania abonamentów najłatwiej użyć [Ofert](https://grzegorz2047.pl/aim-language/oferty.html). Podajesz kwoty w złotych, a nieznaną cenę routera możesz zostawić pustą. Wpisz kolejno 7,95 i 7,96 zł w [przykładzie z poprawką](katalog.md#oferty--kiedy-brakuje-ceny-routera).

Poniższa tabela przyda się do sprawdzenia tych obliczeń w Playground oraz do poznania formatu danych modelu.

| Przykład | Dane w trybie **Bajty** | Co sprawdzić |
|---|---|---|
| [Dzielenie wiersz po wierszu](https://grzegorz2047.pl/aim-language/playground.html#frames/ratio.aim) | `8 2 6 3 8 0` | Pierwsze dwie pary dają 4 i 2. Rozwiń **Dane wyjściowe**. Statusy `0 0 3` wskazują dzielenie przez zero w trzecim wierszu. |
| [Wykres pracy drukarek](https://grzegorz2047.pl/aim-language/playground.html#raster/load_chart.aim) | `220 100 170 2` | Czerwona część pierwszego paska przekracza termin. Zmień 220 na 120. Ostatni bajt samodzielnie ustawia kolor dolnego paska oceny. |
| [Porównanie abonamentów](https://grzegorz2047.pl/aim-language/playground.html#offers/porownaj.aim) | `220 30 244 26 24 36 19 27 3 1` | Wynik `2 1 189580` wskazuje nową ofertę i koszt w groszach. Zastąp 27 przez 28. Teraz `2 0 189600` wskazuje obecną ofertę. |

W ostatnim wierszu pary bajtów kodują kwoty w groszach. Kolejne pola to obecna stawka 79 zł (`220 30`), nowa stawka 69 zł (`244 26`), czas umowy (`24` miesiące), aktywacja 49 zł (`36 19`), router 7,95 zł (`27 3`) i opłata miesięczna (`1`). W parze `27 3` niższy bajt jest pierwszy. Otrzymujesz 27 + 3 × 256 = 795 groszy. Zmiana 27 na 28 zwiększa opłatę za router o jeden grosz miesięcznie.

W [Rysiku](https://grzegorz2047.pl/aim-language/rysik.html) wejście przygotujesz odręcznym szkicem i pobierzesz ikonę SVG. [Katalog](katalog.md) wyjaśnia te przykłady i pozwala uruchomić wszystkie 92 gotowe modele.

## Własny plik i zależności

**Otwórz .aim** wczytuje jeden plik źródłowy w UTF-8. Możesz również zastąpić całą zawartość edytora. Gdy program odwołuje się do innych plików, użyj **Dołącz pliki**. Wybierz komplet naraz. Nowy wybór zastąpi poprzedni. **Usuń pliki** odłącza zależności od projektu w karcie. Pliki na urządzeniu pozostają bez zmian.

Na przykład zapisz na komputerze plik `lib.aim` zawierający jedną funkcję.

```aim-project
fn twice(x: u8) -> u16 { return x * 2 }
```

W edytorze wpisz program główny, dołącz `lib.aim` i skompiluj. Dane wejściowe mogą zostać puste.

```aim-project
import "lib.aim"
fn main() { print twice(7) }
```

Wynik to `14`. Gdy zapisujesz kod, zachowaj również dołączone pliki. **Zapisz kod** pobiera tylko tekst z edytora. Na przykład do samodzielnej kompilacji [Rysika](https://grzegorz2047.pl/aim-language/playground.html#lab10/rysik.aim) potrzebny jest również [klasyfikator centers.safetensors](../examples/lab10/centers.safetensors).

## Jak działa wykonanie i gdzie są granice

Na liście **Przykład** znajdziesz programy, które nie potrzebują dodatkowych plików. Przycisk **Edytuj kod** w katalogu otwiera też źródła spoza tej listy z oryginalnymi danymi startowymi. Nie przenosi zmian z formularza. Część programów wymaga zewnętrznych wag, treningu, importów lub kilku wejść. Do takich zadań masz również [kompilator lokalny](cli.md).

| Element | Ograniczenie |
|---|---|
| Kod główny | Do 64 KiB po zakodowaniu w UTF-8. W katalogu roboczym nosi nazwę `main.aim`. |
| Zależności | Do 16 plików o łącznym rozmiarze do 8 MiB. Rozszerzenia `.aim`, `.csv`, `.txt`, `.json`, `.safetensors` lub `.onnx`. Używaj unikalnych nazw w jednym katalogu. Nazwa `main.aim` jest zarezerwowana. |
| Kompilacja | Do 90 sekund wraz z uruchomieniem środowiska. Każdy wynikowy model może mieć do 16 MiB. |
| Wykonanie | Do 30 sekund. Formularz Playground obsługuje jeden port wejściowy. Po udanej kompilacji można pobrać wagi także przy błędzie danych lub wielu wejściach. |
| Dane | Dla bajtów używaj liczb całkowitych 0–255 oddzielonych spacjami lub przecinkami. Strumień może mieć do 4096 bajtów. Dla zmiennej partii `B` podaj 1–64 pełne wiersze. Stały kształt wymaga dokładnej liczby wartości. |

**Przerwij** lub **Esc** zatrzymuje trwającą pracę. Jeśli zmieniły się tylko dane, użyj **Uruchom ponownie**. Po zmianie kodu lub zależności wybierz **Kompiluj i uruchom**.

Kompilator AIM pracuje w osobnym wątku przeglądarki przez Pyodide. Tworzy oba modele. ONNX Runtime Web wykonuje graf ONNX na danych użytkownika. Czas przy wyniku obejmuje przygotowanie sesji i obliczenia, z pominięciem wcześniejszej kompilacji. Sekcja **Gotowy model** pokazuje nazwy, typy i wymiary wejść oraz wyjść. Rozwiń **Dane wyjściowe**, gdy potrzebujesz wszystkich liczb, w tym długości i statusów poszczególnych odpowiedzi.

## Bez sieci i bez utraty pracy

1. Przy działającym połączeniu na dole strony kliknij **Pobierz offline**. Zezwól na zapisywanie danych witryny. Cały pakiet AIM ma około 37 MiB.
2. Poczekaj na **Gotowe offline**. Zapisz zakładkę do Playground. Zachowaj też edytowany kod, zależności i wagi na urządzeniu. Pakiet offline zawiera aplikację i przykłady. Nie zapisuje Twojego projektu.
3. Odłącz sieć i ponownie otwórz zakładkę w tej samej przeglądarce oraz tym samym profilu. Zmień napis w Hello world i skompiluj. Po odzyskaniu połączenia użyj **Sprawdź aktualizację**. Po usunięciu danych witryny pobierz pakiet ponownie.

Kod i dane są przetwarzane lokalnie. Pobrany model może zawierać literały programu i wagi wyuczone z dołączonych danych. Przed przekazaniem plików sprawdź ich zawartość. Pobrany pakiet zawiera także kurs i podręcznik AIM. Odnośniki do repozytorium GitHub i zewnętrznych witryn wymagają połączenia.
