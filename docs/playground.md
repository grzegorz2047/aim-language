# AIM Playground • od kodu do otwartych wag

[Otwórz Playground](https://grzegorz2047.pl/aim-language/playground.html#hello.aim). W tej karcie napiszesz program, skompilujesz go do ONNX i SafeTensors oraz sprawdzisz wynik na własnych danych. Wystarczy aktualna przeglądarka obsługująca moduły JavaScript, Web Workers i WebAssembly SIMD. Pierwsze otwarcie wymaga sieci. Nie potrzebujesz konta ani lokalnej instalacji Pythona.

## Pierwszy program

1. W przykładzie **Hello world** zastąp tekst w cudzysłowie własnym, np. `print "Dzień dobry!"`. Pozostaw puste **Dane wejściowe**.
2. Naciśnij **Kompiluj i uruchom** albo **Ctrl + Enter** na komputerze lub **⌘ + Enter** na Macu. Pierwsza kompilacja ładuje dodatkowe pliki. W polu **Wynik** zobaczysz `Dzień dobry!`.
3. Kliknij **Zapisz kod**. To pobierze plik `hello.aim`. W sekcji **Otwarte wagi** wybierz osobno **ONNX** i **SafeTensors**, aby zachować obie wersje programu. Każdy przycisk pobiera jeden plik.

Program z samym `print` zawsze zwraca ten sam napis. Zobacz, co się zmieni, gdy zacznie odczytywać dane.

## Ten sam model, różne odpowiedzi

Wybierz [Powitanie](https://grzegorz2047.pl/aim-language/playground.html#greet.aim). W polu **Dane wejściowe** pozostaw tryb **Tekst UTF-8**. Wpisz `Łucjo 🌍` i skompiluj. Otrzymasz `Cześć, Łucjo 🌍!`. Zastąp dane słowem `Anno` i wybierz **Uruchom ponownie**. Teraz ten sam model odpowie `Cześć, Anno!`.

Zmień kod na poniższy, pozostawiając `Anno` w polu danych.

```aim
print "AIM → "
for b in input {
    print b
}
print "!"
```
<!-- output: "AIM → Anno!" -->
<!-- input: "Anno" -->

Edycja kodu unieważnia poprzednie modele. Skompiluj ponownie. Wynik to `AIM → Anno!`. Pętla kopiuje po jednym bajcie, dzięki czemu zachowuje także wielobajtowe znaki UTF-8. Aby zobaczyć to na liczbach, zmień tryb na **Bajty**, zastąp treść pola przez `197 129` i wybierz **Uruchom ponownie**. To zapis litery Ł, więc zobaczysz `AIM → Ł!`. Przełącznik w Playground zmienia sposób odczytu pola, pozostawiając jego zawartość do edycji.

Jeśli pobierzesz oba modele po tej zmianie, po [instalacji AIM](cli.md) możesz sprawdzić je także z terminala. Dostosuj nazwy do plików zapisanych przez przeglądarkę.

```sh
aim run greet.onnx Test
aim run greet.safetensors Test
```

Oba powinny odpowiedzieć `AIM → Test!`. Sam graf ONNX można wykonać także przez ONNX Runtime. Plik SafeTensors zawiera wagi i opis obliczeń odczytywany przez AIM.

## Co wybrać do kolejnej próby

| Przykład | Dane w trybie **Bajty** | Co sprawdzić |
|---|---|---|
| [Dzielenie wiersz po wierszu](https://grzegorz2047.pl/aim-language/playground.html#frames/ratio.aim) | `8 2 6 3 8 0` | Pierwsze dwie pary dają 4 i 2. Rozwiń **Dane wyjściowe**. Statusy `0 0 3` wskazują dzielenie przez zero w trzecim wierszu. |
| [Wykres pracy drukarek](https://grzegorz2047.pl/aim-language/playground.html#raster/load_chart.aim) | `220 100 170 2` | Czerwona część pierwszego paska przekracza termin. Zmień 220 na 120. Ostatni bajt samodzielnie ustawia kolor dolnego paska oceny. |
| [Porównanie abonamentów](https://grzegorz2047.pl/aim-language/playground.html#offers/porownaj.aim) | `220 30 244 26 24 36 19 27 3 1` | Wynik `2 1 189580` wskazuje nową ofertę i koszt w groszach. Zastąp 27 przez 28. Teraz `2 0 189600` wskazuje obecną ofertę. |

W [Ofertach](https://grzegorz2047.pl/aim-language/oferty.html) możesz zamiast bajtów wpisać kwoty w złotych, pozostawić nieznaną cenę routera i sprawdzić oba warianty. W [Rysiku](https://grzegorz2047.pl/aim-language/rysik.html) wejście przygotujesz odręcznym szkicem i pobierzesz ikonę SVG. [Katalog](katalog.md) wyjaśnia te przykłady i pozwala uruchomić wszystkie 84 gotowe modele.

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

Na liście **Przykład** znajdziesz 35 samodzielnych szablonów. Przycisk **Edytuj kod** w katalogu otwiera też źródła spoza tej listy z oryginalnymi danymi startowymi. Nie przenosi zmian z formularza. Część programów wymaga zewnętrznych wag, treningu, importów lub kilku wejść. Do takich zadań masz również [kompilator lokalny](cli.md).

| Element | Ograniczenie |
|---|---|
| Kod główny | Do 64 KiB po zakodowaniu w UTF-8. W katalogu roboczym nosi nazwę `main.aim`. |
| Zależności | Do 16 plików o łącznym rozmiarze do 8 MiB. Rozszerzenia `.aim`, `.csv`, `.txt`, `.json`, `.safetensors` lub `.onnx`. Używaj unikalnych nazw w jednym katalogu. Nazwa `main.aim` jest zarezerwowana. |
| Kompilacja | Do 90 sekund wraz z uruchomieniem środowiska. Każdy wynikowy model może mieć do 16 MiB. |
| Wykonanie | Do 30 sekund. Formularz Playground obsługuje jeden port wejściowy. Po udanej kompilacji można pobrać wagi także przy błędzie danych lub wielu wejściach. |
| Dane | Dla bajtów używaj liczb całkowitych 0–255 oddzielonych spacjami lub przecinkami. Strumień może mieć do 4096 bajtów. Dla zmiennej partii `B` podaj 1–64 pełne wiersze. Stały kształt wymaga dokładnej liczby wartości. |

**Przerwij** lub **Esc** zatrzymuje trwającą pracę. Jeśli zmieniły się tylko dane, użyj **Uruchom ponownie**. Po zmianie kodu lub zależności wybierz **Kompiluj i uruchom**.

Kompilator AIM pracuje w osobnym wątku przeglądarki przez Pyodide. Tworzy oba modele. ONNX Runtime Web wykonuje graf ONNX na danych użytkownika. Czas przy wyniku obejmuje przygotowanie sesji i obliczenia, z pominięciem wcześniejszej kompilacji. **Otwarte wagi** pokazują nazwy, typy i wymiary wejść oraz wyjść. Rozwiń **Dane wyjściowe**, gdy potrzebujesz wszystkich liczb, w tym długości i statusów poszczególnych odpowiedzi.

## Bez sieci i bez utraty pracy

1. Przy działającym połączeniu na dole strony kliknij **Pobierz offline**. Zezwól na zapisywanie danych witryny. Cały pakiet AIM Studio ma około 36 MiB.
2. Poczekaj na **Gotowe offline**. Zapisz zakładkę do Playground. Zachowaj też edytowany kod, zależności i wagi na urządzeniu. Pakiet offline zawiera aplikację i przykłady. Nie zapisuje Twojego projektu.
3. Odłącz sieć i ponownie otwórz zakładkę w tej samej przeglądarce oraz tym samym profilu. Zmień napis w Hello world i skompiluj. Po odzyskaniu połączenia użyj **Sprawdź aktualizację**. Po usunięciu danych witryny pobierz pakiet ponownie.

Kod i dane są przetwarzane lokalnie. Pobrany model może zawierać literały programu i wagi wyuczone z dołączonych danych. Przed przekazaniem plików sprawdź ich zawartość. Linki do repozytorium i pełnej dokumentacji wymagają sieci.
