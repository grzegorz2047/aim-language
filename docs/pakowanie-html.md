# Program AIM w jednym pliku HTML

[English](en/pakowanie-html.md) · **Polski**

**Polecenie `aim pack` zapisuje program jako jedną stronę, która działa bez instalacji i bez internetu.** W pliku są wagi, wykonawca i interfejs do wprowadzania danych. Polecenie działa po [instalacji CLI](cli.md).

Od wersji 14 możesz też [zbudować aplikację z CSV](tabela.md) i spakować regułę `decide` z opcjonalnymi polami `resolve`. W przypadku `action` HTML pokazuje propozycję bez wykonywania działania. Do lokalnego wpisu użyj [aim action](schemat.md).

## Pierwszy program

```sh
aim pack examples/hello.aim --html -o start.html
aim pack examples/greet.aim --html -o powitanie.html
```

Po otwarciu pierwszej strony zobaczysz `hello world`. W drugiej wpisz swoje imię i wybierz **Uruchom**. Zawartość pola wejściowego trafia jako UTF-8 lub bajty do sieci sekwencyjnej w JavaScript. Strona wykonuje obliczenia od początkowych wag za każdym kliknięciem. Możesz spakować też sekwencyjny plik SafeTensors. Ten wariant obsługuje programy bez dodatkowych klasyfikatorów i bez importowanego stanu strumienia. Budżet to do 4096 bajtów na wejściu, 64 KiB odpowiedzi, milion kroków i 60 milionów jednostek pracy obliczanych na podstawie wymiarów i liczby krawędzi. W dużych programach, np. sortowaniu, limit pracy może zadziałać już na kilku bajtach. Wtedy użyj `aim run` w terminalu.

## Formularz dla ramki w WebAssembly

Od AIM 25.0 formularz `decide` przyjmuje te same [nazwane rekordy JSON](../examples/decisions/delivery-index.test.csv) co `aim test`, także dla pól tablicowych. Układ jest odczytywany z programu albo z gotowych wag SafeTensors. Kolejność kluczy w obiekcie JSON nie zmienia kolejności bajtów.

```sh
aim test examples/decisions/delivery-index.aim examples/decisions/delivery-index.test.csv
aim pack examples/decisions/delivery-index.aim --examples examples/decisions/delivery-index.test.csv -o dostawa.html
```

Wybierz pierwszy przykład, potem drugi. Po wydłużeniu terminu z dwóch do pięciu dni powinna wygrać tańsza oferta o indeksie 1. Ostatni przykład pokazuje brak rozwiązania.

```sh
aim pack examples/use11/pranie.aim --html -o pranie.html --title "Pranie gotowe" --examples examples/use11/pranie.test.csv
```

Otwórz `pranie.html` w przeglądarce, wybierz gotowy przykład albo zmień liczby. Wynik przelicza się od razu.

| Opcja | Działanie |
|---|---|
| `--html` | Format wyniku. Na razie jedyny, więc można pominąć. |
| `-o PLIK.html` | Nazwa pliku. Domyślnie nazwa programu z rozszerzeniem `.html`, obok programu. Istniejący plik nie zostanie nadpisany. |
| `--title` | Nagłówek strony |
| `--examples TESTY.csv` | Dla ramki i `decide`. Do 100 wejść z pierwszej kolumny [pliku testów](test-programu.md). AIM porównuje odpowiedzi modelu z drugą kolumną i przy różnicy nie zapisuje strony. **Te dane trafią do strony**, więc nie dodawaj prywatnych. |
| `--json` | Rozmiar oraz liczba stanów i neuronów dla sekwencji. Dla ramki także skrót wag, liczba prób i liczba różnych wyników |

## Formularz z jednostkami i zakresem

Zapisz program [`masa.aim` z lekcji o jednostkach](miary-18.md#przyjmij-gramy-lub-kilogramy). Wpisz w terminalu poniższe polecenie.

```sh
aim pack masa.aim -o masa.html --title "Masa przesyłki"
```

Otwórz `masa.html`. Przy polu **masa** znajdziesz dozwolony zakres od 0,001 do 10 kg. Wpisz `0,520` lub `0.520`. Zobaczysz wynik `520 g`. Wybierz na liście **g**. Wartość w polu zmieni się na `520`, a wynik pozostanie taki sam. By od razu podać inną masę w gramach, możesz też wybrać jednostkę przed wpisaniem liczby.

Wpisz `520,1` g. Ten program ma dokładność do jednego grama, więc formularz wskaże wymagany krok. Popraw wartość albo wyczyść pole przed zmianą jednostki. Przy błędnych danych formularz usuwa poprzedni wynik. Dla zwykłego pola z zakresem, np. `sztuki: u8 in 1..=12`, wpisuj liczby całkowite.

### Dodaj gotowe przykłady

Jeśli chcesz pokazać wynik już przy otwieraniu strony, zapisz w `masa.test.csv` dwa wiersze. W obiekcie JSON podaj liczbę jako tekst w polu `value`, a jednostkę w polu `unit`. Część ułamkową oddziel kropką. Przecinek dziesiętny działa w formularzu.

```text
{"masa":{"value":"0.520","unit":"kg"}},"520 g"
{"masa":{"value":"750","unit":"g"}},"750 g"
```

```sh
aim test masa.aim masa.test.csv
aim pack masa.aim -o masa-przyklady.html --examples masa.test.csv
```

Pierwsze polecenie sprawdza oczekiwane odpowiedzi. Drugie dodaje wejścia do strony. Strona uruchamia program i wyświetla pola w jednostkach głównych, więc przy drugim przykładzie zobaczysz w polu `0,75` kg. Bez `--examples` pola z zadeklarowanym zakresem czekają na wpisanie wartości. Gotowe wagi `.safetensors` zawierają zakresy i przeliczniki, więc możesz też spakować je bez pliku źródłowego.

### Pakuj aktualny program

`aim pack program.aim` za każdym razem buduje model od nowa. `aim pack program.safetensors` pakuje ostatnio zbudowany model i nie zagląda do pliku `.aim`. Po zmianie programu powtórz więc `aim build`.

Z `--examples` AIM wykryje różnicę, którą obejmują testy. Poda wiersz, odpowiedź oczekiwaną i odpowiedź modelu, a strony nie zapisze. Zmiany, której testy nie obejmują, albo pakowania bez `--examples` ta kontrola nie wychwyci. W odróżnieniu od `aim test` polecenie `aim pack` pomija puste wiersze w pliku testów.

## Co można spakować

Oprócz opisanych wyżej sekwencji obsługiwany jest program `frame` albo `record` z jedną ramką, ze źródła `.aim` lub z gotowego `.safetensors`. Źródło i komentarze nie trafiają do strony. Nazwy pól, wagi i stałe można z niej odczytać.

Nieobsługiwane są między innymi `score`, `raster`, `batch`, `pipeline`, wznawianie strumienia i dodatkowe klasyfikatory w sekwencji. Polecenie kończy się wtedy błędem i nie zapisuje pliku. Pole złożone z bajtów można wpisać jako liczby albo tekst UTF-8, reszta pola to wtedy zera. Koniec wiersza w tekście to zawsze jeden bajt 10. Bajt 13 podaj w trybie liczbowym. Gdy zmiana sposobu wpisywania zmieniłaby dane, strona jej nie wykona. Wynik z jednego bajtu strona pokazuje jako liczbę i jako znak.

## Jak działa kontrola ramek WebAssembly

- **Podczas pakowania** AIM sprawdza, czy sumy iloczynów są dokładne przy każdej kolejności dodawania. Jeżeli nie da się tego zagwarantować, odmawia. Wagi całkowite i sieci uczone z `weights int8` przechodzą tę kontrolę, natomiast surowe wagi ułamkowe `f32` często nie. Do oceny przewagi najlepszej klasy w spakowanej ramce użyj `margin(model(...))`.
- **Przy każdym otwarciu** strona sprawdza sumę całego modułu i porównuje 256 stałych prób oraz podane przykłady z wynikami spakowanego modelu. Przy różnicy program się nie uruchomi. Ta kontrola nie wie, czy model odpowiada bieżącej wersji pliku `.aim`.
- Liczba **różnych wyników** w podsumowaniu mówi, jak wiele pokazują próby. Gdy jest mała, dodaj `--examples`.

Suma pomaga wykryć przypadkowe uszkodzenie. Kto zmieni plik, może zmienić także sumę.

## Gdzie to nie zadziała

- iPhone i iPad zwykle pokazują tylko podgląd lokalnego pliku HTML. Umieść stronę pod adresem internetowym.
- Poczta i komunikatory często blokują załączniki HTML. Na Androidzie otwarcie zależy od aplikacji.
- Potrzebny jest JavaScript. Ramki wymagają też WebAssembly.

Strona nie zawiera kodu, który cokolwiek wysyła, a reguły przeglądarki dodatkowo blokują pobieranie i wysyłanie danych w tle.

Testy uruchomisz poleceniem `python -m unittest tests.test_pack tests.test_pack_seq tests.test_pack18`. Wykonanie stron wymaga Node.js, bez niego te testy są pomijane.
