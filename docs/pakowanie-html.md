# Program AIM w jednym pliku HTML

**Polecenie `aim pack` zapisuje program jako jedną stronę, która działa bez instalacji i bez internetu.** W pliku są wagi, wykonawca i interfejs do wprowadzania danych. Polecenie działa po [instalacji CLI](cli.md).

Od wersji 14 możesz też [zbudować aplikację z CSV](tabela.md) i spakować regułę `decide` z opcjonalnymi polami `resolve`. W przypadku `action` HTML pokazuje propozycję bez wykonywania działania. Do lokalnego wpisu użyj [aim action](schemat.md).

## Pierwszy program

```sh
aim pack examples/hello.aim --html -o start.html
aim pack examples/greet.aim --html -o powitanie.html
```

Po otwarciu pierwszej strony zobaczysz `hello world`. W drugiej wpisz swoje imię i wybierz **Uruchom**. Zawartość pola wejściowego trafia jako UTF-8 lub bajty do sieci sekwencyjnej w JavaScript. Strona wykonuje obliczenia od początkowych wag za każdym kliknięciem. Możesz spakować też sekwencyjny plik SafeTensors. Ten wariant obsługuje programy bez dodatkowych klasyfikatorów i bez importowanego stanu strumienia. Budżet to do 4096 bajtów na wejściu, 64 KiB odpowiedzi, milion kroków i 60 milionów jednostek pracy obliczanych na podstawie wymiarów i liczby krawędzi. W dużych programach, np. sortowaniu, limit pracy może zadziałać już na kilku bajtach. Wtedy użyj `aim run` w terminalu.

## Formularz dla ramki w WebAssembly

```sh
aim pack examples/use11/pranie.aim --html -o pranie.html --title "Pranie gotowe" --examples examples/use11/pranie.test.csv
```

Otwórz `pranie.html` w przeglądarce, wybierz gotowy przykład albo zmień liczby. Wynik przelicza się od razu.

| Opcja | Działanie |
|---|---|
| `--html` | Format wyniku. Na razie jedyny, więc można pominąć. |
| `-o PLIK.html` | Nazwa pliku. Domyślnie nazwa programu z rozszerzeniem `.html`, obok programu. Istniejący plik nie zostanie nadpisany. |
| `--title` | Nagłówek strony |
| `--examples TESTY.csv` | Tylko ramka. Do 100 wejść z pierwszej kolumny [pliku testów](test-programu.md). **Te dane trafią do strony**, więc nie dodawaj prywatnych. |
| `--json` | Rozmiar oraz liczba stanów i neuronów dla sekwencji. Dla ramki także skrót wag, liczba prób i liczba różnych wyników |

## Co można spakować

Oprócz opisanych wyżej sekwencji obsługiwany jest program `frame` albo `record` z jedną ramką, ze źródła `.aim` lub z gotowego `.safetensors`. Źródło i komentarze nie trafiają do strony. Nazwy pól, wagi i stałe można z niej odczytać.

Nieobsługiwane są między innymi `score`, `raster`, `batch`, `pipeline`, wznawianie strumienia i dodatkowe klasyfikatory w sekwencji. Polecenie kończy się wtedy błędem i nie zapisuje pliku. Pole złożone z bajtów można wpisać jako liczby albo tekst UTF-8, reszta pola to wtedy zera. Koniec wiersza w tekście to zawsze jeden bajt 10. Bajt 13 podaj w trybie liczbowym. Gdy zmiana sposobu wpisywania zmieniłaby dane, strona jej nie wykona. Wynik z jednego bajtu strona pokazuje jako liczbę i jako znak.

## Jak działa kontrola ramek WebAssembly

- **Podczas pakowania** AIM sprawdza, czy sumy iloczynów są dokładne przy każdej kolejności dodawania. Jeżeli nie da się tego zagwarantować, odmawia. Wagi całkowite zwykle przechodzą, wytrenowane wagi ułamkowe często nie.
- **Przy każdym otwarciu** strona sprawdza sumę całego modułu i porównuje 256 stałych prób oraz podane przykłady z wynikami wykonawcy SafeTensors. Przy różnicy program się nie uruchomi.
- Liczba **różnych wyników** w podsumowaniu mówi, jak wiele pokazują próby. Gdy jest mała, dodaj `--examples`.

Suma pomaga wykryć przypadkowe uszkodzenie. Kto zmieni plik, może zmienić także sumę.

## Gdzie to nie zadziała

- iPhone i iPad zwykle pokazują tylko podgląd lokalnego pliku HTML. Umieść stronę pod adresem internetowym.
- Poczta i komunikatory często blokują załączniki HTML. Na Androidzie otwarcie zależy od aplikacji.
- Potrzebny jest JavaScript. Ramki wymagają też WebAssembly.

Strona nie zawiera kodu, który cokolwiek wysyła, a reguły przeglądarki dodatkowo blokują pobieranie i wysyłanie danych w tle.

Testy uruchomisz poleceniem `python -m unittest tests.test_pack tests.test_pack_seq`. Wykonanie stron wymaga Node.js, bez niego te testy są pomijane.
