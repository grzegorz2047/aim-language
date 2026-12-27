# Nocna zmiana

**Kiedy warto dopytać o przerwę?** Zmiana od 22:00 do 06:00 trwa 480 minut.
Jeżeli pracownik zrobił przerwę od 23:45 do 00:15, wystarczy odjąć 30 minut.
Wiadomo, że przerwa skończyła się następnego dnia, bo 00:15 pierwszego dnia
wypada przed jej początkiem. Pytanie o dzień byłoby zbędne.

Inspiracją jest [pytanie o obliczanie czasu pracy kierowców na r/excel](https://www.reddit.com/r/excel/comments/1wg67l6/formulas_with_time_past_midnight/)
z września 2026 r. Godziny przykładowej zmiany i przerwy pochodzą z odpowiedzi w wątku.
Obsługę niepełnych danych i wybór pytania dodaliśmy w tym eksperymencie.

## Wypróbuj w AIM 9.0

Uruchom polecenia z katalogu repozytorium. Obie wersje modelu są gotowe do użycia.

```sh
python aim.py run examples/roadmap10/zmiana/zmiana.onnx --bytes 40 5 8 7 145 5 15 0 2 1
python aim.py run examples/roadmap10/zmiana/zmiana.safetensors --bytes 40 5 8 7 145 5 15 0 2 2
python aim.py run examples/roadmap10/zmiana/zmiana.safetensors --bytes 40 5 8 7 145 5 15 0 0 1
```

| Ostatnie dwa bajty | Informacja | Wynik |
|---|---|---|
| `2 1` | Przerwa potwierdzona, dzień końca nieznany | `OK 450 min` |
| `2 2` | Nie wiadomo, czy przerwa się odbyła | `ASK Czy była przerwa? TAK 450 min, NIE 480 min` |
| `0 1` | Potwierdzona przerwa miałaby się zakończyć przed rozpoczęciem | `REFUSE` |

Po `ASK` wpisz odpowiedź w ostatnim bajcie i uruchom model ponownie.
`1` daje 450 minut, `0` daje 480 minut. Po `REFUSE` sprawdź wpisane dane.

## Jak przesłać inną zmianę

Rekord `Shift` zajmuje 10 bajtów. W Pythonie powyższy przypadek `ASK` zapiszesz
jako `struct.pack("<HHHHBB", 1320, 1800, 1425, 15, 2, 2)`.
Pierwsze cztery liczby są 16-bitowe bez znaku, młodszy bajt pierwszy.
Ostatnie dwie zajmują po jednym bajcie.

| Pole | Dopuszczalne wartości w kolejności zapisu |
|---|---|
| `start` | Początek zmiany w minutach od pierwszej północy, 0–1439 |
| `finish` | Koniec od tej samej północy, od `start + 1` do `start + 1439`. 06:00 następnego dnia to 1440 + 360 = 1800 |
| `pause_start` | Początek planowanej przerwy od tej samej północy, 0–2879 |
| `end_clock` | Godzina końca przerwy w minutach od północy jej ostatniego dnia, 0–1439 |
| `end_day` | Dzień końca przerwy. `0` pierwszy, `1` następny, `2` nieznany |
| `taken` | Czy przerwa się odbyła? `0` nie, `1` tak, `2` nie wiadomo |

Wejście modelu ma kształt `uint8[B,10]`. Dla każdej pozycji z `status = 0`
odczytaj z `output` pierwsze `length` bajtów jako UTF-8. Port `output` ma
kształt `uint8[B,96]`, a `length` i `status` mają kształt `int64[B]`.
`REFUSE` jest poprawnie obliczoną odpowiedzią aplikacji przy `status = 0`.

## Kiedy wynik jest jednoznaczny

[Program AIM](../examples/roadmap10/zmiana/zmiana.aim) odrzuca wartości poza
dziedziną. Następnie osobno sprawdza możliwość pracy bez przerwy i z przerwą.
Zmiana trwa krócej niż dobę, więc wskazana godzina końca przerwy może w niej
wystąpić najwyżej raz. Program oblicza różnicę minut modulo 1440, po czym
sprawdza dzień i granice zmiany. Przerwa musi mieć dodatnią długość
i mieścić się w zmianie. Może zająć całą zmianę.

Godziny opisują planowaną przerwę. Gdy `taken = 2` i plan jest niemożliwy,
pozostaje wariant bez przerwy. Przykładowo `0 2` w ostatnich dwóch bajtach
daje `OK 480 min`. Dla potwierdzonej przerwy identyczny plan daje `REFUSE`.
Pytanie powstaje tylko wtedy, gdy oba warianty są możliwe i dają różne wyniki.

Przykład obsługuje jedną zmianę, najwyżej jedną przerwę i stałe przesunięcie
względem UTC. Wymaga znanego początku i końca zmiany. Pomija zmianę czasu
letniego i zimowego oraz reguły płacowe. Wszystkie obliczenia wykonuje model.
`ASK` to tekst wypisywany przez `print`. Składnia `?` i `else ask` pozostaje
propozycją na przyszłość.

## Sprawdź obie wersje

```sh
python aim.py build examples/roadmap10/zmiana/zmiana.aim
python aim.py test examples/roadmap10/zmiana/zmiana.aim examples/roadmap10/zmiana/zmiana.test.csv
python -m unittest tests.test_roadmap10_zmiana
```

[Plik CSV](../examples/roadmap10/zmiana/zmiana.test.csv) zawiera 12 przykładów.
[Test niezależny](../tests/test_roadmap10_zmiana.py) porównuje modele
z wyliczeniem wszystkich możliwych dni i odpowiedzi. Dla tej samej zmiany
i początku przerwy sprawdza 1440 minut końca × 3 kody dnia × 3 kody przerwy,
łącznie 12 960 przypadków. Modele zgodziły się z niezależnym wyliczeniem
we wszystkich przypadkach. Pytanie padło 750 razy. Przerwa mogła kończyć się
w każdej z 375 minut od 23:46 do 06:00 włącznie. Przy nieznanej odpowiedzi
na pytanie o przerwę dla każdej minuty pasowały dwa kody dnia, właściwy
i nieznany. Test obejmuje także granice dziedziny i 1024 losowe zmiany.
