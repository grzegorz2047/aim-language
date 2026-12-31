# Kilka źródeł i jedna odpowiedź

Za pomocą `aim sources` sprawdzisz, który wpis obowiązuje danego dnia, przeczytasz cytaty i zobaczysz, kto wprowadził korektę. Wystarczą pliki UTF-8 i zainstalowany [CLI AIM](cli.md). Ćwiczenia wykonuj w głównym katalogu projektu. Oba przykłady korzystają z fikcyjnych danych i działają offline.

## 18.2 • Połącz harmonogram z komunikatem

```sh
aim sources ask demos/zrodla19/kalendarz.json --scope lipowa --intent odbior --subject papier --day 2027-01-01 --json
```

Odczytaj `value`. Wynik to `2027-01-11`. Firma podała nową datę w [kopii odpowiedzi REST](../demos/zrodla19/firma.json). W polu `evidence` znajdziesz wpis `W01`, a w `replaced` poprzedni wpis `G01` z [kalendarza gminy](../demos/zrodla19/gmina.csv). Sekcja `coverage` wymienia też [ogłoszenia osiedla](../demos/zrodla19/osiedle.csv). Sprawdziliśmy ich treść, chociaż nie potwierdzają tego terminu.

**Własny projekt.** Zacznij od jednego pliku i jednego pytania. Zapisz poniższy tekst jako `plan.csv` w UTF-8 bez BOM. Kolejność nagłówków jest istotna. Przecinek za `date` zostawia ostatnią kolumnę pustą.

```csv
id,scope,intent,subject,condition,start,end,value,unit,replaces
P1,grupa-a,termin,spotkanie,*,2027-01-01,2027-01-31,2027-01-18,date,
```

Wylicz skrót zawartości. Również zmiana końców linii spowoduje zmianę skrótu.

```sh
python -c "from hashlib import sha256; from pathlib import Path; print(sha256(Path('plan.csv').read_bytes()).hexdigest())"
```

Utwórz `projekt.json` w tym samym katalogu. Zastąp `SKROT` otrzymaną wartością. Ustaw `checked` na dzień faktycznego sprawdzenia dokumentu i `expires` na ostatni dzień, w którym chcesz polegać na tej kopii.

```json
{
  "version": 19,
  "units": {"termin": "date"},
  "sources": [
    {
      "id": "plan",
      "path": "plan.csv",
      "scopes": ["grupa-a"],
      "rank": 1,
      "checked": "2026-12-28",
      "expires": "2027-01-31",
      "sha256": "SKROT"
    }
  ]
}
```

```sh
aim sources review projekt.json
aim sources ask projekt.json --scope grupa-a --intent termin --subject spotkanie --day 2027-01-02
```

Wynik to 18 stycznia, o ile kopia jest aktualna. **Dzień sprawy i dzień kontroli to różne daty.** Opcja `--day` wskazuje, które reguły obowiązywały w wybranym dniu. Aktualność kopii CLI sprawdza według bieżącej lokalnej daty. Przy `STALE_SOURCE` sprawdź u wydawcy, czy dokument nadal obowiązuje. Podczas testu w Pythonie można ustawić zegar wprost.

```python
from aim_lang.assistant.sources import query

wynik = query("projekt.json", scope="grupa-a", intent="termin",
              subject="spotkanie", day="2027-01-02", today="2026-12-28")
assert wynik["decision"] == "HIT"
assert wynik["value"] == "2027-01-18"
print(wynik["evidence"][0]["fields"]["value"])
```

### Jak opisać fakty

| Pole | Co wpisujesz |
|---|---|
| `id` | Unikalny w projekcie identyfikator wpisu, do 80 znaków ASCII. Dozwolone litery, cyfry, kropki, myślniki i podkreślenia. Osobną nazwę ma plik w `sources[].id`. |
| `scope` | Zakres, np. ulica lub grupa. Musi występować w `scopes` danego źródła. |
| `intent` i `subject` | Cel i przedmiot, np. `koszt` i `ekspertyza`. Druga usługa z tego samego cennika ma własny przedmiot. |
| `condition` | `*` w danych oznacza regułę ogólną. Inna etykieta wskazuje wyjątek. W pytaniu nieznany warunek oznacz `?` lub pomiń opcję. |
| `start` i `end` | Daty obowiązywania w formacie `YYYY-MM-DD`, włącznie z obiema granicami. Puste pole oznacza brak danej granicy. |
| `value` | Tekst odpowiadający jednostce. `!cancel` oznacza odwołanie. |
| `unit` | Jednostka z `units` dla tego celu. `date` oznacza datę, `days` nieujemną liczbę całkowitą, `PLN` kwotę np. `15.00`, `bool` tekst `true` lub `false`, `text` dowolny niepusty tekst w jednej linii. |
| `replaces` | Puste lub lista odwołań `id_wpisu@sha256_pliku` rozdzielonych spacjami. Przykład znajduje się w [komunikacie firmy](../demos/zrodla19/firma.json). |

**Plik JSON po pobraniu z REST.** Skorzystaj z [przykładu firmy](../demos/zrodla19/firma.json) jako wzoru. Zapisz tablicę obiektów o dokładnie tych samych nazwach pól co w nagłówku CSV. Wszystkie wartości, także kwoty i daty, zapisz jako ciągi znaków. Puste pole to `""`. W razie innego układu API najpierw przygotuj taką tabelę. Cytat potwierdza zapisany plik. Jeśli przekształcasz dane, zachowaj także pierwotną odpowiedź i sposób przekształcenia do własnej kontroli.

**Kolejne źródło.** Dodaj następny obiekt do `sources`. Podaj względną ścieżkę z ukośnikiem `/` do pliku w katalogu projektu lub podkatalogu. Ścieżka nie może zawierać dowiązań ani punktów połączenia katalogów. `rank` to liczba całkowita od 0 do 127. Źródło uprawnione do zastępowania wpisów planu otrzyma w manifeście `"can_replace": ["plan"]`. Korekta wskazuje konkretny wpis i skrót jego pliku. Zastępowany i nowy wpis muszą dotyczyć tego samego zakresu, celu, przedmiotu i warunku. Zmiana dat wypiera wcześniejszy wpis tylko w okresie obowiązywania korekty. Przy odwołaniu wpisz `!cancel` i wskaż w `replaces` odwoływany wpis.

Plik tekstowy, CSV lub JSON ma najwyżej 1 MiB. Obowiązuje limit 32 źródeł i 1000 wpisów na odczyt. W CSV używaj jednego fizycznego wiersza na wpis, przecinków i podwójnego cudzysłowu. Wartość może zawierać do 512 znaków drukowalnych bez skrajnych spacji. Program nie pobiera plików z sieci, nie wyszukuje nowych publikacji i nie może potwierdzić autentyczności nieznanego wydawcy. Sam skrót umożliwia wykrycie zmiany pliku względem zaufanej listy.

## 18.2 • Sprawdź aneks napisany zwykłym językiem

**Tryb eksperymentalny.** Ćwiczenie korzysta z [fikcyjnego regulaminu](../demos/zrodla19/regulamin.csv), [cennika](../demos/zrodla19/cennik.csv) i [aneksu](../demos/zrodla19/aneks.txt). Zasady dotyczą wyłącznie ćwiczenia. Skopiuj przykład do nieistniejącego jeszcze katalogu. Potwierdzenie zmienia kopię manifestu.

```sh
python -c "from shutil import copytree; copytree('demos/zrodla19', 'dist/sklep-mewa')"
aim sources ask dist/sklep-mewa/sklep.json --scope sklep --intent limit --subject elektronika --day 2026-02-10
aim sources review dist/sklep-mewa/sklep.json
```

Przed pierwszym zatwierdzeniem otrzymasz `ASK` z przyczyną `UNCONFIRMED_CLAIM`. W podglądzie sprawdź pełny tekst `sources[].text` i wszystkie wskazane w `pending` pliki. Porównaj propozycję `A01` z cytatami przy `claims[].evidence.fields`. Początek obowiązywania jest w pierwszym zdaniu. Drugie zdanie podaje 30 dni i wymaga nienaruszonej plomby. Sprawdź także dwa wpisy `absent`. Oznaczają, że aneks nie wypowiada się o cenie żadnej z tych usług.

Po sprawdzeniu zastąp `KOD` wartością z `confirm`. Jedno potwierdzenie dotyczy wszystkich propozycji w tym podglądzie. Jeśli widzisz błąd, najpierw popraw opis i wróć do `review`.

```sh
aim sources confirm dist/sklep-mewa/sklep.json --confirm KOD
aim sources ask dist/sklep-mewa/sklep.json --scope sklep --intent limit --subject elektronika --day 2026-02-10
aim sources ask dist/sklep-mewa/sklep.json --scope sklep --intent limit --subject elektronika --day 2026-02-10 --condition plomba --json
aim sources ask dist/sklep-mewa/sklep.json --scope sklep --intent koszt --subject zwrot --day 2026-02-10
```

Po potwierdzeniu pierwsze pytanie daje `CLARIFY`. W drugim `plomba` oznacza nienaruszoną plombę i uruchamia wyjątek 30 dni. Dla `otwarte` obowiązuje ogólna reguła 14 dni. Ostatnie pytanie zwraca `15.00 PLN`. Zmień `zwrot` na `ekspertyza`, aby uzyskać `49.50 PLN`.

Przy własnym pliku `.txt` przygotuj ręcznie `claims` jak w [przykładzie](../demos/zrodla19/sklep.json). Każde twierdzenie zawiera pola tabeli i dodatkowy słownik `proof`. Umieść w nim unikalne cytaty dla wszystkich pól poza `id`. Cytat ma wskazywać jednoznaczny zapis danej liczby lub daty. Przykładowo `Od 1 września 2026 r.` odpowiada dacie `2026-09-01`, a `6 zł` i `12,30 zł` odpowiadają kwotom `6.00` i `12.30`. W cytacie grupy tysięcy może rozdzielać spacja, również nierozdzielająca. Przykładowo `1 234,50 zł` w pliku tekstowym odpowiada wartości `1234.50` w manifeście. Dla jednostki `days` dozwolone są m.in. `1 dnia` lub `30 dni`. Zwrócony cytat i jego położenie odpowiadają oryginalnemu tekstowi. Z każdej daty zrób osobny cytat. Dla niewskazanej granicy dat, reguły ogólnej i braku korekty wpisz w `proof` jawne `null`. Uzupełnij `absent` dla sprawdzonych kluczy, których dokument nie reguluje. Brak opisu nowego tekstu nie jest dowodem braku reguły.

**Zobacz też całe zdanie w podglądzie.** Liczby w ułamku `3/7 zł`, w zakresie `8–14 dni` i w kwocie `6 zł 50 gr` nie są osobnymi wartościami. Program odrzuci próbę wycięcia z nich kolejno `7 zł`, `14 dni` i `6 zł`. Również `14 dni roboczych` nie można opisać samą liczbą dni kalendarzowych. Gdy znaczenie zależy od dopisku, zdefiniuj cel z jednostką `text` i jako wartość wskaż pełną frazę. Kontrola typowych zapisów nie obejmuje wszystkich sposobów sformułowania wyjątku.

Sprawdzając dany klucz, bierzesz odpowiedzialność za uwzględnienie **wszystkich okresów i wyjątków**. Zatwierdzenie przypisuje interpretację do wersji danych. Program nie rozumie samodzielnie całego tekstu i może nie wykryć pominiętej negacji albo warunku w innym zdaniu. Używaj zaufanego manifestu i kontrolowanych etykiet. Przy niepewności pozostaw `?`.

### Jak odpowiedzieć na pytanie o warunek

Opcjonalny słownik w manifeście sklepu ma postać `"conditions": {"limit": ["plomba", "otwarte"]}`. Wymienia dozwolone etykiety celu `limit`. Bez niego dozwolone nazwy wynikają z wyjątków zapisanych w źródłach dla konkretnego klucza. Nazwy rozróżniają wielkie i małe litery. `Plomba` lub `plombaa` dają `CLARIFY` z przyczyną `UNKNOWN_CONDITION`. Wybierz dosłowną etykietę z `options`.

- `--condition none` oznacza „żaden z tych wyjątków nie zachodzi”. Program może wtedy wybrać regułę ogólną lub zwrócić `ASK`, jeśli jej brakuje.
- Pominięcie `--condition`, podanie `?` lub `*` oznacza nieznany stan. Program poprosi o rozstrzygnięcie, jeśli od warunku zależy wybór wpisu.
- W źródłach tylko `*` oznacza regułę ogólną. `?`, `*` i `none` to nazwy zastrzeżone, pomiń je w słowniku.

## 18.3 • W jaki sposób model wybiera odpowiedź

1. AIM rozlicza wszystkie źródła zadeklarowane dla wskazanego zakresu. Pliki tabelaryczne odczytuje w całości. W prozie wymaga pokrycia pełnego klucza `scope`, `intent` i `subject`. Odczytanie innej usługi z cennika nie wystarcza do potwierdzenia ceny zwrotu.
2. Program sprawdza datę sprawy, warunek i jawne korekty. Pięć pasujących, aktywnych wpisów da `ASK` z `TOO_MANY_CLAIMS`, liczbą `count` i listą `slots`. Przeterminowane wpisy nie zużywają miejsca.
3. [Program AIM w module reguł](../aim_lang/assistant/sources_model.py) wybiera najwyższą rangę. Przy remisie wybiera późniejszy początek obowiązywania, a następnie pasujący wyjątek. Jeżeli wśród najlepszych wpisów jest wyjątek, a pytanie nie określa warunku, program poprosi o doprecyzowanie.
4. Równorzędne różne wartości dają `CONFLICT`, jednakowe dają `HIT` i listę wszystkich dowodów. Odwołanie bez nowej daty daje `ASK` z `CANCELLED`. Program porównuje wynik SafeTensors i ONNX.

W `slots` znajdziesz kolejność wpisów dla tego jednego pytania. Bity `mask` wskazują zwycięskie wpisy od najmłodszego bitu. Do dalszej pracy wybieraj trwałe `claim_id` z `evidence`. Pole `span` wskazuje bajty cytatu w oryginalnym UTF-8, od pierwszej pozycji włącznie do ostatniej wyłącznie. W JSON cytat pola może obejmować cudzysłowy i zapisane sekwencje specjalne. Odczytaną wartość znajdziesz obok w `value`.

| Przyczyna | Co zrobić |
|---|---|
| `UNREAD_SOURCE` | Przywróć brakujący plik albo dokończ sprawdzanie klucza w prozie. |
| `CHANGED_SOURCE` | Sprawdź treść, pochodzenie, skrót pliku i odwołania do poprzedniej wersji. Potwierdź tekst ponownie. |
| `STALE_SOURCE` | Zweryfikuj daty ostatniego sprawdzenia i ważności kopii. |
| `UNCONFIRMED_CLAIM` | Przejrzyj treść i interpretację przez `review`. |
| `NO_CLAIM` | Sprawdź przedmiot, dzień sprawy i warunek. |
| `DIFFERENT_VALUES` | Porównaj równorzędne cytaty. Poproś wydawcę o rozstrzygnięcie. |

Przy każdym pytaniu program czyta pliki ponownie. `manifest_sha256` w wyniku zapytania obejmuje źródła tego zakresu, ich stan i jednostkę celu. Nowy aneks zmienia ten skrót nawet wtedy, gdy nie zmienił się żaden wcześniejszy plik. W `review` to pole oznacza skrót całego pliku manifestu. `policy_sha256` wskazuje wersję modelu reguł. Aktualizacja harmonogramu nie wymaga zmiany modelu.

## Testy i granice badania

```sh
python -m unittest tests.test_sources19 tests.test_sources_cli
aim sources test demos/zrodla19/kalendarz.json demos/odbior19/pytania.json
```

Testy obejmują zmianę wersji, korekty i cykle, niepełną kontrolę cennika, błędną datę aneksu, podmianę jednostki, zakresy UTF-8 i liczebność zbioru po odfiltrowaniu. Próba 4000 układów porównuje oba formaty wag z niezależnym wyliczeniem. Jeśli masz Node.js, obejmuje także WebAssembly.

[Zestaw A](../demos/zrodla19/tor-a.json) i [zestaw B](../demos/zrodla19/tor-b.json) przygotował Claude z niezależnymi autorami syntetycznych przykładów. A był jawny od początku. Zestaw B ujawniono po ocenie kandydata i od tego momentu służy wyłącznie do sprawdzania regresji. Adapter `evaluate_prepared` przyjmuje już opisane pola. W teście sprawdzamy kody decyzji i identyfikatory źródeł w każdej kolejności twierdzeń. Nie przekazujemy adapterowi oczekiwanych odpowiedzi. W A wynik 19/19 obejmuje 14 niezależnych spraw. W B wynik 39/39 obejmuje 28 niezależnych spraw. Pozostałe przypadki są wariantami kontrastowymi. Ten wynik mierzy wybór źródła po przygotowaniu danych. Osobnego badania wymaga rozumienie swobodnego pytania oraz czas, jaki człowiek poświęca na opis dokumentów.

Dodatkowe testy regresji odtwarzają m.in. korektę dotyczącą innego warunku, łańcuch zmian wygasających w różnych dniach, konflikt z odwołaniem, datę podpisania użytą zamiast daty obowiązywania i błędną jednostkę w innej usłudze tego samego cennika. W odrębnej próbie C przez adapter przechodziło 28 z 28 oraz 27 z 27 reprezentowalnych przypadków. Osiem przypadków w pierwszej części i trzy w drugiej pominięto, ponieważ adapter do CSV nie odwzorował części dowodów tekstowych i zastąpienia w jednym dokumencie. Testy konkretnych błędów cytatów uruchamiamy bezpośrednio na plikach tekstowych.
