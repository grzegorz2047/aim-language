# AIM 16.1 · Historia odczytów i powrót do wyniku

Jeżeli chcesz jutro sprawdzić, skąd wzięła się propozycja spaceru, wybierz `--save` już dziś. Do listy potwierdzonych prób wystarczy `--history`. Można włączyć obie opcje. Zacznij od [ćwiczeń offline](rest-16.md), żeby poznać działanie programu bez wysyłania zapytania.

## Zapisz raz, odtwarzaj offline

W głównym katalogu repozytorium wybierz nową nazwę pliku i prywatny katalog historii. Pierwsze polecenie wymaga połączenia. Przeczytaj adres oraz miejsca zapisu. Wpisz `tak` tylko jeśli zgadzasz się na tę jedną próbę.

```sh
python aim.py tool --catalog demos/catalog.json --ask "Spacer w Warszawie" --live --history moje-odczyty --save spacer-1.json --json
python aim.py history moje-odczyty
python aim.py tool --catalog demos/catalog.json --ask "Spacer w Warszawie" --replay spacer-1.json --json
```

Ostatnie dwa polecenia działają bez sieci. Porównaj `start_utc`, `end_utc`, `input_bytes` i `output_bytes`. Tryb `replay` oznacza wynik historyczny. Aby sprawdzić zmianę pogody, zrób **nowy** potwierdzony odczyt pod inną nazwą.

| Co zostaje lokalnie | Zawartość i zastosowanie |
|---|---|
| `--history moje-odczyty` | Oddzielny wpis `read-ID.json`. Zawiera identyfikator, czas próby, narzędzie, host, nazwy parametrów, skrót powiązania ustawień z modelami i status. Po sukcesie dochodzą czasy, skrót odpowiedzi i bajty wyniku. Nie przechowuje treści pytania, wartości parametrów ani pełnej odpowiedzi. Sam wynik może ujawniać dane. |
| `--save spacer-1.json` | Zapis `aim.read/1` z całą odpowiedzią Base64, także niewykorzystanymi polami, czasem UTC oraz skrótami żądania i wyniku. Base64 jest odwracalne. Chroń plik jak surowe dane. Wymaga nowej nazwy w istniejącym folderze. |
| Bez obu opcji | Po potwierdzeniu pozostaje lokalny licznik prób. Nie powstają historia ani kopia do odtworzenia. |

Odmowa lub nieznane pytanie nie wykonują GET i nie tworzą wpisu. Po zgodzie i rezerwacji limitu historia zapisuje `ATTEMPT` przed wysłaniem. Taki wpis może pozostać po błędzie sieci, walidacji lub przerwaniu procesu. Nie potwierdza dostarczenia żądania. Po poprawnym przeliczeniu wpis otrzymuje `OK`, a wynik JSON zawiera `receipt_id`. Gdy nie powiedzie się końcowy zapis, sprawdź `save_error` oraz kod zakończenia 1. Sam wynik może pozostać dostępny.

`--replay` wymaga zgodności ustawień, modeli i wariantu. Klient ponownie sprawdza dane względem **zapisanego czasu pobrania**, uruchamia modele i sprawdza skrót wyniku. Zachowaj też wersję programu, źródła i ustawienia. Zmiana miasta, limitu w ustawieniach, wag lub bajtów może uniemożliwić odtworzenie. Skróty pomagają wykryć przypadkowe zmiany. Osoba kontrolująca plik może przeliczyć je ponownie. Nie traktuj kopii jako dowodu pochodzenia.

## Usuń wpis i kopię

```sh
python aim.py history moje-odczyty
python aim.py history moje-odczyty --delete 0123456789abcdef01234567 --confirm
```

Wstaw dokładne 24 znaki `id` z listy zamiast przykładowego identyfikatora. Sprawdź najpierw datę i host. Polecenie usuwa tylko ten wpis. Aby skasować kopię do odtworzenia, usuń osobno wybrany plik `spacer-1.json` w menedżerze plików. Nie ma automatycznego kasowania historii ani kopii.

## Jak rozumieć trzy czasy

- `attempted_at` w historii oznacza początek potwierdzonej próby.
- `read_at` oznacza czas UTC po pobraniu. Dla `--fixture` jest pusty. W `--replay` pozostaje ten z wcześniejszego odczytu.
- `data_at` w wersji 2 pochodzi z danych usługi przeliczonych na UTC. W spacerze jest to początek osi prognozy. W tabeli kursów to umowna północ daty obowiązywania kursu. Te wartości nie podają dokładnej chwili utworzenia prognozy czy publikacji tabeli.

## Ustaw regułę świeżości

W `settings.json` wersji 2 pole `freshness` jest obowiązkowe. Sprawdź je przez `python aim.py tool --settings demos/spacer/api2/settings.json --check-config`. [Tokio](../demos/spacer/api2/settings.json) używa takiej reguły.

```json
{
  "format": "iso",
  "path": "/dateTime",
  "offset_minutes": 540,
  "max_age_s": 90,
  "max_future_s": 5,
  "match_clock": {"hour": "/hour", "minute": "/minute"}
}
```

Dla `iso` i `date` ważność `max_age_s` wynosi od 1 s do 31 dni. Domyślna tolerancja przyszłości to 0 s. `max_future_s` przyjmuje wyłącznie całkowite 0–60 s. W Tokio przyjmujemy czas źródła od 90 s przed pobraniem do 5 s po nim, włącznie. Tolerancja pomaga przy małej rozbieżności zegarów. Stare dane nadal wygasają po 90 s.

- `iso` wymaga daty i czasu, np. `2026-01-03T17:30:00.0500000+09:00`. Dopuszcza od 1 do 9 cyfr części ułamkowej sekundy. Granice są sprawdzane z zachowaniem tych cyfr, w raporcie czas ma najwyżej sześć. Przy liczbowym `offset_minutes` od −840 do 840 brakujące przesunięcie pochodzi z ustawień, a jawne musi się zgadzać. `match_clock` wymaga zgodności osobnych całkowitych pól godziny i minuty z czasem lokalnym.
- Dla zmiennej strefy, np. czasu letniego, `"offset_minutes": "source"` wymaga przy każdym odczycie `Z` lub jawnego przesunięcia od −14:00 do +14:00. Tylko `iso` bez `match_clock`. Klient ufa przesunięciu serwera i nie odtwarza reguł geograficznych.
- `date` oznacza północ dnia `RRRR-MM-DD` w zadanym stałym przesunięciu. Jeśli chcesz objąć całą dobę, podaj co najmniej 86 400 s. [Kurs EUR](../demos/kurs/settings.json) dopuszcza 7 dni od północy UTC.
- `{"format":"timeline"}` działa z [osią spaceru](../demos/spacer/settings.json). Wymaga ciągłych pełnych godzin UTC od bieżącej godziny pobrania. Jeśli godzina zmieniła się podczas zapytania, sprawdź zegar i ponów odczyt po kolejnej zgodzie.

`--fixture` pomija porównanie z aktualnym zegarem. Nadal sprawdza składnię dat, zgodność przesunięcia, wymagane pola, ciągłość osi oraz jednostki. Przy błędzie zegara sprawdź czas urządzenia, strefę usługi i znacznik w odpowiedzi.

Jeżeli jeden wpis jest uszkodzony, `aim history` wypisze ostrzeżenie z nazwą pliku osobno na wyjściu błędów. Lista JSON nadal zawiera poprawne wpisy. Polecenie `--delete` odmawia skasowania pliku, którego nie rozpoznaje jako potwierdzenia. Sprawdź go ręcznie.

## Limit odczytów

`requests_per_minute` przyjmuje w wersji 2 liczbę całkowitą 1–60. Domyślna wartość to 30. Po zgodzie próba zużywa miejsce także przy błędzie pobrania. Dla danego hosta sumują się odczyty różnych narzędzi i procesów używających tego samego katalogu stanu. Obowiązuje próg właśnie uruchamianego narzędzia. Po przekroczeniu limitu odczekaj minutę.

Licznik SQLite przechowuje skrót hosta i czas w `~/.aim/requests.sqlite3` lub w katalogu `AIM_STATE_DIR`. Przy kolejnych rezerwacjach usuwa wpisy sprzed co najmniej 60 s i te ponad 60 s w przyszłości po dużej korekcie zegara. Małe cofnięcie czasu zachowuje ostatnie próby. To ograniczenie lokalne. Niezależnie przestrzegaj [zasad dostawcy](rest-16.md#źródła-i-użycie-danych).

```sh
python -m unittest tests.test_read161 tests.test_freshness16 tests.test_tool16
```
