# Paczka · czy zdążę po pracy?

O 18:15 możesz odebrać przesyłkę przy Rynku 8. Punkt zamyka się o 20:00, ale termin odbioru upływa o 19:30. Jeśli przewoźnik przekieruje tę samą paczkę na Lipową 4, przyjedziesz za późno. Tam drzwi zamykają się o 18:00.

To ćwiczenie na fikcyjnych danych z 15 stycznia 2027 r. Możesz zmienić godzinę przyjazdu i wersję powiadomienia. Nie wpisuj numeru przesyłki ani kodu odbioru.

## Uruchom w terminalu

Z katalogu repozytorium po instalacji AIM wykonaj

~~~sh
aim bind demos/paczka22/binding.json --set przyjazd=18:15
aim bind demos/paczka22/binding.json --set przyjazd=19:30 --json
aim schema demos/paczka22/odbior.aim --format json -o odbior.schema.json
~~~

Pierwsze wywołanie pokaże „Tak, zdążysz” oraz pięć pól z ich pochodzeniem. Drugie zwróci wynik [4, 1]. Kod 4 oznacza upływ terminu, a 1 oznacza Rynek 8. Przyjazd dokładnie na otwarcie jest dozwolony. Zamknięcie i termin stanowią granice wyłączne. W przypadku remisu pierwszeństwo ma komunikat o zamknięciu.

| Pierwszy bajt | Znaczenie |
|---|---|
| 1 | Można odebrać |
| 2 | Jeszcze za wcześnie |
| 3 | Punkt jest już zamknięty |
| 4 | Minął termin odbioru |
| 6 | Termin mija najpóźniej w chwili otwarcia |

Drugi bajt wskazuje punkt. Lipowa 4 ma numer 2. Pole `decision` opisuje gotowość danych. `HIT` oznacza wykonanie obliczenia, także gdy jest już za późno. `ASK`, `CLARIFY` i `CONFLICT` mają `output: null`. Program decyzji pozostaje wtedy niewykonany. Sprawdź `reason` i `field`. Poprawne odpowiedzi protokołu, również odmowy, kończą się kodem procesu 0. Niepoprawny opis projektu, uszkodzony plik lub zły argument kończą polecenie kodem 2.

## 21.1 · Od godziny do minut

`aim bind` obsługuje samodzielny program z `record` i `frame`. Deklaracje `model`, `adapter`, `import`, `action` i `decide` na poziomie programu kończą polecenie przed odczytem dodatkowych plików. Dzięki temu katalog, z którego uruchamiasz polecenie, nie wybiera wag.

Po każdej zmianie tabeli CSV sprawdź jej treść i zaktualizuj `sha256` we właściwym wpisie manifestu zgodnie z [instrukcją źródeł](zrodla-19.md). W PowerShell obliczysz skrót poleceniem `(Get-FileHash -Algorithm SHA256 -LiteralPath .\paczka.csv).Hash.ToLowerInvariant()`. Dla wcześniejszej zmiany planu nadaj potwierdzonemu zawiadomieniu wyższą rangę albo wskaż zastępowany wpis przez uprawnione `replaces`. Gdy rangi i szczegółowość są równe, późniejszy początek obowiązywania może dać pierwszeństwo planowi. Zastąpione wpisy odczytasz w `evidence` w polu `replaced` po użyciu `--json`.

Zacznij od [programu AIM](../demos/paczka22/odbior.aim) i [wiązania JSON](../demos/paczka22/binding.json). Deklaracja w rekordzie ustala typ, skalę, jednostkę i zakres.

~~~aim
przyjazd: u16le scale 1 unit "min" in 0.0..=1439.0
~~~

`--set przyjazd=18:15` daje 1095 minut. Wartość trafia do tego samego kodera rekordu co w `aim schema`. Wybranie godziny 24:00 wymaga zmiany dnia. Nie ma automatycznego zaokrąglania ani zastępowania braków zerem.

Wiązanie wymienia każde pole dokładnie raz. O kolejności odczytu decyduje rekord AIM. Poniżej fragment.

~~~json
{
  "punkt": {"intent": "punkt", "type": "enum", "values": {"Rynek 8": 1, "Lipowa 4": 2}},
  "otwarcie": {"intent": "otwarcie", "via": "punkt", "type": "minute"},
  "termin": {"intent": "termin", "when": "punkt", "type": "minute"},
  "przyjazd": {"user": true, "type": "minute"}
}
~~~

1. `scope` i `item` wskazują wspólny zakres i przedmiot, tutaj miasto i paczkę A. Przewoźnik potwierdza punkt oraz termin dla tej paczki. Każdy odczyt korzysta z [manifestu źródeł AIM 19](../demos/paczka22/manifest.json).
2. `via` wybiera jako przedmiot kolejnego odczytu oryginalną nazwę z wcześniejszego pola słownikowego. Dopuszczone są tylko wartości potwierdzone w źródle i obecne w słowniku. Godziny Rynek 8 i Lipowa 4 nie mogą się pomieszać. Próba podania punktu przez `--set` kończy się błędem.
3. `day` i `zone` ustalają datę oraz strefę IANA. Fakt typu `minute` ma jednostkę źródłową text i zapis `2027-01-15 18:00 Europe/Warsaw`. Wartość użytkownika ma format HH:MM w tej samej strefie. AIM sprawdza każdą minutę dnia w bazie stref. Dzień z luką lub powtórzoną godziną blokuje obliczenie. Przedział `interval` musi zaczynać się wcześniej, niż się kończy, w tym samym dniu i miejscu.
4. `--today` służy wyłącznie do odtworzenia dnia sprawdzenia ważności źródeł w teście. Domyślnie to bieżąca data w strefie projektu. Dzień odbioru jest niezależny. CLI wyróżnia symulację z podaną datą (`simulated_today`) i datę historyczną odbioru (`historical`, gdy `day < today`). Nie ustawiaj daty testowej w celu obejścia wygaśnięcia źródła.
5. AIM kontroluje wersję przy każdym odczycie i ponownie przed wykonaniem. Po zmianie dokumentu ponów próbę. W JSON zajrzyj do `fields` po wartość i jednostkę oraz do `evidence` po pytanie, dokładny cytat, położenie w pliku, skrót źródła i pokrycie. `origin: user` wyróżnia Twoje dane.

Do własnego projektu użyj samodzielnego programu `record` z `frame` i polami skalarnymi. Plik programu i manifest umieść obok wiązania. Obsługiwane są `enum` z różnymi liczbami w zakresie pola, `minute` z jednostką min oraz `integer` dla nieujemnej liczby dni z jednostką days. Dwie ostatnie konwersje wymagają skali 1. Słownik `results` opcjonalnie przypisuje opis do pierwszego bajtu wyjścia. Kolejne pola użytkownika dodasz powtarzając `--set`.

## 22.0 · Sprawdź przekierowanie i źródła

Pole `when` przekazuje potwierdzoną nazwę punktu jako warunek. Przedmiotem pytania pozostaje `paczka-a`. W manifeście `conditions.termin` wymienia Rynek 8 i Lipową 4. W tabeli przewoźnika wpis T1 potwierdza termin wyłącznie dla Rynku. Przekierowanie P2 wymaga osobnego wpisu T2 z warunkiem Lipowa 4, nawet jeśli nadal obowiązuje godzina 19:30. Ogólny wpis z warunkiem `*` nie wystarczy do potwierdzenia terminu dla konkretnego miejsca.

Wygeneruj kopie projektu w dwóch nowych katalogach. W pierwszej sprawdź wynik [3, 2] oraz dowody P2, L1, L2 i T2. W drugiej brakuje potwierdzenia terminu. Nawet przy przyjeździe przed zamknięciem dostaniesz `ASK`, `NO_CLAIM`, pole `termin` i pusty wynik.

~~~sh
python demos/paczka22/scenarios.py moja-paczka --case 1 --variant 1
aim bind moja-paczka/binding.json --set przyjazd=18:15 --json
python demos/paczka22/scenarios.py brak-terminu --case 3 --variant 3
aim bind brak-terminu/binding.json --set przyjazd=17:30 --json
~~~

Wariant 0 to plan, 1 oznacza zmianę odwracającą decyzję przy przykładowej godzinie, 2 zmienia godziny innego punktu, 3 usuwa lub podważa potwierdzenie zamknięcia albo terminu. Sprawdź szczególnie scenariusze 1 i 2 w wariancie 3. Zobaczysz odpowiednio brak wpisu i dwa sprzeczne wpisy. W ćwiczeniu zmiany mają rangę 8, pozostałe źródła rangę 5. Ranga i długi okres ważności przykładowych dokumentów są założeniami demonstracji.

Obie granice `interval` muszą pochodzić ze źródeł i mieć zgodne odwołania `via` i `when`. Użytkownik może podać godzinę przyjazdu. Gdy źródło wymaga warunku, a wiązanie go nie dostarcza, otrzymasz `ASK UNSUPPORTED_CONDITION`. Popraw opis projektu. Plik wiązania musi być zwykłym plikiem.

Wartość `!cancel` wycofuje wpis i zatrzymuje obliczenie z komunikatem `CANCELLED`. Odwołanie `replaces` ma postać identyfikatora, znaku @ i 64 cyfr szesnastkowych SHA-256 źródła. Niepoprawny zapis zatrzymuje wczytywanie konfiguracji z kodem procesu 2. Poprawnie sformatowany skrót do innej wersji albo brak uprawnienia `can_replace` powoduje podczas odczytu `ASK INVALID_SOURCE`. Nie otrzymasz decyzji o odbiorze.

## Własny plik HTML bez serwera

~~~sh
python demos/paczka22/build.py --output dist/pages-catalog/paczka22.html
node demos/paczka22/check.cjs dist/pages-catalog/paczka22.html
python -m unittest discover -s tests -p test_binding22.py
~~~

Po pierwszym poleceniu otwórz plik w przeglądarce. Możesz pobrać z niego ONNX i SafeTensors. Drugi krok testuje stronę i wymaga instalacji zależności `site` oraz przeglądarek Playwright Chromium i Firefox. Do samego korzystania z HTML wystarczy przeglądarka z Wasm.

Budowanie weryfikuje pełne dokumenty przez CLI. Strona zawiera zatwierdzone migawki, cytaty i program Wasm z tego samego planu co model AIM. W przeglądarce zmieniasz scenariusz i godzinę, a decyzja jest obliczana ponownie. Strona nie czyta ponownie plików z dysku ani nie pobiera nowych powiadomień. Udostępnienie HTML ujawnia także osadzone cytaty. Do publicznej wersji używaj tylko jawnych danych.

Próba obejmuje sześć rodzajów zmiany po pięć godzin, każdy w czterech wersjach. Liczy się cały zestaw poprawnych wyników, powodów oraz dowodów. Wagi są stałe. To test poprawności przepływu danych, bez wniosków o uczeniu języka naturalnego.
