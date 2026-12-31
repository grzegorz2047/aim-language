# Kiedy na spacer? • REST i narzędzia w AIM

**[Otwórz przykład](https://grzegorz2047.pl/aim-language/spacer.html)** · [Ustawienia](settings.json) · [Drugi przykład z innym API](api2/README.md) · [Plan 16.0](../../docs/plan-16.0.md)

To pierwszy przykład klienta GET z etapu 15.1. Obecne pliki korzystają z ustawień w wersji 2. Zobacz [pięć narzędzi i katalog](../../docs/rest-16.md) oraz [historię, limity i odtwarzanie](../../docs/historia-16.md).

## Wypróbuj w minutę

Po otwarciu strony widzisz **fikcyjne dane** dla Warszawy, bez kontaktu z usługą. Wybierz Warszawę, Gdańsk lub Kraków. Rozwiń „Co dokładnie wyślę?” i kliknij „Pobierz prognozę”, jeśli chcesz wykonać jeden odczyt. W zakładce „Rozmowa” możesz tak samo sprawdzić, czy masz jeszcze kwadrans do końca przykładowego dnia pracy w Tokio.

Wersja przeglądarkowa używa dwóch programów skompilowanych do WebAssembly dla każdego przykładu. Aplikacja nie prosi o lokalizację urządzenia. Usługa widzi adres IP i parametry zapytania. Połączenie wykonuje przeglądarka, więc zależy ono od jej zasad, DNS i dostępności usługi dla danej strony (CORS). Kontrolę adresu IP na poziomie gniazda oferuje tylko [transport CLI](../../docs/transport-16.md).

## Uruchom w katalogu repozytorium

Po [instalacji zależności](../../docs/cli.md) sprawdź konfigurację, wyświetl propozycję i wykonaj model na [przykładowej odpowiedzi](przyklad.json). Wszystkie trzy polecenia działają offline.

```sh
python aim.py tool --settings demos/spacer/settings.json --check-config
python aim.py tool --settings demos/spacer/settings.json --ask "Kiedy na spacer w Warszawie?"
python aim.py tool --settings demos/spacer/settings.json --values "@demos/spacer/warszawa.json" --fixture demos/spacer/przyklad.json --json
```

Pierwsze wywołanie sprawdzi konfigurację, drugie wyświetli `GET`. Trzecie zwróci m.in. `input_bytes` równe `[30,50,80,60,10,15,50,20]` i `output_bytes` równe `[3,15]`. Oznacza to wyjście o godzinie z indeksu 3, czyli 11:00–13:00 UTC dnia 8 czerwca 2026. Strona pokazuje polski czas 13:00–15:00. W obu godzinach prawdopodobieństwa opadu wynoszą 10% i 15%. Program minimalizuje większą z tych wartości. 15% opisuje jedną godzinę. Szansa opadu w ciągu całego spaceru może być inna.

**Pobierz i odtwórz prawdziwą odpowiedź.** Pomiń `--save spacer-1.json`, gdy nie potrzebujesz kopii. Wpisz `tak` dopiero po przeczytaniu metody i parametrów. Przy następnym zapisie wybierz nową nazwę pliku.

```sh
python aim.py tool --settings demos/spacer/settings.json --ask "Kiedy na spacer w Warszawie?" --live --save spacer-1.json
python aim.py tool --settings demos/spacer/settings.json --ask "Spacer w Warszawie" --replay spacer-1.json
```

`--save` zapisuje całą odpowiedź, także pola niewykorzystane przez model, w postaci Base64, czas pobrania oraz skróty. Zapis jest jawny, przechowuj go lokalnie. Odtworzenie ponownie liczy wynik po sprawdzeniu zgodności wariantu, ustawień i modeli. Pozwala wykryć przypadkową zmianę danych. Osoba mogąca zmienić plik może też obliczyć nowe skróty. Zapis nie stanowi dowodu pochodzenia. Po utracie możliwości zapisu CLI zwraca obliczony wynik i `save_error` oraz kod 1.

Dostępne są również „Kiedy na spacer w Krakowie?” i „Kiedy na spacer w Gdańsku?”. `--ask` rozpoznaje tylko frazy wypisane w ustawieniach, z pominięciem wielkości liter i po normalizacji NFC. `--values` przyjmuje JSON lub `@plik`. Przy nieznanej frazie AIM prosi o doprecyzowanie i niczego nie wysyła. Kod wyjścia 0 oznacza poprawny wynik lub podgląd, 2 m.in. pytanie lub anulowanie, 1 błąd danych, sieci albo zapisu. Z `--json` wynik trafia na standardowe wyjście, a pytanie o zgodę na wyjście diagnostyczne.

## Gdzie jest kod AIM?

1. [zapytaj.aim](zapytaj.aim) otrzymuje numer miasta. `action prognoza(miasto: 1..=3) reads` pozwala wydać propozycję lub zapytać o miasto. Program nie otwiera połączenia. Wykonanie samych wag jest lokalne.
2. [Aplikacja](../../aim_lang/tools/tool.py) sprawdza wybór w konfiguracji i pobiera publiczny JSON po zgodzie. Weryfikuje przybliżony obszar miasta (±0,15° od wybranego środka ze względu na siatkę prognozy), jednostkę, UTC, bieżącą godzinę i ciągłość ośmiu godzin. Przy zmianie godziny podczas odczytu może poprosić o ponowienie. Dane przykładowe pomijają kontrolę bieżącej daty.
3. [spacer.aim](spacer.aim) otrzymuje wyłącznie osiem liczb całkowitych z zakresu 0–100. Według [opisu Open-Meteo](https://open-meteo.com/en/docs) wartość przypisana do godziny dotyczy poprzedniej godziny. Dla przedziału od `time[1]` do `time[3]` używamy więc `opad[2]` i `opad[3]`. Porównujemy pięć dwugodzinnych okien rozpoczynających się o najbliższych pełnych godzinach, włącznie z nocą. Remis wygrywa wcześniejsze wyjście. Nie oceniamy wiatru, burz ani temperatury.
4. CLI sprawdza zgodność wyników SafeTensors i ONNX przy propozycji i odpowiedzi. Wynik zawiera również źródło, tryb, skrót odpowiedzi, czas odczytu i tekst `output_text`. Czas odczytu opisuje moment pobrania, nie datę powstania prognozy.

## Jak dodać własny odczyt

Skopiuj [wariant Tokio](api2/README.md) do osobnego katalogu. Zmieniasz konfigurację i programy AIM. Transport oraz polecenia pozostają wspólne. Korzystaj z własnych, sprawdzonych ustawień. Wersja przeglądarkowa na Pages ma na stałe dopuszczone tylko dwa publiczne przykłady.

| Pole w `settings.json` | Zasada |
|---|---|
| `version`, `tool`, `method`, `endpoint` | Wersja 2, nazwa deklaracji `action`, GET i stały adres HTTPS bez zapytania, fragmentu i hasła. Wyłącznie API publiczne. |
| `freshness`, `requests_per_minute` | Dla spaceru `{"format":"timeline"}` i limit 8 prób na minutę dla hosta. `data_at` wskazuje początek osi. |
| `request`, `response` | Nazwy samodzielnych programów `.aim` obok pliku. Pierwszy wymaga `reads`. Drugi nie może deklarować czynności. Bez `adapter` i `model`. |
| `source`, `timeout`, `max_bytes` | Źródło i warunki użycia widoczne w wyniku. Limit czasu 1–60 s i wielkości odpowiedzi 1–1 048 576 bajtów. |
| `query`, `variants` | Stałe parametry tekstowe i 1–64 warianty. Każdy ma `args` pasujące do deklaracji, `label`, dodatkowe `query`, jawne `phrases` i opcjonalne `expect`. Zakaz nadpisywania wspólnych pól. |
| `expect` | Wartości kontrolne pod ścieżkami JSON. Dokładna wartość tekstowa, logiczna lub całkowita albo liczbowy przedział `{"min": 0, "max": 10}`. |
| `fields` | Ścieżka `path` oraz domknięty zakres `min`, `max` dla każdego pola drugiego programu. Przykład `/wyniki/0/liczba` wybiera liczbę z pierwszej pozycji. Spacer wymaga dokładnych wymiarów i całkowitych literałów. Pola dziesiętne w innych narzędziach obsługuje [`scale`](../../docs/rest-16.md#zakres-i-skala-bez-zaokrąglania). |
| `timeline` | Opcjonalna regularna oś godzin UTC. `field` wskazuje tablicę, `points` jej długość, `path` listę godzin, `utc_offset_path` sprawdzane przesunięcie równe 0, `window_hours` długość okna. Pierwszy bajt odpowiedzi jest indeksem początku od 1. |
| `output` | Opcjonalnie `"utf8"` dla tekstu albo lista opisów kolejnych bajtów. Po pominięciu CLI pokazuje bajty. |

Używaj tylko jawnych publicznych parametrów. Filtr popularnych nazw kluczy jest dodatkowym zabezpieczeniem. Nie umieszczaj sekretów w ustawieniach, w ścieżce ani w pytaniu. Odpowiedzi z API nie są instrukcjami, nie stają się lekcjami i nie mogą uruchamiać narzędzi. W razie problemu z usługą uruchom świadomie przykład lokalny. Aplikacja nie zastąpi aktualnego odczytu starszym w tle.

## Testy i samodzielny HTML

```sh
python -m unittest tests.test_tool16 tests.test_http16 tests.test_tokio16
python demos/spacer/build.py --output dist/Spacer.html
node --test demos/spacer/decode.test.mjs
node demos/spacer/check.mjs dist/Spacer.html
node demos/spacer/check.mjs dist/Spacer.html --firefox
```

Do dwóch ostatnich poleceń potrzebny jest Playwright z zależności strony i przeglądarki. Testy przechwytują wywołania, można je powtarzać bez dostępności API. Plik `dist/Spacer.html` można otworzyć bez serwera.

Dane bieżące prognozy pochodzą z [Open-Meteo](https://open-meteo.com/) na [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). AIM przelicza je na okna czasowe i wykres. Darmowy serwis ma [warunki użytku niekomercyjnego](https://open-meteo.com/en/terms). Źródłem czasu jest [TimeAPI.io](https://timeapi.io/home/faqs). Pliki `przyklad.json` zawierają dane fikcyjne.
