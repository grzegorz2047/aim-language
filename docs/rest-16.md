# Pobierz publiczne dane i przelicz je w AIM

Wpisz pytanie, obejrzyj gotowy adres i zdecyduj, czy wysłać zapytanie. W ćwiczeniach wystarczą pliki z repozytorium. Po [instalacji](cli.md) wykonuj polecenia w jego głównym katalogu. Zainstalowana komenda `aim` może zastąpić `python aim.py`.

## Pięć odpowiedzi bez sieci

```sh
python aim.py tool --catalog demos/catalog.json --check-config
python aim.py tool --catalog demos/catalog.json --ask "Kiedy na spacer w Warszawie?" --fixture demos/spacer/przyklad.json
python aim.py tool --catalog demos/catalog.json --ask "Czy mam kwadrans na rozmowę z Tokio?" --fixture demos/spacer/api2/przyklad.json
python aim.py tool --catalog demos/catalog.json --ask "Temperatura w Warszawie" --fixture demos/mroz/przyklad.json --json
python aim.py tool --catalog demos/catalog.json --ask "Ile to 100 euro?" --fixture demos/kurs/przyklad.json
python aim.py tool --catalog demos/catalog.json --ask "Mycie auta w Suwałkach" --fixture demos/mycie/przyklad.json
```

Pierwsze polecenie sprawdza ustawienia i programy. Następne używają **danych ćwiczeniowych**. Daty i wartości służą wyłącznie do odtworzenia działania.

| Program | Co sprawdzić w wyniku |
|---|---|
| [Spacer](../demos/spacer/README.md) | 11:00–13:00 UTC. Większe z dwóch godzinowych prawdopodobieństw opadu wynosi 15%. |
| [Tokio](../demos/spacer/api2/README.md) | O 17:45 pełny kwadrans może się już nie zmieścić. |
| [Termometr](../demos/mroz/termometr.aim) | −2,3 °C. W JSON widać zapis liczby ujemnej w dwóch bajtach. |
| [Tabela A](../demos/kurs/euro.aim) | 100 EUR = 423,05 PLN według ćwiczeniowej wartości 4,2305. To przeliczenie kursu średniego, bez kosztów wymiany. |
| [Mycie auta](../demos/mycie/mycie.aim) | Przy −7,4 °C program proponuje odłożyć mycie. Dla tej reguły temperatura ma pierwszeństwo przed porywem wiatru. |

W ostatnim poleceniu zmień pytanie na „Mycie auta we Wrocławiu”. Te same dane z Suwałk nie przejdą kontroli położenia. Brakujące pole, zła jednostka albo niezgodność takiej kontroli przerywa obliczenie.

## Jeden odczyt na żywo

```sh
python aim.py tool --catalog demos/catalog.json --ask "Temperatura w Warszawie"
python aim.py tool --catalog demos/catalog.json --ask "Temperatura w Warszawie" --live
```

Domyślny podgląd pokazuje propozycję `PROPOSE`. Z `--live` sprawdź nazwę hosta, ścieżkę i każdy parametr GET. Tylko wpisanie `tak` zatwierdza tę próbę. Każde następne wysłanie wymaga kolejnej zgody. Usługa zobaczy adres IP i parametry, w tym np. współrzędne. Pytanie pozostaje lokalne. Używaj zaufanych plików ustawień i publicznych parametrów bez sekretów. Gdy usługa nie działa, można jawnie wrócić do ćwiczenia z `--fixture`.

`--json` udostępnia m.in. argumenty, wariant, pola po przeliczeniu, bajty, źródło, tryb i czas danych. Pytanie o zgodę trafia na wyjście diagnostyczne. Kod zakończenia 0 oznacza poprawny wynik lub podgląd, 2 obejmuje doprecyzowanie i anulowanie, 1 oznacza błąd. [Historia i odtwarzanie](historia-16.md) wyjaśniają różnicę między `--save` i `--history` oraz reguły świeżości.

## Katalog czy pojedyncze ustawienia

[Katalog](../demos/catalog.json) w wersji 1 wskazuje od 1 do 16 plików ustawień względem własnego folderu. Każde narzędzie ma jednoznaczną nazwę i własne frazy. `--catalog` przyjmuje `--ask`. Przy próbach bez projektu użyj jednej z fraz zapisanych w `phrases`. Wielkość liter nie ma znaczenia, tekst przechodzi normalizację NFC. Nieznane pytanie kończy się `ASK`. Słownik `intents` służy do obsługi osobistych zwrotów z projektem. Dla katalogu opartego wyłącznie na gotowych pytaniach wystarczy `"intents": {}`.

Do jednego odczytu wystarczy `--settings`. Zamiast pytania można wtedy podać pola jednego rekordu w JSON lub z pliku poprzedzonego `@`. Przykład poniżej używa numeru miasta.

```sh
python aim.py tool --settings demos/spacer/settings.json --values "@demos/spacer/warszawa.json" --fixture demos/spacer/przyklad.json
```

## Dodaj własne narzędzie

Skopiuj [folder termometru](../demos/mroz/) i uruchom na kopii `--settings ścieżka/do/settings.json --check-config`. Zmieniaj jedną rzecz naraz i utrzymuj lokalny przykład odpowiedzi. Samo sprawdzenie konfiguracji nie sprawdza dostępności usługi ani kształtu przesyłanych przez nią danych.

1. W [pytanie.aim](../demos/mroz/pytanie.aim) zadeklaruj `action temperatura(miasto: 1..=1) reads` i zwróć `propose` albo `ask`. Nazwa musi zgadzać się z `tool`. W [drugim programie](../demos/mroz/termometr.aim) przyjmij rekord liczb i zwróć wynik ramki. Oba źródła leżą obok ustawień. Programy są samodzielne, bez `model` i `adapter`. Program odpowiedzi nie może zawierać akcji.
2. W [settings.json](../demos/mroz/settings.json) podaj `version: 2`, nazwy plików `request` i `response`, `source`, metodę `GET` i stały publiczny `endpoint` HTTPS bez parametrów. Ustaw `timeout` od 1 do 60 s i `max_bytes` od 1 do 1 048 576. Do `query` wpisz wartości tekstowe.
3. Dla każdego z 1–64 elementów `variants` określ unikalne całkowite `args` zgodne z deklaracją, etykietę `label`, dodatkowe `query` i listę `phrases`. Przy ładowaniu model musi faktycznie proponować te argumenty. Wariant nie może nadpisać stałych parametrów ani wspólnych kontroli `expect`.
4. W `expect` porównuj podane ścieżki z dokładną wartością tekstową, logiczną lub całkowitą albo z liczbowym przedziałem `{"min": 52.08, "max": 52.38}`. Sprawdź jednostkę, miejsce i strefę. Na przykład [mycie auta](../demos/mycie/settings.json) sprawdza współrzędne oddzielnie dla każdego wariantu. W `fields` przypisz każdemu polu rekordu ścieżkę `path` i domknięty zakres `min`–`max`. W `/rates/0/mid` zero oznacza pierwszy element listy. Tablice muszą mieć dokładnie zadane wymiary.
5. Ustaw [`freshness` i `requests_per_minute`](historia-16.md). Wybierz `"output": "utf8"` dla drukowalnego tekstu lub listę opisów kolejnych bajtów. Pominięcie `output` pozostawia bajty. Uruchom `--check-config`, potem `--fixture` i sprawdź też usunięcie pola oraz błędną jednostkę. Dopiero wtedy wykonaj świadomy odczyt.

Model wybiera parametry i liczy odpowiedź. Aplikacja buduje adres, odbiera JSON przez [transport HTTPS](transport-16.md), sprawdza wartości, koduje rekord i porównuje wyniki ONNX i SafeTensors. Dane z API nie mogą same wywołać kolejnego żądania.

## Zakres i skala bez zaokrąglania

```json
{"t":{"path":"/current/temperature_2m","scale":10,"min":-1000,"max":700}}
```

To zawartość `fields` dla `record Pogoda { t: i16le }`. Przy `scale: 10` liczba `-2.3` daje `-23` dziesiąte stopnia, czyli bajty `[233,255]`. Typ `i16le` przyjmuje od −32 768 do 32 767, młodszy bajt pierwszy. Zakres w ustawieniach obowiązuje **po przeliczeniu** i może być węższy. Wartość `-2.31` wymagałaby zaokrąglenia, więc zostanie odrzucona. Zwiększenie skali wymaga dostosowania zakresów i programu.

Bez `scale` pole przyjmuje wyłącznie literał całkowity, np. `2`. Z `scale` od 1 do 10⁹ klient mnoży dokładną wartość dziesiętną przez tę liczbę i wymaga całkowitego wyniku. `null`, `"2"` i `true` są niedozwolone. Liczba może mieć do 128 znaków, a moduł wykładnika reprezentacji dziesiętnej do 128. [Kurs](../demos/kurs/settings.json) używa `scale: 10000` i `u24le`. Dla 100 EUR wartość 42 305 odpowiada dokładnie liczbie groszy.

## Wersje i migracja

Etap 15.1 wprowadził spacer i potwierdzany GET, 15.2 rozszerzył przykłady o kolejne usługi i przeliczenia. Dla interfejsu 16.0 korzystaj z `tool` i sprawdzania ustawień, a dla 16.1 także z [historii](historia-16.md). Numer formatu pliku jest niezależny od numeru wydania AIM.

Stare `settings.json` z `version: 1` obsługują pola całkowite. `--check-config` ostrzeże o braku jawnej reguły czasu. Aby przejść na wersję 2, zmień numer, dodaj `freshness`, ustaw limit prób i dodaj `scale` tylko tam, gdzie potrzeba. Ponownie sprawdź dane offline. Zachowaj starszą konfigurację i modele do starszych zapisów.

## Źródła i użycie danych

- [Open-Meteo](https://open-meteo.com/) dostarcza bieżące dane pogodowe. AIM przelicza je na okna spaceru, opis temperatury lub ocenę warunków mycia. Przy publikacji oznacz źródło, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) oraz własne zmiany. [Warunki darmowego API](https://open-meteo.com/en/terms) przewidują użytek niekomercyjny i mniej niż 600 wywołań na minutę, 5 000 na godzinę i 10 000 dziennie. Użycie komercyjne wymaga odpowiedniego planu dostawcy.
- Źródłem kursu na żywo jest [nbp.pl](https://nbp.pl/) przez [NBP Web API](https://api.nbp.pl/). Tabela A podaje ostatnią opublikowaną wartość. Sprawdź `effectiveDate`, szczególnie w dni wolne. API wymaga HTTPS i pozwala pytać o najwyżej 93 dni w jednym przedziale. Przy ponownym wykorzystaniu zastosuj [§ 2 regulaminu NBP](https://static.nbp.pl/dokumenty/regulaminy/regulamin_nbppl.pdf). Podaj źródło z linkiem, datę danych i pozyskania albo datę aktualizacji oraz sposób przetworzenia, tutaj przeliczenie na 100 EUR. Ćwiczeniowy plik nie podaje bieżącego kursu.
- [TimeAPI.io](https://timeapi.io/swagger/) dostarcza czas w Tokio. Okno rozmowy jest regułą przykładu.

```sh
python -m unittest tests.test_tool16 tests.test_tokio16 tests.test_freshness16 tests.test_read161 tests.test_route17
```
