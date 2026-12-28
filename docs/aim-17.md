# AIM 17.0 · od pierwszego programu do własnego narzędzia

[Zacznij kurs](https://grzegorz2047.pl/aim-language/kurs.html) · [Przeszukaj podręcznik](https://grzegorz2047.pl/aim-language/kurs.html#poradniki) · [Zainstaluj CLI](cli.md)

## Napisz pierwszy program w przeglądarce

Otwórz **Kurs** i wybierz **Wypróbuj kod**. Pierwsze uruchomienie pobiera kompilator WebAssembly. Zmień powitanie, uruchom ponownie klawiszami Ctrl + Enter i pobierz wagi w formacie ONNX lub SafeTensors. **Przywróć** przywraca przykład. Kod jest wykonywany lokalnie. Odpowiedzi zaliczone w quizie zostają w pamięci tej przeglądarki. Edycje kodu przetrwają zmianę lekcji do odświeżenia karty.

Po lewej znajdziesz tematy i wyszukiwanie, na telefonie otwórz menu ☰. Przyciski **Poprzednia** i **Następna** prowadzą przez kurs. **Podręcznik** przeszukuje także treść instrukcji i historycznych planów wydań. Lekcje z terminalem mają przycisk kopiowania i wymagają lokalnej instalacji.

## Znajdź dźwięk w wielogodzinnym nagraniu

Otwórz [Długie nagrania](https://grzegorz2047.pl/aim-language/nagrania.html) i wybierz plik WAV. Zacznij od ustawień domyślnych. Jeśli wentylator wypełnia niemal całą oś czasu, podnieś próg. Jeśli ginie cicha wypowiedź, obniż go i odsłuchaj kilka miejsc. Przy wielu krótkich przerwach zwiększ czas łączenia. Wyeksportuj listę do CSV, etykiety Audacity albo wybrany fragment WAV.

Przeglądarka przetwarza kolejne bloki na urządzeniu. Plik pozostaje u Ciebie. Aplikacja wykrywa poziom sygnału, więc na liście może być także szum lub stuknięcie. Do plików MP3 i M4A potrzebna jest wcześniejsza konwersja do obsługiwanego WAV. [Obsługiwane formaty i ograniczenia](../demos/lab17/README.md) · [Pomiary](../demos/lab17/pomiar.md)

## Jak sprawdzić każdą zmianę

Poniższe pliki testów znajdziesz w `tests/`. Na przykład `python -m unittest discover -s tests -p test_numbers152.py` sprawdza liczby ze znakiem i dziesiętne.

| Etap | Co możesz zrobić | Kontrola |
|---|---|---|
| 15.1 | [Sprawdzić adres przed odczytem](../demos/spacer/README.md) | `test_tool16.py` |
| 15.2 | [Przekazać do modelu ujemną temperaturę lub dokładny kurs](rest-16.md) | `test_numbers152.py`, `test_tokio16.py` |
| 16.0 | [Zbudować katalog narzędzi i zweryfikować konfigurację](rest-16.md) | `test_read161.py`, `test_package.py` |
| 16.1 | [Zachować historię lub powtórzyć odczyt offline](historia-16.md) | `test_freshness16.py`, `test_read161.py` |
| 16.2 | [Wywołać lokalny model przez własne API](serwer-16.md) | `test_serve16.py` |
| 16.3 | [Poprawić rolę lub granice nazwy](nauka-17.md) | `test_learn17_reader.py`, `test_learn17_roles.py` |
| 16.4 | [Powiązać zwyczaj z zapytaniem](trasy-17.md) | `test_route17.py` |
| 17.0 | [Porównać, aktywować i cofnąć osobne lekcje](nauka-17.md) | `test_learn17_project.py`, `test_trial17.py` |
| 17.1 | [Przefiltrować tekst](std-text.md) | `test_std_text.py`, `test_unit_cases.py` |
| 17.2 | [Zwrócić tekst z funkcji](funkcje.md) i [sprawdzić tabelę przypadków](test-programu.md) | `test_text_functions.py`, `test_parameterized.py`, `test_discovery.py` |

## Ograniczenia wydania

Klient `aim tool` korzysta z publicznych odczytów opisanych w plikach ustawień. `aim serve` służy obliczeniom na tym samym komputerze. Uczenie z korekt i osobiste zwroty są eksperymentalne i wymagają świadomego włączenia. Użytkownik podaje cytat i rolę w poleceniu CLI. Rozpoznawany jest ograniczony zbiór konstrukcji językowych. [Wyniki 220 prób](../demos/proba17/README.md) wskazują zbyt wiele dodatkowych pytań. Brakuje jeszcze wyników pilotażu z użytkownikami.

## Testy witryny

Po instalacji zależności Pythona przejdź do `site`. Uruchom `npm ci --ignore-scripts`, `npx playwright install chromium firefox` i `npm run build`. Polecenia `node check-kurs.mjs` oraz `node check-kurs.mjs --firefox` przechodzą przez lekcje. `npm start` otwiera lokalny serwer plików. [Kod demonstracji audio i jego testy](../demos/lab17/README.md)
