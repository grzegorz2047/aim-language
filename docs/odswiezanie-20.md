# AIM 19.4 • aktualizacja wiedzy bez zmiany wag

Wykonaj [pierwszą rozmowę](aim-20.md) albo utwórz nowy projekt poleceniem `aim assistant init MojKurs`. Projekt zawiera trzy lokalne źródła i plik `nowa-sala.json` z przykładową odpowiedzią REST. Możesz powtórzyć całą procedurę bez sieci.

## Porównaj stan przed zmianą i po niej

```sh
aim assistant ask MojKurs "Gdzie jest pracownia?" --scope B --json
aim assistant refresh MojKurs zmiany --file MojKurs/nowa-sala.json
```

Grupa B ma zajęcia w sali 7. W podglądzie znajdź `changes`. Dla B propozycja zmienia 7 na 21, a grupa A pozostaje w sali 12. Sprawdź listę cytatów `claims`. W `changes` znajdziesz zmiany odpowiedzi, decyzji lub wariantów do wyboru. `proof_changes` pokazuje osobno wymianę samego dowodu. `added`, `removed` i `changed` opisują wpisy w wybranych źródłach, także te przesłonięte przez inne dokumenty.

AIM porównuje każdy znany cel i grupę dla dnia projektu, początków okresów i dni po ich zakończeniu w obu wersjach. Sprawdza warunki nazwane, brak informacji (`?`) i brak zniżki lub innego warunku (`none`), a także przypadki z lekcji. To próbki z przedziałów obowiązywania przy dzisiejszym stanie dokumentów. Liczbę prób podaje `compared`. Przekroczenie limitu 8192 wstrzymuje operację. Przeczytaj `warnings`, zwłaszcza gdy źródło wygaśnie przed dniem projektu. Jeśli nadpiszesz pierwotny plik poza AIM, porównanie jego dawnych wpisów stanie się niemożliwe. Zachowuj poprzednią wersję i wskazuj nowy plik przez `--file`. Nowy plik pozostaje nieaktywny do chwili potwierdzenia.

Powtórz z otrzymanym kodem zamiast `KOD`.

```sh
aim assistant refresh MojKurs zmiany --file MojKurs/nowa-sala.json --confirm KOD
aim assistant ask MojKurs "Gdzie jest pracownia?" --scope B --json
aim assistant ask MojKurs "Gdzie jest pracownia?" --scope A
```

Nowe dane zmieniają `manifest_sha256` dla grupy B. Skróty ucznia i modelu reguł pozostają identyczne. Powtórzenie starego kodu po zmianie projektu, danych lub odpowiedzi serwera nie zatwierdzi innego wyniku.

## Połącz własne API

1. Wskaż nazwę istniejącego strukturalnego źródła JSON z `sources.json`. W przykładzie to `zmiany`. Dokumenty wyjściowe, w szczególności plik korygowany, muszą być dostępne.
2. Przygotuj publiczny adres HTTPS zwracający listę [rekordów AIM 19](zrodla-19.md) identyczną w strukturze z `nowa-sala.json`. Wszystkie pola są napisami. `replaces` wskazuje konkretny identyfikator oraz skrót zastępowanego dokumentu. Przy innym formacie danych najpierw przygotuj adapter do tych kolumn i skorzystaj z `--file`.
3. W `assistant.json` zastąp zawartość `feeds` mapą nazw na dokładne adresy. Poniżej podano przykładowy wpis do zastąpienia własnym. Nie usuwaj pozostałych ustawień.

```json
{"feeds": {"zmiany": "https://example.org/kurs/zmiany.json"}}
```

4. Po sprawdzeniu adresu wywołaj pobranie. Wybierz ważność od jednego do 365 dni od chwili odświeżenia. `--days 1` oznacza, że włącznie z następnym dniem dokument może być użyty. Po tej dacie odpowiedź zostanie wstrzymana do ponownego sprawdzenia.

```sh
aim assistant refresh MojKurs zmiany --online --days 1
aim assistant refresh MojKurs zmiany --online --days 1 --confirm KOD
```

Sieć działa tylko przy jawnym `--online`. Oba polecenia pobierają aktualną odpowiedź GET. Używaj stabilnego dokumentu. Gdy źródło dopisuje zmienny znacznik czasu do każdej odpowiedzi, pobierz kopię i sprawdź ją przez `--file`. Nie ma procesu działającego w tle ani automatycznego zatwierdzania. Awaria sieci pozostawia ostatnią zaakceptowaną wersję z jej pierwotną datą ważności.

Obowiązują zasady klienta HTTPS z AIM 16, w tym brak przekierowań, lokalnych adresów i danych logowania. Limit odpowiedzi to 1 MiB. Zapytanie używa wyłącznie adresu z ustawień. Klient nie wysyła pytań, lekcji ani historii. Treść dokumentu jest przetwarzana jak dane. Nie może samodzielnie uruchamiać narzędzi. Przed podaniem adresu i zatwierdzeniem projektu sprawdź pochodzenie konfiguracji.

## Wersje i prywatność

Przy zapisie program tworzy lokalny plik nazwany skrótem aktualizacji i dopiero potem atomowo przełącza manifest. Wcześniejsze pliki nadal mogą znajdować się w katalogu. `assistant undo` dotyczy lekcji i nie przywraca starszych dokumentów. `forget` usuwa wybrane sformułowanie z bieżącej pamięci. Nie usuwa kopii zapasowych ani wcześniej wyeksportowanych modeli. Przy odświeżaniu pliki źródłowe muszą leżeć obok manifestu, mieć proste nazwy z liter ASCII, cyfr, łącznika i podkreślenia oraz rozszerzenie `.csv`, `.txt` lub `.json`. Automatyczna wymiana dotyczy JSON. Interpretację nowej prozy sprawdź osobno poleceniem `aim sources review`.

## Zmień plan i poprawkę razem

Jeśli komunikat odnosi się do konkretnej wersji planu, sama podmiana planu nie wystarczy. Przeczytaj nową wersję i sprawdź, czy korekta pozostaje w mocy. Gdy tak jest, zaktualizuj w drugim pliku `replaces`, zachowując poprawny identyfikator oraz nowy skrót SHA-256 pliku planu, np. z `Get-FileHash plan2.json -Algorithm SHA256` (zapisany małymi literami). Jeśli korekta przestała obowiązywać, jej wydawca powinien dostarczyć aktualną listę wpisów. Podaj oba pliki do wspólnego podglądu.

```sh
aim assistant refresh MojKurs plan --file plan2.json --also zmiany=zmiany2.json
```

Po porównaniu zmian powtórz z `--confirm KOD`. Wszystkie wpisy przełączają się poprzez jedną zmianę manifestu. Kod jest związany z obiema wersjami. Parametr `--also` możesz powtórzyć dla kolejnego źródła JSON.
