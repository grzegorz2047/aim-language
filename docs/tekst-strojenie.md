# Poprawianie modelu na własnym komputerze

[Notatnik i CLI](tekst-edytor.md) · [Uczenie modelu podstawowego](tekst-model.md) · [Testy zmian wag](../tests/test_text9_tune.py)

Lokalne strojenie dotyczy metody `network`. Domyślne n-gramy korzystają z zamrożonych liczebności, więc po aktualizacji nie zaczną się zachowywać jak dostrojona sieć. Otwórz jawnie tryb sieciowy, aby zobaczyć zmianę.

## 8.6 • Osobna zgoda dla każdego przykładu

Przy kontroli rozdziału treningu od walidacji każda niepusta linia w zatwierdzonej notatce jest osobnym przykładem. Nowa forma spoza słownika wymaga przebudowy modelu. Zwykły zapis notatki nie tworzy zbioru uczącego. Po wybraniu w Notatniku **Użyj do nauki** możesz zapisać osobno konkretny oryginał i zaakceptowaną wersję. Sprawdź najpierw, czy oba teksty mogą pozostać w lokalnym pliku. Z konsoli dodaj jedną parę z dwóch plików TXT. Oba muszą mieć identyczne spacje i końce wierszy. Różnica może dotyczyć wyłącznie dodanych polskich znaków. Zachowanie tej samej formy również jest przykładem.

```sh
python aim.py text examples prywatne.jsonl --add oryginal.txt zatwierdzone.txt --consent
python aim.py text examples prywatne.jsonl --list
python aim.py text examples prywatne.jsonl --forget 1
```

Bez `--consent` zapis zostanie odrzucony. Numeracja zaczyna się od 1. Po usunięciu wiersza pozostałe zmieniają numery. Usunięcie przykładu nie odwraca wcześniej wykonanego treningu. W takim przypadku użyj poprzedniej wersji i ponów uczenie bez tego wiersza.

Własny plik JSONL, wynik polecenia `--list` i oryginały są prywatne. Nie umieszczaj ich w repozytorium. Próba poniżej wykorzystuje wyłącznie dziesięć [przykładów demonstracyjnych](../examples/text9/consented.jsonl), w tym „Wybieramy sad” → „Wybieramy sąd” i „Młody sad kwitnie” bez zmiany.

## 8.7 • Ocena przed i po

Wybierz nowy katalog docelowy i przygotuj niezależne, poprawne zdania kontrolne. Dla próby użyj dołączonej walidacji.

```sh
python aim.py text tune examples/text9/model examples/text9/consented.jsonl --valid examples/text9/valid.txt -o kandydat
python aim.py text audit kandydat --previous examples/text9/model
```

Sprawdź `published`, `regressions` i `changes`. W dołączonej próbie zapisano kandydata, a zmiany objęły 57 liczb w `context`, 18 w `spelling` i 3 w `prior`. Dopuszczone są tylko te trzy tensory, przy tym samym słowniku, kształtach, granicach wartości, zasobach i stałych regułach. Nie dodajemy prywatnych słów do słownika podczas strojenia. Forma niedostępna przy bieżącym słowniku wymaga [odrębnego treningu podstawowego](tekst-model.md). Zamiana słownika, niezgodny graf lub wagi poza zakresem blokują użycie pakietu.

Program porównuje przed i po na tych samych trzech profilach walidacji. W `profiles` znajdują się m.in. liczby trafień wszystkich słów (`all`), poprawnych bez zmiany (`clean`), z brakami (`missing`) i wieloznacznych (`ambiguous`). `unknown`, `once` i `frequent` rozróżniają liczbę wcześniejszych wystąpień hasła w bazie. `exact` liczy w całości poprawne wiersze, `review` podpowiedzi wymagające przeglądu.

Zapis kandydata zostaje zablokowany przy spadku łącznej trafności, trafności na słowach poprawnych, liczby poprawnych wierszy lub przy spadku o ponad pięć punktów procentowych w innej kategorii. Zbyt mała próba (`small`) nie pozwala wnioskować o jakości w przyszłości. Program pokazuje tylko liczby opisowe, bez testu mocy statystycznej. Wersja demonstracyjna ma jedynie 20 wierszy kontrolnych. Brak wykrytego pogorszenia wystarcza do obejrzenia kandydata, ale nie powoduje podmiany modelu.

Przekazanie materiału treningowego jako walidacji, np. `--valid examples/text9/train.txt`, zatrzyma próbę. Jeśli zbiór jest pusty, zawiera powtórzenia albo brakuje historii uczenia, przygotuj odrębną kontrolę lub odtwórz model przed strojeniem. Nie używaj zamrożonej próby końcowej do dobierania wersji.

W raporcie przenośnym są liczby i skróty. W pliku `manifest.json` dodatkowo przechowywane są skrócone odciski materiału uczącego do wykrywania powtórzeń przy kolejnej walidacji. Wagi i te odciski mogą ujawniać informacje o materiale, mimo że test kontrolny nie odnalazł dosłownego prywatnego znacznika w wynikach. Nie udostępniaj dostrojonej wersji bez osobnej decyzji. Przy pełnym treningu bazowym słownik zawiera jawne wyrazy.

## 9.0 • Wypróbuj, wybierz i wróć

```sh
python aim.py text activate wersje examples/text9/model --confirm
python aim.py text activate wersje kandydat --confirm --valid examples/text9/valid.txt
python aim.py text scan examples/text9/notatka.txt --model wersje --method network
python aim.py text rollback wersje
python aim.py text scan examples/text9/notatka.txt --model wersje --method network
```

Pierwsze wywołanie inicjuje nowy rejestr na kopii modelu podstawowego. Następne wymaga zgodności z aktywnym modelem, potwierdzenia i tej samej niezależnej kontroli co przy tworzeniu kandydata. Program ponawia porównanie. Komenda `rollback` zamienia miejscami aktualną i poprzednią wersję. Bez poprzednika zwróci błąd. Oryginalny katalog bazowy oraz teksty użytkownika pozostają bez zmian.

Żeby zobaczyć zmianę na słowie użytym w demonstracji, sprawdź oba katalogi w Pythonie.

```python
from aim_lang.text.editor import Editor
for folder in ("examples/text9/model", "kandydat"):
    row = Editor(folder).scan("Wybieramy sad", method="network")[1]
    print(row["scores"], row["state"], row["suggestion"])
```

Przed strojeniem jest remis `[103, 103]` i pozostaje „sad” w stanie REVIEW. Po strojeniu `[48, 169]` daje propozycję „sąd”. To ilustracja zapamiętania własnej poprawki. O przydatności na innych zdaniach decyduje osobna ocena.
