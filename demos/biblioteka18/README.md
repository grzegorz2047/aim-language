# Biblioteka AIM Lab

Naucz mały model odpowiadać na pytanie o *Katarynkę* Bolesława Prusa cytatem z książki.
Samodzielnie wybierz fragment albo poproś o propozycję lokalnego Qwena. Przed zapisaniem lekcji
obejrzyj, jak zmienią się odpowiedź i wagi. Po zapisaniu możesz wyłączyć Qwena i nadal pytać ucznia.

To eksperyment AIM 18.0. Uczeń rozpoznaje **dokładnie poznane pytania po normalizacji**.
Każdą nową parafrazę trzeba pokazać osobno. `ASK` oznacza, że model wstrzymał się od odpowiedzi.

## Pierwsza lekcja bez internetu i bez Qwena

Potrzebujesz AIM 18.0 z zależnościami Pythona. Z katalogu repozytorium możesz zamienić
`aim library` w każdym poleceniu na `python -X utf8 demos/biblioteka18/biblioteka.py`.
Użyj nowego katalogu projektu. Wersja offline ma cztery krótkie fragmenty.

```console
aim library init dist/Czytelnik
aim library ask dist/Czytelnik "Od ilu lat dziewczynka była niewidoma?"
aim library quotes dist/Czytelnik
aim library correct dist/Czytelnik "Od ilu lat dziewczynka była niewidoma?" --id 3
aim library compare dist/Czytelnik
```

Pierwsze `ask` zwróci `ASK` i numer 0. Po `correct` w podglądzie `before` nadal znajdziesz
`ASK`, a w `after` zobaczysz `HIT`, numer 3 i fragment „dziewczynka była niewidoma od dwu lat”.
Pola `active` i `proposed` pokazują skróty obu modeli oraz liczbę kontroli.
Przeczytaj cytat. Jeśli odpowiada na pytanie, podstaw **bieżącą wartość pola `confirm`**
w miejsce `KOD_AKTYWACJI` poniżej.

```console
aim library activate dist/Czytelnik --confirm KOD_AKTYWACJI
aim library ask dist/Czytelnik "Proszę, od ilu lat dziewczynka była niewidoma?"
aim library ask dist/Czytelnik "Kiedy dziewczynka straciła wzrok?"
aim library export dist/Czytelnik dist/MojUczen
```

Pierwsza odpowiedź to cytat nr 3, druga to `ASK`. Eksport wymaga nowego katalogu.
Zapisuje tylko aktywną wersję ucznia. Możesz ponownie nauczyć to samo pytanie z innym
`--id`, a następnie porównać obie odpowiedzi.

### Odrzucenie lub cofnięcie

Wpisz `aim library compare dist/Czytelnik`, żeby uzyskać aktualny kod.
Wykonaj tylko operację pasującą do stanu projektu.

| Kiedy | Pole z kodem | Polecenie |
|---|---|---|
| Propozycja czeka, ale cytat jest błędny | `reject_code` | `aim library reject dist/Czytelnik --confirm KOD` |
| Chcesz cofnąć ostatnią aktywną lekcję i nie ma oczekującej propozycji | `rollback_code` | `aim library rollback dist/Czytelnik --confirm KOD` |

Po cofnięciu jedynej lekcji znów zobaczysz `ASK`. Stary kod traci ważność po zapisie.
Kody pomagają uniknąć pomyłki przy zmianie wersji. Osoba z dostępem do folderu może zmienić jego zawartość.
Korzystaj wyłącznie z własnego, zaufanego katalogu.

Gdy program zgłasza blokadę `.lock`, poczekaj na zakończenie drugiego zapisu.
Jeżeli aplikacja została wcześniej przerwana, upewnij się, że żaden proces nie używa
projektu. Dopiero wtedy przenieś pozostały plik `.lock` poza katalog projektu i ponów
operację. Biblioteka sama nie usuwa cudzej blokady.

## Lekcja z książki pobranej z Wolnych Lektur

Tylko jawne `init --refresh katarynka` pobiera tekst z sieci. Program tworzy **nowy projekt**.
Wybiera sześć fragmentów z ustalonych akapitów. Dalsza praca korzysta z lokalnej kopii.

```console
aim library init dist/CzytelnikWL --refresh katarynka
aim library quotes dist/CzytelnikWL
aim library ask dist/CzytelnikWL "Od ilu lat dziewczynka była niewidoma?"
```

### Wariant z nauczycielem Qwen

Potrzebujesz programu LM Studio z poleceniem `lms` i lokalnego modelu
`qwen/qwen3.5-2b@q4_k_m` w formacie GGUF. Sprawdź `lms ls --llm --json` i `lms ps`.
Jeśli chcesz pobrać brakujący model, osobne polecenie to
`lms get qwen/qwen3.5-2b@q4_k_m --gguf`. Program sam nie pobiera wag.

Dodaj do `PATH` pełną ścieżkę do zaufanego katalogu programu `lms`.
Wybierz inny katalog roboczy. Biblioteka pomija wpisy względne oraz programy
z bieżącego katalogu, także gdy jest on wymieniony w `PATH`.

Wybierz **jedną** z poniższych metod uruchomienia lekcji. Zacznij od CPU.

```console
aim library teach dist/CzytelnikWL "Od ilu lat dziewczynka była niewidoma?" --device cpu
```

- `--device cpu` lub `--device gpu` odczytuje deklarację nauczyciela z obydwu modeli ucznia.
  Wymaga jednego lokalnego wariantu Q4_K_M i wolnej instancji Qwena. Ładuje model przez
  `lms load` z `--gpu off` lub `--gpu max`. Zakres użycia GPU zależy od sprzętu i LM Studio.
  Po lekcji program próbuje zwolnić swoją instancję. Limit bezczynności wynosi 300 sekund.
- Gdy Qwen działa, użyj zamiast `--device cpu` opcji `--lms --model aim-qwen18`.
  Podstaw identyfikator z `lms ps --json`. Biblioteka korzysta z istniejącej instancji,
  nie uruchamia `lms load` ani `lms unload` i nie przekazuje nowego czasu bezczynności.
- Jeśli masz już zaufany serwer LM Studio z lokalnie załadowanym Qwenem,
  użyj zamiast `--device cpu` opcji `--model qwen/qwen3.5-2b --port 1234`.
  Adres żądania to `http://127.0.0.1:1234/v1/chat/completions`. Port możesz zmienić.
  Opcjonalny token Bearer trafia do klienta HTTP wyłącznie ze zmiennej środowiskowej
  `LM_API_TOKEN`. Sprawdź, jaki proces nasłuchuje na wybranym porcie. Wyłącz rozszerzenia,
  wywołania narzędzi i przekazywanie zapytań do zewnętrznych usług po stronie serwera.

**Kilka wariantów na dysku.** Przy zainstalowanych Q4_K_M oraz Q8_0 wybierz Q4_K_M
i ustawienie CPU lub GPU w LM Studio. W `lms ps --json` znajdź instancję z polem
`modelKey` równym `qwen/qwen3.5-2b` i `selectedVariant` równym
`qwen/qwen3.5-2b@q4_k_m`. Podaj jej `identifier` w opcji `--model`.
Wybierz unikalny identyfikator, np. `aim-qwen18`. Klucza `qwen/qwen3.5-2b`
możesz użyć tylko wtedy, gdy jest też identyfikatorem działającej instancji.
Oba narzędzia, `aim library teach` i [`aim mentor`](../../docs/nauka-18.md), weryfikują
zgodność z importem ucznia oraz listą lokalnych modeli GGUF.

```console
aim library teach dist/CzytelnikWL "Od ilu lat dziewczynka była niewidoma?" --lms --model aim-qwen18
```

Nauczyciel dostaje pytanie i listę fragmentów. Jego odpowiedź może zawierać tylko jedną cyfrę.
Zero oznacza brak odpowiedzi. Jeśli wybierze cytat, musi wskazać go ponownie po zmianie
numeracji, po czym zwrócić zero po usunięciu wybranego fragmentu. Wynik niespójny daje
`ASK`, błędny format daje błąd. W obu przypadkach notes pozostaje bez zmian.
Zgodność w trzech próbach nie gwarantuje prawdziwości odpowiedzi. **Sprawdź ją przed aktywacją.**

```console
aim library compare dist/CzytelnikWL
aim library activate dist/CzytelnikWL --confirm KOD_AKTYWACJI
aim library ask dist/CzytelnikWL "Od ilu lat dziewczynka była niewidoma?"
```

W próbie z Qwen3.5-2B na CPU i GPU nauczyciel wskazał fragment 3
„Istotnie, dziewczynka była niewidoma od dwu lat.”
Jeśli Qwen się wstrzyma, możesz samodzielnie sprawdzić `quotes` i użyć
`aim library correct dist/CzytelnikWL "Od ilu lat dziewczynka była niewidoma?" --id 3`,
a potem porównać i zatwierdzić propozycję. Ten sam nauczyciel działa także z próbką offline.

## Co się zmienia w modelu

Kod [uczen.aim](uczen.aim) deklaruje nauczyciela i importuje mały klasyfikator.
Python normalizuje pytanie do NFC, ignoruje wielkość liter, dodatkowe spacje,
początkowe „proszę” z opcjonalnym przecinkiem i końcowy pytajnik. Polskie znaki i kolejność
słów pozostają istotne. Pytanie musi zawierać od 2 do 16 słów złożonych z liter, łącznie
do 180 widocznych znaków. Różne projekty mogą mieć różne słowniki.

1. Każda para pozycji i słowa z zaakceptowanych lekcji dostaje jedną z 128 flag.
   Wejście AIM zawiera też pełną liczbę słów. Nierozpoznane słowo oznacza zbyt mało ustawionych flag.
2. Przy każdej zmianie program wylicza nowe wagi klasyfikatora. Jedna jednostka ReLU
   rozpoznaje wzorzec jednego pytania. Druga warstwa wskazuje numer cytatu lub 0.
   Wagi Qwena pozostają bez zmian.
3. AIM sprawdza flagi i zwraca jeden bajt. Program uruchamia graf SafeTensors i ONNX,
   porównuje wyniki oraz kontroluje znane pytania, odmowy i uszkodzone ramki.
   Pięć pytań kontrolnych z `NEGATIVES` w [biblioteka.py](biblioteka.py) jest zarezerwowanych
   do testów odmowy.
4. Python odczytuje dosłowny cytat o zwróconym numerze. Projekt przechowuje pytania,
   źródło, historię i propozycję w jawnym `notes.json`. Przy uruchomieniu odtwarza z nich
   modele. Limit wynosi 16 różnych pytań, 128 par pozycji i słów oraz 32 wpisy historii.

Eksport zawiera `uczen.aim`, `lekcje.safetensors`, `uczen.safetensors`, `uczen.onnx`
i `slownik.json`. W słowniku indeksy pozycji i flag zaczynają się od zera.
Grafy przyjmują ramkę z liczbą słów oraz 128 flagami 0 lub 1. Do użycia ze zwykłym tekstem
potrzebujesz też kodowania z [uczen.py](uczen.py) i listy cytatów ze słownika.
Pytania mogą trafić do historii powłoki, argumentów procesu i logów lokalnego modelu.
W słowniku pozostają poznane słowa i pozycje. Nie wpisuj danych prywatnych.

## Pochodzenie tekstu i kontrola źródła

Bolesław Prus, [*Katarynka*](https://wolnelektury.pl/katalog/lektura/katarynka/),
Wolne Lektury, ISBN 978-83-288-2671-7. Tekst utworu jest w domenie publicznej.
Wydanie na podstawie wydania 8, Państwowy Instytut Wydawniczy, Warszawa 1975.
Wydawca cyfrowy Fundacja Nowoczesna Polska w ramach projektu Wolne Lektury.
Reprodukcja cyfrowa Biblioteka Narodowa. Opracowanie i przypisy Izabela Erdmann i Aleksandra Sekuła.
Cytaty pochodzą z treści utworu. Opracowanie redakcyjne, przypisy i motywy podlegają
[odrębnym zasadom wykorzystania](https://wolnelektury.pl/info/zasady-wykorzystania/).

Odświeżanie odpytuje [API Wolnych Lektur](https://wolnelektury.pl/api/books/katarynka/)
i pobiera [wydanie TXT](https://wolnelektury.pl/media/book/txt/katarynka.txt) przez HTTPS,
bez przekierowań. Limity to 64 KiB danych API, 96 KiB tekstu oraz 12 s na żądanie.
Program kontroluje autora, tytuł, adres, ISBN, status domeny publicznej i SHA-256 tekstu.
Zmiana wydania zatrzymuje import do czasu weryfikacji. Pole `span` podaje przedział
bajtów UTF-8 od początku włącznie do końca wyłącznie w polu `body` pliku `notes.json`.
W projekcie online pominięto nagłówek, stopkę i puste wiersze. Pozostałe wiersze po
obcięciu zewnętrznych spacji łączy pojedynczy znak LF. W projekcie offline zakres
odnosi się do czterech wybranych fragmentów.

## Testy programisty

Z katalogu repozytorium uruchom testy offline. Obejmują oba rzeczywiste formaty modelu.
Połączenia z internetem i procesy LM Studio zastępują odpowiedzi testowe.

```console
python -m unittest discover -s demos/biblioteka18 -v
```

Polecenia programu zwracają JSON w UTF-8 również przy przekierowaniu do pliku. Kod wyjścia 0 obejmuje `ASK`. Kod 1 oznacza błąd operacji,
a 2 oznacza niepoprawne argumenty.
