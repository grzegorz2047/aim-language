# Wersje i przenoszenie czatu • 11.0

Pakiet ZIP przenosi gotowy klasyfikator **Pytanie**, jego źródło, słownik i reguły. Na drugim komputerze potrzebujesz zgodnej instalacji AIM. Plan podróży możesz dostarczyć oddzielnie albo użyć fikcyjnego planu wbudowanego w aplikację. Wykonanie jest lokalne.

**Domyślny eksport tworzy publiczną bazę od początku.** Dane wyjazdów, nazwa projektu, ustawienia, prywatne słowa i ich wpływ na wagi, zgody oraz przykłady kandydata pozostają poza pakietem. Jeśli chcesz przenieść skojarzenia słów, w obu krokach użyj `--include-words` i najpierw przeczytaj listę.

## Podgląd, potwierdzenie i otwieranie

```sh
aim chat --preview
```

Przejrzyj wersję, pochodzenie, skład i liczbę kontroli. Ostatni wiersz podaje argument `--confirm-export` z kodem dla tej konkretnej zawartości. W następnym poleceniu zastąp `KOD` szesnastoma znakami z własnego podglądu.

```sh
aim chat --export baza.zip --confirm-export KOD
aim chat --inspect baza.zip
aim chat --bundle baza.zip --ask "Czy jest nocleg w Toruniu?"
```

Wynik powinien zawierać **Hostel Nad Wisłą**. Program odrzuci istniejący plik docelowy, niezgodny kod i brak potwierdzenia. Po zmianie zawartości powtórz podgląd. Kod pomaga wykryć zmianę przed zapisem. Nie stanowi podpisu autora.

### Przenoszenie prywatnego znaczenia

Poniższy przykład zakłada, że w [profilu z lekcji 10.1](pamiec-10.1.md) przyjęto słowo „zawijamy” jako powrót.

```sh
aim chat --profile urlop.json --project lato --preview --include-words
```

Na liście odszukaj `zawijamy → powrot`. **Odbiorca zobaczy wszystkie przeniesione słowa, ich etykiety oraz pozycje w macierzy.** Jeśli nie chcesz wysłać choćby jednego z nich, nie potwierdzaj tego wariantu. Wybierz eksport publiczny lub usuń zbędne lekcje z własnego profilu i ponów podgląd. Dotyczy to aktywnych lekcji. Kandydat N+1, historia rozmowy, terminy, źródła osobistych wpisów i zgody na trening nie są eksportowane.

```sh
aim chat --profile urlop.json --project lato --export moj-czat.zip --include-words --confirm-export KOD
aim chat --inspect moj-czat.zip
aim chat --bundle moj-czat.zip --engine onnx --ask "Kiedy zawijamy z Torunia?"
aim chat --bundle moj-czat.zip --engine safetensors --ask "Kiedy zawijamy z Torunia?"
```

Oba wykonania powinny pokazać **6 lipca o 18:05** ze źródłem w wierszu 3. W nowym środowisku można podać inny zgodny plan, np. `aim chat wyjazdy.tsv --bundle moj-czat.zip`. Kolizja słowa z nazwą lub odmianą miasta przerywa otwarcie.

Pakiet służy wyłącznie do odczytu. Nie łączy się z `--profile` i nie importuje zgód. **Kopia pozostaje niezależna po wycofaniu lub wygaśnięciu wpisu w oryginalnym profilu.** Aby usunąć skojarzenie z wcześniej przekazanych kopii, trzeba usunąć tamte pliki i przekazać nową wersję. Właściciel oryginału nie ma mechanizmu zdalnego kasowania.

## Jak odtworzyć poprzednią wersję

1. W aktywnym profilu wpisz `/stan` i zachowaj identyfikator N. Po dwóch kolejnych lekcjach zaakceptowanych przez `/ucz` i `/przyjmij` masz wersję z dwiema dodatkowymi kolumnami.
2. Otwórz ponownie ten sam profil. Dwa wywołania `/cofnij` wraz z potwierdzeniami odtworzą N, jeżeli w międzyczasie nie wygasła ani nie została wycofana żadna wcześniejsza lekcja.
3. Porównaj `/stan`, podgląd prywatnego pakietu i odpowiedzi. Test regresji dodatkowo porównuje wszystkie bajty macierzy, obu gotowych modeli i ZIP-a. Historia przyjęć i cofnięć w pliku profilu pozostaje aktualna.

`/zapomnij słowo` odbudowuje wersję z zachowanych lekcji. Usunięcie środkowego wpisu zeruje jego kolumnę bez przesuwania pozostałych. Następna lekcja może wykorzystać zwolnione miejsce. Identyfikator rodzica odnosi się do wersji odtworzonej z pozostałych wpisów, przed ostatnią zachowaną lekcją. Cofnięcie nie sięga do archiwum usuniętych słów.

## Z czego składa się ZIP

| Składnik | Rola |
|---|---|
| `manifest.json` | Wersja formatu, identyfikator wersji i rodzica, identyfikator reguł, wymagania wykonawcze, liczba prywatnych słów i sumy SHA-256 pozostałych plików. |
| `pytanie.aim` i `intencje.safetensors` | Stały [program](../examples/roadmap10/pytanie.aim) i kompletna warstwa klasyfikatora. Jedyna uczona macierz to `weight` o kształcie 5 × 64. |
| `pytanie.safetensors` i `pytanie.onnx` | Dwa kompletne modele gotowe do uruchomienia na przygotowanych rekordach. |
| `features.json` | Nazwy słów, etykiety i rzeczywiste indeksy kolumn od zera. Po usunięciu lekcji mogą wystąpić luki. |
| `rules.json` | Wersja stałych reguł, słowa bazowe i zastrzeżone, normalizacja i nazwy kontroli wykonywanych przez aplikację. |
| `report.json` | Zmienione kolumny oraz 69 kontroli w każdym formacie. Zero uczestników. Brak awansu ogólnego. |

Graf otrzymuje `input` typu `uint8[B,66]`. Pierwsze bajty oznaczają ustalony temat i obecność nieznanego słowa. Następne 64 to flagi cech. `output` typu `uint8[B,1]` zwraca 0 dla prośby o wyjaśnienie lub 1–4 odpowiednio dla wyjazdu, powrotu, noclegu i miejsca. `length` oraz `status` mają typ `int64[B]` i wynoszą odpowiednio 1 oraz 0. Aplikacja rozpoznaje temat i słowa, sprawdza kierunek podróży oraz cytuje pole TSV. Sam graf nie przetwarza surowego tekstu.

## Kontrola i odzyskiwanie

`--inspect` przyjmuje oryginalny pakiet AIM do 256 KiB. Bez rozpakowania na dysk czyta listę cech, odtwarza z dozwolonych kolumn oba modele i sprawdza zgodność bajtów całej paczki. Nie uruchamia dostarczonego grafu w ciemno. Obce pliki, dopiski, podmiana reguły lub modelu i ponowne przepakowanie ZIP-a mogą spowodować odmowę. Różne wersje kompilatora lub bibliotek mogą generować inne bajty. Wtedy sprawdź pakiet w tej samej wersji środowiska, która go utworzyła. Pozytywna kontrola potwierdza spójność i ograniczony zestaw zachowań. Nie gwarantuje prawidłowego znaczenia prywatnych słów ani anonimowości danych.

### Po awarii zapisu profilu

AIM tworzy obok przykładowego profilu `urlop.json` jeden plik roboczy `urlop.json.lock`. Służy on zarazem jako blokada i może zawierać prywatne wpisy. Pierwszy zapis wymaga obsługi dowiązań twardych, np. na NTFS. Kolejne zapisy zastępują profil po sprawdzeniu i zapisaniu danych roboczych. Program nie nadpisuje zastanej blokady ani nie usuwa sąsiednich plików `.tmp`.

1. Jeśli widzisz komunikat o blokadzie, upewnij się, że żadna inna sesja nie zapisuje tego profilu. Odczekaj do końca jej pracy.
2. Po nagłym zamknięciu programu sprawdź nazwę i pochodzenie pozostawionego pliku. Usuń wyłącznie osieroconą blokadę, którą rozpoznajesz jako roboczy zapis tego konkretnego profilu AIM. Zachowaj `urlop.json`. Jeśli nie masz pewności co do właściciela blokady, pozostaw plik na miejscu i użyj osobnego profilu pod nową nazwą.
3. Otwórz profil ponownie. Sprawdź `/pamiec` i `/zgody` przed powtórzeniem ostatniej czynności. Jeśli przerwano pierwszy zapis, profil może jeszcze nie istnieć. Aby zapomnieć wszystko w aktywnym profilu, użyj `/wyczysc`, następnie `/usun profil` i potwierdź kodem.

Błędny plik, inny projekt i zmieniony plan zostaną odrzucone. ZIP umożliwia używanie zapisanego modelu bez sprawnego profilu, lecz nie odtwarza usuniętych zgód. Wcześniejsze wersje próbne mogły przy awarii pozostawić osobny plik tymczasowy o losowej nazwie. Program nie przypisuje sobie takich plików. Zwróć na nie uwagę przy przeglądaniu własnych kopii.

```sh
python -m unittest tests.test_memory110 tests.test_memory_forget
```

[Pamięć i usuwanie](pamiec-10.1.md) · [Osobna próba N+1](kandydat-10.2.md) · [Plan oceny ogólnej](plan-11.0.md)
