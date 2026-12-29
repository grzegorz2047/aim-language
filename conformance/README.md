# Testy zgodności z AIM Language

[Zestaw 9.0.1–11.0](11.0.md) obejmuje źródła, decyzje przy brakach, oferty, pamięć, cofanie, badanie i Playground.

[Zestaw 9.0](9.0.md) obejmuje edycję, strojenie, przenoszenie wag i powrót do poprzedniego modelu.

[Zestaw 8.0](8.0.md) sprawdza pakiety, partie, wydruk i pracę po ponownym otwarciu bez sieci.

[Zestaw 7.0](7.0.md) sprawdza składanie programów, potwierdzenie, obraz i przenośność.

[Zestaw 6.0](6.0.md) dodaje testy rekordów, skrzyni i odczytu oraz instrukcję migracji.

[Zestaw 5.0](5.0.md) dodaje 15 przypadków planowania. Łącznie pięć zestawów obejmuje 88 przypadków.

[Zestaw 4.0](4.0.md) dodaje sześć testów partii z pełnym dopełnieniem, długościami i statusami każdej ramki.

[Zestaw 3.0](3.0.md) rozszerza wcześniejsze przypadki o trwały stan, uczenie na korektach, niezmienne modele oraz przekazywanie decyzji nauczyciela. Trzy zestawy obejmują łącznie 67 przypadków.

## AIM Language 1.0

[cases.json](cases.json) zawiera 25 niezależnych programów sprawdzających [reguły języka](../docs/specyfikacja.md). Zestaw opisuje oczekiwane wyniki za pomocą bajtów i kodów błędów. Można go wykonać także w innej implementacji AIM bez porównywania jej wag z wagami kompilatora referencyjnego.

## Uruchomienie testów

Po [instalacji zależności](../docs/cli.md#windows-i-powershell) otwórz PowerShell w głównym katalogu repozytorium i uruchom poniższe polecenie.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_conformance.py -v
```

[Test referencyjny](../tests/test_conformance.py) sprawdza najpierw strukturę danych, a następnie kompiluje każdy program z optymalizacją i bez niej. Spośród 25 programów 7 powinno zostać odrzuconych. Pozostałe 18 zawiera łącznie 27 uruchomień na każdy wariant kompilacji i środowisko wykonawcze. Każde uruchomienie sprawdzamy w NumPy i ONNX Runtime. Raport `unittest` grupuje je w dwóch metodach testowych. Przy błędzie podaje identyfikator programu, wariant optymalizacji i, dla błędów wykonania, numer próby liczony od zera.

## Format danych

Plik jest dokumentem JSON w UTF-8. Pole `schema_version` ma wartość liczbową `1` i określa format dokumentu. Pole `aim_version` ma wartość tekstową `"1.0"` i określa wersję języka. Tablica `cases` zawiera obiekty o następujących polach.

| Pole | Znaczenie |
|---|---|
| `id` | Unikalny identyfikator z małych liter ASCII, cyfr i łączników. |
| `since` | Wersja, w której pojawiła się sprawdzana funkcja języka. Pole informacyjne. |
| `source` | Pełna treść jednego pliku `.aim` po odczytaniu napisu JSON. |
| `files` | Opcjonalna lista plików potrzebnych do kompilacji. Ścieżki są względne wobec głównego katalogu repozytorium. |
| `compile_error` | Wyłącznie dla błędnych źródeł. Wartość `true` oznacza oczekiwane odrzucenie przy kompilacji. |
| `runs` | Wyłącznie dla poprawnych źródeł. Niepusta lista prób wykonania skompilowanego programu. |

Każda próba ma pola `input_hex`, `output_hex` i `status`. Dwa pierwsze zawierają po dwie cyfry szesnastkowe na bajt, bez separatorów i prefiksu. Dopuszczalne znaki to `0–9` i `a–f`. Pusty napis oznacza zero bajtów. Na przykład `"00ff"` oznacza dwa bajty o wartościach 0 i 255, a `"3030"` dwie cyfry ASCII `00`. Nie dodawaj znaku końca wiersza i nie dekoduj wyniku jako tekstu.

| `status` | Oczekiwane zachowanie |
|---:|---|
| 0 | Sukces. Wynik musi być dokładnie równy `output_hex`. |
| 1 | Indeks dynamiczny poza tablicą. Wynik musi być pusty. |
| 2 | Przekroczony limit pętli `while`. Wynik musi być pusty. |

## Sprawdzenie innej implementacji

1. Dla każdego przypadku potraktuj `source` jako plik umieszczony w głównym katalogu repozytorium. Możesz użyć osobnego katalogu roboczego i skopiować tam pliki z `files`, zachowując ścieżki. Brak pliku testowego jest błędem przygotowania testu.
2. Skompiluj program raz. W przypadku `compile_error` sprawdź, czy kompilator odrzucił źródło. Treść komunikatu może być inna. Awaria kompilatora nie spełnia tego warunku.
3. Dla poprawnego programu wykonaj kolejne próby w podanej kolejności, zawsze z początkowym stanem modelu. Po błędzie kolejna próba nadal musi działać.
4. Porównaj status wykonania i bajty wyjścia. Jeżeli interfejs zgłasza wyjątki, odwzoruj rodzaj wyjątku na odpowiedni status. Sprawdź również, czy przed błędem nie zwrócono częściowego wyniku.

Przypadek treningowy sprawdza decyzje na wybranych próbkach i korzysta z dołączonych danych CSV. Różne środowiska mogą uzyskać nieco inne parametry po treningu. Przejście zestawu potwierdza zgodność w opisanych przypadkach, bez gwarancji zgodności dla wszystkich programów.

## Zgodność z AIM Language 2.0

Aby sprawdzić wersję 2.0, uruchom **oba zestawy**. Nowy plik [cases-2.0.json](cases-2.0.json) rozszerza listę programów. Poprzedni [cases.json](cases.json) nadal obowiązuje. W głównym katalogu projektu uruchom poniższe polecenie.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_conformance*.py" -v
```

W środowisku Linux z aktywnym środowiskiem Pythona użyj `python -m unittest discover -s tests -p "test_conformance*.py" -v`. Wyniki są zgrupowane w pięciu metodach testowych. [Program sprawdzający 2.0](../tests/test_conformance_v2.py) uzupełnia poprzednie testy o rzadkie wagi starszych programów i wszystkie warianty nowych programów.

| Zestaw | Programy | Oczekiwane błędy kompilacji | Próby wykonania na jeden wariant i jedno środowisko |
|---|---:|---:|---:|
| Regresja 1.0 | 25 | 7 | 27 |
| Rozszerzenia 2.0 | 23 | 10 | 20 |
| Łącznie | 48 | 17 | 47 |

Wykonawca referencyjny sprawdza każdą kombinację układu wag (`dense` lub `sparse`) i optymalizacji (z `-O` lub bez). Daje to 192 próby kompilacji. Dla każdej kompilacji zakończonej sukcesem te same dane przechodzą przez zapisany i ponownie odczytany SafeTensors oraz przez samodzielny graf ONNX. Łącznie wykonywanych jest 376 prób, w tym przypadki z oczekiwanym statusem błędu.

### Dodatkowe reguły dla autora własnego kompilatora

1. Odczytaj `cases-2.0.json` jako UTF-8. Pole `schema_version` wynosi `2`, a `aim_version` wynosi `"2.0"`. Pozostają w mocy reguły bajtów i kompilacji zestawu 1.0. Programy z różnych zestawów mają różne identyfikatory.
2. Przygotuj osobny katalog dla każdej próby kompilacji. Umieść w nim źródło i kopie plików z `files`, zachowując ścieżki z listy. Na przykład [pair.aim](fixtures/pair.aim) udostępnia funkcję `pick` czytającą wskazany element dwuelementowej tablicy. Wywołujący może aktualizować tablicę między wywołaniami. Zapis do parametru wewnątrz funkcji ma zostać odrzucony. Po kompilacji sprawdź, czy wykonanie działa bez dostępu do plików wejściowych.
3. Obsłuż dodatkowy **status modelu 3**. Dzielenie lub modulo przez zero powoduje błąd podczas wykonywania, również dla stałego dzielnika zero. W trybie jednorazowym usuń cały dotychczasowy wynik. Przypadek `division-floors-and-resets-after-zero` zawiera najpierw prawidłowe wejście, potem błąd i kolejne prawidłowe wejście. Sprawdź każdy status osobno. Kody zakończenia procesu CLI są odrębne od statusów modelu.
4. Sprawdź priorytety działań i skrócone obliczanie warunków. W `short-circuit-suppresses-effects` tylko jedno wywołanie funkcji ma dopisać znak `!`. Kompilator nadal musi odrzucić niepoprawne typy w pomijanym wyrażeniu.
5. Gdy przypadek zawiera pole `contract`, porównaj również opis klasyfikatora. W SafeTensors odczytaj wektor `uint8` o nazwie `aim.contract` jako JSON w UTF-8. W ONNX odczytaj tekst z wpisu `metadata_props` o tym samym kluczu. Porównuj zdekodowane obiekty JSON. Kolejność pól obiektu jest dowolna, kolejność list cech i klas ma znaczenie. Wewnętrzna wersja opisu `version` wynosi `1`. Zobacz [nazwy i kolejność cech](../docs/ocena.md).
6. [xy.csv](fixtures/xy.csv) i [yx.csv](fixtures/yx.csv) opisują te same cztery obserwacje z inną kolejnością kolumn. Zespół musi odrzucić taką parę opisanych modeli. Przypadek `compatible-ensemble-contracts` sprawdza też, czy taki sam porządek jest akceptowany.

Zestaw dotyczy kompilacji i jednorazowego wykonania. Nie rozstrzyga o wydajności urządzenia, trafności dowolnego wytrenowanego modelu ani zachowaniu interfejsu strumieniowego przy podziale wejścia na porcje.
