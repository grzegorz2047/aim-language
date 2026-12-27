# Testy zgodności z AIM Language 1.0

[cases.json](cases.json) zawiera 25 niezależnych programów sprawdzających [reguły języka](../docs/specyfikacja.md). Zestaw opisuje oczekiwane wyniki za pomocą bajtów i kodów błędów. Można go wykonać także w innej implementacji AIM bez porównywania jej wag z wagami kompilatora referencyjnego.

## Uruchomienie testów

Po [instalacji zależności](../README.md#pierwszy-program) otwórz PowerShell w głównym katalogu repozytorium i uruchom poniższe polecenie.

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
