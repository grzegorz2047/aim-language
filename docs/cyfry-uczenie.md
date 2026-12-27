# AIM 3.0 • Kalibracja czytnika odręcznych cyfr po zmianie położenia pola

Po przestawieniu skanera wycięte cyfry mogą trafić w inne miejsce siatki niż podczas treningu. W tym eksperymencie symulujemy przesunięcie o jedną kolumnę w prawo na siatce 8 × 8. Lewa kolumna staje się tłem, a prawa wypada poza pole. Sprawdzamy, czy opisane przez operatora przykłady poprawiają późniejsze odczyty innych osób.

## Jak powtórzyć pomiar

Po [instalacji](cli.md) wykonaj krok 1 z [instrukcji czytnika cyfr](cyfry.md). Jeśli masz już pliki `dist/digits/train.csv` i `dist/digits/test.csv` przygotowane z oryginalnego zbioru UCI, od razu wykonaj poniższe polecenie w katalogu AIM.

```powershell
.\.venv\Scripts\python.exe tests/verify_adaptive_digits.py dist/digits
```

W aktywnym środowisku Linuksa lub macOS użyj `python tests/verify_adaptive_digits.py dist/digits`. Aby sprawdzić spakowany kompilator, dodaj `--compiler dist/aim.pyz` lub własną ścieżkę do pliku `.pyz`, np. `--compiler aim-3.0.pyz` w rozpakowanym wydaniu.

[Skrypt](../tests/verify_adaptive_digits.py) przygotowuje `base.csv` w katalogu tymczasowym i kompiluje [adaptive.aim](../examples/digits/adaptive.aim) z opcjami `-O --stream --layout sparse`. Wczytuje bajty gotowego modelu ONNX, usuwa katalog tymczasowy i uruchamia dwie niezależne sesje na CPU. Każda sesja otrzymuje porcje najwyżej 251 bajtów. Przy rozmiarze ramki 65 bajtów część granic wypada w środku pola. Python przenosi stan między wywołaniami. Korekty ostatniej warstwy wykonuje [graf ONNX](onnx-uczenie.md).

## Podział danych

| Etap | Próbki | Co dostaje model |
|---|---|---|
| Trening początkowy | Pierwsze 3567 z 3823 pól treningowych | Wyśrodkowane pola z etykietami |
| Kalibracja tylko drugiej sesji | Ostatnie 256 pól treningowych w kolejności pliku | Przesunięte pola z etykietami |
| Odczyt w obu sesjach | Pola o numerach 1, 11, 21, …, 1791 w osobnym zbiorze testowym | Identyczne 180 przesuniętych pól z bajtem zapytania 255 |

Etykiety testowe służą wyłącznie do porównania odpowiedzi. Skrypt przerywa pomiar, jeżeli po przesunięciu ten sam obraz pojawi się w różnych częściach eksperymentu. Każda z 256 etykiet kalibracyjnych pozwala wykonać [korektę](algorytm-uczenia.md), jeśli predykcja jest błędna. Liczba przekazanych etykiet i liczba zmian wag mogą się różnić.

## Wyniki na CPU

| Pomiar | Poprawne | Błędne | Trafność |
|---|---:|---:|---:|
| Przed kalibracją | 65 | 115 | 36,11% |
| Po kalibracji | 100 | 80 | 55,56% |

Wśród tych samych 180 pól **51 odczytów poprawiło się, a 16 pogorszyło**. Daje to 35 dodatkowych poprawnych odpowiedzi. Wciąż pozostało 80 błędów. W praktyce warto też skorygować położenie siatki przy wycinaniu pól.

Pomiar powtórzony na kompilatorze 3.0 z paczki .pyz łącznie z kompilacją i obiema sesjami zajął 136,93 s przy użyciu NumPy 2.5.5 i ONNX Runtime 1.32.0. Skrypt wypisuje raport JSON. `correct_before` i `correct_after` zliczają poprawne odczyty, `fixed` zlicza usunięte pomyłki, a `regressed` nowe błędy. Czas zależy od sprzętu i obciążenia. Różnice zaokrągleń mogą wpływać na decyzje oraz kolejne aktualizacje wag.

Próbka obejmuje wszystkie cyfry, po 10–31 przykładów na klasę. Każde zapytanie wymaga decyzji bez progu odrzucenia. Wynik dotyczy jednego syntetycznego przesunięcia na rzeczywistych próbkach pisma. Nie przewiduje skuteczności kalibracji dowolnego skanera. Przed zastosowaniem sprawdź także, czy poprawki nie pogarszają odczytu pól w pierwotnym położeniu.

## Własne dane

Każda ramka zawiera 64 liczniki pikseli od 0 do 16, wierszami od lewego górnego rogu, oraz bajt sterujący. Przekaż wartość 255, aby otrzymać jedną cyfrę i znak końca wiersza. Przekaż etykietę 0–9, aby uczyć bez wypisywania wyniku. Między korektą a zapytaniem zachowaj stan tego samego strumienia. Uruchomienie nowej sesji z pustym stanem przywraca model początkowy.

Wartość piksela powyżej 16 powoduje wypisanie `INVALID` i pominięcie korekty całego pola. Niedokończona ramka na końcu danych daje `INCOMPLETE`. Bajt sterujący 10–254 dla poprawnego pola oznacza błąd etykiety, status 4. Przed uruchomieniem odfiltruj puste pola. Ten wariant służy do porównywania surowych predykcji.

Krótki test na danych syntetycznych nie wymaga archiwum UCI.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_adaptive_digits
```

Źródłem pól jest E. Alpaydin i C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), UCI Machine Learning Repository, [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49), licencja [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Skrypt tworzy przesunięte warianty lokalnie.
