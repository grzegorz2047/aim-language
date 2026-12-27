# AIM 3.0 • Od pomyłki do poprawionej wersji programu

Wyobraź sobie czujnik, który po zamontowaniu w innym miejscu zbyt rzadko zgłasza ruch. Otrzymujesz od operatora poprawną etykietę jednego pomiaru. Zobacz, co zmienia się od razu, co warto zapisać na dysku i jak sprawdzić, czy poprawka nie pogorszyła wcześniejszych odczytów.

## Pierwsze pięć minut

Po [instalacji](cli.md) otwórz PowerShell w katalogu AIM. Dane w [przykładzie](../examples/adaptive/calibrate.aim) są syntetyczne. Pierwszy bajt pary określa poziom sygnału. Drugi bajt 255 oznacza pytanie, 0 albo 1 oznacza potwierdzoną etykietę. W systemie Linux albo macOS używaj `python aim.py` w aktywnym środowisku i podstaw ścieżki bezpośrednio.

```powershell
$d = "examples/adaptive"
$p = "$d/calibrate.opt.stream.onnx"
.\aim.cmd build -O --stream "$d/calibrate.aim"
.\aim.cmd inspect $p
.\aim.cmd run $p --bytes 100 255
.\aim.cmd run $p --save-state lesson.state --bytes 100 1
.\aim.cmd run $p --resume lesson.state --bytes 100 255
```

Oczekiwane odczyty to kolejno `0` i `1`. Pierwszy model trafił do pliku ONNX przy kompilacji. Po pomyłce graf skorygował ostatnią warstwę. Nowe wagi znajdują się w `lesson.state`. Powtórzenie pierwszego odczytu bez `--resume` wciąż da `0`.

### Jak zachować wynik bez pliku stanu

```powershell
.\aim.cmd promote $p lesson.state --model sensor --validate "$d/validation.csv" --threshold 80 -o calibrated.onnx
.\aim.cmd audit $p calibrated.onnx --model sensor --require-change
.\aim.cmd run calibrated.onnx --bytes 100 255
```

Ostatnie polecenie wypisze `1`. Nowy program zawiera cztery zmienione parametry i rozpoczyna przetwarzanie od początku. Możesz przenieść sam `calibrated.onnx` do [aplikacji używającej ONNX Runtime](onnx-uczenie.md). Aby wrócić do ustawień fabrycznych, otwórz oryginał. Przy następnym eksperymencie wybierz nowe nazwy plików stanu i programu.

### Kiedy odrzucić poprawkę

Na 12 pomiarach kontrolnych liczba poprawnych decyzji wzrosła z 9 do 11. Jednocześnie czujnik pomylił się dla pomiaru 84, który wcześniej interpretował prawidłowo. Jeśli zależy Ci na każdej klasie, powtórz próbę z ostrzejszym warunkiem.

```powershell
.\aim.cmd promote $p lesson.state --model sensor --validate "$d/validation.csv" --threshold 80 --per-class -o strict.onnx
```

Spodziewaj się odmowy i kodu wyjścia 1. Liczba trafień klasy spoczynek spadła z 5 do 4. Plik `strict.onnx` nie powstanie. Opcja `--threshold` dotyczy oceny klasyfikatora. Reguły odrzucania danych w działającym programie ustalasz osobno w kodzie AIM.

## Wybierz narzędzie

| Cel | Jak go osiągnąć |
|---|---|
| Przerwać odczyt w połowie ramki i wznowić po uruchomieniu komputera | [Zapis i odczyt stanu](wznawianie.md) |
| Korygować decyzje na podstawie wiarygodnych etykiet | [adaptive model i learn](uczenie.md) |
| Zachować model odniesienia i stałą regułę kontrolną | [immutable model i immutable fn](niezmienne.md) |
| Przekazywać wskazania zespołu mniejszej sieci | [teach i próg akceptacji](transfer.md) |
| Automatycznie wybrać wielkość sieci | [tune i oddzielna walidacja](dobor.md) |
| Zapisać zweryfikowane korekty w nowym programie | [promote i audit](promocja.md) |
| Powtórzyć eksperyment z przesuniętym obrazem | [Czytnik cyfr UCI](cyfry-uczenie.md) |
| Napisać własne środowisko wykonawcze | [Format programu](format.md) i [testy zgodności 3.0](../conformance/3.0.md) |

## Co dokładnie oznacza uczenie

AIM wykonuje korekty nadzorowane na CPU. Klasę przekazuje programista, operator albo inny klasyfikator. [Reguła aktualizacji](algorytm-uczenia.md) zmienia dwa wiersze ostatniej warstwy po błędnej predykcji. Architektura oraz wcześniejsze warstwy pozostają stałe. Po zmianie architektury przez `tune` trzeba przebudować program. Nowa sieć wymaga nowej sesji.

Zapis stanu pozwala wznawiać program razem z częściowo przetworzonym wejściem. Do przenoszenia jednego wyuczonego modelu na inne stanowisko służy `promote`. Przechowuj oryginał i sprawdzaj poprawki na oznaczonych danych z miejsca użycia. Odróżniaj etykiety, na których uczysz, od danych walidacyjnych i końcowego testu.
