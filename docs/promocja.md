# AIM 3.0 • Jak zachować wyuczone wagi w nowej wersji programu

Jeśli [uczenie w trakcie pracy](uczenie.md) poprawiło odczyty czujnika, możesz zapisać zdobyte doświadczenie w osobnym pliku programu. Polecenie `aim promote` bierze z [zapisanego stanu](stan.md) wyłącznie wagi i przesunięcia ostatniej warstwy wskazanego klasyfikatora `adaptive`. Po udanym audycie i walidacji zapisuje kopię programu w tym samym formacie. Kolejny strumień zaczyna od początku z nowymi wagami. Zachowaj oryginał, aby móc wrócić do wcześniejszej wersji.

## Przykład z czujnikiem

Po [instalacji](cli.md) otwórz PowerShell w katalogu repozytorium. W Linuksie lub macOS zastąp `.\aim.cmd` przez `python aim.py` i wpisuj pełne ścieżki zamiast zmiennej `$d` albo ustaw ją przez `d=examples/adaptive`.

```powershell
$d = "examples/adaptive"
.\aim.cmd build -O --stream "$d/calibrate.aim"
.\aim.cmd run "$d/calibrate.opt.stream.onnx" --bytes 100 255
.\aim.cmd run "$d/calibrate.opt.stream.onnx" --save-state "$d/correction.state" --bytes 100 1
.\aim.cmd promote "$d/calibrate.opt.stream.onnx" "$d/correction.state" --model sensor --validate "$d/validation.csv" --threshold 80 --json
.\aim.cmd run "$d/calibrate.opt.stream.learned.onnx" --bytes 100 255
```

[Program](../examples/adaptive/calibrate.aim) czyta pary bajtów. W pierwszej próbie `100 255` oznacza pomiar 100 bez korekty. Fabryczny model wypisuje `0`. Para `100 1` przekazuje potwierdzoną etykietę ruchu. Powstaje plik stanu, a sam program pozostaje bez zmian. Po przeniesieniu wag ostatnie polecenie wypisuje `1`. Z nowego pliku ONNX można korzystać bez CSV, kodu źródłowego i pliku stanu.

Wariant SafeTensors sprawdzisz przez zamianę `.onnx` na `.safetensors` w powyższych poleceniach i wybór innej nazwy stanu. Każdy format wymaga stanu zapisanego z odpowiadającego mu pliku programu. Dla ONNX kompiluj z opcją `--stream`.

## Co sprawdzono

Przykład korzysta z osobnych, syntetycznych [danych walidacyjnych](../examples/adaptive/validation.csv). Przyjęto, że wartości od 85 oznaczają ruch. Te 12 pomiarów różni się od [danych treningowych](../examples/adaptive/factory.csv) oraz od pomiaru 100 użytego do korekty.

| Wynik lokalny dla progu 80 | Przed zmianą | Po zmianie |
|---|---:|---:|
| Trafne ogółem | 9/12 | 11/12 |
| Przyjęte trafne | 8 | 9 |
| Przyjęte błędne | 0 | 0 |
| Odrzucone | 4 | 3 |

Próg dotyczy tylko [oceny klasyfikatora](ocena.md) na CSV. Nie zmienia reguł działania programu. Wynik ogólny uwzględnia wszystkie wiersze, także te odrzucone przy zadanym progu. Ocena pewności nie gwarantuje prawidłowej odpowiedzi.

**Sprawdź też pojedyncze przypadki graniczne.** Po korekcie pomiar 84 otrzymuje błędną klasę 1, choć wcześniej otrzymywał prawidłową klasę 0. Jego ocena po zmianie jest niższa od 80. W przykładzie sam program wypisuje klasę bez stosowania progu. Jeśli to istotny przypadek, utwórz dodatkowy plik `boundary.csv` z danymi poniżej.

```csv
signal,label
5,0
84,0
```

Przy domyślnym progu 0 następująca próba zakończy się odmową, bo w drugim zbiorze wynik spadnie z 2/2 do 1/2. Użyj tego samego oryginalnego programu i tego samego stanu co w pierwszym przykładzie.

```powershell
.\aim.cmd promote "$d/calibrate.opt.stream.onnx" "$d/correction.state" --model sensor --validate "$d/validation.csv" --validate boundary.csv -o "$d/checked.onnx"
```

Dla osobnej kontroli każdej klasy możesz również użyć `--per-class` z głównym plikiem walidacyjnym. Każdy CSV musi wtedy zawierać wszystkie klasy. Dla żadnej z nich liczba prawidłowych decyzji przed odrzuceniem nie może się zmniejszyć. W tym przykładzie wynik klasy spoczynek spada z 5 do 4, więc opcja zatrzyma zapis.

## Zasady przyjmowania zmiany

- Wybierz model `adaptive` wykonujący instrukcję `learn` albo uczony przez `teach`, z nazwanymi klasami i cechami. Użyj oryginalnego programu, z którego pochodzi stan. AIM sprawdza jego skrót zapisany w metadanych stanu. Korzystaj z zaufanych plików. Zgodność skrótu nie potwierdza pochodzenia korekt.
- AIM wykonuje [audyt](audyt.md) z wymaganiem rzeczywistej zmiany wag. Wyuczone parametry innych modeli, licznik instrukcji oraz fragment bieżącej ramki pozostają w starym stanie.
- Podaj co najmniej jeden `--validate`. Każdy CSV powinien zawierać niezależne pomiary z właściwym nagłówkiem. Dla każdego zbioru po zmianie musi pozostać co najmniej jedna przyjęta próbka. Liczby trafień ogółem i trafnych przyjętych odpowiedzi nie mogą spaść, a liczba błędnych przyjętych odpowiedzi nie może wzrosnąć. Remis jest dozwolony. Używaj progu całkowitego od 0 do 100.
- Jeśli choć jeden warunek nie jest spełniony, program wynikowy nie powstaje. Gdy docelowy plik już istnieje, wybierz nową ścieżkę przez `-o`. Nie wznawiaj starego stanu z nowym programem, gdyż po aktualizacji zmienia się skrót pliku.
- Jeśli klasyfikator pracuje również w zespole, nowa kopia korzysta z nowych wag we wszystkich jego wywołaniach. W raporcie JSON `ensembles` wskazuje tensory opisujące składy tych zespołów. Pole `sha256` zawiera skróty programu wejściowego, zapisu i nowego programu. Każdy wynik walidacji ma własny skrót CSV.
- W raporcie JSON `output` wskazuje nowy plik, `audit.changed_values` liczy zmienione parametry, a `validation` zawiera sekcje `before` i `after` dla każdego CSV. Walidacja sprawdza decyzje samego klasyfikatora. Przed wdrożeniem uruchom również całą aplikację na osobnych danych testowych.

[Testy przenoszenia wag](../tests/test_promotion.py) uruchomisz w aktywnym środowisku przez `python -m unittest tests.test_promotion`.
