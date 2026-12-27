# Porównanie programu przed wymianą wag i po niej w AIM 2.4

`aim audit` sprawdza, czy dwie wersje programu różnią się wyłącznie wartościami wag i przesunięć wskazanego klasyfikatora. Porównanie działa lokalnie i nie uruchamia programu. Jako pierwszy argument podaj zaufaną wersję wyjściową. Wynik nie potwierdza pochodzenia plików ani jakości nowych decyzji. Potrzebne są dwa pliki programu w tym samym formacie oraz nazwa klasyfikatora z deklaracji `model`.

Przykładowo [czytnik formularzy](cyfry.md) mógł otrzymać nowe wagi rozpoznawania cyfr. Przed przeniesieniem kopii na komputer pracujący offline możesz sprawdzić, czy zachowano zapisane reguły dzielenia wejścia na pola po 64 bajty, rozpoznawania pustego pola i odrzucania słabych decyzji. Po zmianie wag inne pola mogą trafić poniżej tego samego progu. Jakość odczytu sprawdź osobno na znanych danych.

Od wersji 2.7 [deklaracje modeli](niezmienne.md) mogą dodatkowo ograniczyć listę dozwolonych zmian. Dla `adaptive` jest to tylko ostatnia warstwa, a `immutable` wymaga identycznych parametrów. Możesz również [zapisać i skontrolować wyuczoną warstwę](promocja.md) jednym poleceniem.

## Wypróbuj na przykładzie z repozytorium

Po [instalacji](cli.md) otwórz PowerShell w katalogu repozytorium. W Linuksie lub macOS używaj `python aim.py` zamiast `.\aim.cmd`. Poniższe polecenia wykorzystują wyłącznie dołączone dane syntetyczne. Jeżeli masz już oba pliki z [instrukcji wymiany wag](wymiana.md), przejdź od razu do `audit`.

```powershell
.\aim.cmd build examples/quality/replace.aim
.\aim.cmd train examples/quality/evaluate.aim
.\aim.cmd replace examples/quality/replace.onnx rgb examples/quality/evaluate.rgb.safetensors
.\aim.cmd audit examples/quality/replace.onnx examples/quality/replace.updated.onnx --model rgb --require-change --json
```

W tym przykładzie porównujemy cały program ONNX z jego nową kopią. W lokalnym teście zmieniło się 126 wartości w czterech tensorach sieci `rgb`. Poniższe polecenia pokazują tę samą operację na plikach SafeTensors.

```powershell
.\aim.cmd replace examples/quality/replace.safetensors rgb examples/quality/evaluate.rgb.onnx
.\aim.cmd audit examples/quality/replace.safetensors examples/quality/replace.updated.safetensors --model rgb
```

Jeśli nazwa kopii jest zajęta, wybierz nową przez `replace -o` i podaj tę samą ścieżkę jako drugi argument `audit`. Przy zespole wskaż klasyfikator, którego wagi wymieniono. Jeśli sieć jest współdzielona, jej zmiana dotyczy wszystkich wywołań.

## Jak odczytać wynik

| Kod procesu | Znaczenie |
|---:|---|
| 0 | Porównanie zakończone. Zmiany mieszczą się w dozwolonych tensorach albo bez opcji `--require-change` porównano wersje identyczne. |
| 1 | Przy `--require-change` nie zmieniła się żadna wartość, wykryto niedozwoloną zmianę lub porównanie jest niemożliwe, np. brakuje pliku, wskazanej sieci lub opisu klas. |
| 2 | Błędne argumenty polecenia, np. pominięto `--model`. |

Bez `--json` poprawny raport trafia na stdout, a diagnostyka błędu na stderr. Dla kodu 0 lub 1 z opcją `--json` odczytaj obiekt JSON ze stdout. Pole `ok` podaje, czy porównanie się powiodło. Przy odmowie `error` opisuje pierwszą wykrytą przeszkodę.

Udany raport zawiera nazwy dozwolonych tensorów w `allowed_tensors` oraz listę faktycznie zmienionych w `changed_tensors`. Pole `changed_values` liczy zmienione elementy float32. Domyślnie dwie identyczne wersje dają pustą listę i zero. Jeśli oczekujesz aktualizacji, dodaj `--require-change`. Wtedy identyczne wagi powodują błąd, nawet jeśli pliki mają różne nazwy. Pole `checked_tensors` liczy wszystkie tensory SafeTensors albo inicjalizatory głównego grafu ONNX.

## Co obejmuje porównanie

- W obu formatach dozwolona jest zmiana wartości `model.i.layers.j.weight` i `model.i.layers.j.bias` tylko dla sieci wybranej przez `--model`. Numer `i` pochodzi z [opisu modelu](ocena.md). Typy, kształty i nazwy muszą się zgadzać. Różne reprezentacje zera ze znakiem liczą się jako zmiana.
- W SafeTensors porównywane są metadane jako pary klucz–wartość, wszystkie nazwy, typy i kształty oraz bajty pozostałych tensorów. Brak metadanych i pusty słownik są równoważne. Kolejność pól w nagłówku i ich fizyczne położenie w pliku mogą się różnić. Wektor `aim.contract` podlega porównaniu bajt po bajcie.
- W ONNX obowiązuje zapis wag `raw_data` używany przez AIM. Polecenie `replace` zachowuje opis i metadane aktualizowanego tensora. Porównanie obejmuje również porty stanu, kolejność i pełny opis inicjalizatorów, operatory, połączenia, podgrafy `Loop` i `If`, wersje operatorów oraz metadane. AIM sprawdza deterministyczny zapis odczytanych struktur protobuf, pomijając jedynie dozwolone bufory wag. Zewnętrzne pliki danych nie są obsługiwane.

Porównuj kopie tego samego programu. Inny układ wag, zmiana optymalizacji, konwersja formatu lub przejście na wersję strumieniową mogą spowodować odmowę, nawet jeśli wybrane dane dają taki sam wynik. Po porównaniu użyj [`evaluate`](ocena.md) na niezależnym zbiorze i `run` na próbkach pełnego wejścia, uwzględniając puste i błędne pola.
