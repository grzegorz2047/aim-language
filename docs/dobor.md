# Automatyczny dobór architektury w AIM 2.9

Polecenie `aim tune` trenuje kilka wersji jednego klasyfikatora. Wybiera wersję, która rozpoznała najwięcej przykładów na walidacji. Przy remisie wybiera mniejszą sieć. Otrzymujesz dwa pliki z tymi samymi wagami wybranego klasyfikatora. Źródło i wcześniej zbudowane programy pozostają bez zmian.

## Porównaj trzy sieci

Po [instalacji](cli.md) otwórz PowerShell w katalogu repozytorium i uruchom poniższe polecenie. W Linuksie lub macOS użyj `python aim.py` w aktywnym środowisku.

```powershell
.\aim.cmd tune examples/tuning/signal.aim --model signal --hidden 0 4 8
```

[Program](../examples/tuning/signal.aim) uczy się rozpoznawać, czy pomiar w postaci jednego bajtu jest w środkowej części zakresu. Dane są syntetyczne. Klasa 1 oznacza wartość w zakresie, klasa 0 wartość poza nim. [Trening](../examples/tuning/train.csv) zawiera 16 pomiarów, a [walidacja](../examples/tuning/validate.csv) osiem innych. W lokalnym teście otrzymano poniższe wyniki.

| Rozmiary warstw | Trafne na treningu | Trafne na walidacji | Parametry |
|---|---:|---:|---:|
| 1 → 2 | 8/16 | 4/8 | 4 |
| **1 → 4 → 2** | **16/16** | **8/8** | **18** |
| 1 → 8 → 2 | 16/16 | 8/8 | 34 |

Dwie sieci uzyskały po osiem trafień. Wygrała ta z czterema neuronami ukrytymi, która ma 18 parametrów. AIM liczy wszystkie wagi i przesunięcia. Rozmiar pliku i czas wykonania możesz sprawdzić osobno [narzędziami do profilowania](profilowanie.md).

## Sprawdź wynik na nowych danych

Pliki `signal.signal.tuned.onnx` i `signal.signal.tuned.safetensors` powstają w katalogu przykładu. Pierwsze `signal` pochodzi z nazwy źródła, drugie z nazwy modelu. Po zakończeniu doboru porównaj przewidywania z etykietami w osobnym [zbiorze testowym](../examples/tuning/test.csv), a potem uruchom [program odczytu](../examples/tuning/read.aim).

```powershell
.\aim.cmd evaluate examples/tuning/signal.signal.tuned.safetensors examples/tuning/test.csv
.\aim.cmd verify examples/tuning/read.aim --bytes 4 116 140 252
```

W lokalnym teście klasyfikator uzyskał 8/8, a program wypisał `0110`. Wyniki dotyczą tylko tych próbek. Plik `read.aim` importuje klasyfikator instrukcją `model signal from "signal.signal.tuned.onnx"`. Możesz zmienić rozszerzenie na `.safetensors`. Aby uzyskać samodzielny program z regułami odczytu i wybranymi wagami, wykonaj `.\aim.cmd build examples/tuning/read.aim`. Jeśli zmieniła się architektura, [wymiana wag](wymiana.md) w starym programie nie zadziała. Przebuduj go z importem nowej sieci.

## Własny projekt

1. Wskaż nazwę z deklaracji `model` i odpowiadającego jej bloku [`train`](trening.md). W tym bloku dodaj `validate "validate.csv"`. Stosuj tę samą kolejność kolumn i oznaczenia klas w obu plikach. Opcja `classes` pozwala zachować nazwy cech i klas w eksportowanej sieci.
2. Przygotuj osobne próbki treningowe, walidacyjne i testowe. Program odrzuca ten sam plik i kopię o identycznych bajtach. Samodzielnie sprawdź, czy podziały nie zawierają powtórzonych przykładów. Przy rozpoznawaniu pisma przydziel wszystkie próbki jednej osoby do jednego podziału. Podczas porównania zachowaj te same pliki CSV.
3. Podaj po `--hidden` jedną lub więcej liczb. Zero oznacza model liniowy. Liczba 1…256 oznacza jedną warstwę ukrytą ReLU tej szerokości. Model zadeklarowany w źródle bierze udział jako pierwszy, również jeśli ma kilka warstw ukrytych. Pozostałe warianty są uporządkowane według szerokości. Każdy układ warstw jest trenowany raz.
4. AIM sprawdza poprawność całego projektu i trenuje wyłącznie wskazaną sieć. Każdy wariant korzysta z tych samych ustawień `epochs`, `learning_rate` i `seed`. Trening każdego wariantu zaczyna się od nowa. Przy identycznej liczbie trafień na walidacji i równej liczbie parametrów wygrywa wcześniejszy wariant. Przeszukiwanie obejmuje tylko te architektury.

Czas pracy rośnie z liczbą wariantów. Wyniki obliczeń zmiennoprzecinkowych mogą się nieznacznie różnić między środowiskami. Walidacja służy do wyboru, dlatego dopiero [ocena](ocena.md) na niezależnym zbiorze testowym pozwala sprawdzić trafność po doborze.

## Kolejny eksperyment i JSON

AIM odmawia zapisu, jeżeli choć jeden z docelowych plików już istnieje. Podaj nową ścieżkę bez rozszerzenia w istniejącym katalogu. Ścieżka `--output-prefix` jest liczona od katalogu roboczego, a ścieżki CSV od pliku źródłowego.

```powershell
.\aim.cmd tune examples/tuning/signal.aim --model signal --hidden 0 4 8 --output-prefix examples/tuning/demo --json
```

Nowe pliki to `demo.onnx` i `demo.safetensors`. W raporcie JSON `candidates` zawiera warianty w kolejności sprawdzania, a `best` wskazuje wybrany wariant. Pola `correct` i `validation_correct` podają liczby trafień na odpowiednio `rows` i `validation_rows` próbkach. Pole `outputs` zawiera obie ścieżki. Błędy trafiają na stderr.

[Automatyczne testy doboru](../tests/test_tuning.py) uruchomisz w środowisku Pythona poleceniem `python -m unittest tests.test_tuning`.
