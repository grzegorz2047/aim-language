# Test programu AIM jednym plikiem przypadków

Po [instalacji](cli.md) w katalogu repozytorium wykonaj w PowerShell poniższe polecenie.

```powershell
.\aim.cmd test examples/frames/ratio.aim examples/frames/ratio.test.csv
```

W aktywnym środowisku Pythona możesz użyć `python aim.py test examples/frames/ratio.aim examples/frames/ratio.test.csv`. Polecenie kompiluje program raz w pamięci, przygotowuje wersje SafeTensors i ONNX, a następnie sprawdza każdą z nich na tych samych wejściach. Nie zapisuje modeli ani nie zmienia istniejących plików. Każdy wiersz zaczyna od stanu początkowego programu.

## Przygotuj przypadki

[Przykładowy plik](../examples/frames/ratio.test.csv) zawiera pięć sprawdzeń [ramki dzielącej dwie liczby](../examples/frames/ratio.aim).

```text
8 2,"4\n"
8 0,!3
0 0,""
255 1,"255\n"
1 2,"0\n"
```

Użyj UTF-8 bez nagłówka i bez pustych wierszy. Jeden przypadek zajmuje jeden fizyczny wiersz. Pierwszy przecinek oddziela wejście od oczekiwanego wyniku.

- **Wejście** to dziesiętne bajty od 0 do 255 rozdzielone spacjami. Dla `frame` liczba bajtów musi odpowiadać jednej ramce. Dla programu sekwencyjnego możesz zostawić pole puste, np. `,"Hello world"`.
- **Oczekiwany tekst** to napis JSON w cudzysłowach. Porównanie obejmuje wszystkie bajty UTF-8, również spacje i końcowy znak nowego wiersza. Zapis `"4\n"` oznacza cyfrę 4 oraz LF, a `""` oznacza sukces bez żadnego bajtu. Przecinek w napisie nie wymaga dodatkowego cytowania. Cudzysłów w tekście zapisz jako `\"`.
- **Dane binarne** zapisz jako tablicę bajtów JSON. Wiersz `1,[0,255,128]` sprawdza dokładnie trzy bajty, w tym dwa, których nie da się samodzielnie odczytać jako tekst UTF-8. Zapis `[]` oznacza wyjście długości zero.
- **Oczekiwany status** zapisz bez cudzysłowów. Wiersz `8 0,!3` wymaga zgłoszenia dzielenia przez zero. Zapis `"!3"` sprawdza dosłowny tekst złożony z wykrzyknika i cyfry.

| Zapis | Znaczenie |
| --- | --- |
| `!1` | Indeks tablicy poza zakresem |
| `!2` | Przekroczony limit pętli |
| `!3` | Dzielenie lub reszta z dzielenia przez zero |
| `!4` | Etykieta uczenia poza zakresem klas |
| `!5` | Przekroczony zakres liczbowy modelu adaptacyjnego |
| `!-1` | Brak sygnału zakończenia w limicie kroków |

Tabela dotyczy programów sekwencyjnych. Dostępne statusy zależą od rodzaju programu. Dla [odczytu](odczyt.md) sprawdzisz też kod `!6`. W przypadku [decyzji](aim-6.0.md) spodziewanym wynikiem jest pełny wiersz tekstu z werdyktem, wraz z końcowym LF. Te same przypadki można uruchomić dla programu sekwencyjnego i ramkowego, jeśli przyjmują te same wejścia i mają zwracać te same odpowiedzi. Polecenie nie obsługuje programów `plan`.

## Odczytaj wynik

Kod zakończenia 0 oznacza, że oba formaty spełniły wszystkie oczekiwania. Przy pierwszej różnicy polecenie kończy się kodem 1 i podaje numer wiersza, oczekiwany wynik oraz rzeczywisty wynik dla każdego niezgodnego formatu. Wypróbuj to, zmieniając w kopii pliku pierwszy wynik z `"4\n"` na `"5\n"`. Pusty plik, zły bajt i błędna długość ramki również kończą test błędem.

W Pythonie wywołaj `program_tests.test_program(source_path, csv_path)`. Funkcja zwraca liczbę zgodnych przypadków lub zgłasza `ValueError` przy błędzie przypadku.
