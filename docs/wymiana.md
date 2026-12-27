# Wymiana klasyfikatora w AIM 1.8

Polecenie `replace` zapisuje kopię programu z nowymi wagami wybranej sieci. Wystarczą plik programu oraz zgodny klasyfikator. Przy wymianie AIM nie potrzebuje kodu źródłowego ani zbioru uczącego.

Od AIM 2.7 obowiązują też [zasady niezmienności](niezmienne.md). Model `immutable` blokuje wymianę, a `adaptive` zezwala tylko na zmianę ostatniej warstwy. Jeśli wyuczyłeś model podczas działania, zobacz [jak utrwalić korekty w nowym programie](promocja.md).

## Wypróbuj na przykładzie kolorów

W katalogu repozytorium po [instalacji zależności](cli.md) przygotuj dwa pliki. Pierwsze polecenie buduje [czytnik pikseli](../examples/quality/replace.aim) z klasyfikatorem uczonym przez jedną epokę. Drugie uczy [sieć o tej samej architekturze](../examples/quality/evaluate.aim) przez 250 epok. Oba przykłady korzystają z tych samych nazw klas i cech.

```powershell
.\aim.cmd build examples/quality/replace.aim
.\aim.cmd train examples/quality/evaluate.aim
```

Porównaj sieci na tych samych danych. Opcja `--model` wybiera sieć w programie, gdy takich sieci jest kilka.

```powershell
.\aim.cmd evaluate examples/quality/replace.onnx examples/data/colors_test.csv --model rgb
.\aim.cmd evaluate examples/quality/evaluate.rgb.safetensors examples/data/colors_test.csv
```

W próbie z 18 syntetycznymi pikselami pierwsza sieć rozpoznała poprawnie 3 kolory, a druga 18. Przy własnych danych sprawdź też [macierz pomyłek i liczbę odrzuconych decyzji](ocena.md). Jeśli wybierasz model na podstawie tych wyników, zachowaj dodatkowy niezależny zbiór do ostatecznej oceny.

### Zapisz kopię programu

```powershell
.\aim.cmd replace examples/quality/replace.onnx rgb examples/quality/evaluate.rgb.safetensors
.\aim.cmd replace examples/quality/replace.safetensors rgb examples/quality/evaluate.rgb.onnx -o v2.safetensors
```

Pierwszy argument to gotowy program. Drugi to nazwa wbudowanej sieci z deklaracji `model rgb`. Trzeci to sam klasyfikator do podmiany. Każdy z plików wejściowych może mieć format ONNX lub SafeTensors. Nowy program zachowuje format oryginału. Domyślna nazwa ma dodatkowy człon `.updated`. Użyj `-o` lub `--output`, aby wybrać inną ścieżkę. Wskaż istniejący katalog i wolną nazwę pliku.

Możesz teraz [porównać obie wersje poleceniem `audit`](audyt.md) i sprawdzić, czy zmieniły się wyłącznie wagi i przesunięcia wybranego klasyfikatora.

### Sprawdź zachowanie programu

```powershell
.\aim.cmd run examples/quality/replace.updated.onnx --bytes 230 32 55 42 71 238
.\aim.cmd run v2.safetensors --bytes 230 32 55 42 71 238
```

W obu przypadkach program przypisuje klasę czerwoną i niebieską według kolejności klas w zbiorze.

```text
klasa 2
klasa 4
```

Do powrotu do wcześniejszych wag wystarczy ponownie uruchomić zachowany program `examples/quality/replace.onnx` lub `examples/quality/replace.safetensors`. Zmianę wersji zaplanuj między niezależnymi uruchomieniami. Dokończ rozpoczęty strumień przed przełączeniem na inny model.

## Co się zmienia

Aktualizowane są tylko `model.i.layers.j.weight` i `model.i.layers.j.bias` wybranej sieci. Obejmują też standaryzację włączoną do pierwszej warstwy podczas treningu. Wszystkie wywołania tego klasyfikatora korzystają z jednej kopii parametrów, również wewnątrz zespołów. Pozostałe klasyfikatory, sterowanie, adresy wejść, graf ONNX i kolejność klas pozostają bez zmian.

## Typowe błędy

| Komunikat | Co zrobić |
|---|---|
| Program nie ma opisów klas | Podczas treningu podaj listę `classes` i nagłówek CSV. Przebuduj program z opisanym klasyfikatorem. |
| Niezgodna kolejność cech lub klas | Uzgodnij kolejność kolumn, indeksy etykiet w danych i listę `classes`. Ponownie wytrenuj nowy klasyfikator. |
| Niezgodna architektura | Zachowaj liczbę i rozmiary warstw oraz typ wag `float32`. Przy innej architekturze przebuduj program ze źródeł. |
| Wybierz klasyfikator z programu | Wskaż nazwę pojedynczej sieci. Przy podmianie członka zespołu użyj nazwy członka z komunikatu. |
| Plik już istnieje | Wskaż nową nazwę przez `--output`. Polecenie nie nadpisuje istniejących plików. |

Nazwy i wymiary określają oczekiwany sposób podania danych. Poprawność tych opisów oraz jakość nowych wag trzeba potwierdzić na znanych przykładach.
