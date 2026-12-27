# AIM 1.9 • Od obrazu do znaku w jednym modelu

Zbudujesz czytnik znaków `+`, `−` i `×`. Pierwszy klasyfikator widzi na treningu wyłącznie znaki ze środkiem w jednej pozycji. Drugi uczy się też przesunięć. Wymienisz klasyfikator w istniejącym programie i sprawdzisz wynik bez importowania kompilatora.

Program [reader.aim](../examples/symbols/reader.aim) zbiera 64 bajty w tablicy, wierszami od lewego górnego piksela. Każdy bajt to jasność od 0 do 255. Jeśli wszystkie wartości są poniżej 64, program wypisuje `?`. W pozostałych przypadkach [decision.aim](../examples/symbols/decision.aim) porównuje najwyższą ocenę z progiem 90. Na końcu danych resztę krótszą niż 64 bajty sygnalizuje jako niepełny obraz.

## 1. Przygotuj obrazy i pierwszy czytnik

Po [instalacji](cli.md) w katalogu AIM wykonaj poniższe polecenia. [Generator](../examples/symbols/prepare.py) nadpisuje demonstracyjne dane w katalogu `examples/symbols/data`. Uruchamia się bez internetu.

```powershell
$py = ".\.venv\Scripts\python.exe"
$d = "examples/symbols"
& $py "$d/prepare.py"
.\aim.cmd build -O --stream --layout sparse "$d/reader.aim"
.\aim.cmd evaluate "$d/reader.opt.stream.onnx" "$d/data/test.csv" --threshold 90
```

Powstają dwa zbiory treningowe (36 znaków wyśrodkowanych i 288 w różnych pozycjach), 60 próbek walidacyjnych i 90 testowych. Szum tła i jasność kresek zmieniają się między obrazami. Dane są syntetyczne. Możesz powtórzyć ćwiczenie bez zmiany ich zawartości.

## 2. Naucz sieć rozpoznawania przesuniętych znaków

[Drugi trening](../examples/symbols/improve.aim) zachowuje architekturę, nazwy cech oraz klas. Parametry uczenia pozostają takie same. Dla każdej kopii wybierz wolną nazwę. Przy ponownej próbie możesz ustawić inną przez `--output`.

```powershell
.\aim.cmd train "$d/improve.aim"
.\aim.cmd replace "$d/reader.opt.stream.onnx" symbol "$d/improve.symbol.safetensors"
.\aim.cmd replace "$d/reader.opt.stream.safetensors" symbol "$d/improve.symbol.onnx"
.\aim.cmd evaluate "$d/reader.opt.stream.updated.onnx" "$d/data/test.csv" --threshold 90
```

| Trening | Trafne na walidacji | Trafne na teście | Trafne wśród przyjętych | Odrzucone |
|---|---:|---:|---:|---:|
| Stała pozycja | 14/60 | 21/90 | 17/78 | 12 |
| Różne pozycje | 60/60 | 90/90 | 88/88 | 2 |

Wyniki uzyskano lokalnie na CPU. [Ocena klasyfikatora](ocena.md) na CSV pomija obsługę pustych i urwanych obrazów przez kod AIM. Pierwsza sieć zwracała wiele błędnych decyzji nawet przy wysokiej ocenie. Sam próg nie usuwa skutków braków w zbiorze treningowym.

## 3. Uruchom samodzielny program

```powershell
& $py -I "$d/demo.py" "$d/reader.opt.stream.updated.onnx" "$d/data/sample.bin" --chunk 17
```

[Skrypt](../examples/symbols/demo.py) potrzebuje NumPy i ONNX Runtime. Możesz skopiować go, model i próbkę do pustego katalogu. Zmieniając `--chunk` możesz przecinać ramki w innych miejscach. Próbka zawiera trzy znaki, pusty obraz i dwa bajty kolejnego obrazu. Oczekiwany wynik jest taki sam dla porcji po 1, 17 i 64 bajty.

```text
+
−
×
?
Niepełny obraz
```

Przy własnych danych podaj surowy strumień pikseli po wcześniejszym przygotowaniu pól. Nagłówek i skompresowane dane PNG lub JPEG nie mają takiego układu. Działanie obu formatów, podmianę i zgodność z optymalizacją sprawdza `python -m unittest tests.test_symbols`.
