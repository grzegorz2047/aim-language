# AIM 2.6 • Kalibracja na podstawie korekt

Odczyt czujnika może zależeć od warunków w konkretnym miejscu. W [przykładzie](../examples/adaptive/calibrate.aim) miernik po treningu fabrycznym klasyfikuje wartość 100 jako spoczynek. Operator potwierdza ruch. Następne wywołanie widzi już zmienione parametry.

## Pierwsze uruchomienie

Po [instalacji](cli.md) w katalogu AIM uruchom poniższe polecenie. W przykładzie każda para bajtów oznacza pomiar i polecenie. Bajt 255 prosi o odczyt. Wartości 0 i 1 oznaczają etykiety operatora.

```powershell
.\aim.cmd verify examples/adaptive/calibrate.aim --bytes 100 255 100 1 100 255
```

Wypisane zostaną dwie linie, najpierw `0`, potem `1`. Zmiana zachodzi w trakcie wykonania. Aby ją zachować pomiędzy procesami, zapisz stan.

```powershell
.\aim.cmd build -O --stream examples/adaptive/calibrate.aim
.\aim.cmd run examples/adaptive/calibrate.opt.stream.onnx --save-state sensor.state --bytes 100 1
.\aim.cmd run examples/adaptive/calibrate.opt.stream.onnx --resume sensor.state --bytes 100 255
.\aim.cmd run examples/adaptive/calibrate.opt.stream.onnx --bytes 100 255
```

Sama podpowiedź nie wypisuje odpowiedzi. Przywrócony strumień wypisze `1`, a nowy `0`. Zobacz też [wznawianie w terminalu](wznawianie.md) i [wykonanie bez instalacji AIM](onnx-uczenie.md).

## Jak dodać uczenie do własnego kodu

1. Zadeklaruj `adaptive model sensor`. Po nazwie podaj architekturę i osobny blok `train` albo użyj `from "plik.onnx"` lub `from "plik.safetensors"` z gotowym klasyfikatorem.
2. Użyj `learn sensor(value) = label` tylko wtedy, gdy masz wiarygodną poprawną odpowiedź. Argumenty są takie jak przy predykcji, w tym tablica typu `u8`. Etykieta jest nieujemną liczbą z zakresu bajtu, numerowaną od 0. Tak samo jak w CSV jej znaczenie wynika z kolejności klas.
3. Dla tej samej sieci można wywołać `sensor(value)` przed i po korekcie. Samo odczytanie predykcji nie uczy modelu. Po błędzie zmieniają się dwa wiersze ostatniej warstwy zgodnie z [regułą korekty](algorytm-uczenia.md).

Przykład poniżej wymaga pliku [factory.csv](../examples/adaptive/factory.csv) i uruchomienia z głównego katalogu repozytorium.

```aim
adaptive model sensor { input 1 output 2 }
train sensor from "examples/adaptive/factory.csv" {
    epochs 50 learning_rate 0.3 classes ["spoczynek", "ruch"]
}
print sensor(100)
learn sensor(100) = 1
print sensor(100)
```
<!-- output: "01" -->

Ten przykład wypisze `01`. Oba wywołania `sensor(100)` zwracają numery klas, najpierw 0 (spoczynek), potem 1 (ruch). Instrukcje `print` nie dopisują separatora. Sama korekta `learn` zmienia wagi bez wypisywania odpowiedzi.

Kompilator odrzuci stałą etykietę spoza zakresu. Dla błędnej etykiety z wejścia program kończy się statusem 4. Wycofywane są zmiany z błędnej porcji. Aby cofnąć również wcześniejsze porcje, wróć do ostatniego poprawnego zapisu sprzed całej operacji.

Testy można wykonać przez `python -m unittest tests.test_learn tests.test_learning_runtime tests.test_learning_onnx`.
