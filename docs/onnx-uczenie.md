# Korekty modelu w samym ONNX Runtime

W AIM 2.6 instrukcję `learn` wykonuje graf ONNX. Możesz ją wykorzystać do kalibracji czujnika na komputerze pracującym offline. [Przykładowy miernik](../examples/adaptive/calibrate.aim) czyta pary bajtów. Pierwszy to pomiar, drugi to polecenie odczytu (255) lub podpowiedź operatora (0 albo 1).

## Pokaz w Pythonie

Po [instalacji](cli.md) w katalogu AIM zbuduj program z portami stanu.

```powershell
.\aim.cmd build --stream examples/adaptive/calibrate.aim
```

Zapisz poniższy kod jako `pokaz.py` w katalogu AIM. Uruchom go przez `.\.venv\Scripts\python.exe pokaz.py`. Do pokazu w innym katalogu potrzebujesz tylko skryptu, NumPy, ONNX Runtime i skompilowanego pliku `.onnx`. Dopasuj ścieżkę w `InferenceSession`.

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("examples/adaptive/calibrate.stream.onnx",
                                providers=["CPUExecutionProvider"])
state = np.empty(0, np.float32)

for part, final in [([80, 255], False), ([80, 1], False), ([80, 255], True)]:
    out, status, candidate, halted = session.run(None, {
        "input": np.array(part, np.uint8),
        "state": state,
        "final": np.array(final),
    })
    if status.item() != 0:
        raise ValueError(f"Błąd programu AIM {status.item()}")
    state = candidate
    print(out.tobytes().decode("ascii"), end="")
    if halted.item():
        break
```

Pierwszy odczyt dla wartości 80 daje `0`. Operator koryguje tę decyzję na `1`. Ostatni odczyt tego samego pomiaru zwraca `1`. Sesja używa skorygowanej warstwy również przy kolejnych wywołaniach modelu wewnątrz zespołu. Zmiana może wpłynąć też na inne pomiary. Po kalibracji sprawdź zachowanie na niezależnych próbkach.

## Jak przechowywać wyniki nauki

- Zwykły graf bez `--stream` uczy się w trakcie jednego wywołania. Następne wywołanie zaczyna od wag zapisanych w pliku ONNX.
- Graf z `--stream` zwraca [stan](strumienie.md) w `state_out`. Zachowaj go po udanej porcji, a następnie przekaż jako `state` do tego samego programu. Jeden obiekt sesji może obsługiwać kilka niezależnych urządzeń, jeśli każde ma własny wektor. Pusty wektor oznacza nowy strumień z parametrami początkowymi.
- Jeśli `status` jest różny od zera, odrzuć wyniki porcji. Graf adaptacyjny zwraca wtedy wejściowy stan również po wcześniejszych udanych korektach w tej porcji. Kod 4 oznacza etykietę spoza zakresu klas. Kod 5 oznacza przekroczenie zakresu liczbowego przez uczoną sieć. Wróć do prawidłowego zapisu. Zakończony strumień ma `halted=True`. Jeżeli zamierzasz wznowić ten sam strumień, wstrzymaj się z wysyłaniem `final=True` do ostatniej porcji.
- [Zapis i wznowienie za pomocą CLI](wznawianie.md) pozwalają przenieść stan między procesami. Sam plik ONNX pozostaje bez zmian.

## Układ stanu

W programie z `learn` wektor `state_out` zawiera najpierw stan sterowania, a następnie dla każdego klasyfikatora z tensorem `model.i.teach` kolejno macierz wag ostatniej warstwy zapisaną wierszami oraz wektor jej przesunięć. Klasyfikatory są uporządkowane według rosnącego numeru `i`. Każdy zajmuje `liczba_klas × (szerokość_wejścia_warstwy + 1)` dodatkowych wartości float32. Nie zmieniaj ręcznie zawartości wektora.

[Przykłady testów](../tests/test_learning_onnx.py) obejmują równoległe strumienie, kilka uczących się sieci, wycofanie zmian po błędzie oraz ponowne uruchomienie po wymianie wag początkowych.
