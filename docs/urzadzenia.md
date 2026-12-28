# AIM 13.0 • Uruchom program na procesorze lub karcie graficznej

AIM domyślnie działa na CPU. Podczas `aim run` możesz poprosić o użycie GPU do uruchomienia pliku ONNX. Do pierwszej próby użyj [Za ile odjazd?](../examples/use13/odjazd.aim). W przykładowym planie jest 23:54, odjazd nastąpi o 00:08. Oczekiwany wynik to **14** minut.

```sh
aim devices
aim run examples/use13/odjazd.safetensors --device cpu --bytes 154 5 168 5 196 5 1
aim run examples/use13/odjazd.onnx --device cpu --bytes 154 5 168 5 196 5 1
aim run examples/use13/odjazd.onnx --device gpu --bytes 154 5 168 5 196 5 1
```

Wystarczy zwykły terminal otwarty w katalogu repozytorium. Jeżeli nie masz polecenia `aim`, poniżej znajdziesz pełne wywołania przez Pythona.

| Opcja | Format | Co wybierasz |
|---|---|---|
| `--device cpu` lub bez opcji | SafeTensors i ONNX | Procesor, także w środowisku wyposażonym w obsługę GPU. |
| `--device gpu` | ONNX | Pierwszego zgłoszonego przez bibliotekę wykonawcę w kolejności AIM, najpierw CUDA, potem DirectML. |
| `--device directml` | ONNX | DirectML na Windowsie z urządzeniem zgodnym z DirectX 12. |
| `--device cuda` | ONNX | CUDA dla obsługiwanej karty NVIDIA w Windowsie lub Linuksie. |

`aim devices` wyświetla obsługę dostępną w bieżącym Pythonie. Dopiero uruchomienie danego modelu sprawdza sesję i przydział węzłów. Gdy wybrany wykonawca nie działa, AIM zwraca błąd. Wtedy możesz świadomie uruchomić program z `--device cpu`. Wybór dotyczy jednego wywołania. Nie zmienia wykonawcy aplikacji na telefonie, GitHub Pages ani strony z `aim pack`.

## Przygotuj osobne środowisko

Wybierz **jedną** poniższą ścieżkę. Użyj świeżego katalogu dla każdej odmiany. W środowisku GPU instalujemy NumPy, SafeTensors, ONNX i tylko jedną wersję wykonawcy ONNX Runtime. Wszystkie odmiany udostępniają nazwę `onnxruntime`. [Instrukcja ONNX Runtime](https://onnxruntime.ai/docs/get-started/with-python.html) zaleca jedną dystrybucję w każdym środowisku.

Do pracy z GPU uruchamiaj `aim.py` wprost z repozytorium. Zarówno `pip install -r requirements.txt`, jak i zwykłe `pip install .` w tym projekcie instalują wersję CPU. Zostaw te polecenia dla środowiska CPU. Nie trzeba zmieniać ustawień skryptów PowerShell, aktywować środowiska ani usuwać istniejących pakietów.

### CPU • Windows, PowerShell

```powershell
py -m venv .venv-cpu
.\.venv-cpu\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-cpu\Scripts\python.exe aim.py devices
.\.venv-cpu\Scripts\python.exe aim.py run examples/use13/odjazd.safetensors --bytes 154 5 168 5 196 5 1
```

### CPU • Linux

```sh
python3 -m venv .venv-cpu
.venv-cpu/bin/python -m pip install -r requirements.txt
.venv-cpu/bin/python aim.py devices
.venv-cpu/bin/python aim.py run examples/use13/odjazd.onnx --bytes 154 5 168 5 196 5 1
```

### GPU • Windows z DirectML

Sprawdź wymagania [DirectML dla ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html). Potrzebujesz zgodnej karty, sterownika i wydania [onnxruntime-directml](https://pypi.org/project/onnxruntime-directml/) dostępnego dla swojej wersji Pythona. Sesja DirectML używa wykonania sekwencyjnego i ma wyłączoną optymalizację wzorców pamięci.

```powershell
py -m venv .venv-directml
.\.venv-directml\Scripts\python.exe -m pip install "numpy>=1.26,<3" "safetensors>=0.5,<1" "onnx>=1.17,<2" "onnxruntime-directml>=1.24.4,<2"
.\.venv-directml\Scripts\python.exe aim.py devices
.\.venv-directml\Scripts\python.exe aim.py run examples/use13/odjazd.onnx --device directml --bytes 154 5 168 5 196 5 1
```

Jeżeli w katalogu repozytorium masz gotowe środowisko `.venv-directml`, skrypt `aim.cmd` automatycznie wybiera jego Pythona dla `devices` i `run`. Wybór karty nadal wymaga opcji `--device`. Możesz wtedy użyć krótszego polecenia.

```powershell
.\aim.cmd devices
.\aim.cmd run examples/use13/odjazd.onnx --device gpu --bytes 154 5 168 5 196 5 1
```

Dla środowiska CUDA uruchamiaj bezpośrednio jego Pythona, tak jak w instrukcjach poniżej.

### GPU • Linux z CUDA

Dla CUDA najpierw sprawdź wersje sterownika, CUDA i cuDNN dla swojego [wydania ONNX Runtime GPU](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html). Przy ręcznej instalacji bibliotek upewnij się, że środowisko je widzi. [Instrukcja instalacji](https://onnxruntime.ai/docs/install/) opisuje konfigurację `LD_LIBRARY_PATH` na Linuksie oraz `PATH` w Windowsie.

```sh
python3 -m venv .venv-cuda
.venv-cuda/bin/python -m pip install "numpy>=1.26,<3" "safetensors>=0.5,<1" "onnx>=1.17,<2" "onnxruntime-gpu>=1.24,<2"
.venv-cuda/bin/python aim.py devices
.venv-cuda/bin/python aim.py run examples/use13/odjazd.onnx --device cuda --bytes 154 5 168 5 196 5 1
```

### GPU • Windows z CUDA

```powershell
py -m venv .venv-cuda
.\.venv-cuda\Scripts\python.exe -m pip install "numpy>=1.26,<3" "safetensors>=0.5,<1" "onnx>=1.17,<2" "onnxruntime-gpu>=1.24,<2"
.\.venv-cuda\Scripts\python.exe aim.py devices
.\.venv-cuda\Scripts\python.exe aim.py run examples/use13/odjazd.onnx --device cuda --bytes 154 5 168 5 196 5 1
```

## Jak sprawdzić, czy GPU dostał pracę

Podczas lokalnego sprawdzenia na Windowsie z Intel Arc 130V, Pythonem 3.14.6 i DirectML 1.24.4 program odjazdu zwrócił `14` w obu formatach. Na GPU uruchomiono ONNX. W strumieniu diagnostycznym `stderr` pojawił się komunikat

```text
AIM • DmlExecutionProvider • przydzielone węzły GPU 256, CPU 14
```

To przydział węzłów po optymalizacji grafu. Wynik programu trafia osobno na `stdout`. Niektóre operacje nadal wykonuje CPU. Liczby zależą od modelu, sprzętu i biblioteki. Nie oznaczają procentu czasu obliczeń ani przyspieszenia. Porównaj identyczne dane i czas całego zadania, także uruchomienie sesji i transfer. Dla małych zadań CPU może być szybszy.

| Co widzisz | Co sprawdzić |
|---|---|
| Tylko `cpu` na liście | Użyj tego samego Pythona do instalacji i uruchomienia AIM. Polecenie `python -m pip list` w wybranym środowisku powinno pokazać jedną odmianę ONNX Runtime. |
| Brak pakietu dla Twojego Pythona | Sprawdź zgodność architektury i wersji Pythona z dostępnymi plikami pakietu. Utwórz odrębne środowisko dla zgodnej wersji. |
| GPU jest na liście, ale sesja nie powstaje | Sprawdź sterownik i wymagane biblioteki. Raport przydziału węzłów wymaga obsługi `get_provider_graph_assignment_info`. |
| Wykonawca GPU nie otrzymał żadnego węzła | Ten graf w tej konfiguracji nie wykorzystał GPU. Wybierz CPU lub inny obsługiwany model. |
| Plik SafeTensors i prośba o GPU | Wybierz CPU albo użyj odpowiadającego mu pliku ONNX. Zmiana samego rozszerzenia nie konwertuje modelu. |

[Testy wyboru urządzenia](../tests/test_device13.py) uruchomisz przez `python -m unittest tests.test_device13`. Używają prawdziwych modeli na CPU i symulują sytuacje, w których biblioteka nie może potwierdzić przydziału GPU. Do sprawdzenia karty w swoim komputerze użyj również odpowiedniego polecenia `aim run` z tej instrukcji. CUDA wymaga osobnego sprawdzenia na sprzęcie NVIDIA.
