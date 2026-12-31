# AIM 1.6 • Przetwarzanie danych porcjami

Strumień zachowuje stan programu między porcjami danych. Dzięki temu granica porcji może wypaść nawet w środku piksela RGB. Język źródłowy pozostaje ten sam. Każdy model SafeTensors, również z AIM 1.0, obsługuje porcje w nowym wykonawcy. Dla ONNX wybierz eksport `--stream`, który dodaje wejście i wyjście stanu.

## Pierwsze uruchomienie

Po [instalacji](cli.md) wykonaj poniższe polecenia w PowerShell. Program [hybrid.aim](../examples/hybrid.aim) odczytuje trójki bajtów. Wysyłamy po dwa bajty.

```powershell
.\aim.cmd build -O --stream --layout auto examples/hybrid.aim
.\aim.cmd run examples/hybrid.opt.stream.onnx --chunk-size 2 --bytes 230 32 55 42 71 238
.\aim.cmd run examples/hybrid.opt.stream.safetensors --chunk-size 2 --bytes 230 32 55 42 71 238
```

Obie wersje wypisują dwa wiersze.

```text
czerwony 98%
niebieski 99%
```

Do krótkiego tekstu użyj argumentu, np. `python aim.py verify examples/greet.aim abc` w aktywnym środowisku. Wynik to `Cześć, abc!`. Przy `--stdin` model otrzymuje także końce wierszy dodane przez powłokę. W Bash `echo abc` wysyła również znak LF, więc wykrzyknik trafi do następnego wiersza. Aby tego uniknąć, użyj `printf '%s' abc | python aim.py verify examples/greet.aim --stdin`. W PowerShell do tekstu bez końca wiersza najprościej użyć argumentu.

Przy czytaniu surowego pliku lub potoku wybierz `--stdin`. `--chunk-size N` czyta od 1 do 1 048 576 bajtów w jednej porcji. Rozmiar dobierz do budżetu pamięci. ONNX zbiera pomocnicze wyniki wszystkich kroków w obrębie jednej porcji. Przy długich pętlach zacznij od małego N.

- **Domyślnie** polecenie z porcjami gromadzi wynik do chwili sukcesu, po 1 MiB przenosi bufor do pliku tymczasowego. Błąd programu unieważnia cały wynik.
- **Z opcją `--live`** wynik każdej udanej porcji od razu trafia do odbiorcy. Błąd odrzuca bieżącą porcję, a wcześniejszych bajtów nie można wycofać. Domyślna porcja to wtedy 64 bajty. Program gotowy wcześniej może zakończyć czytanie przed końcem pliku.
- **Bez obu opcji** wykonawca czyta całe wejście w pamięci, tak jak w AIM 1.0. Śledzenie `--trace` jest dostępne w tym trybie dla SafeTensors.

## Własny odbiorca w Pythonie

W katalogu źródłowym AIM utwórz plik skryptu. Po kompilacji przykładu powyżej wystarczy jeden wybrany model.

```python
from aim_lang.core.streaming import Stream

s = Stream.open("examples/hybrid.opt.stream.onnx")
out = s.feed(bytes([230, 32]))
out += s.feed(bytes([55, 42, 71]))
out += s.feed(bytes([238]), final=True)
print(out.decode(), end="")
s.reset()
```

`feed` działa jak tryb na żywo. Pusta porcja bez `final=True` nie wykonuje żadnego kroku. Po faktycznym końcu danych koniecznie wyślij `final=True`, także gdy ostatnia porcja jest pusta. Po STOP właściwość `halted` ma wartość prawdziwą, a dalsze wywołania oddają puste bajty. Po błędzie trzeba wywołać `reset()`. Ta sama sesja ONNX może obsługiwać wiele strumieni, jeśli każdy otrzyma własny obiekt `Stream(session)`.

## Protokół ONNX bez AIM

Wejścia to `input` typu uint8[N], `state` typu float32[S] oraz skalar logiczny `final`. Pusty wektor stanu wybiera początkowe `h0`. Przy kolejnych wywołaniach podaj dokładnie `state_out` z poprzedniej porcji tej samej sesji logicznej i tego samego modelu. Nie łącz stanów z różnych wersji wag. Stan to zaufane dane wewnętrzne, graf nie sprawdza poprawności ręcznie skonstruowanego stanu.

Wyjścia w kolejności to `output` typu uint8[M], `status` typu int64, `state_out` typu float32[H] i skalar logiczny `halted`. Kod 0 bez zatrzymania oznacza oczekiwanie na dane. Przy każdym innym statusie odrzuć wyniki stosownie do trybu i przerwij strumień. Po zatrzymaniu nie wywołuj ponownie grafu dla tego samego strumienia.

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("examples/hybrid.opt.stream.onnx",
                               providers=["CPUExecutionProvider"])
state = np.empty(0, np.float32)
result = bytearray()
for chunk in (b"\xe6\x20", b"\x37\x2a\x47\xee", b""):
    out, status, state, halted = session.run(None, {
        "input": np.frombuffer(chunk, np.uint8),
        "state": state,
        "final": np.array(chunk == b""),
    })
    if status.item():
        raise ValueError(status.item())
    result.extend(out.tobytes())
    if halted.item():
        break
print(result.decode(), end="")
```

W tym przykładzie ostatnia pusta porcja oznacza koniec danych. Przy połączeniu, które może zwracać puste porcje w trakcie transmisji, ustawiaj znacznik końca osobno. Limit dla porcji to `B × (N + int(final))`. Tylko ostatnia porcja może odczytać znacznik EOF.

## Diagnostyka

Jeśli pojawi się komunikat o brakującym interfejsie, wybierz plik z końcówką `.stream.onnx` zbudowany przez `--stream`. Testy podziału, przerw, błędów i ponownego użycia sesji uruchom przez `python -m unittest tests.test_streaming`.
