# Kontynuacja programu w innym procesie w AIM 2.5

Program [parity.aim](../examples/parity.aim) liczy parzystość wystąpień znaku `1`. Odpowiedź wypisuje dopiero po zakończeniu wejścia. Po [instalacji](cli.md) w katalogu AIM wykonaj w PowerShell poniższe polecenia. W systemie Linux albo macOS używaj `python aim.py` w aktywnym środowisku.

```powershell
.\aim.cmd build --stream examples/parity.aim
.\aim.cmd run examples/parity.stream.onnx "10" --save-state stan.safetensors
.\aim.cmd run examples/parity.stream.onnx "01" --resume stan.safetensors
```

Pierwszy proces zawiesza program tuż po drugim znaku, więc niczego nie wypisuje. Drugi wznawia go i dopisuje kolejne dwa znaki. Wynik to `parzysta`. Samo `--resume stan.safetensors` bez dalszych danych kończy program w miejscu zapisu i wypisze `nieparzysta`. Plik pozostaje dostępny do ponownego użycia.

## Kolejne porcje

Aby wznowić, dopisać dane i ponownie zawiesić program, podaj obie opcje w jednym poleceniu. Możesz wskazać nową nazwę, jeśli chcesz zachować obie wersje.

```powershell
.\aim.cmd run examples/parity.stream.onnx "1" --resume stan.safetensors --save-state stan.safetensors
.\aim.cmd run examples/parity.stream.onnx --resume stan.safetensors
```

Teraz wynik to `parzysta`. Wskaż wolną nazwę przy pierwszym zapisie. W razie błędu programu poprzedni zapis zostaje zachowany. Opcja `--live` pozwala wypisać część odpowiedzi przed błędem. Wcześniej wysłane bajty pozostaną u odbiorcy.

Zapis zmienia się dopiero po oddaniu całego wyniku. Jeśli odbiorca przerwie odczyt, poprzedni stan pozostaje i możesz powtórzyć tę samą porcję. Przerwanie procesu tuż po oddaniu wyniku albo nieudana podmiana zapisu może spowodować powtórzenie odpowiedzi. Program nie może jednocześnie potwierdzić odbioru i zapisu, dlatego wybiera powtórzenie zamiast utraty danych.

## Jak korzystać z pamięci

- `--save-state` pomija końcowy sygnał EOF. Kod po pętli wejścia wykona się po wznowieniu bez tej opcji. Program może też sam osiągnąć STOP wcześniej.
- Przy `--stdin` przekazuj kolejne porcje bez powtarzania odebranych danych. Zapis obejmuje stan modelu. Pozycję w zewnętrznym pliku, wcześniej wypisane odpowiedzi i numer partii przechowuj osobno.
- Ten sam mechanizm działa na programach SafeTensors. Zbuduj nowy zapis dla każdego pliku programu. Do ONNX wybierz wariant `--stream`. Po zmianie wag lub formatu rozpocznij nową sesję.
- Pliki stanu mogą zawierać dane wejściowe lub wyuczone parametry. Używaj zapisów z zaufanego źródła i jednego procesu zapisującego daną ścieżkę.

[Interfejs Pythona i format zapisu](stan.md) · [Testy uruchamiane w osobnych procesach](../tests/test_state_cli.py)
