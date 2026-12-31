# AIM 4.0 • Przetwarzanie wielu rekordów naraz

Dostajesz zlecenia z arkusza. Każda linia zawiera liczbę wydruków i poziom ryzyka. [Program drukarni](../examples/frames/press.aim) zwróci liczbę stanowisk, jaką warto uruchomić. W katalogu projektu z aktywnym [środowiskiem Pythona](cli.md) wykonaj poniższe polecenia.

```sh
python aim.py check examples/frames/press.aim
python aim.py build examples/frames/press.aim
python aim.py inspect examples/frames/press.onnx
python aim.py run examples/frames/press.onnx --rows examples/frames/press.csv
python aim.py verify examples/frames/press.aim --bytes 100 0 100 5 100 7 0 16
```

`--rows` obsługuje CSV w UTF-8 bez nagłówka. Każdy fizyczny wiersz ma zawierać dokładnie tyle liczb dziesiętnych 0…255, ile bajtów przyjmuje ramka. Separatorem jest przecinek. Dla [danych przykładowych](../examples/frames/press.csv) pierwszą odpowiedzią będzie `{"row": 0, "status": 0, "bytes": [50, 10], "line": 1}`. Bajty oznaczają cyfrę 2 i znak końca wiersza. Ostatnie polecenie porówna oba formaty i wypisze `2`, `4`, `0` oraz `?` w kolejnych liniach.

- Od wydania 5.0 pole `row` zawsze liczy rekordy od zera. W CSV dodatkowe pole `line` liczy fizyczne linie od 1. W wersji 4.0 w CSV pole `row` było numerem linii od 1. Błędne pole przerywa operację bez publikowania częściowych odpowiedzi. Przy wejściu binarnym `--rows-json` liczy **rekordy od 0**. W obu trybach wynik to JSON Lines. Status wykonania różny od zera w dowolnej ramce oznacza kod procesu 1, a poprawne wiersze nadal są dostępne.
- Dla niezależnych próbek zastąp pętlę odczytu deklaracją `frame`. Ogranicz długość odpowiedzi i usuń odczyty zależne od wcześniejszej ramki. [Składnia i porty grafu](ramki.md) obejmują etapy 3.2–3.6. `--precision f64` jest domyślną precyzją akumulacji. Przed przejściem na `f32` sprawdź decyzje blisko progu.
- Dla historii, pętli i uczenia podczas wykonania zachowaj [kod sekwencyjny 3.0](aim-3.0.md). Przełączniki `-O`, `--layout` i `--stream` dotyczą tej ścieżki. Starsze programy działają bez migracji. Przed przekazaniem gotowego ONNX wystarczy skopiować sam graf z wagami. Dla SafeTensors potrzebujesz też wykonawcy AIM.

## 3.7 • Wznawianie w połowie rekordu

```sh
python aim.py run examples/frames/press.onnx --bytes 100 --save-state pole.stan
python aim.py run examples/frames/press.onnx --resume pole.stan --bytes 5 100 0 --chunk-size 1
```

Użyj nowej nazwy zapisu. Pierwsze polecenie nie wypisze niczego. Drugie dokończy parę i wypisze `4` oraz `2`. Stan obejmuje numer następnego wiersza, mniej niż jeden rekord i skrót SHA-256 programu. Podanie `--save-state` odracza zamknięcie wejścia. Bez tej opcji brakujący bajt na końcu jest błędem. `--stdin` przyjmuje surowe bajty. `--live` wysyła wyniki po każdej porcji, więc wcześniejsze odpowiedzi mogą dotrzeć do odbiorcy także przed późniejszym błędem. Domyślne wykonanie tekstowe buforuje całość.

**Kiedy przesuwa się zapis** · Program najpierw oddaje i opróżnia wynik, a dopiero potem podmienia plik stanu. Gdy odbiorca zamknie potok albo zabraknie miejsca na wynik, poprzedni zapis pozostaje bez zmian. Powtórz wtedy tę samą porcję. Jeśli proces zostanie przerwany między oddaniem wyniku a podmianą zapisu albo sama podmiana się nie uda, wynik jest już wypisany, a zapis stary. Powtórzenie da wtedy te same odpowiedzi drugi raz. Rozpoznasz je po polu `row` w trybie `--rows-json`. Błędną ścieżkę zapisu program zgłasza przed pierwszą odpowiedzią. Brak miejsca na plik stanu także zatrzymuje go przed wypisaniem wyniku, a z `--live` dopiero po odpowiedziach. Ponowna kompilacja tych samych źródeł i wag w tym samym środowisku daje identyczny plik, więc zapis nadal do niego pasuje.

**Błędny rekord a zapis stanu** · Przy `--rows-json` status wiersza jest częścią wyniku. Program zapisuje stan także wtedy, gdy któraś ramka zwróciła błąd, i kończy się kodem 1. Kolejną porcję przekaż od następnego bajtu, bez powtarzania odebranych danych. W trybie tekstowym błąd ramki nie tworzy ani nie zmienia zapisu.

```python
from aim_lang.frames.program import FrameStream

reader = FrameStream.open("examples/frames/press.safetensors")
other = reader.fork()
assert reader.feed(bytes([100])) == []
assert other.feed(bytes([100, 0]), final=True) == [(b"2\n", 0)]
assert reader.feed(bytes([5]), final=True) == [(b"4\n", 0)]
```

`fork()` współdzieli gotowy model i zaczyna z pustym wejściem. Do odtworzenia dokładnej pozycji użyj `save_state` oraz `load_state`. Zakończony strumień nie przyjmie kolejnej porcji.

## 3.8 • Wymiana czujnika

```sh
python aim.py build examples/frames/signal.aim
python aim.py inspect examples/frames/signal.onnx --json
```

Skopiuj [signal.aim](../examples/frames/signal.aim) do tego samego katalogu jako `site.aim` i zmień `factory.csv` na `site.csv`. Wytrenuj i wyeksportuj sam klasyfikator, następnie wstaw go do kopii programu.

```sh
python aim.py train examples/frames/site.aim
python aim.py replace examples/frames/signal.onnx sensor examples/frames/site.sensor.safetensors
python aim.py audit examples/frames/signal.onnx examples/frames/signal.updated.onnx --model sensor --require-change
```

Sprawdź na własnych odłożonych danych, czy decyzje się poprawiły. Audyt potwierdza zakres zmian. Obowiązuje [kontrakt wag](wymiana.md). Sieć `presses` z drukarni ma politykę `immutable`. Wymiana takiego modelu jest zabroniona. Stan zapisany przed zmianą działa z poprzednim plikiem. Aby się wycofać, wskaż ten plik również przy `run`.

## 3.9 • Ile trwa obliczenie

[Pomiar bazowy z etapu 3.1](baseline.md) rozdziela cały program od klasyfikatora i obejmuje czytnik z progiem 90%. W poniższym porównaniu uruchamiamy oba wykonania z tymi samymi wagami w ramach danego zadania. Czujnik wykorzystuje prostszy model fabryczny, a czytnik wersję bez odrzucania. Dlatego nie dziel czasów pomiędzy raportami.

W tabeli podajemy medianę w mikrosekundach na **całą partię**. Kolumna 3.0 to kompilacja sekwencyjna z optymalizacją i rzadkimi wagami, uruchomiona w ONNX Runtime. Oba warianty realizują te same decyzje tylko do odczytu. Czytnik zwraca jedną cyfrę ASCII na pole. Kolumna Python korzysta z przygotowanej tablicy dla pierwszych dwóch programów i z NumPy dla cyfr.

| Program | Rekordy | 3.0 | ONNX 4.0 | SafeTensors 4.0 | Python |
|---|---:|---:|---:|---:|---:|
| Drukarnia | 1 | 1231,3 | 83,7 | 133,4 | 0,4 |
| Drukarnia | 1024 | 878912,0 | 227,5 | 282,8 | 11,7 |
| Czujnik | 1 | 342,3 | 57,5 | 98,5 | 0,4 |
| Czujnik | 1024 | 189615,6 | 195,4 | 213,3 | 13,7 |
| Cyfry | 1 | 168749,4 | 255,2 | 192,1 | 43,1 |
| Cyfry | 32 | 5736247,2 | 420,2 | 443,9 | 116,2 |

Zmierzyliśmy na Windows 11 pięć serii na jednym wątku, w każdej trzy wejścia dla drukarni i czujnika oraz jedno dla czytnika. Dla 1024 rekordów nawet najniższy stosunek median 3.0 do ONNX 4.0 w pojedynczej serii przekroczył 2670 dla drukarni i 564 dla czujnika. Dla B = 1 p95 ONNX zmalało odpowiednio z 1465,7 do 284,6 µs oraz z 668,5 do 184,6 µs. Odczyt 32 cyfr w starszym wariancie trwał ok. 5,7 s. Porównanie całych programów cyfr kończymy na B = 32. Próbki są syntetyczne. Jakość odczytu pisma oceniamy na [osobnym zbiorze](laboratorium-3.md).

```sh
python examples/performance/bench.py --target both --case press signal --sizes 1 4 32 1024 --repeat 3 --series 5
python examples/performance/bench.py --target both --case digits --sizes 1 4 32 --repeat 1 --series 5
```

[Surowe wyniki](../examples/performance/results.json) podają też p95, przepustowość, czas przygotowania, rozmiary i szczyt pamięci całego procesu ze wszystkimi metodami. Kolejność metod jest odwracana między seriami. [Pomiar](../examples/performance/bench.py) obejmuje wejście bajtowe aż do odpowiedzi w pamięci, po załadowaniu modeli. Nie obejmuje otwierania pliku, parsowania CSV ani uruchamiania Pythona. Każdy wynik porównujemy bajt po bajcie. Pomiary pokazują przyspieszenie względem poprzedniego wykonawcy AIM. Na tych danych wyspecjalizowany Python jest szybszy.

## 4.0 • Odbiór i przykłady

[Przypadki zgodności](../conformance/4.0.md) obejmują też pustą partię i błędny środkowy rekord. [Testy integracyjne](../tests/test_frame_workflow.py) sprawdzają kolejne miejsca podziału, zapis, wymianę i CLI. Aby wypróbować model sterujący 32 obiektami, uruchom [grę Ławica świateł](laboratorium-3.md).

```sh
python -m unittest tests.test_conformance_v4 tests.test_frame_compiler tests.test_frame_workflow tests.test_lab3_shoal
python examples/lab3/shoal.py --demo
```
