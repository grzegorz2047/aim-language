# Czytnik cyfr z formularza w AIM 2.3

[English](en/cyfry.md) · **Polski**

[Program `reader.aim`](../examples/digits/reader.aim) czyta kolejne pola formularza. W każdym polu spodziewa się jednej odręcznej cyfry. Sprawdza zakres wartości, rozpoznaje puste pole, uruchamia klasyfikator, a decyzje z oceną poniżej 90% oznacza znakiem `?`. Po kompilacji wszystkie te reguły i wagi trafiają do jednego pliku ONNX albo SafeTensors.

Wejście to już wycięte, wyśrodkowane pola. Własny skan wymaga wcześniejszego znalezienia pól, wyodrębnienia znaków i przeskalowania ich do właściwej postaci.

## 1. Przygotuj dane lokalnie

Pobierz [oryginalne archiwum ZIP z UCI](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip) i zapisz je np. jako `uci-digits.zip` obok `aim.cmd`. Nie trzeba go rozpakowywać. Dalsza praca odbywa się bez połączenia z siecią.

Po [instalacji zależności](cli.md) w katalogu repozytorium wykonaj w PowerShell poniższe polecenie. W aktywnym środowisku na Linuksie lub macOS zamiast `.\.venv\Scripts\python.exe` używaj `python`, a zamiast `.\aim.cmd` używaj `python aim.py`.

```powershell
.\.venv\Scripts\python.exe examples/digits/prepare.py uci-digits.zip
```

[Skrypt przygotowujący](../examples/digits/prepare.py) czyta z archiwum wyłącznie `optdigits.tra` i `optdigits.tes`. Sprawdza liczbę wierszy, liczbę kolumn i zakresy wartości. Zachowuje podział, kolejność i wartości, dodaje nagłówki `r0c0`…`r7c7`, `label`. W nowym katalogu `dist/digits` umieszcza pliki `train.csv`, `test.csv` i kopię `reader.aim`. Jeśli katalog już istnieje, wybierz nową ścieżkę przez `--output` i używaj jej we wszystkich poleceniach.

## 2. Wytrenuj i zbuduj program

```powershell
.\aim.cmd check dist/digits/reader.aim
.\aim.cmd build --layout sparse -O dist/digits/reader.aim
```

Klasyfikator ma 64 wejścia, warstwę ukrytą z 64 neuronami ReLU i 10 wyjść odpowiadających cyfrom od 0 do 9. Trening obejmuje 200 epok z `learning_rate 0.5` i `seed 42`. Korzysta wyłącznie z 3823 przykładów treningowych. Plik `test.csv` nie uczestniczy w uczeniu.

Pełne programy to `reader.opt.onnx` i `reader.opt.safetensors`. Pliki `reader.digit.onnx` i `reader.digit.safetensors` zawierają sam klasyfikator. Możesz go ocenić osobno lub [wymienić w kopii programu](wymiana.md).

## 3. Uruchom samodzielny ONNX

```powershell
.\.venv\Scripts\python.exe examples/digits/demo.py dist/digits/reader.opt.onnx dist/digits/test.csv
```

[Skrypt pokazu](../examples/digits/demo.py) potrzebuje Pythona, NumPy, ONNX Runtime, pełnego pliku ONNX oraz przykładowych danych. Pierwsze pięć pól przekazuje w jednym wywołaniu bez etykiet. Prawidłowe odpowiedzi dopisuje obok wyniku dopiero przy wyświetlaniu. Opcją `--count` możesz wybrać od 1 do 32 pól. W przeprowadzonym teście wynik wyglądał następująco.

| Pole | Prawidłowa cyfra | Odczyt |
|---:|---:|---:|
| 1 | 0 | 0 |
| 2 | 1 | 1 |
| 3 | 2 | ? |
| 4 | 3 | 3 |
| 5 | 4 | 4 |

### Format własnego wejścia

Pojedyncze pole zajmuje 64 surowe bajty. Podziel binarny obraz 32 × 32 na bloki 4 × 4 i policz w każdym bloku piksele znaku. Przekaż wyniki od 0 do 16 jako siatkę 8 × 8 wierszami od lewej do prawej. Tło ma wartość 0. Dla kolejnego pola dopisz następne 64 bajty bez separatorów. Nie dodawaj etykiet ani nagłówków. Taką reprezentację stosuje [zbiór UCI](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits).

| Linia wyjścia | Interpretacja |
|---|---|
| `0`…`9` | Klasyfikator uzyskał ocenę co najmniej 90%. |
| `?` | Niższa ocena. Skieruj pole do ponownego odczytu. |
| `BLANK` | Wszystkie 64 bajty wynoszą zero. |
| `INVALID` | Przynajmniej jeden bajt pełnego pola przekracza 16. Następne pole zachowuje swoją pozycję. |
| `INCOMPLETE` | Na końcu danych pozostało od 1 do 63 bajtów. |

Puste wejście daje pusty wynik. Każda odpowiedź kończy się bajtem LF. Surowe dane możesz też podać do `aim run` przez `--stdin` w środowisku zachowującym bajty. Przy zapisie tekstowym liczba 16 zajmuje dwa bajty ASCII, więc taki plik nie spełnia wymagań czytnika.

## 4. Oceń sieć na 1797 polach testowych

```powershell
.\aim.cmd evaluate dist/digits/reader.opt.onnx dist/digits/test.csv --model digit --threshold 90
.\aim.cmd evaluate dist/digits/reader.opt.safetensors dist/digits/test.csv --model digit --threshold 90 --json
```

Polecenie [`evaluate`](ocena.md) odczytuje z wybranego pliku wagi klasyfikatora i liczy decyzje w NumPy dla całego zbioru. Ten pomiar dotyczy rozpoznawania cyfr. Osobny pokaz z kroku 3 sprawdza wykonanie całej aplikacji w ONNX Runtime na małej próbce.

| Miara w teście lokalnym | Wynik |
|---|---:|
| Poprawne decyzje przed odrzuceniem | 1720 / 1797 (95,72%) |
| Przyjęte przy progu 90% | 1574 / 1797 |
| Skierowane do ponownego odczytu | 223 / 1797 |
| Poprawne wśród przyjętych | 1565 / 1574 (99,43%) |
| Błędne wśród przyjętych | 9 |

Próg stosuje się po zaokrągleniu największej wartości softmax do całkowitej oceny procentowej AIM. Ocena 90% nie jest gwarancją trafności. Obie wersje pliku dały te same wyniki przy tym samym treningu. Na innym sprzęcie zaokrąglenia mogą zmienić pojedyncze decyzje. Gdy planujesz dobrać próg lub parametry, wydziel część zbioru treningowego na walidację, a zbiór testowy zachowaj do końcowego pomiaru.

Próba obejmuje odizolowane cyfry w reprezentacji UCI. Nie mierzy jakości wykrywania pól na stronie, skuteczności na literach ani odporności na zdjęcia z telefonu. Poprawną obsługę pustych, uszkodzonych i niepełnych pól sprawdzają [testy na lokalnych danych syntetycznych](../tests/test_digits.py). Można je uruchomić bez archiwum UCI.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_digits
```

## 5. Sprawdź odczyt przez cały program ONNX

Zbuduj wersję z jawnym stanem. Uruchom dłuższy [test całej aplikacji](../tests/verify_digits.py), jeśli chcesz powtórzyć pomiar w ONNX Runtime. Skrypt nie importuje kompilatora.

```powershell
.\aim.cmd build --layout sparse -O --stream dist/digits/reader.aim
.\.venv\Scripts\python.exe tests/verify_digits.py dist/digits/reader.opt.stream.onnx dist/digits/test.csv --jobs 3
```

Skrypt dzieli zbiór na niezależne grupy do 100 pól. Każda grupa zaczyna się w stanie początkowym i przechodzi przez graf porcjami po 251 bajtów. W ten sposób granice porcji przecinają obrazy złożone z 64 bajtów. Przebieg na CPU z trzema procesami dał 1565 prawidłowych akceptacji, 9 błędnych i 223 znaki zapytania. Weryfikacja obejmuje reguły wejścia, próg i formatowanie. Dla tego przykładu jako kryteria regresji przyjęto co najmniej 1500 zaakceptowanych pól i co najmniej 98% trafności wśród nich.

## Źródło i warunki użycia danych

E. Alpaydin i C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), UCI Machine Learning Repository, [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49), licencja [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Autorzy podzielili zbiór według osób piszących. Próbki 30 osób służą do treningu, a 13 innych do testu. Repozytorium zawiera kod przekształcenia do CSV z nagłówkami. Dane pobierasz bezpośrednio od UCI.
