# AIM Lab 04. Północ

Zmień ziarno, żeby przesunąć chatę i księżyc oraz przebudować pasma gór. Przesuń fazę, żeby wprawić w ruch zorzę i odbicie w jeziorze. Każdy punkt obrazu powstaje z czterech bajtów w [programie AIM](../examples/lab4/north.aim). Ten model jest generatorem proceduralnym. Kształty i reguły ruchu zaprojektowaliśmy ręcznie. Nie było treningu ani zbioru zdjęć.

![Północ. Ruchome pasma zorzy nad jeziorem, domek ze światłem w oknach i góry](../examples/lab4/night.png)

[Animacja APNG](../examples/lab4/night.png) ma 256 klatek. Jeśli widzisz jedną, otwórz plik w przeglądarce obsługującej animowane PNG albo uruchom pokaz na pulpicie. Pliki graficzne w przykładzie są wynikami działania programu. Możesz je usunąć bez wpływu na generowanie kolejnych obrazów.

## Pierwsze uruchomienie

Po [instalacji zależności](cli.md) w katalogu repozytorium wykonaj w PowerShell poniższe polecenie. W aktywnym środowisku na Linuksie lub macOS zamiast `.\.venv\Scripts\python.exe` użyj `python`.

```powershell
.\.venv\Scripts\python.exe examples/lab4/north.py
```

Na Windows po instalacji możesz też dwukrotnie kliknąć [polnoc.cmd](../examples/lab4/polnoc.cmd). Ten skrót uruchamia szybszy wariant rastrowy.

[Odtwarzacz](../examples/lab4/north.py) wywołany bez dodatkowych argumentów używa gotowego [modelu ONNX](../examples/lab4/north.onnx). Do okna potrzebujesz Tk. Tryby zapisu i pomiaru działają także bez ekranu i bez Tk.

| Sterowanie | Działanie |
| --- | --- |
| ← i → | Poprzednie lub następne ziarno |
| P | Przełącz paletę barw |
| Spacja | Zatrzymaj lub wznów animację |
| Esc | Zamknij okno |

Pod obrazem widać nazwę palety, ziarno, fazę oraz bieżącą liczbę odświeżeń. Zatrzymaj obraz spacją i użyj odczytanych wartości w poleceniu zapisu. Parametry `--seed` i `--phase` przyjmują liczby całkowite od 0 do 255. Domyślne wartości to odpowiednio 41 i 0.

## Zapisz tapetę lub ruchomą pocztówkę

Pierwsze polecenie zapisze [tapetę PNG w rozdzielczości 1920 × 1080](../examples/lab4/desktop.png). Drugie utworzy zapętlony APNG o wielkości 576 × 324. Za każdym razem wybierz nową nazwę pliku.

```powershell
.\.venv\Scripts\python.exe examples/lab4/north.py --seed 41 --phase 0 --palette polar --scale 10 --png tapeta.png
.\.venv\Scripts\python.exe examples/lab4/north.py --seed 41 --phase 0 --palette polar --scale 3 --loop pocztowka.png
```

Rozdzielczość bazowa to 192 × 108. Parametr `--scale` od 1 do 12 powiększa każdy piksel do jednolitego kwadratu, zachowując styl grafiki pikselowej. Domyślnie skala wynosi 4. Powiększenie nie dodaje szczegółów. APNG ma czas wyświetlania 1/30 sekundy na klatkę i pełny cykl 8,53 s. Zapis klatek odbywa się po kolei.

### Trzy gotowe ustawienia

| [Noc polarna](../examples/lab4/polar.png) | [Żar](../examples/lab4/ember.png) | [Laguna](../examples/lab4/lagoon.png) |
| --- | --- | --- |
| ![Granatowa noc i miętowa zorza](../examples/lab4/polar.png) | ![Zorza nad purpurową zatoką](../examples/lab4/ember.png) | ![Turkusowe góry i zatoka](../examples/lab4/lagoon.png) |
| `--palette polar --seed 41 --phase 0` | `--palette ember --seed 73 --phase 116` | `--palette lagoon --seed 166 --phase 84` |

## Gdzie powstaje obraz

AIM wykonuje na pikselach tę samą funkcję niezależnie od kolejności ich podania. W każdym wejściowym wierszu `uint8[4]` podaj kolejno współrzędną X od 0 do 191, współrzędną Y od 0 do 107, fazę i ziarno. Początek układu jest w lewym górnym rogu. Y rośnie w dół. Zwykle do modelu trafia naraz 20 736 takich rekordów. Możesz też zapytać o pojedynczy piksel.

```powershell
.\aim.cmd run examples/lab4/north.onnx --bytes 157 18 0 41
.\aim.cmd run examples/lab4/north.safetensors --bytes 30 70 0 41
```

Dla pierwszego punktu wynik `80` oznacza środek księżyca. Drugi punkt daje `89`, czyli światło w oknie. To dwie cyfry ASCII, więc `80` jest parą bajtów 56 i 48. W API grafu sygnał `length` wynosi 2, a `status` wynosi 0. [Otwarte wagi SafeTensors](../examples/lab4/north.safetensors) zawierają plan obliczeń i stałe.

Program AIM określa, gdzie leżą brzegi, śnieg, gwiazdy, księżyc i dom. Wysokość zorzy wynika z dwóch łuków o różnych okresach. Ruch wody zależy od położenia pikseli i fazy, a położenie jaśniejszej smugi także od współrzędnej księżyca. Ten sam komplet parametrów daje ten sam układ kolorów. Python przekazuje współrzędne i parametry, przekształca kody w kolory RGB i obsługuje ekran lub zapis. Możesz zmienić odcienie w słowniku `PALETTES` w odtwarzaczu bez przebudowy grafu.

### Szybszy graf dla pełnej klatki

[Wariant rastrowy](../examples/lab4/raster.onnx) specjalizuje tę samą scenę dla uporządkowanego obrazu o ustalonych wymiarach. Ma inny interfejs. Na wejściu przyjmuje tylko dwa bajty `[faza, ziarno]`, na wyjściu zwraca macierz indeksów palety `uint8[108,192]`. Odtwarzacz rozpoznaje ten wariant po kształcie portu.

```powershell
.\.venv\Scripts\python.exe examples/lab4/north.py --model examples/lab4/raster.onnx --seed 73 --phase 116 --palette ember
```

### Odtwórz model i sprawdź wynik

```powershell
.\aim.cmd build --target frames examples/lab4/north.aim
.\aim.cmd test examples/lab4/north.aim examples/lab4/north.test.csv
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_lab4_generator.py" -v
```

Pierwsze polecenie odtwarza `north.onnx` i `north.safetensors`. Jeżeli zmienisz program, odtwórz także wariant rastrowy zgodnie z [instrukcją generatora](eksperyment-raster.md). Testy porównują świeżo skompilowany graf z zapisanymi wagami na pełnej klatce, sprawdzają oba interfejsy ONNX, kontrolują wskazane piksele i odczytują przykładowe pliki PNG oraz APNG. Każda z 256 klatek animacji jest inna. Test porównuje wszystkie z obrazami z szybkiego grafu.

## Ile klatek można uzyskać

Wykonaj dwa pomiary na swoim komputerze. Każde polecenie rozgrzewa jednowątkową sesję CPU przez pięć klatek. Pomiar obejmuje przekazanie parametrów, wykonanie grafu i utworzenie tablicy RGB. Wynik pomija wyświetlanie i kompresję pliku. Parametr 256 oznacza pełny cykl bez powtarzania klatek.

```powershell
.\.venv\Scripts\python.exe examples/lab4/north.py --measure 256
.\.venv\Scripts\python.exe examples/lab4/north.py --model examples/lab4/raster.onnx --measure 256
```

W pomiarze na Intel Core Ultra 5 226V z Windows 11, Pythonem 3.14.6, NumPy 2.5.5 i ONNX Runtime CPU 1.32.0 otrzymaliśmy następujące wyniki.

| Graf | Klatki RGB/s | Mediana | 95. percentyl | Klatki do 33,33 ms |
| --- | ---: | ---: | ---: | ---: |
| `north.onnx` | 40,34 | 23,19 ms | 31,92 ms | 249/256 |
| `raster.onnx` | 578,68 | 1,60 ms | 2,83 ms | 256/256 |

Odtwarzacz celuje w 30 klatek na sekundę. Jeżeli animacja zwalnia, użyj wariantu rastrowego. Okno dodatkowo ponosi koszt przesłania i powiększenia obrazu. Szybkość widoczna na ekranie zależy także od obciążenia komputera.

W [oddzielnej próbie przeciwko C](pomiar-lab4.md) porównaliśmy samo wyznaczanie kolorów, przed mapowaniem na RGB. Dla dowolnych punktów graf AIM zwracający ASCII potrzebował medianowo 19,40 ms na 20 736 pikseli, a C około 0,20 ms. Dla uporządkowanego obrazu z dwubajtowym wejściem specjalizacja ONNX osiągnęła 0,97 ms wobec 0,038 ms w dynamicznym wariancie C. **W obu próbach wygrało C.** Na tym sprzęcie największe przyspieszenie po stronie AIM dała zmiana interfejsu na pełną klatkę i wspólne obliczenia dla pikseli w tym samym wierszu lub kolumnie.
