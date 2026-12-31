# Północ • animacja z programu AIM 7

[Źródło sceny](../examples/raster/north_raster.aim) · [ONNX](../examples/raster/north_raster.onnx) · [SafeTensors](../examples/raster/north_raster.safetensors) · [Odtwarzacz](../examples/raster/north.py) · [Wyniki](../examples/raster/north-results.json)

## 6.6 • Obejrzyj zorzę

W aktywnym środowisku Pythona w katalogu AIM uruchom odtwarzacz. Pierwsze polecenie otwiera okno Tk. Pozostałe działają także bez ekranu.

```sh
python examples/raster/north.py
python examples/raster/north.py --phase 64 --seed 73 --palette lagoon --png jezioro.png
python examples/raster/north.py --backend safetensors --palette ember --scale 2 --loop zorza.apng
python examples/raster/north.py --measure 256
```

**← i →** zmieniają ziarno, **P** przełącza paletę, **spacja** zatrzymuje lub wznawia ruch, **Esc** zamyka okno. Ziarno zmienia m.in. położenie księżyca i chaty. Faza przesuwa światła i odblaski. Obie liczby mieszczą się w zakresie 0…255. Pełny cykl 256 faz trwa około 8,53 s przy 30 kl./s.

Domyślnie odtwarzacz wybiera ONNX, ziarno 41, fazę 0, paletę `polar` i skalę 4, czyli 768 × 432 piksele. Wybierz skalę całkowitą 1…12. Zapis PNG i APNG wymaga nowej nazwy. APNG zapisuje kolejne klatki w trakcie obliczeń. Jeśli przeglądarka obrazów pokazuje tylko pierwszą klatkę, otwórz plik w przeglądarce internetowej wspierającej APNG.

### Własna aplikacja

Podaj dwa bajty w kolejności **faza, ziarno**. Program zwróci indeksy palety o kształcie `uint8[108,192]`. Numer wiersza odpowiada współrzędnej y. Numery kolorów Północy należą do zakresu 0…99. Do programu wystarczy jeden wybrany model. Oba działają po odłączeniu źródła.

```python
from aim_lang.records.raster import RasterProgram
from examples.lab4.north import palette, png

model = RasterProgram.open("examples/raster/north_raster.onnx")
indices = model.run([64, 73])
rgb = palette("lagoon")[indices]
with open("moja-polnoc.png", "xb") as file:
    file.write(png(rgb, scale=3))
```

Własne modyfikacje sceny skompilujesz z jednego pliku zgodnie z [instrukcją rastra](raster.md). Możesz użyć `safe, onnx = compile_raster(source)` i `RasterProgram(onnx, ".onnx")` bez zapisu na dysk. W surowym ONNX porty nazywają się `input` i `output`. Paleta, kodowanie obrazu, sterowanie i zegar pozostają po stronie aplikacji. Gotowych klatek nie ma w modelu. Kolor piksela wyznacza program, bez uczenia.

## 6.9 • Obraz i czas wykonania

W badaniu porównaliśmy oba modele z [wersją C z Laboratorium 04](../examples/lab4/reference.c). Dla ziaren 41, 0 i 255 oraz wszystkich 256 faz sprawdziliśmy **15 925 248 indeksów na metodę**. Każdy zgadzał się z bezpośrednim liczeniem pikseli w C. Dla ziarna 41 sprawdziliśmy także równość RGB oraz zgodność skrótu pełnego cyklu indeksów z [wcześniejszą próbą](pomiar-lab4.md).

Zmierzono jeden cykl 256 faz dla ziarna 41 i palety `polar` po ośmiu klatkach rozgrzewających. Kolejność czterech wywołań losowano dla każdej fazy ze stałym ziarnem 404. Wszystkie dostają parę bajtów. Wspólne przeliczenie palety przez NumPy dodano do czasu indeksów, a porównanie obrazów wykonano poza pomiarem. P95 to 244. najkrótszy z 256 czasów. Każdy wiersz zmieścił się w budżecie 33,33 ms dla 256 z 256 klatek RGB.

| Metoda | Indeksy p50 / p95, ms | Z RGB p50 / p95, ms |
|---|---:|---:|
| ONNX Runtime | 1,390 / 2,145 | 1,514 / 2,292 |
| SafeTensors i NumPy | 2,894 / 7,185 | 3,028 / 7,608 |
| C z obliczaniem tła | 0,053 / 0,064 | 0,139 / 0,189 |
| C z tablicą teł | 0,020 / 0,029 | 0,103 / 0,166 |

Specjalizowane C było szybsze także po dodaniu RGB. Wariant z tablicą przygotował 256 nieruchomych teł w 10,95 ms, zajmując 5 308 416 bajtów. C korzysta z przygotowanych buforów indeksów przez `ctypes`. AIM używa publicznego `RasterProgram.run` ze sprawdzeniem portów i zwraca tablicę. Koszty wywołania interfejsu wchodzą do pomiaru.

**Osobny przebieg z oknem** wykorzystał ONNX oraz Tk 8.6.15 w skali 4. Po pięciu klatkach rozgrzewki samo przekazanie RGB, powiększenie i obsługa okna miały medianę 3,722 ms i p95 9,318 ms. Od podania fazy w odtwarzaczu do powrotu z `update()` mediana wyniosła 5,458 ms, p95 11,889 ms. Wszystkie 256 prób zmieściło się w 33,33 ms. Okno było zmapowane poza widocznym obszarem pulpitu. Pominięto odświeżanie tekstów interfejsu i odczekiwanie do kolejnej fazy. Ten pomiar nie potwierdza faktycznej prezentacji klatki przez monitor.

W pojedynczej próbie otwarcie programu trwało 384,15 ms dla ONNX i 22,94 ms dla SafeTensors. Biblioteka C wymagała 2,78 s kompilacji i 70,17 ms ładowania. Szczyt pamięci procesu całego porównania wyniósł 95,6 MiB, włącznie z bibliotekami i buforami. Modele mają odpowiednio 8359 i 8500 bajtów. Użyto Windows 11, procesora Intel Family 6 Model 189, jednego wątku obliczeń, Python 3.14.6, NumPy 2.5.5, ONNX Runtime 1.32.0 i GCC 16.2.0 z `-O3 -march=native`. Wyniki zależą od sprzętu i bieżącego obciążenia.

### Powtórzenie

Do porównania potrzebny jest GCC z poleceniem `gcc` w PATH. Flaga `--window` dodaje próbę Tk. Bez dostępnego Tk raport zapisze przyczynę pominięcia okna. Samo odtwarzanie i pomiar `--measure` nie wymagają GCC. Testy automatyczne działają bez GCC i bez pulpitu.

```sh
python examples/raster/north.py --benchmark moj-pomiar.json --window
python -m unittest tests.test_north7 tests.test_raster -v
```

[Testy odtwarzacza](../tests/test_north7.py) obejmują osobne pliki bez źródeł, porządek osi i parametrów, zgodność palet z Laboratorium 04, zawartość PNG, zapętlenie faz APNG, błędy zakresu, ochronę istniejących plików oraz obliczanie percentyli z zapisanego pomiaru.
