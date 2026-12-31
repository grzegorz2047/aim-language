# AIM 7.3 i 7.4 • Od zdjęcia do listy materiałów

## 7.3 • Wspólne pole i zwarte indeksy

[Palette](../examples/batch/palette.aim) odwołuje się do [mapy pikseli](../examples/lab5/mosaic.aim). Sześć bajtów wiersza to RGB, x, y i tryb. Podaj ostatnie pole rekordu, 24 dostępne kolory, tylko raz. Z katalogu głównego projektu wykonaj poniższe polecenia.

```sh
aim build examples/batch/palette.aim
aim verify examples/batch/palette.aim --rows examples/batch/pixels.csv --shared 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 --json
aim verify examples/batch/marks.aim --bytes 1 2 3 4 5 6 7 8 9 --json
```

Dla obrazu 56 × 42 wysyłasz 14 136 zamiast 70 560 bajtów. Wewnątrz grafu `Expand` nadal rozkłada maskę na rekordy. [Marks](../examples/batch/marks.aim) stosuje alternatywną komendę `indices 27`. Każdy z dziewięciu indeksów 0…26 rozwija się w jeden z 27 wektorów. Zmiana ostatniego na 27 zwróci status 8 i wykluczy wiersz z zestawienia.

W wywołaniu modelu w `record` lub ramce rozwiń tablicę przez trzy kropki. W [mozaice](../examples/lab5/mosaic.aim) ostatnie wywołanie możesz zapisać jako `emit swatch(...p.rgb, offset, level, ...p.available)`. Działa też wycinek `...p.rgb[0:3]`. Argumenty trafiają do modelu od najmniejszego indeksu. Przy błędnej liczbie, pustym wycinku lub próbie rozwinięcia skalaru kompilator odrzuci program.

## 7.4 • Mapa, histogram i ranking

`batch Nazwa limit 25600` przyjmuje 1–25 600 wierszy. Każdy ma mieć identyczną liczbę bajtów. `map` wskazuje źródło `record` z wyjściem o maksymalnej długości 1. `histogram 24 top 5` liczy poprawne wyniki 0…23 i podaje pięć indeksów według malejącej liczności, przy remisie rosnąco po indeksie. Dla trzech przykładowych pól dostaniesz 3, 0, 3. Koloru 3 potrzebujesz dwie sztuki. Zera też zajmują miejsca w rankingu. Liczniki są 64-bitowe. Pusta odpowiedź lub indeks poza paletą ma status 8.

W Pythonie użyj `Artifact.open("examples/batch/palette.onnx").run(rows, shared)` z klasy `aim_lang.records.extensions.Artifact`. Identycznie działa SafeTensors. Obie tablice mają typ NumPy uint8, kształty [B,6] oraz [24]. Odpowiedź zawiera output, length, status, histogram i top. Po ręcznej zmianie policz `aim_lang.records.batch.count_ids(ids, 24, 5)`, przekazując jednowymiarową tablicę zaakceptowanych indeksów. Dla większych obrazów podziel wiersze na kilka partii i dodaj histogramy przed wyborem najlepszych kolorów. Nie dodawaj rankingów.

Limit pamięci 128 MiB chroni etap rozwijania i agregacji. Nie jest limitem pamięci całego modelu. Po błędzie zmniejsz limit i wielkość partii. Surowe ONNX wymaga kontroli rozmiaru wejścia przed wywołaniem, jak w wykonawcy AIM.

Testy odtwarzają podział, zmianę kolejności, granice i korektę jednego pola. Uruchom `python -m unittest tests.test_batch`.
