# Samodzielny program z 25 poprawkami decyzji

[Doświadczenie z pakowaniem](README.md) dało 26 rozbieżności przy terminie 15 minut. Bezpośrednie pomiary potwierdziły 25 zmian z „tak” na „nie”. Gotowy zestaw (0,4,3) wyjątkowo zajmuje tylko 14 minut. Dla niego i pozostałych 316 zamówień zachowujemy N0.

## Zbuduj pliki

Z katalogu repozytorium z zależnościami AIM uruchom poniższe polecenie. Wybierz nowy katalog docelowy.

```sh
python demos/shadow/export_shadow.py --out dist/deadline
```

Powstaną `deadline.aim` oraz samodzielne `deadline.onnx` i `deadline.safetensors`. [Generator](export_shadow.py) korzysta wyłącznie z fikcyjnego scenariusza z wyjątkiem. Nie przyjmuje listy ręcznie zatwierdzonych przypadków. AIM oblicza prognozy i kandydaturę wag. Python zadaje pytania o zmienione decyzje, używa tylko bezpośrednio potwierdzonych odpowiedzi i zapisuje warunki w źródle. Oba skompilowane modele podejmują decyzję samodzielnie. Nie potrzebują historii projektu, pomiarów ani symulatora.

To demonstracja poza aktywacją produkcyjną. Profil tymczasowy pozostaje na N0 do usunięcia. Zapisany program nie zmienia wag profilu ani nie uzyskuje prawa do aktywacji. Jego źródło i graf zawierają składy wybranych zamówień. Projekt przeznaczono do fikcyjnych danych.

## Sprawdź trzy odpowiedzi

```sh
aim verify dist/deadline/deadline.aim --bytes 0 4 2 15 --json
aim verify dist/deadline/deadline.aim --bytes 0 4 3 15 --json
aim verify dist/deadline/deadline.aim --bytes 0 4 2 14 --json
```

| Wejście A B C termin | Wyjście | Uzasadnienie |
|---|---:|---|
| 0 4 2 15 | 0 | Pomiar 20 minut przekracza termin. |
| 0 4 3 15 | 1 | Wyjątek potwierdza „tak”. Brak przenoszenia wyniku z mniejszej partii. |
| 0 4 2 14 | 1 | Inny termin zachowuje N0. Jego prognoza 12 minut jest tu błędna. |

Wejście `input` ma typ `uint8[B,4]`. Po 0–6 paczek każdego typu, co najmniej jedna łącznie, termin 0–255 minut włącznie. Przy poprawnym statusie i długości 1 bajt `output` równy 1 oznacza „tak”, 0 oznacza „nie”. Długość 0 oznacza odmowę. Najpierw sprawdź status i długość.

Przykład bez AIM po skopiowaniu tylko pliku ONNX do bieżącego katalogu, z zainstalowanymi NumPy i ONNX Runtime

```python
import numpy as np
import onnxruntime as ort

model = ort.InferenceSession("deadline.onnx", providers=["CPUExecutionProvider"])
batch = np.array([[0, 4, 2, 15], [0, 4, 3, 15], [7, 0, 0, 15]], dtype=np.uint8)
output, length, status = model.run(None, {"input": batch})
for row, n, code in zip(output, length, status):
    print(int(row[0]) if code == 0 and n == 1 else "odmowa")
```

## Granice wyniku

Eksport weryfikuje po 342 przypadki dla terminów 14, 15 i 16 minut oraz cztery niepoprawne składy w obu formatach. Dla 15 minut decyzje zgadzają się z próbą bezpośrednią 342/342. Nadal mylą się w **41 przypadkach względem symulatora**, gdzie oba pierwotne modele obiecywały zbyt wiele. Ograniczony zakres miał zapobiec przeniesieniu poprawki na niepotwierdzone zamówienia.

Uruchom `python -W error demos/shadow/test_export_shadow.py`. [Testy](test_export_shadow.py) sprawdzają też pozostałe 255 progów dla wszystkich zamówień, działanie samego ONNX, ponowną kompilację i odmowę nadpisania plików. Po wycofaniu wszystkich pomiarów oprócz (0,4,2) tylko ten rekord zmienia decyzję. Bez pomiarów żaden wynik nie odbiega od N0.
