# Próba do AIM 4.0 • Cztery cyfry od surowych bajtów do tekstu

**Wynik lokalny** · Dla czterech gotowych pól mediana czasu od odebrania 256 bajtów do zwrócenia czterech cyfr ASCII wyniosła **26,00 µs w eksperymentalnym grafie i 36,15 µs w najlepszym z czterech wariantów NumPy**. To około 28% krótszy czas. Graf wygrał 10 z 11 rund. Dla jednego pola NumPy wygrało każdą rundę.

To kolejna próba po [eksperymencie AIM Lab 02](laboratorium-2.md). Tym razem w modelu są też przekształcenie bajtów, wybór cyfr i ich kodowanie. [Eksperymentalny skrypt](../examples/roadmap/specialize.py) rozpoznaje jeden wzorzec źródła i buduje osobny graf dla ustalonej liczby kompletnych pól. Polecenie `aim build` w 3.0 wciąż generuje program sekwencyjny. To ograniczenie ma usunąć [proponowana wersja 4.0](plan-4.0.md).

## Uruchom gotowy graf

Po [instalacji](cli.md) w katalogu repozytorium wykonaj w Pythonie poniższy kod. Nie potrzebujesz plików treningowych.

```python
from pathlib import Path
import numpy as np
import onnxruntime as ort
from examples.lab2.demo import pixels

image = Path("examples/lab2/year.txt").read_text(encoding="utf-8")
data = pixels(image).astype(np.uint8).reshape(256)
session = ort.InferenceSession("examples/roadmap/fields-4.onnx",
                               providers=["CPUExecutionProvider"])
digits, = session.run(["digits"], {"bytes": data})
print(digits.tobytes().decode("ascii"))
```

Wynik dla [rysunku](../examples/lab2/year.txt) to `2026`. Funkcja `pixels` służy wyłącznie do odczytu rysunku. Do własnego odbiornika wystarczy [plik ONNX](../examples/roadmap/fields-4.onnx). Podawaj cztery już wycięte pola, każde jako 64 bajty po wierszach, o wartościach od 0 do 16. Podobnie jak [fields.aim](../examples/lab2/fields.aim) ten wariant zawsze wybiera cyfrę. Odrzucenie złej długości wynika ze stałego wymiaru wejścia.

## Co obejmuje przyspieszenie

1. Parser AIM wczytuje źródło. Skrypt sprawdza dokładną sekwencję tokenów pętli, typy, rozmiar i liczbę klas. Odmawia m.in. dla dodatkowego wydruku lub modelu uczącego się w trakcie pracy. Zwykła kompilacja sprawdza program i trenuje sieć.
2. Przy ustalonym rozmiarze partii kod kończący niepełne pole nigdy się nie wykona. Skrypt zastępuje odczyt kolejnych bajtów przez przekształcenie wektora w wiersze po 64 wartości. Zachowuje wagi i tworzy graf ze standardowymi operatorami ONNX. Model przyjmuje `uint8[64 × N]` na porcie `bytes` i zwraca `uint8[N]` na porcie `digits`.
3. Zwykły [program 3.0](laboratorium-2.md#co-się-wykonuje) obsługuje również dowolne długości wejścia i niepełną końcówkę. Do strumieni o nieznanej długości użyj tamtej wersji. Ten eksperyment pomija takie wejścia i nie wprowadza nowego stabilnego formatu AIM.
4. NumPy i ONNX Runtime wykonują tę samą sieć z tymi samymi wagami, z jednego procesu Pythona na jednym wątku obliczeniowym. NumPy ma gotowe bufory, układ wierszowy i kolumnowy oraz osobne albo włączone do mnożenia przesunięcia. W wariancie połączonym kopia do bufora zamienia bajty na float32 bez dodatkowej tymczasowej macierzy. ONNX używa związanych buforów. Kopię danych wejściowych i utworzenie wyniku `bytes` wliczamy po obu stronach.

## Jak mierzyliśmy

[Zapis pomiarów](../examples/roadmap/fields-report.json) obejmuje Windows 11, CPU Intel Core Ultra 5 226V, Python 3.14.6, ONNX Runtime 1.32.0 i NumPy 2.5.5. Dla każdego rozmiaru wykonaliśmy 11 rund. W rundzie mieszamy kolejność metod oraz partii z ziarnem 765. Każda metoda otrzymuje te same partie. Przed pomiarem wykonuje do 16 wywołań rozgrzewających. Kilka pierwszych pól uzupełnia ostatnią niepełną partię. W ocenie jakości każde oryginalne pole liczy się raz.

W tabeli podajemy medianę z median oraz medianę z 95. percentyli poszczególnych wywołań w rundach, w mikrosekundach na **całą partię**. Wybieramy wariant NumPy o najniższej medianie dla danego N. W kolumnie zwycięstw porównujemy z najszybszą medianą NumPy w każdej rundzie osobno.

| Pola | Partie w rundzie | Graf p50 / p95 | NumPy p50 / p95 | NumPy / graf | Wygrane grafu |
|---:|---:|---:|---:|---:|---:|
| 1 | 1797 | 21,50 / 35,30 | 14,50 / 21,62 | 0,67× | 0/11 |
| 4 | 450 | 26,00 / 37,37 | 36,15 / 65,32 | 1,39× | 10/11 |
| 16 | 113 | 59,80 / 85,62 | 70,90 / 118,24 | 1,19× | 7/11 |
| 64 | 29 | 171,00 / 216,86 | 211,60 / 317,56 | 1,24× | 7/11 |

Dla czterech pól graf zajmuje 303 979 B. Wspólna kompilacja z treningiem trwała ok. 10,58 s. Wygenerowanie grafu dla czterech pól zajęło kolejne 4,61 ms, a przygotowanie sesji 2,32 ms wobec 0,081 ms przygotowania NumPy z wag w pamięci. Przy tych medianach różnica przygotowania zwróciłaby się po około 675 partiach. Wyliczenie pomija uruchomienie Pythona, odczyt z dysku, oczekiwanie na komplet pól i rozgrzewkę.

Decyzje wszystkich pięciu metod były zgodne z wynikiem odniesienia obliczonym w float64 dla 1797 pól testowych [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits). Każda metoda rozpoznała poprawnie 1701 cyfr i pomyliła się 96 razy. Testy zgodności nie obejmują wszystkich możliwych obrazów. Zestaw, podział, sposób przetwarzania i pochodzenie wag opisuje [AIM Lab 02](laboratorium-2.md#źródło-i-warunki-użycia).

Czasy zmieniały się z obciążeniem komputera. We wcześniejszej krótszej próbie dla czterech cyfr graf wygrywał medianą, a przegrywał 95. percentylem. Ten pomiar oraz próba AIM Lab stosują różne sposoby agregacji czasów. Nie wyznaczamy z ich różnicy kosztu pojedynczej operacji. To wstępny wynik dla konkretnej implementacji i sprzętu. Nie obejmuje programu w C ani pięciu niezależnych serii wymaganych w proponowanym kryterium [planu 4.0](plan-4.0.md#jak-ocenimy-wydajność).

## Powtórzenie

Przygotuj [lokalne pliki treningowe i testowe](cyfry.md#1-przygotuj-dane-lokalnie). W aktywnym środowisku AIM wykonaj poniższe polecenia. Wybierz nowy katalog docelowy. Pierwsze polecenie trenuje model i tworzy cztery grafy oraz raport. [Testy](../tests/test_roadmap_specialize.py) działają bez pobierania danych.

```sh
python examples/roadmap/specialize.py --dataset dist/digits --output dist/moje-pola --rounds 11
python -m unittest tests.test_roadmap_specialize -v
```
