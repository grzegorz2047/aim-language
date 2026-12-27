# 6.7. Wydrukuj kartę zlecenia

[Model karty](../examples/pipeline/ticket.onnx) wyznacza podział pracy
między dwie drukarki, treść potwierdzenia po polsku i wykres obciążenia.
[Program prezentujący](../examples/pipeline/demo.py) zapisuje wynik w jednym
pliku HTML. Możesz go otworzyć offline, wydrukować na A4 albo w oknie
drukowania wybrać zapis do PDF.

## Wypróbuj

Po [instalacji](cli.md) otwórz terminal w katalogu głównym AIM.
W Windows w środowisku projektu zamiast `python` możesz użyć
`.\.venv\Scripts\python.exe`.

```sh
python examples/pipeline/demo.py --jobs 3 3 2 2 2 --deadline 8 --number 003124 --seed 9 --html ticket.html
```

Otwórz `ticket.html`. Pięć zadań zajmuje łącznie 12 minut pracy.
Dwie drukarki kończą równolegle po 6 minutach. Przy terminie 8 minut
zostają 2 minuty zapasu. Na karcie sprawdzisz numery zadań przydzielonych
do obu drukarek oraz tekst z identyfikatorem `003124`.

- `--number` przyjmuje dokładnie sześć cyfr ASCII. Zera na początku należą
  do numeru. Użyj identyfikatora potwierdzonego wcześniej w systemie drukarni.
- `--jobs` przyjmuje od 1 do 24 całkowitych czasów po 1…255 minut. Na karcie
  `#01` oznacza pierwsze zadanie z listy, `#02` drugie itd.
- `--deadline` oznacza liczbę minut od rozpoczęcia, w zakresie 0…65534.
  Bez tej opcji planista szuka najlepszego podziału bez limitu czasu.
- `--seed` wybiera wariant językowy od 0 do 255. Domyślna wartość to 9.
  Ziarno nie wpływa na obciążenie drukarek.
- `--html` wymaga nowej nazwy z rozszerzeniem `.html`. Program nie zastępuje
  Twoich plików. Bez tej opcji wypisuje wiadomość lub decyzję w terminalu.
- `--model` pozwala wskazać inny zgodny plik z rozszerzeniem `.onnx`. W tym pokazie nie można użyć SafeTensors. Stopka karty zawiera
  pierwsze 12 znaków skrótu SHA-256 użytego pliku i ziarno.

## Gdy termin jest za krótki

```sh
python examples/pipeline/demo.py --jobs 3 3 2 2 2 --deadline 5 --number 003124 --seed 9 --html odmowa.html
```

Nawet idealny przydział wymaga co najmniej 6 minut. Otrzymasz kartę
„Termin poza zasięgiem” bez obietnicy zakończenia i bez wykresu.
Zaproponuj późniejszy termin i powtórz próbę. „Plan nierozstrzygnięty”
oznacza brak rozstrzygnięcia. Sprawdź dane i uruchom dokładny wariant
[planisty](aim-5.0.md). Przy innym błędzie stopka karty pozwala sprawdzić
kod oraz numer kroku. Błędy argumentów, niespójny przydział i uszkodzony
model przerywają polecenie przed zapisem.

## Uruchom poza repozytorium

Skopiuj `demo.py` i `ticket.onnx` z katalogu `examples/pipeline` do jednego
folderu. Potrzebujesz Pythona 3.10 lub nowszego, NumPy i ONNX Runtime.
Po zainstalowaniu bibliotek możesz pracować bez sieci.

```sh
python demo.py --number 003124 --jobs 3 3 2 2 2 --deadline 8 --seed 9 --html karta.html
```

Graf otrzymuje `input` typu `uint8[34]`. Pierwsze sześć bajtów to cyfry
numeru, następny to ziarno, ostatnie 27 bajtów stanowi
[rekord planisty](aim-5.0.md). Prezentacja wykonuje jedno wywołanie grafu.

| Port wyniku | Interpretacja |
|---|---|
| `output`, `length` | `uint8[128]` i skalar int64. Pierwsze `length` bajtów to UTF-8. |
| `status`, `failed` | Skalarny kod int64 i numer kroku błędu. Przy powodzeniu obie wartości są zerowe. |
| `path` | Skalar int64. 1 oznacza sieć działającą w ramach reguły, 2 oznacza szablon. |
| `report` | `int64[5]`. Werdykt, maska przydziału, minuty A, minuty B i czas zakończenia. |
| `image` | `uint8[108,192]`. Indeksy palety [wykresu](../examples/raster/load_chart.aim). |

Program sprawdza sumy czasów wynikające z maski, termin oraz zgodność
numeru i czasu z [tekstem generatora](generowanie.md). Z portu `image`
przenosi każdy indeks do PNG i przypisuje mu kolor z palety do druku.
Zielony pasek pokazuje drukarkę A, niebieski drukarkę B. Pionowa linia oznacza termin lub koniec pracy. Osobny zielony pasek pod wykresem oznacza potwierdzony plan. Każdy piksel podlega kontroli zgodności z obciążeniem i werdyktem. Pełna skala odpowiada
terminowi albo czasowi zakończenia, jeśli termin pominięto. Wykres ma
ograniczoną rozdzielczość. Dokładne wartości znajdziesz obok przydziału.
Przy niezerowym statusie program pomija komunikat i obraz zwrócone
przez graf. Pokazuje wyłącznie opis decyzji z interfejsu użytkownika.

Testy sprawdzają także odmowę, kompletność PNG i uruchomienie poza projektem.

```sh
python -m unittest discover -s tests -p test_ticket_demo.py -v
```
