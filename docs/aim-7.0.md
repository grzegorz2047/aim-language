# AIM 7.0 • Połącz modele w jeden program

W drukarni numer, czasy druku i termin wystarczą do przygotowania [karty zlecenia](karta.md). [Przykładową kartę](../examples/pipeline/ticket.html) możesz pobrać i otworzyć offline. Wszystkie obliczenia wykonuje jeden plik [ticket.onnx](../examples/pipeline/ticket.onnx). Program prezentujący wynik sprawdza jego spójność i nakłada kolory na gotowy wykres.

Po [instalacji](cli.md) w katalogu AIM wywołaj polecenie z nową nazwą pliku wyjściowego.

```sh
python examples/pipeline/demo.py --jobs 3 3 2 2 2 --deadline 8 --number 003124 --seed 9 --html moja-karta.html
```

Powinien pojawić się komunikat „Potwierdzamy zlecenie 003124. Czas pracy 6 min. Zachowaj potwierdzenie.”. Otwórz `moja-karta.html`. Do terminu zostały dwie minuty zapasu. Przy terminie 5 i innej nazwie pliku zobaczysz odmowę bez wykresu. Próby z tym samym numerem nie wysyłają ani nie rejestrują zamówienia.

## 6.1 • Połączenia i typy

[Program](../examples/pipeline/ticket.aim) ma jedno źródło wejściowe `ticket.aim`. Każdy `step` włącza do niego osobny, sprawdzalny blok AIM. Plik kroku wskazujesz względem katalogu programu. Przy kompilacji odtwórz układ katalogów przykładów i zachowaj wskazane pliki wag. Po kompilacji wszystkie bloki i ich wagi są w jednym modelu.

```text
pipeline Ticket input 34 {
    step schedule from "../planning/shop.aim" (input[7:34])
    require schedule[0] == 1
    require input[7] > 0
    step bars from "scale.aim" (
        schedule[2] as u16le, schedule[3] as u16le,
        schedule[4] as u16le, input[32:34]
    )
    step picture from "../raster/load_chart.aim" (bars)
    step words from "../generation/notice.aim" (input[0:6], schedule[4] as u16le, input[6:7])
    return words image picture report schedule
}
```

- `input W` to jeden rekord złożony z W bajtów, 1…65536. Pierwsze 6 bajtów karty to cyfry ASCII, kolejny bajt to ziarno, dalej [27 bajtów planisty](aim-5.0.md). Możesz użyć `aim_lang.planning.planner.encode_jobs`. Jeden krok korzysta z wejścia i poprzednich kroków. Pipeline ma 1…8 kroków o różnych nazwach. Nie zagnieżdżaj `pipeline` i nie trenuj planisty w kroku.
- `źródło[i:j]` bierze bajty od i włącznie do j wyłącznie. Numeracja zaczyna się od zera. `źródło[i]` to jeden element. Sama nazwa bierze całą zadeklarowaną szerokość. Automatyczna kontrola odrzuca zbyt krótki wynik, także gdy port ma dodatkowe zerowe wypełnienie.
- Z `plan` i `decide` wybierz pojedynczą liczbę i określ docelowy typ `as u8` lub `as u16le`. Kompilator sprawdza liczbę przekazanych bajtów. Wykonanie zgłasza przekroczenie zakresu. Nie dochodzi do obcięcia liczby. Każdy krok ma do 256 argumentów.
- Po kroku dodaj do 64 warunków `require`. Porównaj pojedynczy element przez `==`, `!=`, `<`, `<=`, `>` lub `>=` ze stałą 0…2147483647. **Sam status 0 oznacza poprawne wykonanie.** Dobierz osobny warunek dla dopuszczalnej decyzji. W [planiście](planista-graf.md) 1 oznacza OPTIMAL. W [decyzji](aim-6.0.md) 1 to FEASIBLE, a 2 to OPTIMAL.
- `return` wymaga wyniku bajtowego z `record`, `recognize` lub `generate`. Opcjonalnie dołącz `image` z `raster` i `report` z `plan` lub `decide` w tej kolejności. [Drugi przykład](../examples/pipeline/read.aim) łączy czytnik z generatorem. Zatrzymuje się także przy CORRECTED. To eksperyment wymagający potwierdzenia numeru przez człowieka.

## 6.2–6.6 • Wymień jeden element

Wypróbuj [trening i reguły generatora](generowanie.md) lub [obraz z programu pikselowego](raster.md). Polecenie `verify` porówna wszystkie porty obu formatów. Zmiana ziarna może zmienić dobór słów. Reguła kopiuje numer i obliczony czas. Wynik generatora jest ograniczony do dozwolonych fraz. Do pokazania dowolnego krajobrazu zdefiniowanego kodem AIM służy [odtwarzacz](polnoc-7.md).

```sh
python aim.py verify examples/generation/notice.aim --bytes 48 48 51 49 50 52 240 0 9 --json
python aim.py build examples/raster/north_raster.aim
python examples/raster/north.py --phase 70 --seed 41 --png polnoc.png
```

## 6.7 • Własna aplikacja

```sh
python aim.py build examples/pipeline/ticket.aim
python aim.py test examples/pipeline/ticket.aim examples/pipeline/ticket.test.csv
python aim.py inspect examples/pipeline/ticket.safetensors
```

W Pythonie uruchom gotowy model. Zmień rozszerzenie na `.safetensors`, aby wykorzystać wykonawcę NumPy.

```python
from aim_lang.records.extensions import Artifact
import numpy as np
from aim_lang.planning.planner import encode_jobs

model = Artifact.open("examples/pipeline/ticket.onnx")
data = b"003124" + bytes([9]) + encode_jobs([3,3,2,2,2], 8)
ports = model.run(np.frombuffer(data, np.uint8))
output, length, status, path, report, image, failed = ports
if int(status) == 0:
    print(bytes(output[:int(length)]).decode("utf8"))
else:
    print("Odmowa", int(status), "w kroku", int(failed))
```

### Porty i obsługa błędów

`aim.kind=pipeline`, `aim.format=7`. Metadane `aim.pipeline` opisują źródła pól, warunki i nazwy kroków. SafeTensors zawiera tablice kroków z prefiksami `s1.`, `s2.` i kolejnymi. ONNX ma standardowe operacje zestawu 17. Wejście `input` ma typ `uint8[W]`. Poniżej podano stałą kolejność zwracanych portów.

ONNX Runtime 1.32 przy domyślnej optymalizacji zamienia całkowite `(1 / x) * y` na `y / x`. Dla x=2 i y=6 daje to 3 zamiast 0. Od wersji 7.0.1 rastry i potoki mają w grafie ONNX zabezpieczenie przed tą zamianą, a AIM wyłącza ją także przy odczycie starszych plików. Jeśli Twój raster lub potok zawiera takie wyrażenie i uruchamiasz plik ONNX bez AIM, zbuduj go ponownie.

| Port | Typ | Odczyt |
|---|---|---|
| output | uint8[N] | Bajty odpowiedzi, w karcie UTF-8. |
| length | int64 | Liczba użytych bajtów. |
| status | int64 | Zero oznacza sukces. Zachowujemy pierwszy błąd kroku, kod 5 dla brakujących lub za szerokich danych połączenia i 6 dla niespełnionego warunku. |
| path | int64 | 1 dla wyboru sieci, 2 dla szablonu, 0 bez generowania. |
| report | int64[M] | Werdykt i dane wybranego kroku lub jedno zero. Przy odmowie wyświetlaj najwyżej powód z werdyktu. Sprawdź najpierw, czy krok wyliczył raport. |
| image | uint8[H,W] | Indeksy palety. Bez obrazu tablica zer 1 × 1. |
| failed | int64 | Krok pierwszego błędu liczony od 1. Zero przy sukcesie. |

Kody kroku odczytaj w jego instrukcji. Graf może obliczać późniejsze węzły również przy odmowie. Zeruje wtedy wyjście, długość, obraz i ścieżkę. Raport zachowuje decyzję, jeśli powstała przed odmową. Raport z kroku następującego po błędzie jest wyzerowany. Rozpoznawaj odrzucony wynik po `status`. Przy odczycie z konsoli `--json` zwraca też pola `failed`, `report`, `path`, `image`, `bytes` i `text`. Kod zakończenia procesu dla odmowy wynosi 1.

Dane wykresu przechodzą przez dwie skale, 0…255 i 0…160 pikseli. Obie zaokrąglamy w górę, aby nawet minutowa praca miała widoczny pasek. Odczytuj dokładne czasy z raportu.

## 6.8–7.0 • Sprawdź, co otrzymałeś

[Ślad, audyt i własny model lokalny](generowanie-lab.md) pomagają wyjaśnić decyzję. [Porównanie wiadomości](generowanie-pomiar.md) opisuje 10 000 przypadków i 100 par ocenionych przez AI. Nie wykazaliśmy przewagi nad szablonem w badaniu z ludźmi. Generator pozostaje eksperymentalny. [Pomiary obrazu z RGB](polnoc-7.md) rozdzielają obliczenia od pracy okna. [Testy zgodności i przenoszenie](../conformance/7.0.md) obejmują starsze wersje.
