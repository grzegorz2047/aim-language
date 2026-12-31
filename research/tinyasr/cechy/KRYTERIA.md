# Kryteria ustalone przed porównaniem

Ten plik, oba skrypty i skróty sygnałów zapisano w commicie, zanim porównano prawdziwy fragment modelu. Skrypty wypróbowano wcześniej tylko na losowych tablicach w miejscu filtrów i pasm. Po poznaniu wyniku kryteriów i sygnałów się nie zmienia.

**Zakres:** od 16 000 próbek (1 s dźwięku) do tabeli 100×80 z pierwszego `Log` w `model.onnx` pakietu `pl-cs-sk`, SHA-256 `e79dac9c…`. To 16 działań. Stałe są skopiowane z pliku.

## Trzy ogniwa

- **A:** fragment wycięty z `model.onnx` bez zmian, ze zmienną długością nagrania
- **B:** ten sam fragment dla 16 000 próbek. Cztery `Slice` i jeden `Split` zapisane przez `Gather`, a `Clip` bez pustego argumentu. Zamiast proponowanego wcześniej `Max` zostaje `Clip`, bo zachowuje bity także dla nieskończoności
- **C:** ONNX zbudowany przez `aim build` z programu z komentarzami

## Warunki sukcesu

1. `aim convert`, `aim check` i `aim build` przechodzą przy domyślnych limitach. W programie jest dokładnie jeden fragment `graph`, splot.
2. A i B, B i C oraz A i C dają te same surowe bity dla wszystkich 32 sygnałów. Różny znak zera też jest różnicą.
3. Żaden wynik nie ma NaN ani nieskończoności.
4. Zgodność zachodzi w czterech ustawieniach ONNX Runtime: bez optymalizacji i ze wszystkimi, na jednym i na czterech wątkach. Porównuje się zawsze te same ustawienia.
5. Wyniki pośrednie A i B są takie same po każdym działaniu, a `aim verify` nie znajduje różnic między B i programem.

Jeden różny bit oznacza niepowodzenie. Raport wskazuje wtedy pierwsze różne działanie.

Różnice między ustawieniami ONNX Runtime podaje się osobno. To cecha ONNX Runtime, a nie AIM.

## 32 sygnały

SHA-256 każdego sygnału jest w [`sygnaly.json`](sygnaly.json), a wzór w `sprawdz.py`.

| Ile | Sygnał |
|---:|---|
| 1 | cisza |
| 2 | impuls o wartości 1 w próbce 0 i 15 999 |
| 2 | stała wartość 0,5 i −1 |
| 9 | tony o głośności 0,5: 50, 200, 440, 1000, 2000, 3000, 4000, 6000, 7500 Hz |
| 2 | fale prostokątne ±1: 440 i 3000 Hz |
| 2 | bardzo cichy szum o odchyleniu 10⁻⁶, ziarna 1–2 |
| 14 | szum obcięty do ±1, odchylenie 0,01 dla ziaren 3–9 i 0,3 dla ziaren 10–16 |

## Celowe błędy

Każdy powinien zmienić wynik w porównaniu z A. Niewykryty błąd zostanie opisany i nie unieważnia wyniku.

- waga filtra 64 dla próbki 200 zmieniona o najmniejszy możliwy krok
- okno przesunięte o jedną próbkę
- zamienione pasma 10 i 11
- dolna granica logarytmu 10⁻⁷ zamiast 1,19·10⁻⁷
- odbicie początku przesunięte o jedną próbkę. `aim verify` nie zobaczyłby takiego błędu, gdyby był już w B

Dodatkowo sprawdza się, ile ze 100 losowych wag filtrów (ziarno 17), zmienionych po jednej o najmniejszy krok, wpływa na wynik.
