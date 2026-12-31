# Kryteria ustalone przed porównaniem warstwy

Ten plik, program, skrypty i skróty wejść zapisano w commicie, zanim porównano prawdziwą warstwę. Wcześniej skrypty działały na modelu, w którym wagi tej warstwy losowo przestawiono. Z prawdziwego modelu policzono tylko tabele wchodzące do warstwy. Po poznaniu wyniku kryteriów i wejść się nie zmienia.

W programie miejsce na skrót pliku wag zajmują na razie zera. Wpisze go pierwsza konwersja prawdziwego modelu.

## Granice

Pierwsza z dwóch warstw stosu 0, `encoder_encoders_0_layers_0`, w `model.onnx` pakietu `pl-cs-sk`, SHA-256 `e79dac9c…`.

| | Nazwa w grafie | Rozmiar |
|---|---|---|
| Wejście | `/Add_13_output_0` | 46 ramek po 192 liczby |
| Wyjście | `/Add_61_output_0` | 46 ramek po 192 liczby |

Liczbę 46 odczytano z modelu dla 16 000 próbek, czyli 1 s. Język to polski, numer 0. Wektor języka jest dodany do tabeli tuż przed wejściem, więc na warstwę nie wpływa inną drogą.

## Trzy ogniwa

- **A:** warstwa wycięta z `model.onnx` bez zmian, dla dowolnej liczby ramek, razem z liczeniem położeń
- **B:** ta sama warstwa dla 46 ramek. `Slice` i `Split` zapisane przez `Gather`, `Pad` przez `Concat` z zerami, a cztery wielkości zależne tylko od liczby ramek jako stałe. Pominięte są atrybuty o wartościach domyślnych
- **C:** ONNX zbudowany przez `aim build` z programu [`warstwa_kodera.aim`](warstwa_kodera.aim)

## Wejścia, razem 48

Skróty SHA-256 są w [`wejscia.json`](wejscia.json).

- **32 tabele z pełnego modelu**, policzone przed tą warstwą dla 32 sygnałów z [etapu dźwięku](../cechy/KRYTERIA.md)
- **12 losowych** o odchyleniu 0,18, ziarna 101–112. Podobne odchylenie mają razem tabele z modelu
- **4 losowe** o odchyleniu 0,6, ziarna 113–116, jak w najbardziej zmiennej kolumnie tabel z modelu

**Żadne z wejść nie pochodzi z prawdziwej mowy.** Tabele z ciszy, stałych i bardzo cichego szumu są jednakowe, więc różnych wejść jest mniej niż 48.

## Warunki sukcesu

1. A i B, B i C oraz A i C dają te same surowe bity dla wszystkich wejść w czterech ustawieniach: bez optymalizacji ONNX Runtime i ze wszystkimi, na jednym i na czterech wątkach. Porównuje się zawsze te same ustawienia. Różny znak zera też jest różnicą.
2. Wyniki pośrednie A i B są takie same po każdym działaniu, które jest w obu. Wielkości zależne tylko od liczby ramek mają w B te same bity co w A.
3. `aim convert`, `check`, `build` i `verify` przechodzą przy domyślnych limitach. Fragmentami `graph` są tylko cztery sploty.
4. Nie ma NaN ani nieskończoności.
5. Wynik C wstawiony do całego oryginalnego kodera w miejsce tej warstwy daje te same bity na wyjściu kodera, dla 32 sygnałów i w czterech ustawieniach.

Jeden różny bit oznacza brak sukcesu. Raport podaje wtedy pierwsze różne działanie i ustawienie. Zgodność tylko bez optymalizacji to wynik częściowy.

Różnice między ustawieniami podaje się osobno. To cecha ONNX Runtime, a nie AIM.

## Celowe błędy

- jedna waga, `mnozenie2_W[100, 200]`, zmieniona o najmniejszy krok
- głowice uwagi 0 i 1 zamienione tylko w pytaniach
- filtr splotu przesunięty o ramkę
- waga końcowego obejścia `1 − x` zamiast `x`
- tabela położeń przesunięta o jeden
- numery ramek liczone od końca przesunięte o jeden
- stała funkcji wygładzającej zmieniona o najmniejszy krok

Osobno: 100 wag wylosowanych spośród wszystkich wyuczonych liczb warstwy (ziarno 17), każda zmieniona o najmniejszy krok. Dla niewykrytych skrypt zapisuje, po którym działaniu zmiana zanikła. Niewykryta zmiana zostanie opisana i nie unieważnia wyniku.
