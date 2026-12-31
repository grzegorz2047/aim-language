# TinyASR pl-cs-sk od środka i co z niego przyjmie AIM

Stan na 31 grudnia 2026 r. AIM: commit `4662387`. To rozpoznanie. Na AIM przepisano później tylko dwa fragmenty: [cechy dźwięku](cechy/README.md) i [pierwszą warstwę kodera](warstwa/README.md). Nie zmieniono niczego w `aim_lang/` ani `tests/`.

## W skrócie

TinyASR to w pliku ONNX około 62 miliony liczb i 3068 działań, głównie zwykła arytmetyka i przestawianie tabel. Dźwięk zamienia się najpierw w obrazek głośności poszczególnych tonów, potem 15 warstw opisuje każde 40 ms w szerszym kontekście, a na końcu mała pętla wypisuje kawałki słów jeden po drugim. Tylko część częstych słów ma własny kawałek, resztę model składa.

**Całego pliku AIM dziś nie przyjmie.** Powody to dwa wejścia, zmienna długość nagrania, dodatkowe domeny w nagłówku, rozmiar 237 MiB i pętla w środku grafu.

**Same obliczenia w większości do AIM pasują.** Po ustaleniu długości nagrania i języka w koderze zostaje 2388 działań: 2145 ma odpowiednik w zwykłym AIM, 65 splotów może zostać jako fragmenty `graph`, a 178 trzeba zapisać inaczej. Wszystkie 116 rodzajów użycia sprawdziliśmy na osobnych małych sieciach z losowymi wagami. Nowe zapisy dały te same bity.

Dwa osobne kroki pętli, dekoder z pamięcią LSTM i łącznik, AIM też przyjął na sztucznych wagach z tymi samymi bitami. Pętlę mógłby więc prowadzić zwykły program. Nikt jeszcze nie złożył całego kodera ani całej pętli, dlatego zgodność całości pozostaje hipotezą **[H]**.

Oznaczenia w raporcie: **[O]** odczytane z pliku lub kodu, **[W]** wyliczone skryptem, **[A]** deklaracja autorów, **[H]** hipoteza. Liczby **[W]** są w [`dane.json`](dane.json). Fakty o kodzie Rust pochodzą z podanych plików źródłowych.

<details><summary>Słowniczek</summary>

| Pojęcie | Znaczenie |
|---|---|
| Waga | liczba ustalona podczas uczenia |
| Splot (`Conv`) | ta sama mała tabela wag przesuwana po dźwięku lub obrazie |
| Uwaga i jej głowice | obliczenie, z których ramek skorzystać. Głowica to jedno z kilku takich obliczeń. Porównuje „pytanie” z „kluczami” ramek i zbiera ich „wartości” |
| Koder, dekoder, łącznik | opis dźwięku, pamięć napisanego tekstu, wybór następnego kawałka |
| LSTM | pamięć o stałym rozmiarze, odświeżana po każdym kawałku tekstu |
| TDT | odmiana rozpoznawania, w której model podaje też, ile ramek przeskoczyć |
| `Gemm` | mnożenie przez macierz z dodaniem przesunięcia |
| `softmax` | zamiana liczb na udziały, które sumują się do 1 |
| Waga obejścia | proporcja mieszania wejścia warstwy z jej wynikiem |
| Opset, domena | wersja i zbiór działań ONNX |
| Fragment `graph` | działanie zostawione w AIM jako kawałek ONNX, bez czytelnego zapisu |

</details>

## Droga dźwięku

```text
nagranie, 16 000 próbek na sekundę
   │   okna po 25 ms, nowe co 10 ms
   ▼
80 liczb na okno: głośność 80 pasm tonów            100 okien/s   (gotowe wzory)
   │   4 sploty, wektor języka
   ▼
192 liczby na ramkę                                  50 ramek/s
   │   15 warstw w 6 stosach, środkowe patrzą na dźwięk rzadziej:
   │   50 → 25 → 12,5 → 6,25 → 12,5 → 25 ramek/s
   ▼
512 liczb na ramkę                                   25 ramek/s   (jedna to 40 ms)
   │
   │        ┌──────────── pętla ─────────────────────────────┐
   └──────► │ łącznik: ramka + pamięć dekodera               │
            │   ├─► który kawałek słowa albo „nic”           │──► numery
            │   └─► o ile ramek (0–4) przejść dalej          │
            │ dekoder: po każdym kawałku odświeża pamięć     │
            └────────────────────────────────────────────────┘

numery ──► zwykły program poza plikiem ONNX: usuwa „nic”,
           zamienia numery na kawałki i skleja je ──► tekst
```

Dla 10 s nagrania: 1000 okien, 496 ramek przy 50 Hz i 248 ramek na wyjściu kodera **[W]**. Plik ONNX zwraca jeden numer na każdy krok pętli, także dla „nic”.

## 1. Budowa

### Cechy dźwięku **[O]**

To Kaldi fbank, czyli klasyczna obróbka bez uczenia: okno 400 próbek (25 ms), krok 160 (10 ms), odjęcie średniej, wzmocnienie wysokich tonów 0,97, okno Poveya, widmo z FFT 512, 80 pasm melowych od 20 do 7600 Hz i logarytm z dolną granicą 1,19·10⁻⁷. Brzegi nagrania są odbijane lustrzanie. W ONNX widmo liczy jeden splot z 512 filtrami, a nie osobna transformata.

### Koder Zipformer2 **[O]**

Na wejściu są trzy sploty 3×3 (1→8→32→128 kanałów), blok ConvNeXt ze splotem 7×7, rzut na 192 liczby i dodany wektor języka. Dalej idzie sześć stosów:

| Stos | Warstwy | Liczb na ramkę | Głowice uwagi | Warstwa pośrednia | Splot | Ramki na sekundę |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2 | 192 | 4 | 512 | 31 | 50 |
| 1 | 2 | 256 | 4 | 768 | 31 | 25 |
| 2 | 3 | 384 | 4 | 1024 | 15 | 12,5 |
| 3 | 3 | 512 | 8 | 1536 | 15 | 6,25 |
| 4 | 3 | 384 | 4 | 1024 | 15 | 12,5 |
| 5 | 2 | 256 | 4 | 768 | 31 | 25 |

„Warstwa pośrednia” to szerokość środkowego z trzech bloków mnożenia macierzy. Pierwszy ma 3/4, a trzeci 5/4 tej wartości.

Jedna warstwa liczy raz, które ramki są dla siebie ważne (uwaga), i używa tego trzy razy: dwa razy ze wszystkich głowic, raz tylko z pierwszej. Ma też dwa moduły po dwa sploty po czasie: 31 i 16 albo 15 i 8 ramek. To 60 splotów w całym koderze. Głowica uwagi ma wymiar 32 dla pytań i kluczy, 12 dla wartości i 4 dla położenia. Wynik 512 liczb składa się z części stosów 5, 4 i 3, po czym liczba ramek maleje o połowę.

### Dekoder i łącznik **[O]**

To przetwornik **TDT**: łącznik wybiera kawałek słowa oraz liczbę ramek do przeskoczenia. Pamięć jest mieszana. Splot widzi dwa ostatnie kawałki, a **LSTM** (512 liczb `h` i 512 liczb `c`) całą dotychczasową historię. `config.json` nie wspomina o LSTM, a nagłówek `src/model.rs` mówi o dekoderze bezstanowym. Komentarz w wierszu 1215 tego samego pliku opisuje już LSTM, a wagi i kod potwierdzają, że jest używany.

- „Nic” (blank) nie zmienia pamięci i przesuwa dźwięk o co najmniej jedną ramkę.
- Kawałek słowa odświeża `h`, `c` i poprzedni kawałek.
- Po pięciu kawałkach z rzędu bez przesunięcia pętla sama przechodzi o jedną ramkę. Wybór z 4 wariantami w kodzie Rust dopuszcza sześć.
- Na początku `h` i `c` są zerami, a poprzednim kawałkiem jest „nic”.

### Jak model zapisuje słowa

Model nie ma osobnego kodu dla każdego wyrazu. Składa je z **kawałków**: częste krótkie słowa bywają jednym kawałkiem, a pozostałe powstają z kilku. Znak `▁` oznacza początek słowa. Nowe nazwisko też da się zapisać, w najgorszym razie litera po literze, o ile wszystkie jego litery są dozwolone dla języka. Przy polskim nie ma na przykład `ř`, `š` ani `é`, a `ü` nie ma w słowniku wcale.

Słownik ma 1568 używanych wierszy, wspólnych dla polskiego, czeskiego i słowackiego. Format TZF rezerwuje 4640, ale 3072 to puste miejsca `<unused>`. Przy wybranym języku odpadają kawałki z literami, które mają tylko pozostałe języki. Zostaje 1172 dla polskiego, 1448 dla czeskiego i 1436 dla słowackiego **[W]**.

| Z 1172 wpisów dozwolonych dla polskiego **[W]** | Ile |
|---|---:|
| Zaczyna słowo (`▁` i tekst), w tym 4 ze znakiem, np. `▁€` | 554 |
| Dalszy ciąg słowa, co najmniej 2 znaki | 479 |
| Pojedyncza litera | 70 |
| Cyfra | 10 |
| Znak przestankowy lub inny. Różnych jest 26, bo 6 ma dwa wpisy | 32 |
| Zlepki znaków: `..`, `...`, `%.` | 3 |
| Sam początek słowa `▁` | 1 |
| Wpisy techniczne, np. „nic”, rezerwa i duplikaty | 23 |

Typowy kawałek ma 3 litery, nie licząc `▁` (mediana 1029 kawałków złożonych z samych liter, bez 70 pojedynczych). Najdłuższe mają 10 i nie są polskie: `▁samozrejme`, `▁Slovenskej`.

Przykłady:

- początki słów: `▁po` `▁za` `▁prze` `▁przy` `▁roz` `▁któ` `▁wszyst` `▁moż`
- ciągi dalsze: `cz` `rze` `ność` `ści` `anie` `liśmy` `szcze` `czywiście`
- całe słowa: `▁się` `▁jest` `▁nie` `▁tylko` `▁będzie` `▁który` `▁właśnie` `▁gdzie`
- z sąsiednich języków: `▁naozaj` `▁republiky` `▁vlastne`

Z kawałków da się złożyć na przykład `▁o` + `czywiście`, `▁dzie` + `ń` albo `▁roz` + `po` + `zna` + `wa` + `nie`. To możliwe podziały, a nie wynik działania modelu.

**Ocena:** co najmniej 100 kawałków to całe polskie słowa. Zasada: kawałek zaczyna słowo, ma co najmniej trzy litery i bez dopisywania jest zwykłym polskim słowem, także odmienionym. Formy z małą i wielką literą liczone są osobno. Listę wybrano ręcznie, z pominięciem słów rzadkich i wątpliwych, i nie jest pełna. Znajduje się w `odczyt.py`. Wiele z tych słów, jak `▁tak` czy `▁minister`, należy też do czeskiego lub słowackiego, więc nie wiadomo, z którego języka trafiły do słownika.

### Skąd model wie, co napisać

Łącznik dostaje osobno dwie rzeczy: ramkę dźwięku z kodera i pamięć dotychczasowego tekstu z dekodera, każdą jako 512 liczb. **Przed `tanh` są one po prostu dodawane**, tak w ONNX, jak i w kodzie Rust (`src/model.rs:1987`) **[O]**. Trzecim składnikiem jest stały wektor języka: w ONNX dodano go do ramki dźwięku, a Rust dolicza go po stronie tekstu. Zapisując te składniki, da się później dokładnie rozłożyć sumę przed `tanh`. W Rust trzeba w tym celu osobno policzyć część języka.

To nie są jednak trzy niezależne przyczyny. Drugi wektor języka wchodzi już na początku kodera, więc wybrany język zmienia też ramkę dźwięku. Pamięć tekstu zależy od kawałków wybranych wcześniej na podstawie dźwięku. Koder widzi szerszy kontekst nagrania, więc jego ramka może zawierać wiedzę o typowych słowach, a budowa nie mówi, jak dużo **[H]**. Za `tanh` prosty podział też się kończy, bo wpływ jednego składnika zależy od pozostałych.

### Parametry **[W]**

| Część | Parametry | Bajty float32 | Bajty tensorów w `.tzf` |
|---|---:|---:|---:|
| Sploty wejściowe | 611 953 | 2 447 812 | 619 532 |
| Stos 0 | 2 118 978 | 8 475 912 | 1 218 200 |
| Stos 1 | 3 906 660 | 15 626 640 | 2 187 408 |
| Stos 2 | 11 754 487 | 47 017 948 | 6 538 732 |
| Stos 3 | 22 877 227 | 91 508 908 | 12 553 900 |
| Stos 4 | 11 754 487 | 47 017 948 | 6 538 732 |
| Stos 5 | 3 906 660 | 15 626 640 | 2 187 408 |
| Zmniejszenie na wyjściu | 2 | 8 | 8 |
| Dekoder | 3 170 305 | 12 681 220 | 4 794 500 |
| Łącznik | 1 332 261 | 5 329 044 | 2 947 880 |
| Wektory języka | 11 264 | 45 056 | 5 984 |
| Tylko do treningu | 1 608 768 | 6 435 072 | brak |
| **Razem** | **63 053 052** | **252 212 208** | **39 592 284** |

W `.tzf` dekoder i łącznik obejmują też puste wiersze słownika. Cały plik ma 39 697 123 bajty, a spakowany 31 813 763.

**Druga droga liczenia** daje w ONNX 61 946 580 liczb. Różnica rozlicza się co do jednej:

| Krok | Liczby |
|---|---:|
| SafeTensors | 63 053 052 |
| Nieużywane w ONNX: głowice treningowe (1 608 768) i 15 zbędnych wag obejścia (5 248) | −1 614 016 |
| Zastąpione wartością `exp` lub `softmax` | −38 |
| Dwa przesunięcia LSTM zsumowane w jedno | −2 048 |
| Bramka wliczona w macierz | −1 |
| Kolumny zer dopisane do splotów | +20 992 |
| Druga kopia macierzy łącznika, użyta dla wektora języka | +262 144 |
| Wektor „nic” jako początkowy poprzedni kawałek | +512 |
| **Liczby ONNX pochodzące z wag SafeTensors** | **61 720 597** |
| Wartości policzone w miejsce tych 38 | +38 |
| Stałe ze wzorów (filtry dźwięku 225 280) i zerowy stan początkowy | +225 945 |
| **ONNX** | **61 946 580** |

### Na żywo i z całego nagrania **[O]**

Kod w Rust ma dwie drogi, plik ONNX tylko jedną.

| | Na żywo, szybki strumień (Rust) | Gotowe nagranie (Rust) | ONNX |
|---|---|---|---|
| Porcja | 640 ms. Uwaga każdej warstwy sięga 2,56 s wstecz | do 3 s ciszy albo 20 s od pierwszej mowy | całe nagranie naraz |
| Pamięć | dane każdej warstwy, splotów i dekodera | dekoder, w obrębie jednej porcji | dekoder, wewnątrz pętli |
| Wybór kawałka | zawsze najlepszy | domyślnie 4 równoległe warianty | zawsze najlepszy |
| Wykrywanie mowy | Silero VAD | Silero VAD | brak |

Na żywo działają obie drogi naraz. Strumień daje najświeższe słowa, a program przy krótkiej pauzie albo mniej więcej co 0,32 s nowego dźwięku przelicza niedokończony jeszcze fragment drogą pełną, domyślnie z 4 wariantami, i poprawia tekst. Na wolnym urządzeniu robi to rzadziej albo wyłącza strumień. Komentarz w `session.rs` podaje porcję 320 ms, ale wartości z tego pakietu dają 640 ms.

## 2. Pliki ONNX

| | float32 | 4-bitowy |
|---|---|---|
| Plik | `model.onnx` | `model_q4.onnx` |
| Bajty | 248 180 629 | 56 976 295 |
| Działania razem / graf główny | 3068 / 3005 | 3326 / 3262 |
| Niestandardowe | brak | 274 × `com.microsoft.MatMulNBits` |
| Liczby float32 | 61 946 580 | 7 034 004 |

Wspólne dla obu **[O]**:

- wejścia `input_values` f32 `[1, samples]` i `language` i64 `[1]`, wyjście `sequences` i64 `[steps]`. Zmienne są `samples` i `steps`. `steps` to liczba kroków pętli razem z „nic”, a nie kawałków tekstu
- opset 18, IR 8, brak własnych funkcji. Nagłówek wymienia też siedem innych domen, choć plik float32 z żadnej nie korzysta
- jedna pętla `Loop`, w niej sześć warunków `If` i dwanaście ich gałęzi
- LSTM jest rozpisany na zwykłe mnożenia, dodawania, `Sigmoid` i `Tanh`. Działania `LSTM` w pliku nie ma

<details><summary>Lista działań w pliku float32</summary>

Add 469, Sub 333, Mul 307, Gemm 262, Transpose 184, Gather 167, Reshape 144, Slice 102, MatMul 94, Log 86, Unsqueeze 85, Abs 85, Relu 80, Neg 79, Exp 79, Conv 66, Pad 48, Split 46, Shape 43, Div 42, Sigmoid 33, Concat 31, Range 23, Flatten 22, Clip 19, Tanh 18, ReduceMean 16, Sqrt 16, Softmax 15, Cast 12, po 6: Sign, Atan, Sin, Cos, ConstantOfShape, ReduceSum, If, Identity, dalej Equal 5, ArgMax 3, Less 2, po 1: Loop, Squeeze, GreaterOrEqual, Not.

Plik 4-bitowy różni się czterema pozycjami: Add 727, MatMul 78, Gemm 4, MatMulNBits 274.

</details>

## 3. Zgodność z AIM

### Cały plik

| Przeszkoda | Zwykły `net` | `multi` |
|---|---|---|
| Dwa wejścia | odmowa, `convert.py:110-111` | działa |
| Zmienna długość | odmowa, `build.py:46-47` | działa |
| Osiem domen w nagłówku | odmowa, `build.py:307-312` | odmowa, poza standardową dopuszcza jedną: `com.microsoft` albo `aim.iq`, `multi.py:54-59` |
| Rozmiar float32, 237 MiB | wymaga `--max-weights`, `limits.py:20-21` | odmowa powyżej 64 MiB, chyba że wagi są w osobnym pliku, `convert.py:24` |
| Ponad 2048 działań | wymaga `--max-steps` | mieści się w limicie 65 536, `multi.py:27` |
| `Loop` i `If` | odmowa, `build.py:75-82` | odmowa, `multi.py:107-136` |
| Opisy przy 258 działaniach `Gemm` | działa | odmowa, `multi.py:979-981`. Dotyczy tylko pliku float32 |
| `MatMulNBits` | odmowa, inna domena | działa |

Każdy wiersz potwierdza osobna sztuczna sieć, w obu trybach.

### Koder po ustaleniu długości i języka

Z 2992 działań 604 zależą tylko od długości albo języka. Można je policzyć raz i zapisać jako stałe. Znikają wtedy `Shape`, `Range`, `ConstantOfShape`, `Sign`, `Atan`, `Sin`, `Cos` i `Cast`. Liczba pozostałych działań jest taka sama dla 0,64, 5, 10 i 20 s **[W]**.

| Część | Działanie | Ile | Status |
|---|---|---:|---|
| Cechy dźwięku (16) | Mul 2, Add, MatMul, Log, Concat, Gather, Transpose, Unsqueeze | 9 | działa jako zwykły AIM |
| | Conv 1D, 512 filtrów po 400, krok 160 | 1 | tylko fragment `graph` |
| | Slice 4, Split 1 | 5 | przepisać na `Gather`, bity zachowane |
| | Clip z pustym miejscem po górnej granicy | 1 | opuścić puste miejsce, bity zachowane |
| Sploty wejściowe i język (61) | Sub, Add, Mul, Abs, Neg, Exp, Log, Relu, Transpose, Unsqueeze, MatMul, Gather, Flatten, Gemm | 57 | działa jako zwykły AIM |
| | Conv 3×3 (3 razy) i 7×7 po kanałach | 4 | tylko fragment `graph` |
| 15 warstw i wyjście (2311) | Add 352, Sub 276, Gemm 256, Mul 238, Transpose 165, Reshape 126, Abs, Neg, Exp, Log, Relu i MatMul po 75, Gather 56, Sigmoid i Unsqueeze po 30, ReduceMean, Sqrt i Div po 16, Tanh, Flatten i Softmax po 15, ReduceSum 6, Concat 1 | 2079 | działa jako zwykły AIM |
| | Conv 1D po kanałach, okna 8, 15, 16 i 31 | 60 | tylko fragment `graph` |
| | Slice 79, Split 45 | 124 | przepisać na `Gather`, bity zachowane |
| | Pad 48 | 48 | przepisać na `Concat` z zerami, bity zachowane |

Razem: **2145 działa, 65 jako `graph`, 178 do przepisania**. Po przepisaniu działań jest 2449 **[W]**.

Próby objęły 116 rodzajów użycia z kodera dla 0,64 s, po 3 losowe wejścia w dwóch trybach ONNX Runtime.

„Działa” znaczy tutaj: `aim convert` i `aim build` przyjęły sztuczną sieć z tym działaniem, z tymi samymi atrybutami, typami i liczbą wymiarów co w modelu, a wynik zgadzał się co do bitu. Dla działań bez przepisywania sprawdzono po jednym zestawie rozmiarów. Dla dłuższych nagrań sprawdzono liczbę działań, nie bity. AIM nie dostał całego kodera.

- **Limity.** Potrzebne są `--max-steps` powyżej 2048 i `--max-weights`. Po przepisaniu 178 działań rachunek daje 219 MiB dla 0,64 s, 225 dla 5 s, 352 dla 10 s i 748 dla 20 s **[W]**.
- **Przygotowanie wejścia.** Ustalenie długości, policzenie stałych, zmiana 178 działań, usunięcie zbędnych domen i co najmniej 113 z 871 nieużywanych już wag muszą nastąpić przed `aim convert`. Nieużywaną wagę AIM odrzuca (`build.py:563-565`). AIM tego nie robi, a `aim verify` porówna wynik dopiero z tak przygotowanym plikiem. Zgodność przygotowanego pliku z oryginałem trzeba sprawdzić osobno.
- **`--strict`** odrzuca 65 splotów (`convert.py:240-242`).

### Dekoder, łącznik i pętla

Dwanaście działań przed pętlą zależy tylko od języka i długości, więc można je zamienić na stałe. W pętli są 63 działania i sama `Loop`:

| Działanie | Ile | Status |
|---|---:|---|
| Gemm, Gather, Add po 5, Identity 6, Tanh, Sigmoid, Mul, Reshape, ArgMax po 3, Unsqueeze i Concat po 2, Relu, Squeeze | 42 | działa jako zwykły AIM |
| Conv dwóch ostatnich kawałków | 1 | tylko fragment `graph` |
| Slice | 6 | przepisać na `Gather`, bity zachowane |
| Loop, If 6, Equal 5, Less, GreaterOrEqual, Not | 15 | nieobsługiwane, tę logikę może przejąć zwykły program |

Sztuczny krok dekodera w wymiarach modelu, z tabelą 1568 kawałków i stanem `[numer kawałka, poprzedni wektor, h, c]` w jednym wektorze wejściowym, przeszedł `aim convert` i dał te same bity w 20 próbach. Tak samo krok łącznika z 1172 polskimi kawałkami i trzema numerami na wyjściu **[W]**.

### Plik 4-bitowy

`MatMulNBits` ma ustawienie `accuracy_level=4`, które pozwala zaokrąglać także dane wejściowe, a nie tylko wagi. Zwykłe mnożenie przez odtworzone wagi dało inne wyniki we wszystkich próbach, dla czterech rozmiarów macierzy. Przy `accuracy_level=1` bity zgadzały się dla macierzy o 192 i 256 kolumnach, a dla 384 i 512 różniły się ostatnie cyfry **[W]**. Dla `net` lepszym punktem wyjścia jest więc plik float32. `multi` zapisuje `MatMulNBits` bez zmian.

### Co zmienia `multi`

Pozwala na wiele wejść i wyjść, zmienną długość i wszystkie zwykłe działania modelu, także `Slice`, `Split`, `Pad` i `MatMulNBits`. Nadal odrzuca pętlę i warunki. `multi` mogłoby przyjąć koder bez przepisywania działań po czterech zmianach: wycięciu pętli, usunięciu zbędnych domen, usunięciu opisów przy 257 `Gemm` i przeniesieniu wag do osobnego pliku **[H]**. Cena: `multi` sprawdza strukturę, nie wynik liczbowy (`multi.py:944-989`), i buduje tylko ONNX (`cli.py:407-409`).

## 4. Czego brakuje

### Droga prostsza: zwykły program prowadzi pętlę, AIM liczy kroki

Kolejność według przydatności dla tego modelu:

| | Brak | Do czego potrzebny | Rozmiar zmiany | Poza mową |
|---:|---|---|---|---|
| 1 | Ustalanie wymiarów i liczenie stałych przed konwersją | znika 616 działań, zostaje stały kształt | średni, może być osobnym narzędziem | większość eksportów z PyTorch |
| 2 | `Slice`, `Split`, `Pad` | 183 użycia w koderze i pętli | mały dla każdego. `Split` ma kilka wyjść, a krok `net` jedno | obraz, tekst, dźwięk |
| 3 | Pusty argument opcjonalny (`Clip`, `Pad`) | 49 użyć w koderze | mały | częste w ONNX |
| 4 | Kilka wejść i wyjść w `net` | dźwięk i język, stan dekodera. Dziś trzeba sklejać w jeden wektor | duży: składnia, budowanie, próby i kontrola | każda sieć z pamięcią |
| 5 | `Conv` jako zwykłe działanie | 66 splotów czytelnych i dozwolonych w `--strict` | średni | przede wszystkim obraz |
| 6 | Wagi 4-bitowe w `net` | plik 57 MB zamiast 248 MB | duży, bo bity zależą od sposobu zaokrąglania | modele językowe |

Rozmiar zmiany i przydatność to ocena **[H]**. Mały: jedno działanie w istniejącym mechanizmie. Średni: nowy mechanizm bez zmiany zasad języka. Duży: zmiana składni, budowania i sprawdzania.

Zbędne domeny w nagłówku trzeba usunąć przed konwersją, a limity rozmiaru i liczby działań podnieść przełącznikami. To przeszkody, ale nie braki języka.

Punkty 2–5 da się dziś obejść bez zmiany AIM. Punkt 1 trzeba wykonać w jakiejś postaci.

Drobna uwaga ogólna: automatyczne próby AIM używają liczb do 255. Sieć wybierająca wiersz z tabeli krótszej niż 256 zostanie odrzucona, jeśli nie poda się własnych `--cases`. Dekodera TinyASR to nie dotyczy, bo jego tabela ma 1568 wierszy **[W]**.

**LSTM jako wejście i wyjście: tak, dla pojedynczego kroku.** Program przechowuje 1024 liczby `h` i `c` oraz 512 liczb poprzedniego kawałka, podaje je do kroku i odbiera nowe. Osobne działanie `LSTM` w AIM nie jest do tego potrzebne.

### Droga trudniejsza: pętla wewnątrz grafu

| | Brak | Po co | Rozmiar | Poza mową |
|---:|---|---|---|---|
| 7 | Porównania i warunek `if` | sześć decyzji w pętli | średni. Prototyp jest na gałęzi [`claude/net-warunek`](https://github.com/grzegorz2047/aim-language/tree/claude/net-warunek) (`7f1455d`), bez pętli, `if` w `if` i `if` w funkcji. Tu go nie oceniano | wybór wariantu obliczeń |
| 8 | Pętla ze stanem i wyjściem nieznanej długości | jeden plik od dźwięku do numerów kawałków | duży. Zmienia zasadę stałych wymiarów i liczby działań | pisanie tekstu, sterowanie |
| 9 | Zmienna długość wejścia | jedna sieć dla każdego nagrania | duży | tekst, szeregi czasowe |

Bez punktu 9 trzeba budować sieć dla konkretnej długości. Dopisana cisza zmienia liczby w koderze, bo model nie ma w ONNX maski, która kazałaby ją pominąć **[O]**. Czy zmienia tekst, nie sprawdzono. Program autorów sam dopisuje 0,8 s ciszy na końcu.

Praca na żywo wymagałaby osobnego przeniesienia z kodu Rust. Plik ONNX nie zawiera pamięci warstw kodera.

## 5. Co jest czytelne bez uczenia

| Część | Skąd się bierze |
|---|---|
| Cechy dźwięku | same wzory. Filtry odtworzone ze wzoru różnią się od pliku najwyżej o 6·10⁻⁸, pasma melowe o 3·10⁻⁸ **[W]** |
| Kodowanie położenia w uwadze | wzór |
| Funkcja aktywacji Swoosh | wzór `log(1 + exp(x−a)) − 0,08x − c`. Powtarza się 79 razy po 11 działań, czyli 869 kroków to jedna krótka funkcja |
| Reguły pętli i języka | zwykły kod: „nic”, skok, limit pięciu kawałków, dozwolone litery |
| Macierze, sploty, wektory kawałków i języka, wagi obejść | wyuczone. Bez doświadczeń nie wiadomo, co znaczą pojedyncze liczby |

Cały początek można więc przeczytać i zmienić jak zwykły program. Zapisany ze wzoru nie będzie jednak zgodny co do bitu, bo ostatnie cyfry stałych się różnią.

### Zapis INT4 w `.tzf` **[W]**

| Zapis | Co obejmuje | Tensory | Liczby | Bajty |
|---|---|---:|---:|---:|
| INT4 | macierze i sploty kodera, wektory języka | 362 | 56 160 000 | 30 551 312 |
| INT8 | sploty wejściowe, dekoder, łącznik | 16 | 8 252 360 | 8 318 076 |
| float32 | przesunięcia, normalizacje, wagi obejść | 417 | 180 724 | 722 896 |

- W INT4 każde 64 kolejne wagi wiersza mają wspólną skalę f16. Waga to `kod × skala`, a kod jest liczbą od −7 do 7. Dwa kody zajmują jeden bajt.
- Osobnego zera nie ma: kod 0 zawsze oznacza zero. INT8 ma jedną skalę f32 na wiersz i kody od −127 do 127. 3 145 728 liczb INT8 to puste wiersze słownika.
- Typowy błąd tensora INT4 to 11,6% jego wielkości, a INT8 1,0%. To opis wag, nie jakości rozpoznawania.
- Plik ONNX 4-bitowy powstał inaczej: ma grupy po 32 wagi ze skalą float32, a kod 8 z zakresu 0–15 oznacza zero. W float32 zostają macierz LSTM (2 097 152 liczby), słownik na wejściu i wyjściu (1 605 632), sploty, strona tekstu i skoki w łączniku oraz drobne wagi.

## 6. Najmniejszy następny krok

**Zapisać w AIM samo wyznaczanie cech dźwięku** dla dokładnie 1 s nagrania: 16 000 próbek na wejściu, tabela 100×80 na wyjściu. To 16 działań, w tym jeden splot jako `graph`, pięć zmian na `Gather` i jeden `Clip` bez pustego miejsca. Stałe zajmują (512×400 + 256×80) × 4 = 901 120 bajtów. Podobny początek ma wiele modeli mowy **[H]**, a kod można przeczytać bez wiedzy o sieciach.

Ustalone z góry kryterium sukcesu:

1. **Trzy ogniwa.** A: fragment od próbek do pierwszego `Log`, wycięty z `model.onnx` bez zmian. B: ten sam fragment po ustaleniu długości i przepisaniu sześciu działań. C: ONNX zbudowany z programu AIM. A z B i B z C porównuje się osobno, bo `aim verify` widzi tylko B i C.
2. **Budowanie.** `aim convert` i `aim build` przechodzą przy domyślnych limitach, z dokładnie jednym fragmentem `graph`. Stałe są skopiowane z pliku, nie policzone ze wzorów.
3. **32 sygnały ustalone teraz**, a ich SHA-256 zapisane przed porównaniem:
   - 1 cisza i 2 impulsy o wartości 1, w próbkach 0 i 15 999
   - 2 stałe wartości: 0,5 i −1
   - 9 tonów o głośności 0,5: 50, 200, 440, 1000, 2000, 3000, 4000, 6000 i 7500 Hz
   - 2 fale prostokątne ±1: 440 i 3000 Hz
   - 2 bardzo ciche szumy, odchylenie 10⁻⁶, ziarna 1–2, żeby zadziałała dolna granica logarytmu
   - 14 szumów, ziarna 3–16: siedem o odchyleniu 0,01 i siedem o odchyleniu 0,3, obciętych do ±1
4. **Te same surowe bity**, łącznie ze znakiem zera, bez NaN i nieskończoności. Sprawdzenie obejmuje ONNX Runtime bez optymalizacji i ze wszystkimi, na jednym wątku i na kilku, zawsze przy tych samych ustawieniach dla A, B i C.
5. **Błędy celowe, które próba ma wykryć:** jedna waga filtra zmieniona o najmniejszy krok, okno przesunięte o próbkę, dwa zamienione pasma, inna dolna granica logarytmu. Niewykryty błąd trzeba opisać.
6. **Jeden różny bit oznacza niepowodzenie.** Wynikiem jest wtedy wskazanie pierwszego różnego działania, bez zmiany kryteriów i sygnałów.

**Ten krok został później wykonany i się udał.** Wynik i program są w [`cechy/`](cechy/README.md). Tak samo przepisano potem [pierwszą warstwę kodera](warstwa/README.md), której układ powtarza się 15 razy.

## 7. Źródła i sprzeczności

| Źródło | Commit |
|---|---|
| Hugging Face `TelegramMessenger/TinyASR` | `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239` |
| Hugging Face `onnx-community/TinyASR-ONNX` | `2d4cedace27b6c08d19066be14c9db8bad00ce1e` |
| GitHub `dkaraush/tinyasr` | `388ffb2eb7d3ba39d9c6b39272f2d6a47b1dc454` |

Rozmiary i SHA-256 wszystkich pobranych plików Hugging Face są w `dane.json`, dział `zrodla`. Wag nie ma w repozytorium.

- **Apache czy GPL?** Dziś Apache 2.0: tak mówią pliki `LICENSE` w obu miejscach na Hugging Face i na GitHubie. W historii GitHuba licencja pojawiła się 17 listopada 2026 r. jako GPL-3.0 (`1e71924`), a 29 grudnia zmieniono ją na Apache 2.0 (`ded454f`). Opisy z GPL są więc starsze.
- **Zipformer czy Zapformer?** W zbiorze TinyASR są oba. Pakiet `pl-cs-sk` to Zipformer według `config.json` i manifestu, a układ wag to potwierdza.
- **Dane treningowe:** głównie YODAS v3 **[A]**.

**Pobrano więcej, niż dozwolono.** Klonowanie repozytorium GitHub pobrało także modele innych języków. Usunięto je od razu, bez otwierania. Osobny klon, przeznaczony tylko do czytania historii licencji, dociągnął później w tle około 2 GB takich modeli, prawdopodobnie przez polecenie git użyte w trakcie przeglądu. Też został usunięty, a modeli nie używano.

## 8. Czego nie sprawdzono

- Czy AIM przyjmie cały koder ani czy po złożeniu wszystkich zmian wynik zachowa bity.
- Czy automatyczne próby AIM, z wartościami do 255, nie dadzą nieskończoności w głębi prawdziwego modelu.
- Czasu i pamięci konwersji tak dużej sieci oraz innych procesorów niż ten w chmurze.
- Czy program prowadzący kroki pętli da te same numery co `Loop` w ONNX.
- Jakości rozpoznawania. Nie użyto nagrań ludzi, a pętli dekodera nie uruchomiono.
- Plików `model_q4f16.onnx`, `model_quantized.onnx` i `tokenizer.model`.
- Drogi na żywo uruchomieniem. Opis pochodzi z czytania kodu Rust.

Koder uruchomiono w ONNX Runtime wyłącznie na sztucznym szumie, żeby odczytać kształty przy czterech długościach.

## Jak powtórzyć

Potrzebne są `numpy`, `onnx`, `onnxruntime` i `safetensors`. Użyto wersji 2.5.3, 1.24.0, 1.29.0 i 0.8.0. Foldery `KATALOG_OFICJALNY` i `KATALOG_ONNX` mają układ plików taki jak na Hugging Face. Każdy skrypt dopisuje swój dział do `dane.json`.

```bash
python -I research/tinyasr/odczyt.py KATALOG_OFICJALNY KATALOG_ONNX dane.json
```

```bash
python -I research/tinyasr/zamrozenie.py KATALOG_ONNX/pl-cs-sk/onnx/model.onnx dane.json
```

```bash
python -I research/tinyasr/proby.py . NOWY_KATALOG dane.json KATALOG_ONNX/pl-cs-sk/onnx/model.onnx
```

| Skrypt | Co robi |
|---|---|
| `odczyt.py` | budowa, parametry, lista działań, INT4, słownik, wzory cech dźwięku |
| `zamrozenie.py` | ustala długość i język, liczy pozostałe działania |
| `proby.py` | sztuczne sieci dla AIM i porównania co do bitu, około 1,5 minuty |
