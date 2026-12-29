# Dev6 · Ile RAM zajmują wagi podczas generacji?

**Jedna kopia tabeli słownika wystarczyła do odtworzenia logitów SmolLM2 na Intel Arc.** W obu seriach współdzielona pamięć GPU spadła o 113,62 MB. Mediana prędkości przy 32 krokach była niższa o 6,32%, przy 64 krokach o 0,47%. Pojedyncze serie nie rozstrzygają, czy te różnice są powtarzalne. Przy wyłączonych optymalizacjach ORT i fuzji DML składowanie macierzy w 16 bitach z inną kolejnością obliczeń pozwoliło zaoszczędzić 242,72 MB względem oryginału z takimi samymi ustawieniami. Mediana prędkości była wtedy niższa o 44,13%. Oba warianty pozostają eksperymentalne. W [kolejnym doświadczeniu](glowica-smol-25.md) czytamy 16-bitową tabelę bezpośrednio w mnożeniu na GPU.

## Jak usuwamy kopię

[Źródłowy SmolLM2-135M-Instruct](smol-25.md) odczytuje dla tokenu jeden wiersz tablicy o rozmiarze 49 152 × 576. Ostatnie mnożenie potrzebuje tej samej tablicy po transpozycji, aby wyznaczyć logity wszystkich tokenów słownika. W zapisanym po optymalizacji grafie ONNX Runtime wykryliśmy dwa inicjalizatory FP32 o rozmiarze 113 246 208 B każdy. Jeden nosi nazwę `model.embed_tokens.weight`, drugi `model.embed_tokens.weight_transposed`.

[Konwerter badawczy](../tools/qwen4/pack_smol_shared.py) zapisuje macierz od razu w układzie 576 × 49 152 i pozostawia jej jedną kopię. Operacja `Gather` wybiera kolumny. Transponujemy tylko wynik odczytu wybranych tokenów. Ostatni `MatMul` dostaje tę samą tabelę we właściwej orientacji. Wagi są nadal FP32. Porównujemy bitowo wszystkie 211 dużych macierzy z uwzględnieniem odwrócenia transpozycji, także dla wartości ze znakiem zera.

Sam plik rośnie z 540 345 794 do 540 349 183 B. To poprawa organizacji pamięci w trakcie pracy. [Archiwum 186 MB](smol-25.md) jest osobnym eksperymentem ze zmniejszaniem pliku na dysku.

## Pomiar na laptopie

Użyliśmy Intel Arc 130V, sterownika 32.0.101.8860, ONNX Runtime DirectML 1.24.4 i domyślnych optymalizacji grafu. W każdym osobnym procesie wczytaliśmy model ze ścieżki, zmierzyliśmy profil GPU, następnie wykonaliśmy rozgrzewkę i pomiary. Każdy przebieg zaczynał się od ID 19556 (`Hello`) i świeżych, współdzielonych buforów KV na GPU. Wybieramy największy logit. Pojemność KV jest równa liczbie kroków w obrębie serii.

Jedna seria obejmuje cztery procesy w kolejności oryginał, wariant, wariant, oryginał. Sprawdzamy skróty logitów wszystkich przebiegów, łącznie z profilem i rozgrzewką. W obu wersjach na krok profil wskazał 211 operacji MatMul i 30 operacji uwagi na DML. CPU obsłużył kształty i maskę. Czasy generacji obejmują podawanie wejść, przypinanie buforów, wykonanie grafu, kontrolę zakresu i skończoności logitów i wybór tokenu. Pomijamy inicjalizację sesji, wyzerowanie pamięci KV i liczenie skrótów.

| 32 kroki, 5 pomiarów na proces | Oryginał | Wspólna tabela |
|---|---:|---:|
| Prywatna pamięć procesu po generacji | 877,29 MB | 764,60 MB |
| Szczyt zestawu roboczego procesu | 1050,18 MB | 948,93 MB |
| Szczyt przydziału prywatnego procesu | 1028,11 MB | 926,55 MB |
| Współdzielona pamięć GPU po generacji | 684,71 MB | 571,09 MB |
| Przygotowanie i sprawdzenie pliku | 0,51 s | 0,43 s |
| Tworzenie sesji i zwolnienie danych wejściowych | 1,44 s | 1,08 s |
| Mediana generacji | 46,48 tok/s | 43,54 tok/s |

| 64 kroki, 4 pomiary na proces | Oryginał | Wspólna tabela |
|---|---:|---:|
| Prywatna pamięć procesu po generacji | 923,46 MB | 810,43 MB |
| Szczyt zestawu roboczego procesu | 1072,46 MB | 954,28 MB |
| Szczyt przydziału prywatnego procesu | 1053,17 MB | 935,14 MB |
| Współdzielona pamięć GPU po generacji | 686,81 MB | 573,19 MB |
| Przygotowanie i sprawdzenie pliku | 0,35 s | 0,36 s |
| Tworzenie sesji i zwolnienie danych wejściowych | 1,16 s | 0,99 s |
| Mediana generacji | 63,18 tok/s | 62,88 tok/s |

W tabelach używamy MB dziesiętnych. W każdej serii mediana pamięci obejmuje dwa procesy na wariant. Do median prędkości wchodzi odpowiednio dziesięć i osiem przebiegów po rozgrzewce na wariant. [Liczniki Windows](../tools/qwen4/ram_windows.py) odczytują `PrivateUsage`, `PeakPagefileUsage`, `PeakWorkingSetSize` oraz PDH `GPU Process Memory` dla bieżącego PID. Pamięć GPU i pamięć procesu częściowo się pokrywają na tym laptopie. Ich oszczędności nie sumujemy. Pamięć GPU próbkujemy w wybranych momentach. Te próbki nie dają ciągłego pomiaru szczytu GPU. Rezerwacje sterownika i bufory robocze również wchodzą do pomiaru. Nie przypisujemy wszystkich różnic wprost do wag.

Wszystkie 28 przebiegów po 32 kroki oraz 24 przebiegi po 64 kroki dały w obrębie swoich serii identyczne tokeny i skróty logitów. Nie porównujemy bezpośrednio prędkości między seriami. Zmieniały się pojemność KV oraz warunki na laptopie. Dwa procesy samego oryginału w serii 32 kroków osiągnęły około 49,8 i 44,9 tok/s. Przy takim rozrzucie ani 6,32%, ani 0,47% z pojedynczego bloku czterech procesów nie wystarcza do stwierdzenia powtarzalnego spowolnienia lub potwierdzenia braku regresji.

[Osobny test kontekstu](../tools/qwen4/probe_smol_context.py) podaje z góry ustalony cykl identyfikatorów. Obejmuje 200 kolejnych wywołań po jednym tokenie i pięć przypadków z początkowym wejściem o długości 5, 64 lub 200 tokenów. Dla każdej pary porównujemy ostatnią pozycję wyjścia GPU przy identycznej pojemności KV. Wszystkie 215 porównań z oryginalnym grafem dało zgodne skróty logitów dla wspólnej tabeli. Tutaj wyłączamy optymalizacje ORT i fuzję DML. Osobno sprawdzamy najlepszy token względem CPU. Nie wymagamy identycznych bitów między różnymi pojemnościami KV.

## Czy można przechowywać wagi w 16 bitach?

[Algorytm](../tools/qwen4/half_exact.py) dobiera potęgę dwójki, skaluje macierz i próbuje zapisać ją w FP16. Warunkiem jest bitowy powrót do FP32 po pomnożeniu przez odwrotną skalę. Jeżeli nie ma poprawnej reprezentacji, [budowniczy grafu](../tools/qwen4/smol_resident.py) zachowuje FP32. Dla 209 macierzy wystarczyła pojedyncza skala. Dla dwóch macierzy `gate_proj` w warstwach 27 i 28 zastosowaliśmy skale na kolumnę, aby uniknąć dwóch wartości podnormalnych w FP16. Wszystkie 134 479 872 elementy przeszły kontrolę bitową na hoście. Wagi i skale zajęły 268 972 868 B wobec 537 919 488 B w FP32. Nie zmienialiśmy m.in. skal normalizacji ani tablic sinusa i kosinusa.

[Odczyt archiwum](../tools/qwen4/compact_smol.py) sprawdza najpierw skrót całego ONNX, tworząc indeks rekordów. Drugi przebieg sprawdza skróty pobieranych bloków i przekazuje po jednej macierzy. Największa ma 113 246 208 B. Nie budujemy w Pythonie pełnego bufora źródłowego ONNX. Wszystkie macierze gęste nadal są potrzebne przy każdym kroku sieci. Podczas tworzenia sesji docelowe dane mogą współistnieć z kopiami wykonanymi przez sterownik.

Próby FP16 mają dwa warianty. Pierwszy przywraca wagę przed mnożeniem. Drugi (`--post`) przenosi skalę na wynik mnożenia, gdy jest ona wspólna lub przypisana do kolumny wyjściowej. To ogranicza liczbę skalowanych wartości. Testujemy oba warianty osobno. Zgodność empiryczna nie gwarantuje identyczności dla dowolnych aktywacji, zwłaszcza przy przepełnieniu lub niedomiarze.

| Pojedyncze próby 32 kroków | Współdzielona pamięć GPU po utworzeniu sesji | Po pomiarach | tok/s |
|---|---:|---:|---:|
| ONNX, domyślne optymalizacje | 666,2 MB | 684,7 MB | 63,08 |
| FP16 i skala po mnożeniu, domyślne optymalizacje | 609,5 MB | 628,8 MB | 63,25 |
| ONNX, wyłączone optymalizacje ORT i fuzja DML | 552,5 MB | 705,8 MB | 54,56 |
| FP16 i skala przed mnożeniem, wyłączone optymalizacje | 298,3 MB | 927,1 MB | 15,01 |
| FP16 i skala po mnożeniu, wyłączone optymalizacje | 298,3 MB | 785,8 MB | 33,88 |
| Tylko MLP w FP16 i skala po mnożeniu, wyłączone optymalizacje | 398,5 MB | 669,8 MB | 40,26 |

To niezależne próby diagnostyczne. Nie służą do potwierdzenia braku spowolnienia. Porównanie logitów każdej próby odnosi się do oryginału z takimi samymi ustawieniami optymalizacji. W badanych krokach wszystkie skróty były zgodne.

W zapisanym grafie po domyślnej optymalizacji wariantu FP16 ze skalą po mnożeniu znaleźliśmy 540 169 476 B danych FP32 i 56 623 104 B danych FP16. Zostały m.in. dwie reprezentacje tabeli słownika. Po wyłączeniu optymalizacji pozostało 268 959 744 B danych FP16 oraz 2 250 820 B danych FP32. Mimo tego po uruchomieniu grafu znikała oszczędność widoczna przed pierwszym tokenem. Jawne podanie każdej wagi jako oddzielnego wejścia DML przez `--feed` również nie pomogło. W wariancie FP16 ze skalą po mnożeniu GPU po generacji zajmowało 1284,3 MB.

## Kiedy rozwijać poszczególne macierze?

W profilu pierwszego kroku wariantu `half --post --fp32` odnotowaliśmy 121 z 211 konwersji wag do FP32 przed pierwszym mnożeniem macierzy. Po dodaniu `--priority` ONNX Runtime użył kolejności `PRIORITY_BASED`. Przed pierwszym mnożeniem pozostała jedna konwersja. Pole `first_step_order` w raporcie opisuje kolejność zlecania operacji przez proces. Na tej podstawie nie znamy dokładnego czasu życia buforów GPU ani maksymalnej liczby rozwiniętych macierzy w pamięci.

Porównaliśmy cztery świeże procesy w tej samej kolejności co poprzednio. W obu wariantach włączyliśmy `--fp32 --priority`, czyli wyłączyliśmy optymalizacje ORT i fuzję DML oraz zmieniliśmy kolejność wykonania. Tu punktem odniesienia jest oryginalny graf z tymi samymi ustawieniami. Tej serii nie zestawiamy bezpośrednio z czasami uzyskanymi przy domyślnych ustawieniach.

| 32 kroki, 3 pomiary na proces | Oryginał | FP16 ze skalą po mnożeniu |
|---|---:|---:|
| Współdzielona pamięć GPU po utworzeniu sesji | 552,50 MB | 298,33 MB |
| Współdzielona pamięć GPU po generacji | 705,96 MB | 463,25 MB |
| Prywatna pamięć procesu po generacji | 901,02 MB | 721,43 MB |
| Szczyt zestawu roboczego procesu | 1094,30 MB | 831,23 MB |
| Przygotowanie i sprawdzenie danych | 0,38 s | 2,89 s |
| Tworzenie sesji i zwolnienie danych wejściowych | 1,13 s | 0,81 s |
| Mediana generacji | 51,25 tok/s | 28,63 tok/s |

W każdym z 20 przebiegów tokeny i skróty logitów były zgodne. Osobny test kontekstu z `--half-post --priority` również dał 215 zgodnych par na 215. Współdzielona pamięć GPU po generacji spadła o 34,38%, a prywatna pamięć procesu o 19,93%. Koszt obejmuje przygotowanie wag oraz ponowne konwersje podczas generacji. Kolejny eksperyment powinien sprawdzić odczyt wag 16-bitowych bezpośrednio przez operację mnożenia z akumulacją w FP32. Wymaga to ponownego porównania bitów i czasu z oryginałem.

## Odtworzenie pomiarów

Uruchamiamy polecenia w środowisku DirectML. Zmienna `$onnx` wskazuje [przypięty model](smol-25.md). Raporty i nowy model wymagają wolnych nazw plików.

```powershell
python tools/qwen4/pack_smol_shared.py $onnx --output shared.onnx --report shared.json
$hash = (Get-Content shared.json -Raw | ConvertFrom-Json).output_sha256
$probe = "tools/qwen4/probe_smol_ram.py"
foreach ($id in @("a1","b1","b2","a2")) {
    if ($id.StartsWith("b")) {
        python $probe shared --model shared.onnx --sha256 $hash --steps 32 --repeats 5 --output "$id.json"
    } else {
        python $probe native --model $onnx --steps 32 --repeats 5 --output "$id.json"
    }
}
python tools/qwen4/compare_smol_ram.py a1.json b1.json b2.json a2.json --output ram-paired.json
python tools/qwen4/probe_smol_context.py --model $onnx --shared shared.onnx --sha256 $hash --output context.json
python $probe native --model $onnx --fp32 --output reference.json
python $probe half --model $onnx --archive smol-z1.aimon --post --fp32 --output half.json
foreach ($id in @("a1","b1","b2","a2")) {
    if ($id.StartsWith("b")) {
        python $probe half --model $onnx --post --fp32 --priority --output "priority-$id.json"
    } else {
        python $probe native --model $onnx --fp32 --priority --output "priority-$id.json"
    }
}
python tools/qwen4/compare_smol_ram.py priority-a1.json priority-b1.json priority-b2.json priority-a2.json --output ram-priority-paired.json
python tools/qwen4/probe_smol_context.py --model $onnx --half-post --priority --output priority-context.json
```

Dla serii 64 kroków w pierwszej pętli ustawiamy `--steps 64 --repeats 4` i wybieramy nowe nazwy plików obu wariantów oraz raportu.

[Próbnik](../tools/qwen4/probe_smol_ram.py) odrzuca m.in. niestabilność powtórzeń i obliczenia głównych operacji na CPU. [Porównanie](../tools/qwen4/compare_smol_ram.py) wymaga czterech różnych uruchomień w kolejności czasowej. Weryfikuje tożsamość grafu i profilu w obrębie każdego wariantu oraz zgodność tokenów i skrótów logitów między wariantami. Od następnego przyrostu sprawdza też, czy pomiary nie nakładają się. Starsze raporty bez czasu zakończenia trzeba wygenerować ponownie. Wynik pozostaje eksperymentalny.
