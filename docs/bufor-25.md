# AIM 25.0.dev5 · Które wagi warto zostawić w pamięci?

Dalsze wyniki opisują [osiem kroków z niezależnym wykonaniem natywnym](trasy-25.md) oraz [wpływ fuzji i metakomend na powtarzalność obliczeń GPU](matmul-25.md).

Dla dwóch kroków po słowie `Hello` [Qwen4 od Unsloth](eksperci-25.md) użył 960 projekcji ekspertów na krok. W drugim kroku powtórzyły się 543 projekcje. Przy limicie 128 MiB globalny bufor LRU nie miał ani jednego trafienia. Po podziale tego samego budżetu między warstwy AIM wykorzystał ponownie 157 projekcji.

**Bufor jest domyślnie wyłączony.** Zmniejszył liczbę bajtów odczytanych z plików o 8%, a szczyt pamięci zadeklarowanej przez proces wzrósł o około 123 MiB. Nie potwierdziliśmy przyspieszenia generacji ani zmniejszenia całkowitego użycia RAM.

## Jak działa bufor

Każdy z 40 bloków wybiera 8 ekspertów, każdy ekspert potrzebuje trzech macierzy (`gate`, `up`, `down`). Jeden krok wymaga 637,5 MiB skwantowanych danych. Przy odczycie kolejnych warstw zwykłe LRU wyrzuca początek poprzedniego kroku, zanim model znowu go potrzebuje.

[ExpertStream](../tools/qwen4/moe.py) przyjmuje limit `memory_bytes`. W trybie `lru` zachowuje ostatnio używane projekcje. W trybie `layers` rezerwuje dla każdego kompletnego zestawu tensorów warstwy miejsce na pełne trójki, a resztę rozdziela po jednej projekcji w kolejności warstw. Budżet uwzględnia też nieaktywną warstwę obecną w indeksie. W obrębie warstwy pierwszeństwo mają eksperci z początku bieżącej listy routera. Przed usuwaniem wpisów bufor zabezpiecza wszystkie trafienia tej warstwy. Wybór nie zależy od przyszłych kroków ani kolejności kończenia wątków.

Limit obejmuje zachowane bajty GGUF. Poza nim działają między innymi bieżąca partia, indeks, skróty, silnik i systemowa pamięć podręczna plików. Największa bieżąca partia miała 17,56 MiB i może współdzielić dane z buforem. Ślad `calls` obejmuje domyślnie pierwsze 256 wywołań. Licznik w `stats()` działa przez cały czas.

## Porównanie odczytów

[Próba odczytu](../tools/qwen4/bench_experts.py) najpierw porównuje z zapisem referencyjnym trasę, zakresy i SHA-256. Dla każdej z 1377 różnych projekcji sprawdza też zgodność GGUF i odtworzonego wpisu Zstandard bajt po bajcie. Łącznie to 956 350 464 B oryginału i 948 389 587 B plików podręcznych. Sam zapis Zstandard zaoszczędził 0,83% miejsca.

Wyniki poniżej dotyczą bezpośredniego odczytu GGUF przez cztery wątki. Każdy wariant działał w osobnym procesie. W drugiej serii odwróciliśmy kolejność wariantów. Wstępna kontrola mogła rozgrzać systemową pamięć podręczną. Bajty odczytane przez program nie określają ruchu fizycznego dysku.

| Limit i polityka | Trafienia w kroku 2 | Szczyt bufora w MiB | Odczyt obu kroków w MiB | Odczyt kroku 2 w ms, serie 1 / 2 | Szczyt pamięci zadeklarowanej procesu w MiB |
|---|---:|---:|---:|---:|---:|
| 0 MiB | 0 | 0 | 1275,00 | 259,8 / 228,8 | 46,5–46,8 |
| 128 MiB LRU | 0 | 128 | 1275,00 | 265,2 / 247,0 | 182,9–185,8 |
| 128 MiB według warstw | 157 | 125,25 | 1172,64 | 225,5 / 218,3 | 169,5–170,5 |
| 704 MiB LRU | 543 | 704 | 912,05 | 122,4 / 131,3 | 784,5–785,0 |
| 704 MiB według warstw | 543 | 637,5 | 912,05 | 127,8 / 129,4 | 703,6–704,2 |

Sam czas drugiego odczytu bez bufora różnił się o 31 ms między seriami. Zysk dla 128 MiB według warstw wyniósł około 34 i 10 ms. Dwie serie nie wystarczają do potwierdzenia trwałej przewagi.

Przy 128 MiB teoretyczne maksimum wynosi **223 trafienia**. W tej próbce każda projekcja występuje najwyżej raz w kroku. Wystarczy wybrać najmniejsze z tych, które występują w obu krokach, i zachować je aż do użycia. To dokładna granica dla liczby trafień przy znajomości obu tras. Nie jest to granica zaoszczędzonych bajtów ani metoda dla dłuższych sekwencji. Przy 704 MiB mieści się cały pierwszy krok.

Raport rejestruje czasy, trafienia i odczyty poszczególnych warstw w `steps[].blocks`. Czas `load_ns` obejmuje sprawdzanie danych w strumieniu. Dla `direct` osobno podajemy czas liczenia SHA-256 przy odczycie. Dla `zstd` weryfikacja wchodzi do czasu dekodowania. Czasy pracowników nakładają się. Dodatkowe porównanie skrótów wszystkich zwróconych projekcji wlicza się do `wall_with_checks_ns`. Na Windows mierzymy szczyt zestawu roboczego i pamięci zadeklarowanej. Nie sumujemy tych wartości.

## Kontrola obliczeń modelu na CPU

[Weryfikator](../tools/qwen4/verify.py) z parametrami `--sample --mode direct` wykonuje dwa kroki natywnie, ze śledzeniem i ponownie z AIM. Czyta wyłącznie dostępne zakresy lokalnej próbki. Wymaga zgodności wyborów routera i wierszy PLE oraz wszystkich bitów logitów. Dla 128 MiB i polityki warstwowej zgodziło się 496 640 z 496 640 wartości FP32. Wynik dotyczy skwantowanego GGUF oraz konkretnego silnika llama.cpp. Każdy przebieg odbywa się w tym samym procesie w ustalonej kolejności, więc czasy są diagnostyczne.

Kolejność wszystkich 240 wywołań, rozmiary i indeksy ekspertów zgodziły się z utrwaloną trasą. W tej próbie pierwszy i drugi krok trwały odpowiednio 5,212 s i 0,647 s natywnie oraz 4,839 s i 0,710 s z AIM. Mimo mniejszej liczby odczytów w samym buforze drugi krok generacji na CPU był wolniejszy.

## Osobna próba na Intel Arc 130V

[Próba GPU](../tools/qwen4/probe_expert_gpu.py) używa trzech rzeczywistych macierzy eksperta 136 z warstwy 0, 16 syntetycznych wektorów i grafu ONNX dla jednej funkcji SwiGLU. Wagi odniesienia odtwarza GGML. AIM odtworzył identycznie wszystkie 3 145 728 wag FP32. Profil DirectML obejmuje osobny przebieg obu postaci grafu. Wyłączamy przejście na CPU.

- Wagi przekazywane jako wejścia sesji zmieniły bity 128 091 z 133 120 wyników. Liczba obejmuje rozgrzewkę i 4 serie tych samych 16 wejść. Trzy źródła wag dały te same wyniki między sobą.
- Po wyłączeniu optymalizacji grafu ORT liczba różnic pozostała taka sama. W obu próbach największy błąd bezwzględny wynosił 5,59 × 10⁻⁸. Największy błąd względny wyniósł 9,57% blisko zera, dla 4,0513 × 10⁻⁸ wobec 4,4389 × 10⁻⁸. Odległość wynosiła tam 1 091 200 kroków FP32 (ULP). Samo oznaczenie `DmlFusedNode` w profilu nie ustala przyczyny.
- Sesja z odtworzonymi wagami osadzonymi jako stałe dała 0 różnic. Graf był identyczny bajtowo z referencją, więc to kontrola A/A. Same wagi FP32 zajmowały 12 MiB wobec 1,8125 MiB w GGUF. Przy domyślnych ustawieniach przygotowanie sesji trwało 102 ms. Mediany kolejnych wywołań były niższe w dwóch seriach i wyższe w dwóch.

W dodatkowej próbie `--hybrid` sprawdziliśmy wszystkie osiem sposobów podziału projekcji między wejścia i stałe. Ten sam graf SwiGLU zachował jedno wyjście. Każdy z 16 wektorów liczymy raz, łącznie 32 768 wyników na wariant. Nawet podanie jednej macierzy jako wejścia wystarczyło, aby zmienić wynik bitowy na tym GPU.

Osobno obliczyliśmy ten sam wzór na CPU z wagami i wejściami rozszerzonymi z FP32 do FP64. Wektory wejściowe wylosowaliśmy jednostajnie z przedziału od −0,25 do 0,25, z ziarnem 2505. RMS wyniku FP64 wyniósł 0,012326. Kolumna względna podaje RMS różnicy podzielony przez RMS wyniku FP64. Warianty ze wszystkimi wagami stałymi i wszystkimi dynamicznymi powtórzyliśmy w oddzielnych sesjach DirectML. Oba powtórzyły własne wyniki bitowo.

| Macierze podane jako wejścia | Zmienione wartości względem stałych | Względny błąd RMS wobec FP64 | Maks. błąd bezwzględny wobec FP64 |
|---|---:|---:|---:|
| Żadna, wzorzec | 0 | 1,83 × 10⁻⁷ | 1,28 × 10⁻⁸ |
| `gate` | 30 122 | 3,83 × 10⁻⁷ | 2,87 × 10⁻⁸ |
| `up` | 30 019 | 3,85 × 10⁻⁷ | 2,66 × 10⁻⁸ |
| `down` | 30 391 | 4,25 × 10⁻⁷ | 4,80 × 10⁻⁸ |
| `gate`, `up` | 30 798 | 5,12 × 10⁻⁷ | 3,63 × 10⁻⁸ |
| `gate`, `down` | 31 219 | 5,41 × 10⁻⁷ | 5,29 × 10⁻⁸ |
| `up`, `down` | 31 240 | 5,42 × 10⁻⁷ | 5,35 × 10⁻⁸ |
| Wszystkie trzy | 31 528 | 6,39 × 10⁻⁷ | 5,38 × 10⁻⁸ |

W tej próbce wszystkie warianty dynamiczne miały większy błąd RMS niż stałe. Porównanie pojedynczego eksperta nie mierzy jakości generowanego tekstu.

Żaden wariant nie kwalifikuje się do automatycznego użycia. Wciąż potrzebujemy dłuższych tras na różnych tekstach i porównania pełnego ONNX na tym samym GPU, z identycznymi wynikami i bez pogorszenia czasu pierwszego tokenu ani tempa dalszej generacji.

## Jak powtórzyć próby

Testy jednostkowe działają bez modelu. Próby na wagach wymagają [środowiska z dev3](eksperci-25.md) oraz lokalnego wycinka `Hello` z dwoma plikami GGUF i zapisami `active.jsonl`, `online-zstd/manifest.json`, `reference-zstd/events-0.json` i `reference-zstd/events-1.json`. Porównanie odczytów potrzebuje również gotowego katalogu `cache` z wpisami Zstandard. Plików tych nie dołączamy do repozytorium. Użyj nowych ścieżek raportów poza katalogiem próbki.

```powershell
python -m unittest tests.test_moe25 tests.test_experts25 tests.test_bench_experts25 tests.test_expert_gpu25 tests.test_verify25
$proba = "dist/qwen4/run"
python tools/qwen4/bench_experts.py $proba --workers 4 --memory-mib 0 128 704 --policies lru layers --rounds 2 --output experts-by-layer.json
python tools/qwen4/verify.py $proba --sample --mode direct --memory-mib 128 --memory-policy layers
```

Pomiary poniżej uruchom w środowisku ONNX Runtime z DirectML. Kod wyjścia 1 oznacza wykrytą niezgodność bitów. Raport zostaje zapisany także przy takim wyniku.

```powershell
python tools/qwen4/probe_expert_gpu.py $proba --report gpu-ulp.json
python tools/qwen4/probe_expert_gpu.py $proba --disable-optimizations --report gpu-ulp-noopt.json
python tools/qwen4/probe_expert_gpu.py $proba --hybrid --report gpu-hybrid-fp64.json
```
