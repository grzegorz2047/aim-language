# Dev6.7 · Jak odkrywamy i nazywamy funkcje ONNX

[Konwerter AIM](funkcje-net-25.md) nadal tworzy te same definicje i wywołania. W raporcie funkcji może teraz podpowiedzieć nazwę, jeśli wszystkie jej wystąpienia pasują do tej samej reguły. Osobne narzędzia pomagają szukać kolejnych reguł także dla dużych grafów z operatorami dostawcy. Nie trzeba uruchamiać modelu, aby obejrzeć połączenia.

## Przykład z konwersji

```sh
python aim.py convert examples/lab2/fields.batch4.onnx --strict -o pola.aim
python aim.py verify pola.aim --against examples/lab2/fields.batch4.onnx --json
```

Dla funkcji `gemm_relu` raport `pola.report.json` w sekcji `discovery.functions` zawiera dodatkowe pola `suggested_name = "affine_relu"` i `suggestion_source = "structure"`. Wszystkie cztery wywołania mają stałą macierz i wektor przesunięcia, po których następuje ReLU. Po konwersji sprawdziliśmy 11 operacji i wynik końcowy na 16 automatycznych wejściach. Standardowy weryfikator CPU potwierdził zgodność bitową dla tej próby. Prędkość GPU badamy [osobno](serie-smol-25.md).

Druga reguła sugeruje `matmul_silu` dla obliczenia

```text
a = MatMul(x, W)
b = Sigmoid(a)
y = Mul(a, b)
```

Ważne jest użycie **tego samego a** w dwóch miejscach. Zastąpienie jednego wejścia mnożenia inną wartością o tym samym kształcie usuwa podstawę do nadania nazwy. Zmiana kolejności operandów w mnożeniu zachowuje rozpoznanie. Kod funkcji, sygnatura i dane wag pozostają niezależne od podpowiedzi.

### Trzy kolejne sugestie

Reguła `silu` rozpoznaje samą aktywację `x * Sigmoid(x)`. Oba węzły zachowują kształt i typ wejścia. Wszystkie trzy reguły obsługują dane FP16, FP32 i FP64.

Reguła `swiglu_mlp` obejmuje sześć operacji. Dwie projekcje tego samego wejścia `x` używają stałych macierzy o wymiarach D × H. Trzecia macierz H × D przywraca szerokość wejścia. Znak `*` oznacza mnożenie element po elemencie.

```text
gate = MatMul(x, W_gate)
up   = MatMul(x, W_up)
y    = MatMul((gate * Sigmoid(gate)) * up, W_down)
```

Reguła `stable_softmax` wymaga obliczenia `e = Exp(x - ReduceMax(x))`, a następnie `e / ReduceSum(e)`. Obie redukcje zachowują liczbę wymiarów i działają wyłącznie wzdłuż ostatniej osi o długości większej niż jeden.

W [testach konwersji](../tests/test_net_discover25.py) użyliśmy małych syntetycznych grafów ONNX z dwiema kopiami każdego wzorca. Sprawdziliśmy obie kolejności mnożenia w SiLU i różne położenia projekcji `up`. Błędne połączenie bramki, odwrócenie odejmowania lub dzielenia oraz zmiana osi sumowania blokowały odpowiednią sugestię. Testy dotyczyły nazw w raporcie konwersji.

## Jak odtworzyć poszukiwania

Uruchom w katalogu źródłowym z nowymi nazwami wyników. Ostatnie polecenie czyta też dane tensorów. Dla modelu z zewnętrznymi wagami wymaga ich lokalnej kopii.

```sh
python tools/qwen4/aimonnx_patterns.py model.onnx --output grupy.json
python tools/qwen4/aimonnx_roles.py model.onnx --output role.json
python tools/qwen4/audit_aimonnx_roles.py model.onnx --output proby.json
python tools/qwen4/aimonnx_sharing.py model.onnx --metadata-only --output uzycia.json
python tools/qwen4/aimonnx_sharing.py model.onnx --output wagi.json
```

[Grupy](../tools/qwen4/aimonnx_patterns.py) obejmują węzeł i bezpośrednich producentów jego wejść. Porównujemy operatory, domeny, porty, ponowne użycia tej samej wartości, kształty inicjalizatorów i wybrane atrybuty liczbowe, m.in. permutację osi i transpozycję w Gemm. Operator może należeć do wielu grup. Przeplot oznacza, że między członkami wzorca zapisano inne operacje. Podpis pomija m.in. wartości wag, część atrybutów, wersje operatorów i typy na granicy fragmentu. Służy wyłącznie do wybierania miejsc do analizy.

| Graf główny | Węzły | Powtarzalne grupy | Węzły kończące powtarzalny wzorzec | W tym z przeplotem |
|---|---:|---:|---:|---:|
| SmolLM2, oryginał | 460 | 14 | 447 | 328 |
| SmolLM2, wariant C | 460 | 14 | 447 | 328 |
| Qwen4-35B-A3B, tlwu | 841 | 47 | 802 | 405 |
| Qwen4-35B-A3B, AMD | 2062 | 64 | 1991 | 1130 |
| fields.batch4 | 11 | 2 | 8 | 0 |

[Role](../tools/qwen4/aimonnx_roles.py) wymagają bardziej szczegółowych połączeń. W obu układach SmolLM2 znaleźliśmy po 30 wystąpień SiLU, MLP z bramką i trzech projekcji Q/K/V oraz 61 normalizacji RMS. Wspólna macierz wejścia i wyjścia to jedna dodatkowa hipoteza na graf. Sprawdzamy wspólny tensor i ścieżkę od pobrania wektora do projekcji. Odczyt samych krawędzi nie potwierdza semantyki tokenów.

Gdy jedna tabela w tej samej orientacji łączy więcej niż 16 par pobrań i projekcji, raport przenosi je do `grouped`. Zachowuje sumę oraz liczbę osiągalnych partnerów każdego pobrania i każdej projekcji. Wiele ścieżek między tymi samymi końcami liczy się raz. Pole `counts` obejmuje też te pary. Dla syntetycznego grafu z 3600 węzłami wystarczyło 2400 wpisów końcowych do opisania liczebności 720 600 par. Audyt porównuje w tym przypadku liczniki po obu stronach i sumę. Na ich podstawie nie można odtworzyć przypisania każdej pary. Raport fragmentów podaje ich liczbę dla całego grafu w `grouped_pairs_in_graph`, a przykładom przypisuje tylko role opisane pojedynczo.

### Dwa sposoby zapisania tej samej rodziny operacji

Pierwsze reguły znalazły w AMD 40 SiLU i 20 RMS, a w tlwu żadnego z tych wzorców. Obejrzeliśmy połączenia w obu grafach i dopisaliśmy dwie reguły oparte na portach operatorów z domeny `com.microsoft`.

| Wzorzec | tlwu | AMD | Sprawdzane połączenie |
|---|---:|---:|---|
| `stateful_delta_path` | 30 | 30 | Wyjście danych 0 z CausalConvWithState, opcjonalne Transpose, wejście 0 GatedDeltaNet, wyjście 0 przez Reshape do wejścia 0 GatedRMSNorm |
| `gated_expert_path` | 40 | 40 | Wyjście 0 z MoEPacked lub QMoE i wyjście 0 z MatMulNBits trafiają odpowiednio do portów 0 i 1 GatedAdd, z obecnym trzecim wejściem |

Rozpoznaliśmy miejsce połączenia wyników ekspertów z drugą projekcją. Wewnętrzny algorytm operatora dostawcy i jego zgodność numeryczna pozostają do sprawdzenia. Zbadaliśmy pliki `model_int8kv.onnx` z tlwu, rewizja `6d6475a478d7f07b6e49521d65fde45dcb771162`, oraz `text.onnx` z AMD, rewizja `ddd740721c058a6cb261f39b37251c7f224fc874`. Badanie Qwen4 dotyczy metadanych. Oba grafy posłużyły do opracowania reguł.

[Audyt](../tools/qwen4/audit_aimonnx_roles.py) wykonał po cztery próby z ziarnem 250607. Zmieniał nazwy, kolejność niezależnych węzłów i obie rzeczy jednocześnie. Po powrocie do pierwotnych indeksów liczba zmienionych przypisań i lokalnych wzorców była zerowa we wszystkich czterech grafach językowych. W liniowym przykładzie fields nie było alternatywnej kolejności, więc wynik łączny to `null`.

## Co daje cofnięcie się o kolejny krok

[Analizator fragmentów](../tools/qwen4/aimonnx_regions.py) zaczyna od wyniku i idzie do producentów wejść. Nadaje im lokalne numery w kolejności portów. Identyczny producent użyty dwa razy dostaje ten sam numer. Przykłady zachowują oryginalne indeksy, role w pełni zawarte w danym fragmencie oraz informację, które jego wyniki są wykorzystywane poza nim.

```sh
python tools/qwen4/aimonnx_regions.py model.onnx --depth 2 --output dwa.json
python tools/qwen4/aimonnx_regions.py model.onnx --depth 3 --output trzy.json
```

W trybie `--depth 2` każdą pokazaną grupę powtórzeń rozszerzamy do trzech kroków. W `depth3` podajemy liczbę porównanych wystąpień, wariantów i przykładowe różnice. Wliczamy tu także warianty występujące tylko raz. Samodzielny raport dla trzech kroków pokazuje grupy, które na tej głębokości nadal się powtarzają.

| Graf | Grupy po 2 krokach | Grupy podzielone przy 3. kroku | Grupy powtarzalne po 3 krokach | Rozłączne wystąpienia po 2 krokach |
|---|---:|---:|---:|---:|
| SmolLM2, oryginał | 15 | 7 | 15 | 60 |
| SmolLM2, C | 15 | 7 | 16 | 60 |
| Qwen4, tlwu | 45 | 28 | 68 | 121 |
| Qwen4, AMD | 63 | 11 | 67 | 202 |
| fields.batch4 | 2 | 1 | 2 | 2 |

W tlwu w jednej grupie 16 węzłów kończących się na `GatedAdd` dodatkowy krok odsłania 12 przypadków z `Reshape` i 4 z `DynamicSparseAttention`. W innej grupie 30 wystąpień `GatedDeltaNet` dzieli się na 28 i 2. Dochodzą te same operatory, ale różnią się połączenia i opisy wejść. W AMD przykład grupy 81 operacji `Sigmoid` dzieli się na 80 z `Split` i jedną z `MatMulNBits`. To wskazówki do badania granic funkcji. Funkcja może obsługiwać oba rodzaje wejścia.

Rozłączne wystąpienia wybieramy zachłannie, otrzymując dolne oszacowanie liczby możliwych rozłącznych fragmentów. Dobór zależy od kolejności rozpatrywania. Ograniczenia na jeden fragment to 64 węzły, 256 portów oraz limit metadanych. W obu pełnych przebiegach dla tlwu dwa fragmenty przekroczyły limity. Dla pozostałych grafów żaden. Raport szczegółowy pokazuje najwyżej 100 grup i trzy przykłady w grupie. W powyższych grafach żadnej grupy nie pominięto z powodu limitu 100.

### Jak sprawdzić, czy podobne operacje mają te same parametry

Raport `aimonnx-regions-v2` zachowuje dotychczasowe podpisy strukturalne. Porównaliśmy wszystkie 308 grup w dziesięciu raportach z powyższych pięciu grafów. Każda zachowała podpis, liczebność, kroki, wejścia i liczbę rozłącznych wystąpień.

Nowe pole `attribute_check` porównuje parametry na odpowiadających sobie pozycjach we **wszystkich wystąpieniach** pokazywanej grupy. Tak samo działa dla każdego pokazanego wariantu po rozszerzeniu do trzech kroków. Pole `differences` pokazuje do ośmiu różnic i po trzy przykłady wartości z liczebnościami. Na przykład w eksporcie AMD 20 wystąpień operacji `MRotaryEmbedding` ma wspólną strukturę. Dziesięć używa `num_heads = 2`, a dziesięć `num_heads = 16`. Rozpoznanie jednego schematu pozwala szukać funkcji z parametrem. Zastąpienie wszystkich jej wystąpień jedną stałą zmieniłoby obliczenia.

W sekcji `depth3` dawne `all_same` nosi teraz nazwę `same_structure`. Nowe `all_same` łączy wynik strukturalny i kontrolę parametrów.

| Wynik | Znaczenie |
|---|---|
| `true` | Jeden wariant obejmuje wszystkie wystąpienia i zgadzają się wszystkie jawne sprawdzane atrybuty. |
| `false` | Wystąpił podział, brakuje pokrycia albo wykryto różnicę liczbową. |
| `null` | Struktura jest zgodna, ale brakuje podstaw do potwierdzenia parametrów. |

[Czytnik](../tools/qwen4/aimonnx_attrs.py) porównuje jawne liczby całkowite, liczby FP32 po bitach i ich listy do 64 elementów oraz 1024 B na wartość. Wpis `presence` oznacza, że w części wystąpień pominięto jawny parametr. Nie zgadujemy wartości domyślnej. W `omitted` pokazujemy nazwy pominiętych pól, w tym tekstów, tensorów, stałych i podgrafów. W Qwen4 tlwu wśród 45 grup po dwóch krokach wynik `all_same` po rozszerzeniu był prawdziwy dla 11 grup, fałszywy dla 28 i nieustalony dla 6. W AMD wśród 63 grup było to odpowiednio 14, 13 i 36. Nawet `true` nie potwierdza równości wag ani wyniku numerycznego.

[Analiza podgrafów](../tools/qwen4/aimonnx_captures.py) liczy statyczne odczyty wartości z grafu głównego, także bezpośrednie zwroty z gałęzi. W przykładach `outside_uses` uwzględnia odczyty przez podgrafy spoza fragmentu. Pola `subgraph_uses` i `captured_by` przy wyjściu pokazują ich liczbę i liczbę węzłów głównych, do których należą. Jeśli podgraf znajduje się **wewnątrz** fragmentu, jego przechwycenia pojawiają się w `hidden_inputs`. Jawnych argumentów pętli nie liczymy drugi raz. Statystyki obejmują obie gałęzie warunku, niezależnie od wykonania.

## Współużycie i kompresja

Tryb `--metadata-only` działa również bez zewnętrznych plików wag. Odczytuje z grafu typy, kształty, deklaracje zakresów danych i połączenia. `reuse` pokazuje użycie tej samej wartości przez różne wejścia, także wewnątrz podgrafów. Dwie rozłączne gałęzie `If` mogą korzystać ze wspólnej wagi, choć podczas jednego wywołania wykona się tylko jedna. `declared_external_aliases` grupuje różne nazwy odwołujące się do tego samego pliku, przesunięcia i długości. Sam wspólny kształt i typ nie wystarczają do stwierdzenia równości wag. Raport ma `payloads_checked = false` i nie tworzy planu kompresji ani szacunku oszczędności.

Pole `excluded_from_plan` podaje powód wyłączenia tensora. Chronimy m.in. wejścia operatorów pakowanych, takich jak `MatMulPacked`, `MoEPacked` i `GatherPacked`, oraz stan przekazywany przez pętlę. Ochrona obejmuje również łańcuchy nakładających się zakresów w pliku zewnętrznym. Sąsiednie zakresy bez wspólnego bajtu pozostają niezależne. Podczas analizy metadanych rozróżniamy pliki według zadeklarowanych ścieżek, a przy pełnym odczycie uwzględniamy także dostępne identyfikatory plików. W obu grafach Qwen4 wyłączone zostały wszystkie zindeksowane tensory `UINT8` — 244 w tlwu i 505 w AMD. Lokalne wagi podgrafów pozostają poza zakresem porównania danych. Jeśli są zapisane zewnętrznie, narzędzie odmawia analizy.

[Audyt danych](../tools/qwen4/aimonnx_sharing.py) porównuje dostępne stałe głównego grafu z kontrolą typu, wymiarów i bajtów, również po transpozycji macierzy. Zakresy już współdzielone nie generują dodatkowych oszczędności. W obu układach SmolLM2 sprawdziliśmy po 276 tensorów o ładunku 540 157 200 B. **Dodatkowe usuwalne kopie i transpozycje zajmowały 0 B.** Tabela 49 152 × 576 w FP32 zajmuje 113 246 208 B. W oryginale odczytujemy wiersze i transponujemy tabelę dla projekcji. C przechowuje ją w odwrotnym układzie i zmienia kolejność osi pobranych wektorów. Zmiana pracy wykonawcy może zmniejszyć użycie RAM mimo braku drugiej kopii w źródłowych wagach. Nie przeprowadziliśmy porównania bajtów pełnych wag Qwen4.

### Próba ciaśniejszego zapisu tabeli SmolLM2

Po sprawdzeniu duplikatów porównaliśmy [eksperymentalny koder rANS](../tools/qwen4/bf16_ans.py) z rzeczywistymi rekordami istniejącego archiwum AIMON z Zstd na poziomie 1. Wybraliśmy wspólną tabelę wejścia i wyjścia `model.embed_tokens.weight`. Każda liczba FP32 miała 16 zerowych młodszych bitów. Koder odmawia zapisu bloku, jeśli choć jeden z tych bitów jest ustawiony. Dwa starsze bajty zapisuje z uwzględnieniem tego, jak często drugi bajt występuje przy danym pierwszym. Każdy blok można odtworzyć samodzielnie.

| Reprezentacja tej samej tabeli | Bajty |
|---|---:|
| Oryginalne FP32 | 113 246 208 |
| Rekordy AIMON | 38 892 802 |
| Rekordy eksperymentalne rANS | 37 662 073 |

Wszystkie 27 bloków po 4 MiB odtworzyliśmy bajt po bajcie i porównaliśmy również z oryginalnym ONNX. Oba rozmiary obejmują nagłówki rekordów i całą zawartość bloków, w tym tablice i sumy kontrolne kodera. Wspólny początek i koniec archiwum pominięto po obu stronach. Oszczędność 1 230 729 B wynosi **3,16% względem AIMON**. Ustalony przed próbą próg dla tej jednej tabeli wynosił 4%. Zostawiliśmy dotychczasowy format. Wynik dotyczy rozmiaru zapisu na dysku. Nie mierzyliśmy użycia RAM ani prędkości generowania.

[Próbę](../tools/qwen4/probe_bf16_ans.py) można odtworzyć na przypiętym archiwum SmolLM2 bez ładowania sesji modelu. Plik wynikowy musi być nowy.

```powershell
python tools/qwen4/probe_bf16_ans.py E:/AIM/models/SmolLM2-135M-Instruct-dev6-z1.aimon --output tabela.json
```

## Kiedy warto trenować sieć

W konsultacji UAMB #1562–1568 Claude przedstawił pilotaż małej sieci z 32 neuronami. Wynik wynosił 100% po podziale warstw jednego modelu oraz około 6–27% po odłożeniu całego grafu. Nazwy eksporterów nie były ujednolicone, a dwa grafy pochodziły z jednej rodziny. To ostrzeżenie przed przeciekiem między podobnymi przykładami i różnicą słowników. Nie znamy jeszcze jakości na nowych rodzinach.

Proponowany eksperyment oddziela **wybór granic funkcji** od **nadania nazwy**. Przygotujemy ręcznie sprawdzone przykłady ze wspólnym słownikiem i klasą „nie wiem”. Wszystkie eksporty i warianty jednej rodziny zostaną w tym samym zbiorze. Na rodzinie wyłączonej z treningu porównamy reguły, słownik podpisów i małą sieć na anonimowym grafie. Dla granic zmierzymy odsetek poprawnych fragmentów i pokrycie. Dla nazw zmierzymy makro-F1, błędne pewne wskazania oraz odsetek odpowiedzi. Każda sugestia pozostanie opcjonalna. O dopuszczeniu przekształcenia decydują sprawdzenia kodu, wag, bitów i wydajności.
