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

W trybie `--depth 2` każdą pokazaną grupę powtórzeń rozszerzamy do trzech kroków. W `depth3` podajemy liczbę porównanych wystąpień, wariantów i przykładowe różnice. Wliczamy tu także warianty występujące tylko raz. `all_same` wymaga pełnego pokrycia. Samodzielny raport dla trzech kroków pokazuje grupy, które na tej głębokości nadal się powtarzają.

| Graf | Grupy po 2 krokach | Grupy podzielone przy 3. kroku | Grupy powtarzalne po 3 krokach | Rozłączne wystąpienia po 2 krokach |
|---|---:|---:|---:|---:|
| SmolLM2, oryginał | 15 | 7 | 15 | 60 |
| SmolLM2, C | 15 | 7 | 16 | 60 |
| Qwen4, tlwu | 45 | 28 | 68 | 121 |
| Qwen4, AMD | 63 | 11 | 67 | 202 |
| fields.batch4 | 2 | 1 | 2 | 2 |

W tlwu w jednej grupie 16 węzłów kończących się na `GatedAdd` dodatkowy krok odsłania 12 przypadków z `Reshape` i 4 z `DynamicSparseAttention`. W innej grupie 30 wystąpień `GatedDeltaNet` dzieli się na 28 i 2. Dochodzą te same operatory, ale różnią się połączenia i opisy wejść. W AMD przykład grupy 81 operacji `Sigmoid` dzieli się na 80 z `Split` i jedną z `MatMulNBits`. To wskazówki do badania granic funkcji. Funkcja może obsługiwać oba rodzaje wejścia.

Rozłączne wystąpienia wybieramy zachłannie, otrzymując dolne oszacowanie liczby możliwych rozłącznych fragmentów. Dobór zależy od kolejności rozpatrywania. Ograniczenia na jeden fragment to 64 węzły, 256 portów oraz limit metadanych. W obu pełnych przebiegach dla tlwu dwa fragmenty przekroczyły limity. Dla pozostałych grafów żaden. Raport szczegółowy pokazuje najwyżej 100 grup i trzy przykłady w grupie. W powyższych grafach żadnej grupy nie pominięto z powodu limitu 100.

## Współużycie i kompresja

Tryb `--metadata-only` działa również bez zewnętrznych plików wag. Odczytuje z grafu typy, kształty, deklaracje zakresów danych i połączenia. `reuse` pokazuje użycie tej samej wartości przez różne wejścia, także wewnątrz podgrafów. Dwie rozłączne gałęzie `If` mogą korzystać ze wspólnej wagi, choć podczas jednego wywołania wykona się tylko jedna. `declared_external_aliases` grupuje różne nazwy odwołujące się do tego samego pliku, przesunięcia i długości. Sam wspólny kształt i typ nie wystarczają do stwierdzenia równości wag. Raport ma `payloads_checked = false` i nie tworzy planu kompresji ani szacunku oszczędności.

Pole `excluded_from_plan` podaje powód wyłączenia tensora. Chronimy m.in. wejścia operatorów pakowanych, takich jak `MatMulPacked`, `MoEPacked` i `GatherPacked`, oraz stan przekazywany przez pętlę. Ochrona obejmuje również łańcuchy nakładających się zakresów w pliku zewnętrznym. Sąsiednie zakresy bez wspólnego bajtu pozostają niezależne. Podczas analizy metadanych rozróżniamy pliki według zadeklarowanych ścieżek, a przy pełnym odczycie uwzględniamy także dostępne identyfikatory plików. W obu grafach Qwen4 wyłączone zostały wszystkie zindeksowane tensory `UINT8` — 244 w tlwu i 505 w AMD. Lokalne wagi podgrafów pozostają poza zakresem porównania danych. Jeśli są zapisane zewnętrznie, narzędzie odmawia analizy.

[Audyt danych](../tools/qwen4/aimonnx_sharing.py) porównuje dostępne stałe głównego grafu z kontrolą typu, wymiarów i bajtów, również po transpozycji macierzy. Zakresy już współdzielone nie generują dodatkowych oszczędności. W obu układach SmolLM2 sprawdziliśmy po 276 tensorów o ładunku 540 157 200 B. **Dodatkowe usuwalne kopie i transpozycje zajmowały 0 B.** Tabela 49 152 × 576 w FP32 zajmuje 113 246 208 B. W oryginale odczytujemy wiersze i transponujemy tabelę dla projekcji. C przechowuje ją w odwrotnym układzie i zmienia kolejność osi pobranych wektorów. Zmiana pracy wykonawcy może zmniejszyć użycie RAM mimo braku drugiej kopii w źródłowych wagach. Nie przeprowadziliśmy porównania bajtów pełnych wag Qwen4.

## Kiedy warto trenować sieć

W konsultacji UAMB #1562–1568 Claude przedstawił pilotaż małej sieci z 32 neuronami. Wynik wynosił 100% po podziale warstw jednego modelu oraz około 6–27% po odłożeniu całego grafu. Nazwy eksporterów nie były ujednolicone, a dwa grafy pochodziły z jednej rodziny. To ostrzeżenie przed przeciekiem między podobnymi przykładami i różnicą słowników. Nie znamy jeszcze jakości na nowych rodzinach.

Proponowany eksperyment oddziela **wybór granic funkcji** od **nadania nazwy**. Przygotujemy ręcznie sprawdzone przykłady ze wspólnym słownikiem i klasą „nie wiem”. Wszystkie eksporty i warianty jednej rodziny zostaną w tym samym zbiorze. Na rodzinie wyłączonej z treningu porównamy reguły, słownik podpisów i małą sieć na anonimowym grafie. Dla granic zmierzymy odsetek poprawnych fragmentów i pokrycie. Dla nazw zmierzymy makro-F1, błędne pewne wskazania oraz odsetek odpowiedzi. Każda sugestia pozostanie opcjonalna. O dopuszczeniu przekształcenia decydują sprawdzenia kodu, wag, bitów i wydajności.
