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

## Jak odtworzyć poszukiwania

Uruchom w katalogu źródłowym z nowymi nazwami wyników. Ostatnie polecenie czyta też dane tensorów. Dla modelu z zewnętrznymi wagami wymaga ich lokalnej kopii.

```sh
python tools/qwen4/aimonnx_patterns.py model.onnx --output grupy.json
python tools/qwen4/aimonnx_roles.py model.onnx --output role.json
python tools/qwen4/audit_aimonnx_roles.py model.onnx --output proby.json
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

### Dwa sposoby zapisania tej samej rodziny operacji

Pierwsze reguły znalazły w AMD 40 SiLU i 20 RMS, a w tlwu żadnego z tych wzorców. Obejrzeliśmy połączenia w obu grafach i dopisaliśmy dwie reguły oparte na portach operatorów z domeny `com.microsoft`.

| Wzorzec | tlwu | AMD | Sprawdzane połączenie |
|---|---:|---:|---|
| `stateful_delta_path` | 30 | 30 | Wyjście danych 0 z CausalConvWithState, opcjonalne Transpose, wejście 0 GatedDeltaNet, wyjście 0 przez Reshape do wejścia 0 GatedRMSNorm |
| `gated_expert_path` | 40 | 40 | Wyjście 0 z MoEPacked lub QMoE i wyjście 0 z MatMulNBits trafiają odpowiednio do portów 0 i 1 GatedAdd, z obecnym trzecim wejściem |

Rozpoznaliśmy miejsce połączenia wyników ekspertów z drugą projekcją. Wewnętrzny algorytm operatora dostawcy i jego zgodność numeryczna pozostają do sprawdzenia. Zbadaliśmy pliki `model_int8kv.onnx` z tlwu, rewizja `6d6475a478d7f07b6e49521d65fde45dcb771162`, oraz `text.onnx` z AMD, rewizja `ddd740721c058a6cb261f39b37251c7f224fc874`. Badanie Qwen4 dotyczy metadanych. Oba grafy posłużyły do opracowania reguł.

[Audyt](../tools/qwen4/audit_aimonnx_roles.py) wykonał po cztery próby z ziarnem 250607. Zmieniał nazwy, kolejność niezależnych węzłów i obie rzeczy jednocześnie. Po powrocie do pierwotnych indeksów liczba zmienionych przypisań i lokalnych wzorców była zerowa we wszystkich czterech grafach językowych. W liniowym przykładzie fields nie było alternatywnej kolejności, więc wynik łączny to `null`.

## Współużycie i kompresja

[Audyt danych](../tools/qwen4/aimonnx_sharing.py) porównuje dostępne stałe głównego grafu z kontrolą typu, wymiarów i bajtów, również po transpozycji macierzy. Zakresy już współdzielone nie generują dodatkowych oszczędności. W obu układach SmolLM2 sprawdziliśmy po 276 tensorów o ładunku 540 157 200 B. **Dodatkowe usuwalne kopie i transpozycje zajmowały 0 B.** Tabela 49 152 × 576 w FP32 zajmuje 113 246 208 B. W oryginale odczytujemy wiersze i transponujemy tabelę dla projekcji. C przechowuje ją w odwrotnym układzie i zmienia kolejność osi pobranych wektorów. Zmiana pracy wykonawcy może zmniejszyć użycie RAM mimo braku drugiej kopii w źródłowych wagach. Nie przeprowadziliśmy porównania bajtów pełnych wag Qwen4.

## Kiedy warto trenować sieć

W konsultacji UAMB #1562–1568 Claude przedstawił pilotaż małej sieci z 32 neuronami. Wynik wynosił 100% po podziale warstw jednego modelu oraz około 6–27% po odłożeniu całego grafu. Nazwy eksporterów nie były ujednolicone, a dwa grafy pochodziły z jednej rodziny. To ostrzeżenie przed przeciekiem między podobnymi przykładami i różnicą słowników. Nie znamy jeszcze jakości na nowych rodzinach.

Proponowany eksperyment oddziela **wybór granic funkcji** od **nadania nazwy**. Przygotujemy ręcznie sprawdzone przykłady ze wspólnym słownikiem i klasą „nie wiem”. Wszystkie eksporty i warianty jednej rodziny zostaną w tym samym zbiorze. Na rodzinie wyłączonej z treningu porównamy reguły, słownik podpisów i małą sieć na anonimowym grafie. Dla granic zmierzymy odsetek poprawnych fragmentów i pokrycie. Dla nazw zmierzymy makro-F1, błędne pewne wskazania oraz odsetek odpowiedzi. Każda sugestia pozostanie opcjonalna. O dopuszczeniu przekształcenia decydują sprawdzenia kodu, wag, bitów i wydajności.
