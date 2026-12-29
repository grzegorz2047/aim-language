# Dev5 · Co zmienia wynik eksperta na Intel Arc?

[Poprzednia próba](bufor-25.md) wykazała, że podanie wag jako wejść zmienia wynik na Intel Arc 130V, mimo identycznego odtworzenia wag. [Nowy test](../tools/qwen4/probe_matmul.py) izoluje każde mnożenie macierzy i niezależnie uruchamia całą funkcję SwiGLU. Badamy eksperta 136 z warstwy 0 Qwen4 na 16 syntetycznych wektorach. Nie odsłaniamy wyników pośrednich w grafie całego eksperta, bo dodatkowe porty mogą zmienić sposób wykonania.

**Wniosek**. Po wyłączeniu łączenia operatorów DirectML wyniki dla stałych i wejść stały się identyczne. Zmienił się jednak także wynik stałych. Żadne z trzech zmienionych ustawień nie odtworzyło pierwotnego wyniku całej funkcji. Przyjmujemy dotychczasowe kryteria zgodności bitowej z oryginałem i braku spowolnienia.

## Ustawienia DirectML

Dla każdej pary ustawień powstał osobny proces. W każdym wyłączyliśmy optymalizacje ogólne przez `ORT_DISABLE_ALL`. Sterowanie łączeniem przez DirectML wymaga odrębnego przełącznika [ep.dml.disable_graph_fusion](https://github.com/microsoft/onnxruntime/blob/2d924974ef/onnxruntime/core/session/inference_session.cc#L2316-L2356). Profil obejmował wszystkie wykonania i potwierdził GPU. Przy dozwolonej fuzji widzieliśmy `DmlFusedNode`, a po jej wyłączeniu trzy oddzielne `MatMul`, `Sigmoid` i dwa `Mul`.

[disable_metacommands](https://github.com/microsoft/onnxruntime/blob/2d924974ef/onnxruntime/core/providers/dml/dml_provider_factory.cc#L446-L472) steruje możliwością użycia specjalizowanych poleceń sterownika. Kontrolnie wymusiliśmy błąd parsera wartością `invalid_boolean`. Zmiana prawidłowej wartości zmieniła bity obliczeń. Taki test potwierdza wpływ opcji, ale nie identyfikuje instrukcji ani kolejności dodawania wewnątrz sterownika.

| Fuzja | Metakomendy | Różne wartości między stałymi a wejściami na 32 768 | Względny błąd RMS stałych wobec FP64 | Względny błąd RMS wejść wobec FP64 | Stałe zgodne z pierwotnym grafem |
|---|---|---:|---:|---:|---|
| Dozwolona | Dozwolone | 31 528 | 1,83 × 10⁻⁷ | 6,39 × 10⁻⁷ | Tak |
| Dozwolona | Wyłączone | 0 | 8,04 × 10⁻⁷ | 8,04 × 10⁻⁷ | Nie |
| Wyłączona | Dozwolone | 0 | 6,39 × 10⁻⁷ | 6,39 × 10⁻⁷ | Nie |
| Wyłączona | Wyłączone | 0 | 8,04 × 10⁻⁷ | 8,04 × 10⁻⁷ | Nie |

Wszystkie powtórzenia **całej funkcji** w oddzielnych sesjach przy tych samych ustawieniach odtworzyły wynik. Za punkt odniesienia służy graf ze stałymi i obiema opcjami dozwolonymi. Skrót jego wyników odpowiada również wcześniejszej próbie z włączonymi optymalizacjami ORT. Błąd RMS jest ilorazem RMS różnicy i RMS wartości wzorca FP64.

## Pojedyncze mnożenie

Dla macierzy `gate`, `up` i `down` porównaliśmy po jednej kolumnie i po 16 kolumn naraz. Wagi były stałe lub podawane jako wejście. Oprócz `W @ X` sprawdziliśmy równoważne matematycznie `X.T @ W.T` z transpozycją wyniku. Te warianty mogą mieć inny porządek dodawania.

- Dla liczb całkowitych od −8 do 8 wszystkie sumy mieszczą się w zakresie dokładnie reprezentowalnym przez FP32. Wymuszony iloczyn wiersza i kolumny wypełnionych ósemkami daje 131 072 przy szerokości 2048. Druga kontrola wybiera wektorami jednostkowymi kolumny rzeczywistych wag. W czterech konfiguracjach łącznie 3 145 728 wyników obu kontroli odpowiadało wartościom oczekiwanym. Znaki zera porównujemy dodatkowo w testach bitowych między sesjami.
- Dla pojedynczej kolumny, rzeczywistych wag i ustawień domyślnych zmiana stałej na wejście w `W @ X` zmieniła 7623 z 8192 wyników `gate`, 7606 z 8192 `up` i 30 345 z 32 768 `down`. Różnice powstają już w mnożeniu macierzy.
- Po transpozycji wagi dynamiczne i stałe dawały zgodne bity między sobą. Oba warianty różniły się od pierwotnego mnożenia ze stałą.
- Przy 16 kolumnach jednocześnie powtórzyliśmy identyczne wejście osiem razy w tej samej sesji. Z 48 kombinacji sześć dało osiem odmiennych wyników. Wszystkie dotyczyły `W @ X` dla `gate` lub `up` z dozwolonymi metakomendami. Przy włączonej fuzji dotyczyło to wag dynamicznych, przy wyłączonej także stałych. Po wyłączeniu metakomend w tych testach nie było różnic między powtórzeniami.

W oddzielnej próbie `--stability` uruchomiliśmy po pięć procesów na każdą parę ustawień, łącznie 20. W każdym procesie wykonaliśmy osiem powtórzeń w tej samej sesji na wariant. Każdy z sześciu niestabilnych wariantów dał 40 różnych skrótów na 40 wykonań. Każdy z pozostałych 42 powtórzył swój wynik we wszystkich procesach. Cała funkcja SwiGLU po jednej kolumnie również powtórzyła wyniki w obrębie poszczególnych ustawień.

Wyniki zawężają obszar dalszej pracy do ścieżki mnożenia na tej konfiguracji. Nie rozstrzygają jakości odpowiedzi modelu ani powtarzalności innych wersji sterownika. Wnioski dotyczą jednego eksperta i syntetycznych wejść.

## Stałe podane z RAM przy tworzeniu sesji

[Druga próba](../tools/qwen4/probe_bound_expert.py) zachowuje dla DirectML stałe wagi. Wzorzec to ONNX z macierzami osadzonymi w grafie, odtworzonymi przez GGML. AIM niezależnie odtwarza te same wagi z GGUF, porównuje bity i przekazuje macierze przez `SessionOptions.add_external_initializers`. Graf [odwołuje się do buforów po nazwie](../tools/qwen4/external_expert.py). Jedynym wejściem jest aktywacja `x`. Zmiana eksperta wymaga utworzenia kolejnej sesji lub zachowania wcześniej przygotowanej.

Każda z trzech trójek macierzy zajmuje 1,8125 MiB w GGUF i 12 MiB po odtworzeniu w FP32. Zapis grafu zmalał z 12 583 196 B do 418 B. **Te 418 B opisuje graf bez danych wag.** Sesja wciąż potrzebuje 12 MiB stałych. Bufory NumPy i OrtValue współdzielą dane przy wiązaniu na CPU. Nie mierzyliśmy dalszych kopii w ORT i sterowniku.

Obie wersje wykonały na Arc po jednym `DmlFusedNode` na wywołanie. Dla każdej konfiguracji porównaliśmy 16 syntetycznych wejść. Zgadzały się bity wszystkich **1 671 168 wyników FP32** w sesjach profilowanych i wszystkich wyników podczas rozgrzewek oraz 384 kolejnych par pomiarów.

| Warstwa / ekspert | Kolumny | Zgodne FP32 w profilu | Iloraz median czasu z RAM / z grafu w czterech seriach |
|---|---:|---:|---|
| 0 / 136 | 1 | 32 768 | 0,877 · 0,945 · 1,409 · 0,917 |
| 0 / 136 | 16 | 524 288 | 0,976 · 0,892 · 1,084 · 0,982 |
| 8 / 151 | 1 | 32 768 | 1,105 · 0,984 · 1,059 · 1,097 |
| 8 / 151 | 16 | 524 288 | 1,047 · 0,923 · 1,136 · 0,954 |
| 15 / 36 | 1 | 32 768 | 1,098 · 1,068 · 0,849 · 0,979 |
| 15 / 36 | 16 | 524 288 | 1,008 · 0,954 · 1,058 · 1,007 |

W każdej serii utworzyliśmy dwie nowe sesje i rozgrzaliśmy je po jednym wywołaniu. Zmienialiśmy kolejność utworzenia między seriami, a w obrębie serii kolejność wywołań między parami. Mierzyliśmy samo `run` z wymianą danych z hostem. Raport osobno zawiera czas tworzenia sesji. Tabela pomija dekwantyzację, budowę grafu i utworzenie sesji.

W każdym wierszu część serii przekroczyła 1. **Nie potwierdziliśmy braku spowolnienia.** Próba dotyczy funkcji SwiGLU z trzech rzeczywistych ekspertów. Pozostaje do sprawdzenia czas do pierwszego tokenu, dalsza generacja i szczyt pamięci pełnego modelu względem oryginalnego ONNX na tej samej karcie.

## Powtórzenie

W środowisku [próby dev5](bufor-25.md) z ONNX Runtime DirectML 1.24.4 oraz przypiętym GGML uruchom poniższe polecenie z katalogu repozytorium. Raport musi być nowym plikiem poza katalogiem nagrania.

```powershell
python tools/qwen4/probe_matmul.py dist/qwen4/run --output arc-matmul-repeat.json
python tools/qwen4/probe_matmul.py dist/qwen4/run --stability --output arc-stability.json
python tools/qwen4/probe_bound_expert.py dist/qwen4/run --output arc-bound.json
```

W `probe_matmul.py` kod 1 oznacza rozbieżności lub brak powtarzalności. Pełne wyniki pozostają w JSON. Narzędzie zapisuje osobno `changed_vs_paired_fixed` dla tej samej orientacji i partii, `changed_vs_original` względem pojedynczej kolumny ze stałą w danej konfiguracji, `repeat_changed` między sesjami oraz `batches[].changed_vs_first` wewnątrz sesji.

W `probe_bound_expert.py` kod 1 oznacza różne bity, niestabilność lub choć jedną serię wolniejszą od wzorca. Mieszane wyniki mają status `inconclusive`. Oba narzędzia pozostawiają optymalizację wyłączoną.

Oba narzędzia zwracają kod 2 w razie awarii. Jeśli można utworzyć raport, zachowują ukończone próby i oznaczają go jako `complete: false`. Kontrola `--stability` porównuje także skróty między procesami dla tej samej konfiguracji. W pełnym raporcie `batch_stability` podaje liczbę wariantów powtarzalnych i niepowtarzalnych. Różnice względem pierwotnego wyniku i między wagami stałymi a podawanymi na wejściu również wpływają na kod wyjścia.
