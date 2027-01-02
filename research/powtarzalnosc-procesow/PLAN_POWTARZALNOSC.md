# Plan badania powtarzalności międzyprocesowej i lokalizacji pierwszej rozbieżnej warstwy (Track 4)

**Status:** Zamrożony przed pomiarem (pre-committed protocol)  
**Odniesienie w mapie rozwoju:** `ROADMAP.pl.md`, punkt 9 (*„Wyjaśnić problem z powtarzalnością”*) oraz sekcja *„Gdzie zatrzymaliśmy próby”*, wiersz 77 (*„Wybór bloków do dokładniejszego zapisu. Dwa procesy dały różne wyniki dla pierwszej trójki tekstów.”*).  
**Zakres:** Wyłącznie syntetyczne sieci AIM `.multi.aim` + `.aimdata` kompilowane przez rzeczywisty parser `aim_lang.net.multi.read_multi` do grafu ONNX i uruchamiane w `onnxruntime.InferenceSession` (`CPUExecutionProvider`). Brak prawdziwych modeli LLM, brak zmian w repozytorium git.

---

## 1. Pytania badawcze

1. **P1 (Zimne vs ciepłe wywołanie w tym samym procesie):** Czy w czystej, kanonicznej ścieżce `AIM .multi.aim -> read_multi -> ONNX -> ORT (CPUExecutionProvider)` wywołanie `#1` daje bitowo identyczne (`0 ULP`) tensory pośrednie i logity jak kolejne wywołania `#2, #3, #4` na tej samej sesji ORT i tym samym wejściu?
2. **P2 (Powtarzalność między świeżymi procesami OS):** Czy wywołanie `#1` w `K = 12` niezależnych, świeżych procesach systemu operacyjnego (zarówno w trybie ścisłej izolacji `python -I -B`, jak i przy jawnie sterowanym `PYTHONHASHSEED = 0, 1, ..., 11` w `python -s -P -B`) daje bitowo identyczne (`0 ULP`) wyniki na wszystkich warstwach i dla wszystkich trzech syntetycznych tekstów?
3. **P3 (Wpływ konfiguracji wątków i optymalizacji grafu ORT):** Czy zmiana liczby wątków (`intra_op=1, inter_op=1` vs `intra_op=4, inter_op=1`) lub poziomu optymalizacji grafu (`ORT_DISABLE_ALL` vs `ORT_ENABLE_ALL`) wprowadza rozbieżność numeryczną w syntetycznej 4-warstwowej sieci SwiGLU, a jeśli tak — w której warstwie pojawia się ona jako pierwsza i ile wynosi w ULP?
4. **P4 (Skuteczność narzędzia diagnostycznego na znanych usterkach):** Czy funkcja lokalizacji `locate_first_divergent_layer` w 100% trafnie (`3/3`) wskazuje dokładnie zaszczepioną pierwszą rozbieżną warstwę/etap dla trzech kontrolowanych klas usterek:
   - `(a)` `unseeded_set_tiebreak` — niedeterministyczne rozstrzyganie remisów w wyborze precyzji bloków przez kolejność iteracji po zbiorze `set` zależną od `PYTHONHASHSEED` (model incydentu z `ROADMAP.pl.md`, wiersz 77),
   - `(b)` `stateful_first_call_drift` — stanowy dryf pierwszego wywołania (`#1` różne od `#2..#4`) zaszczepiony w warstwie `L = 2`,
   - `(c)` `reordered_reduction_ulp_drift` — przestawienie kolejności sumowania FP32 wstrzykujące `1–4 ULP` w warstwie `L = 1` i propagujące w dół grafu?

---

## 2. Syntetyczna sieć testowa (4 warstwy `.multi.aim` + selektor precyzji bloków)

- **Wejścia grafu `.multi.aim`:**
  - `x: [f32; 3, 8, 32]` — ustalona, deterministyczna paczka 3 syntetycznych tekstów (odpowiednik *„pierwszej trójki tekstów”*), po 8 tokenów, wymiar modelu `d = 32` (`seed = 20270102`).
  - `block_hi_prec: [i64; 4]` — binarny wektor wyboru precyzji dla bloków warstw `L0..L3` (`1` = pełne wagi FP32, `0` = wagi grubo skwantowane 4-bitowo z symetryczną skalą kolumnową, wybierane wewnątrz grafu operatorem ONNX `Gather` + `Equal` + `Where`).
  - `l2_state_bias: [f32; 1, 1, 32]` — jawny wektor stanu warstwy `L = 2`; w trybie kanonicznym jest **zawsze** zerowy (`0.0`) we wszystkich wywołaniach `#1..#4`, natomiast w usterce `(b)` przyjmuje niezerowy dryf zimnego startu wyłącznie w wywołaniu `#1`.
- **Architektura:** 4 residualne bloki SwiGLU (`d = 32`, `H = 64`) z wariantem precyzji `fp32` / `coarse_q4` w każdej warstwie oraz projekcja końcowa `lm_head: [32, 48]`.
- **Jawne wyjścia grafu `.multi.aim` (5 tensorów):**
  `layer_0: [f32; 3, 8, 32]`, `layer_1: [f32; 3, 8, 32]`, `layer_2: [f32; 3, 8, 32]`, `layer_3: [f32; 3, 8, 32]`, `logits: [f32; 3, 8, 48]`.
- **Weryfikacja integralności:** Plik `.aimdata` ma zamrożony skrót `SHA-256` w nagłówku `weights "..." sha256 "..."`, kompilowany wyłącznie przez `aim_lang.net.multi.read_multi(..., inspect=False)` (pełna walidacja `onnx.checker.check_model` i `shape_inference` w trybie ścisłym).

---

## 3. Ustalony z góry budżet prób i uwaga o CPython `-I` vs `PYTHONHASHSEED`

- **Budżet międzyprocesowy:** `K = 12` świeżych podprocesów systemu operacyjnego na wariant badania.
- **Budżet wewnątrzprocesowy:** `M = 4` kolejne wywołania tej samej sesji ORT (`#1, #2, #3, #4`) na identycznym wejściu w każdym podprocesie (łącznie `48` wywołań na wariant).
- **Ważna uwaga techniczna o flagach CPython:**
  - Flaga `python -I` (tryb izolowany) implikuje `-E` (ignorowanie zmiennych środowiskowych `PYTHON*`), więc w trybie `python -I -B` interpreter **ignoruje** zmienną `PYTHONHASHSEED` i dla każdego procesu losuje losowe ziarno haszowania z entropii OS (co nadal różnicuje procesy, ale nie jest deterministycznie odtwarzalne po wartości `0..11`).
  - Flagi `python -s -P -B` zapewniają identyczną izolację ścieżek (`-s`: brak user-site, `-P`: brak dopisywania katalogu skryptu/CWD do `sys.path`, `-B`: zakaz zapisu `.pyc`), ale **respektują** jawne `PYTHONHASHSEED = 0, 1, ..., 11` oraz `PYTHONDONTWRITEBYTECODE=1`.
  - **Protokół wykonuje oba reżimy:**
    1. `K = 12` świeżych procesów `python -I -B` (ścisła izolacja, losowe ziarna entropii OS) w teście kanonicznym i w macierzy ORT,
    2. `K = 12` świeżych procesów `python -s -P -B` z deterministycznie narzuconym `PYTHONHASHSEED = 0, 1, ..., 11` zarówno w teście kanonicznym (potwierdzenie `0 ULP` na wszystkich 12 ziarnach), jak i w teście usterki `(a)` `unseeded_set_tiebreak` (oraz dodatkowa weryfikacja usterki `(a)` pod `python -I -B`).
- **Macierz konfiguracji ORT (`CPUExecutionProvider`, każda uruchamiana w świeżym procesie `python -I -B`):**
  - `C1_1t_noopt`: `intra_op_num_threads=1`, `inter_op_num_threads=1`, `ORT_DISABLE_ALL`
  - `C2_1t_opt`: `intra_op_num_threads=1`, `inter_op_num_threads=1`, `ORT_ENABLE_ALL`
  - `C3_4t_noopt`: `intra_op_num_threads=4`, `inter_op_num_threads=1`, `ORT_DISABLE_ALL`
  - `C4_4t_opt`: `intra_op_num_threads=4`, `inter_op_num_threads=1`, `ORT_ENABLE_ALL`
- **Zakaz przedłużania budżetu:** Po wyczerpaniu `K = 12` procesów i `M = 4` wywołań na wariant bieg zostaje zakończony. Nie powtarzamy pomiarów z powodu „nieciekawego” wyniku.

---

## 4. Kryteria zgodności bitowej (`0 ULP`) i rozbieżności

Dla każdej pary tensorów `(A, B)` o tym samym kształcie i typie:

1. **Zgodność bitowa (`bitwise_identical == True`):**
   - Dla `float32`: każdy element ma identyczną 32-bitową reprezentację IEEE-754 little-endian (`A.view(np.uint32) == B.view(np.uint32)`), co jednocześnie gwarantuje `max_ulp_f32 == 0`, `max_abs_diff == 0.0`, identyczny skrót `SHA-256` surowych bajtów oraz brak rozbieżności znaku zera (`+0.0` vs `-0.0`).
   - Dla tensorów całkowitych (`int64`, np. `block_precision_mask`): identyczne bajty (`np.array_equal(A, B)`), `max_abs_diff == 0.0`, identyczny skrót `SHA-256`.
2. **Rozbieżność (`bitwise_identical == False`):**
   - Dowolna różnica kształtu, typu, surowych bitów (w tym `+0.0` vs `-0.0` mimo `max_ulp_f32 == 0`), dowolne `max_ulp_f32 >= 1`, `max_abs_diff > 0.0` lub niezgodność wartości niefinitywnych (`NaN`/`Inf`).
3. **Definicja metryki `max_ulp_f32`:**
   - Dla skończonych wartości `float32` mapujemy bity ze znakiem na monotoniczny porządek `int64`: `ordered(bits) = (-2^31 - bits)` dla `bits < 0` oraz `bits` dla `bits >= 0`, a następnie liczymy `max(abs(ordered(A) - ordered(B)))`.

---

## 5. Kontrakt lokalizacji pierwszej rozbieżnej warstwy

Funkcja `locate_first_divergent_layer(trace_ref, trace_cand)` przyjmuje uporządkowany ślad tensorów od najwcześniejszego do najpóźniejszego etapu:
- Pełny ślad potoku: `[("block_precision_mask", ...), ("layer_0", ...), ("layer_1", ...), ("layer_2", ...), ("layer_3", ...), ("logits", ...)]`, gdzie indeksy logiczne to kolejno `-1, 0, 1, 2, 3, 4`.
- Ślad samej sieci ONNX: `[("layer_0", ...), ("layer_1", ...), ("layer_2", ...), ("layer_3", ...), ("logits", ...)]`, gdzie indeksy to `0, 1, 2, 3, 4`.

Zwraca dokładną 6-krotkę (`DivergenceLocation`, kompatybilna z krotką pozycyjną):
```
(layer_idx, tensor_name, max_ulp_f32, max_abs_diff, first_flat_index, bitwise_identical)
```
- Gdy wszystkie etapy są bitowo identyczne: `(None, None, 0, 0.0, None, True)`.
- Gdy istnieje rozbieżność: zatrzymuje się na **najwcześniejszym** etapie z `bitwise_identical == False` i zwraca jego indeks, nazwę tensora, `max_ulp_f32` (`int` dla `f32`, `None` dla typów nie-`f32` lub niezgodnych), `max_abs_diff`, indeks pierwszego różniącego się elementu w widoku spłaszczonym (`first_flat_index`) oraz `False`.

---

## 6. Reguła werdyktów (w tym obowiązkowe „nierozstrzygnięte”)

Wnioski zapisane z góry przed wykonaniem pomiarów:

| Warunek obserwowany w budżecie `K = 12`, `M = 4` | Werdykt dla syntetycznego potoku AIM+ORT | Werdykt dla historycznego incydentu z `ROADMAP.pl.md:77` |
|---|---|---|
| Czysty tryb kanoniczny osiąga `0 ULP` i `bitwise_identical=True` w `12/12` procesach (`-I -B` i `-s -P -B`) oraz `4/4` wywołaniach w każdym procesie | **`POTWIERDZONO_BIT_EXACT`** (brak spontanicznej rozbieżności w syntetycznym AIM+ORT w budżecie `K = 12`) | **`nierozstrzygnięte`** — czysty syntetyczny potok nie odtworzył samoistnie rozbieżności w budżecie `K = 12`; ustalenie przyczyny historycznego biegu wymaga uruchomienia narzędzia lokalizacyjnego na rzeczywistym skrypcie wyboru bloków (za zgodą właściciela) |
| W czystym trybie kanonicznym wystąpi co najmniej 1 rozbieżność (`>= 1` bit lub `>= 1 ULP`) w którymkolwiek z `K = 12` procesów lub `M = 4` wywołań | **`ROZBIEZNOSC_ODTWORZONA`** — natychmiast raportujemy pierwszą rozbieżną warstwę z `locate_first_divergent_layer`, numer procesu/ziarna i konfigurację ORT | **`HIPOTEZA_RUNTIME_POTWIERDZONA_SYNTETYCZNIE`** — znaleziona warstwa wyznacza bezpośredni punkt dalszej naprawy w AIM/ORT |
| Różnice pojawiają się wyłącznie pomiędzy odmiennymi konfiguracjami ORT (`intra_op=1` vs `4` lub `DISABLE_ALL` vs `ENABLE_ALL`), przy `0 ULP` w obrębie jednej konfiguracji | **`BIT_EXACT_W_RAMACH_KONFIGURACJI_DRYF_MIEDZY_KONFIGURACJAMI`** — raportujemy pierwszą rozbieżną warstwę i dokładny `max_ulp_f32` między konfiguracjami | **`nierozstrzygnięte`** (chyba że dwa procesy z incydentu różniły się konfiguracją wątków/optymalizacji) |
| Którykolwiek z 3 kontrolowanych wstrzykiwaczy usterek (`a`, `b`, `c`) nie odtworzy się w budżecie `K = 12` lub zostanie zlokalizowany w innej warstwie niż zaszczepiona (albo dla `(c)` `max_ulp_f32` w `layer_1` wyjdzie poza `[1, 4]`) | **`AWARIA_NARZEDZIA_DIAGNOSTYCZNEGO`** — blokada użycia na prawdziwym modelu do czasu naprawy | **`nierozstrzygnięte`** |

---

## 7. Oczekiwane wyniki kontrolowanych testów wstrzykiwania usterek (3/3)

1. **`unseeded_set_tiebreak` (usterka a):**
   - W budżecie `K = 12` (`PYTHONHASHSEED = 0..11`, `python -s -P -B`) co najmniej 2 procesy wybierają różne maski precyzji dla zremisowanych bloków `(L0, L1)`.
   - `locate_first_divergent_layer` zwraca dokładny etap selektora `(-1, "block_precision_mask", ...)` na pełnym śladzie oraz `(0, "layer_0", ...)` na śladzie 5-tensorowym sieci, a w `logits` różnią się wszystkie 3 syntetyczne teksty (`texts_diverged == 3/3`).
2. **`stateful_first_call_drift` (usterka b):**
   - W każdym z `K = 12` procesów (`python -I -B`) wywołanie `#1` różni się od `#2`, natomiast `#2 == #3 == #4` są bitowo identyczne (`0 ULP`).
   - `locate_first_divergent_layer(call_1, call_2)` zwraca dokładnie `(2, "layer_2", ...)` przy zachowaniu `0 ULP` w `layer_0` i `layer_1`, z propagacją do `layer_3` i `logits`.
3. **`reordered_reduction_ulp_drift` (usterka c):**
   - Czyste przestawienie nawiasowania sumowania FP32 w `layer_1` (ten sam plik `.aimdata`, te same wagi bit-w-bit) daje `0 ULP` w `layer_0`, dokładnie `1 <= max_ulp_f32 <= 4` w `layer_1`, oraz lokalizację `(1, "layer_1", max_ulp_f32 in 1..4, ...)` z naturalną propagacją przez `layer_2`, `layer_3` i `logits`.
