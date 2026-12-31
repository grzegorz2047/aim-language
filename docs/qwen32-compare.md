# Porównanie dwóch zapisów Qwen2.5 32B na CPU

To narzędzie uzupełnia [przewodnik po Qwen2.5 32B z wagami IQ1_M](qwen2-iq32.md).

`tools/qwen4/qwen32_compare.py` porównuje dwa zapisy z tej samej maszyny z planem ustalonym przed próbą. Pierwszy zapis pochodzi z llama.cpp, drugi z AIM. Takie porównanie nazywamy tu A/C, a porównanie dwóch uruchomień samego llama.cpp to A/A. Narzędzie korzysta z biblioteki standardowej Pythona 3.10 lub nowszego. Nie wczytuje GGUF i nie uruchamia modelu. Nie ocenia szybkości ani jakości względem BF16.

## Przykład bez modelu

Z katalogu repozytorium wykonaj w PowerShellu poniższe polecenia. Wybierz nowy katalog, ponieważ `example` odmawia nadpisania istniejącego.

```powershell
$pin = python -m tools.qwen4.qwen32_compare example q32-fixture
python -m tools.qwen4.qwen32_compare check q32-fixture/plan.json q32-fixture/reference.json q32-fixture/repeat.json --aa --plan-sha256 $pin
python -m tools.qwen4.qwen32_compare check q32-fixture/plan.json q32-fixture/reference.json q32-fixture/candidate.json --repeat q32-fixture/repeat.json --plan-sha256 $pin
```

Generator zapisuje cztery pliki JSON i wypisuje SHA-256 dokładnych bajtów planu. Przykład ma wymyślone identyfikatory, kompilacje i skróty wyników, `synthetic=true` oraz brak KV. Oczekiwany kod wyjścia obu poleceń sprawdzających wynosi **3**. Dane służą wyłącznie do sprawdzenia wymiany plików. Rzeczywiste pomiary wymagają własnego planu i własnych zapisów.

## Umowa JSON v2

Wersja 2 wymaga podziału prefill i wszystkich wierszy logitów. Nie uzupełniaj braków w starym raporcie przez kopiowanie wyników z innego przypadku. Zapis v1 zostanie odrzucony.

Każdy dokument to UTF-8 bez BOM, najwyżej 16 MiB. Obiekty mają dokładnie wskazane pola. Powtórzone klucze, ułamki lub wartości logiczne w miejsce liczb całkowitych i nieznane pola powodują odmowę. Wszystkie SHA-256 zapisujemy jako 64 małe cyfry szesnastkowe.

### Plan

Zapisz `plan.json` przed próbą, oblicz SHA-256 pliku i przechowuj tę sumę osobno. Podaj ją obu wykonawcom i weryfikatorowi. Zachowaj dokładną postać pliku, łącznie z zakończeniami wierszy. Plik zawiera następujące pola.

| Pole | Znaczenie |
|---|---|
| `schema`, `synthetic` | `"qwen32-cpu-plan-v2"` i wartość logiczna. Dla rzeczywistych danych używaj `false`. |
| `config` | Wspólne ustawienia z tabeli poniżej. |
| `builds` | Obiekt z kluczami `llama.cpp` i `aim`. W planie wyłącznie dla A/A wystarczy `llama.cpp`. W A/C muszą wystąpić różne sumy plików wykonywalnych. Dla każdego podaj `source_sha256` utrwalonej paczki źródeł z łatkami, `executable_sha256` pliku wykonywalnego, `compiler` z wersją i `flags` z opcjami kompilacji. |
| `shared_operators` | Wartość logiczna. Zaznacz `true`, jeśli obie ścieżki A/C współdzielą operatory np. ggml. Taki wynik ma ograniczenie `shared-operators`. |
| `cases` | Niepusta uporządkowana lista przypadków z polami `id`, `prompt`, `prompt_ids`, `steps`, `prefill_chunks` i `kernels`. |

| Pole w `config` | Wartość |
|---|---|
| `gguf_sha256` | `f844733912ba8e3f70f5ad3e95e913f6e65c4803c66578a4adab487ec8e7e334` |
| `index_sha256` | `651c1bd282810badcf1a5ba892cd0b82acc9f70e47aaf1289a3c1ecf2f017b0b` dla kanonicznego TSV tensorów bez dopełnienia |
| `llama_revision` | Pełny identyfikator Git `46974534e211561782ef15fe145db495d09871de` lub pełne 40 cyfr szesnastkowych wersji wstępnej `fd36a77cf…`. W obu zapisach musi być identyczny. |
| `backend`, `host`, `threads` | `"cpu"`, stały identyfikator maszyny z opisem CPU i zestawu instrukcji oraz dodatnia liczba wątków. |
| `context`, `batch`, `ubatch` | 256, dodatni rozmiar paczki i dodatni rozmiar mikropaczki nieprzekraczający rozmiaru paczki. |
| `kv_dtype`, `sampler` | `"f16"` albo `"f32"` dla obu części KV oraz `"greedy"` na ustaloną liczbę kroków. |
| `attention`, `arithmetic` | Dokładne nazwy ustawień uwagi i reguł obliczeń, w tym aktywacje, kolejność redukcji oraz próg zmiany algorytmu prefill. |

### Przypadek i rzeczywisty podział wejścia

Każdy przypadek ma unikalną nazwę `id`, dokładny tekst `prompt` po zastosowaniu szablonu, niepustą listę `prompt_ids` i liczbę generowanych tokenów `steps`. Długość wejścia plus `steps` nie przekracza 256. Wartość zero zarezerwowano dla samego prefill. Pierwsze przewidywanie po wejściu też jest krokiem. Przebieg narzędzia `qwen2_iq_check` z `--steps 8` ma więc tutaj `steps` równe 9. Pary 192 + 64 i 248 + 8 uzyskasz z `--steps 63` i `--steps 7`.

- `prefill_chunks` to lista wywołań wykonawcy. Każde zawiera listę rzeczywistych, kolejnych rozmiarów mikropaczek w tokenach. Każdy rozmiar mieści się w 1…`ubatch`, suma w wywołaniu nie przekracza `batch`, całość pokrywa dokładnie wejście. Przykładowo `[[128,72]]` oraz `[[128],[72]]` to dwa różne harmonogramy dla 200 tokenów. Wszystkie ciągi opisują jedną sekwencję od lewej do prawej.
- `kernels` w planie ma te same klucze co `builds`. Dla każdego wykonawcy zamroź listę identyfikatorów faktycznie wybranej ścieżki obliczeń z wcześniejszego rozpoznania. Jeden identyfikator na mikropaczkę, następnie jeden na każdy krok decode po pierwszym tokenie. Dla `[[128,72]]` oraz `steps=3` są to cztery wpisy. Wskaż warianty operatorów i ustawienia np. repack, tiled MM i wymuszenie wariantu. Identyfikator może wskazywać skrót pełnego śladu wyboru jąder. Sama wartość zmiennej środowiskowej nie dowodzi wyboru jądra.
- Osobno zaplanuj każdą długość i sposób podziału. Wejścia 7, 8 i 9 ze wspólnym początkiem mogą mieć różne wyniki w piątym wierszu. Porównuj zapis każdego z nich z własną referencją dla tych samych identyfikatorów, wywołań, mikropaczek i zadeklarowanych ścieżek. Wspólny prefiks nie uzasadnia przeniesienia wzorca.

### Zapisy wykonawców

Każdy zapis zawiera `schema="qwen32-cpu-run-v2"`, `synthetic`, `run_id`, `role` równą `"llama.cpp"` lub `"aim"`, `plan_sha256`, `config`, `build` danego wykonawcy i `cases`. Wykonawca zapisuje rzeczywiste parametry uruchomienia, identyfikatory z tokenizatora i sumy lokalnych plików. Kopiowanie tych wartości z planu pomija kontrolę konfiguracji. Każde uruchomienie nadaje odrębny `run_id`. Powtórka A/A ma ten sam `build`, `role` równą `llama.cpp` i osobny identyfikator. Samo przemianowanie pliku nie wystarcza.

Każdy przypadek zawiera `id`, `prompt`, `prompt_ids`, `reset=true` po opróżnieniu stanu, zaobserwowane `prefill_chunks`, listę rzeczywistych ścieżek `kernels` danego wykonawcy, listę `prefill_rows` oraz listę `steps` o liczbie pozycji z planu.

Dla każdego tokenu wejściowego zapisz w `prefill_rows` obiekt z trzema polami. Pole `row` to globalny indeks pozycji od zera, także po przejściu do następnej mikropaczki. Pole `argmax` oznacza indeks największego logitu w tej pozycji. Pole `logits_sha256` to SHA-256 jednego kompletnego wiersza w układzie opisanym poniżej. Obliczaj sumę po jednym wierszu. Nie trzeba przechowywać całej macierzy. Suma sklejenia wszystkich wierszy nie zastępuje sum poszczególnych pozycji.

Funkcja `fingerprint_rows(rows)` przyjmuje iterator kolejnych ciągłych buforów bajtów FP32 little-endian i zwraca gotową listę `prefill_rows`. Można używać tego samego bufora wielokrotnie, po każdym pobraniu następnej pozycji. Funkcja odrzuca błędną szerokość, NaN i nieskończoności. Przy remisie wybiera najmniejszy indeks. Liczenie skrótów i argmax wykonuj poza pomiarem czasu.

**Ciąg argmax z prefill nie jest wygenerowanym tekstem.** Przy samym prefill zapisz pustą listę `steps`. Przy generowaniu pierwszym tokenem zostaje wyłącznie zwycięzca ostatniego wiersza wejścia. Kolejne wyniki powstają po podaniu poprzedniego tokenu. Każdy element `steps` ma następujące pola.

| Pole | Reprezentacja |
|---|---|
| `phase`, `input_token` | W kroku 0 `"prefill"` oraz `null`, token i suma logitów muszą odpowiadać ostatniemu elementowi `prefill_rows`. Od kroku 1 `"decode"` oraz dokładny identyfikator wybrany w poprzednim kroku. |
| `active` | Liczba aktywnych pozycji KV po obliczeniu logitów. Długość wejścia plus indeks kroku od zera. |
| `token` | Wybrany identyfikator, tak jak dla wejścia w zakresie 0–152063. |
| `logits_sha256` | SHA-256 wszystkich 152 064 surowych wartości FP32 ostatniego wiersza w kolejności indeksów słownika, little-endian, 608 256 bajtów. Przed softmax i próbkowaniem. |
| `kv_sha256` | SHA-256 aktywnych danych po tym kroku w kolejności [warstwa 0–63, K potem V, głowa KV 0–7, pozycja 0–active−1, składowa 0–127], surowe little-endian w typie z planu, bez dopełnienia. Dla FP16 to `active × 262144` bajtów, dla FP32 dwa razy więcej. Przy braku odczytu wpisz `null`. |
| `trace` | Zwykle `[]`. Przy diagnostyce uporządkowana lista obiektów `{"layer":8,"op":"ffn.down","f32le":"0000803f00000080"}`. Przykład koduje 1 i −0. Pole `layer` przyjmuje 0–63 lub −1 poza warstwami. `f32le` przechowuje surowe bajty FP32 w małych cyfrach hex. Oba wykonania muszą pokrywać te same operacje i rozmiary. |

## Odczyt wyniku

| Kod | `status` | Interpretacja |
|---:|---|---|
| 0 | `matched-records` | Zapisy są zgodne w zadeklarowanym zakresie z pełnym zestawem długości, sumami KV i właściwą referencją. Dla `--aa` jest to wyłącznie zgodność powtórki llama.cpp. |
| 1 | `mismatch` | Pierwsza różnica w kolejności przypadków. Najpierw porównujemy wszystkie wiersze prefill, potem w każdym kroku ślad operacji, KV, logity i token. |
| 1 | `unstable-reference` | Dwa wykonania llama.cpp dały różne obserwacje. Przy `--repeat` pierwsza różnica kontroli jest w `control.first_difference`. Nie wyciągaj wniosków o zgodności AIM. |
| 2 | `invalid` | Błąd danych lub konfiguracji. Diagnostyka trafia na stderr. |
| 3 | `preliminary` | Zgodne dostępne obserwacje z ograniczeniami podanymi w `limitations`. |

Użyj `--aa` do kontroli dwóch uruchomień samego wzorca. Przy porównaniu A/C dostarcz w `--repeat` drugie wykonanie tego samego wzorca z tym samym planem. Bez niego narzędzie zaznaczy `no-reference-repeat`. Wartość `prefill_rows` w wyniku jest liczbą porównanych wierszy. `steps` liczy jedynie kroki generacji, a `kv_compared` kroki ze stanem KV po obu stronach.

Pełny zakres długości obejmuje wejścia 1, 2, 4, 7, 8, 9, 15, 16, 17, 26, 27, 32, 192, 200 i 248 oraz dokładne pary wejście + kroki 32 + 56, 200 + 56, 192 + 64 i 248 + 8. Krótki test, przypadki bez generowania, inna wersja odniesienia, dane syntetyczne lub jakikolwiek brak KV ograniczają wynik. Porównanie obejmuje wszystkie dostępne obustronnie sumy. W szczególności niezgodność samych logitów wystarcza do kodu 1 przy brakującym KV.

Porównywarka sprawdza również spójność pozycji w samym pierwszym zapisie llama.cpp. Dla każdej pozycji porównuje wiersze z identycznym ciągiem `prompt_ids` od początku aż do tej pozycji włącznie. Po pierwszym różniącym się tokenie wejścia dalsze pozycje tej pary nie mają wspólnego prefiksu. Długość całego wejścia i ścieżka jądra mogą się różnić.

Pole `prefix_difference` wskazuje pierwszą znalezioną parę przypadków i wiersz z różnicą skrótu lub zwycięzcy, a `prefix_argmax_difference` osobno pierwszą zmianę zwycięzcy. Kolejność wyznaczają kolejne przypadki planu i pozycje od zera. Każdy przedrostek ma za wzorzec swoje pierwsze wystąpienie. Przy braku obserwowanej różnicy pola są puste (`null`). Nie dowodzi to niezmienności dla niebadanych wejść. Zależność od prefiksu daje ograniczenie `prefix-dependent-reference` i kod 3 nawet przy zgodności obu wykonań z odpowiadającymi im przypadkami. Rzeczywista rozbieżność A/A lub A/C nadal daje kod 1.

`first_difference` podaje przypadek, wiersz prefill lub krok, fazę i różniące się pole. Jedynie zgodnie zapisany ślad pozwala wskazać warstwę, operację, indeks od zera i pierwsze dwa różne wzorce bitów. Z pojedynczych sum nie da się ustalić pierwszego różnego elementu. Dla dużego śladu zapisz w odrębnym planie tylko potrzebne operacje. Pierwsza obserwowana różnica może wystąpić po faktycznym źródle rozbieżności.

Narzędzie kontroluje spójność plików. Wiarygodność producentów raportów i niezależność ich wykonania wymagają oddzielnej kontroli. Zgodność z tym GGUF nie gwarantuje zachowania źródłowych wag BF16.
