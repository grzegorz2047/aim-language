# Dev6.74 · Porównanie zapisów CPU Qwen2.5-32B-Instruct IQ1_M

`tools/qwen4/qwen32_compare.py` porównuje dwa zapisy z tej samej maszyny z zatwierdzonym planem Q1. Pierwszy zapis pochodzi z llama.cpp, drugi z AIM. Narzędzie korzysta z biblioteki standardowej Pythona 3.10 lub nowszego. Nie wczytuje GGUF i nie uruchamia modelu. Nie ocenia szybkości ani jakości względem BF16.

## Przykład bez modelu

Z katalogu repozytorium wykonaj w PowerShellu poniższe polecenia. Wybierz nowy katalog, ponieważ `example` odmawia nadpisania istniejącego.

```powershell
$pin = python -m tools.qwen4.qwen32_compare example q32-fixture
python -m tools.qwen4.qwen32_compare check q32-fixture/plan.json q32-fixture/reference.json q32-fixture/candidate.json --plan-sha256 $pin
```

Generator zapisuje trzy pliki JSON i wypisuje SHA-256 dokładnych bajtów planu. Przykład ma wymyślone identyfikatory, kompilacje i skróty wyników, `synthetic=true` oraz brak KV. Oczekiwany kod wyjścia drugiego polecenia wynosi **3**. Dane służą wyłącznie do sprawdzenia wymiany plików. Rzeczywiste pomiary wymagają własnego planu i własnych zapisów.

## Umowa JSON v1

Każdy dokument to UTF-8 bez BOM, najwyżej 16 MiB. Obiekty mają dokładnie wskazane pola. Powtórzone klucze, ułamki lub wartości logiczne w miejsce liczb całkowitych i nieznane pola powodują odmowę. Wszystkie SHA-256 zapisujemy jako 64 małe cyfry szesnastkowe.

### Plan

Zapisz `plan.json` przed próbą, oblicz SHA-256 pliku i przechowuj tę sumę osobno. Podaj ją obu wykonawcom i weryfikatorowi. Zachowaj dokładną postać pliku, łącznie z zakończeniami wierszy. Plik zawiera następujące pola.

| Pole | Znaczenie |
|---|---|
| `schema`, `synthetic` | `"qwen32-cpu-plan-v1"` i wartość logiczna. Dla rzeczywistych danych używaj `false`. |
| `config` | Wspólne ustawienia z tabeli poniżej. |
| `builds` | Obiekt z kluczami `llama.cpp` i `aim`. Dla każdego podaj `source_sha256` utrwalonej paczki źródeł z łatkami, `executable_sha256` pliku wykonywalnego, `compiler` z wersją i `flags` z opcjami kompilacji. |
| `cases` | Niepusta uporządkowana lista obiektów. Każdy ma unikalną nazwę `id`, dokładny tekst `prompt` po zastosowaniu szablonu, niepustą listę `prompt_ids` i dodatnią liczbę odpowiedzi tokenowych `steps`. Długość wejścia plus `steps` nie przekracza 256. |

| Pole w `config` | Wartość |
|---|---|
| `gguf_sha256` | `f844733912ba8e3f70f5ad3e95e913f6e65c4803c66578a4adab487ec8e7e334` |
| `index_sha256` | `651c1bd282810badcf1a5ba892cd0b82acc9f70e47aaf1289a3c1ecf2f017b0b` dla kanonicznego TSV tensorów bez dopełnienia |
| `llama_revision` | Pełny identyfikator Git `46974534e211561782ef15fe145db495d09871de` lub pełne 40 cyfr szesnastkowych wersji wstępnej `fd36a77cf…`. W obu zapisach musi być identyczny. |
| `backend`, `host`, `threads` | `"cpu"`, stały identyfikator maszyny z opisem CPU i zestawu instrukcji oraz dodatnia liczba wątków. |
| `context`, `batch`, `ubatch` | 256, dodatni rozmiar paczki i dodatni rozmiar mikropaczki nieprzekraczający rozmiaru paczki. |
| `kv_dtype`, `sampler` | `"f16"` albo `"f32"` dla obu części KV oraz `"greedy"` na ustaloną liczbę kroków. |
| `attention`, `arithmetic` | Dokładne nazwy ustawień uwagi i reguł obliczeń, w tym aktywacje, kolejność redukcji oraz próg zmiany algorytmu prefill. |

### Zapisy wykonawców

Każdy zapis zawiera `schema="qwen32-cpu-run-v1"`, `synthetic`, `role` równą `"llama.cpp"` lub `"aim"`, `plan_sha256`, `config`, `build` danego wykonawcy i `cases`. Wykonawca zapisuje rzeczywiste parametry uruchomienia, identyfikatory z tokenizatora i sumy lokalnych plików. Kopiowanie tych wartości z planu pomija kontrolę konfiguracji.

Każdy przypadek zawiera `id`, `prompt`, `prompt_ids`, `reset=true` po opróżnieniu stanu i listę `steps` o liczbie pozycji z planu. W kroku 0 przetwarzamy całe wejście. W kroku i > 0 podajemy token wybrany w kroku i − 1. Krok zawiera następujące pola.

| Pole | Reprezentacja |
|---|---|
| `active` | Liczba aktywnych pozycji KV po obliczeniu logitów. Długość wejścia plus indeks kroku od zera. |
| `token` | Wybrany identyfikator, tak jak dla wejścia w zakresie 0–152063. |
| `logits_sha256` | SHA-256 wszystkich 152 064 surowych wartości FP32 ostatniego wiersza w kolejności indeksów słownika, little-endian, 608 256 bajtów. Przed softmax i próbkowaniem. |
| `kv_sha256` | SHA-256 aktywnych danych po tym kroku w kolejności [warstwa 0–63, K potem V, głowa KV 0–7, pozycja 0–active−1, składowa 0–127], surowe little-endian w typie z planu, bez dopełnienia. Dla FP16 to `active × 262144` bajtów, dla FP32 dwa razy więcej. Przy braku odczytu wpisz `null`. |
| `trace` | Zwykle `[]`. Przy diagnostyce uporządkowana lista obiektów `{"layer":8,"op":"ffn.down","f32le":"0000803f00000080"}`. Przykład koduje 1 i −0. Pole `layer` przyjmuje 0–63 lub −1 poza warstwami. `f32le` przechowuje surowe bajty FP32 w małych cyfrach hex. Oba wykonania muszą pokrywać te same operacje i rozmiary. |

## Odczyt wyniku

| Kod | `status` | Interpretacja |
|---:|---|---|
| 0 | `matched-records` | Zapisy są zgodne w zadeklarowanym zakresie z pełnym zestawem długości, sumami KV i właściwą referencją. |
| 1 | `mismatch` | Pierwsza różnica w kolejności przypadków i kroków. Najpierw porównujemy ślad operacji, potem KV, logity i token. |
| 2 | `invalid` | Błąd danych lub konfiguracji. Diagnostyka trafia na stderr. |
| 3 | `preliminary` | Zgodne dostępne obserwacje z ograniczeniami podanymi w `limitations`. |

Pełny zakres długości obejmuje wejścia 1, 2, 4, 7, 8, 9, 15, 16, 17, 26, 27, 32, 192, 200 i 248 oraz dokładne pary wejście + kroki 32 + 56, 200 + 56, 192 + 64 i 248 + 8. Krótki test, inna wersja odniesienia, dane syntetyczne lub jakikolwiek brak KV ograniczają wynik. Porównanie obejmuje wszystkie dostępne obustronnie sumy. W szczególności niezgodność samych logitów wystarcza do kodu 1 przy brakującym KV.

`first_difference` podaje przypadek, krok, fazę i różniące się pole. Jedynie zgodnie zapisany ślad pozwala wskazać warstwę, operację, indeks od zera i pierwsze dwa różne wzorce bitów. Z pojedynczych sum nie da się ustalić pierwszego różnego elementu. Dla dużego śladu zapisz w odrębnym planie tylko potrzebne operacje. Pierwsza obserwowana różnica może wystąpić po faktycznym źródle rozbieżności.

Narzędzie kontroluje spójność plików. Wiarygodność producentów raportów i niezależność ich wykonania wymagają oddzielnej kontroli. Zgodność z tym GGUF nie gwarantuje zachowania źródłowych wag BF16.
