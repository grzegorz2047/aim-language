# AIMONNX · Dev6.4 i Dev6.5 na Intel Arc

**Oryginalny ONNX pozostaje domyślny.** W próbie na SmolLM2 wariant AIMMAP z samym DirectML zachował wynik i zmniejszył zużycie pamięci GPU po generacji. Stracił jednak 1,83–6,34% szybkości i zwiększył szczyt pamięci procesu. Własna warstwa Direct3D 11 zmienia bity wyniku uwagi przy niepustej historii.

Badaliśmy [SmolLM2-135M-Instruct](smol-25.md), rewizję `12fd25f`, na Intel Arc 130V, sterowniku 32.0.101.8860, Windows x64, Pythonie 3.14, ORT DirectML 1.24.4 i tokenizers 0.22.1. Wyniki dotyczą tego eksportu i urządzenia. Brakuje analogicznego pomiaru dla Qwen4. [Generator tekstu z Dev6.1–6.3](aimonnx-25.md) wciąż ma osobną głowicę D3D11. Poniższe próby są oddzielnymi narzędziami.

## Dev6.4 · Oryginalny graf

[Próba](../tools/qwen4/probe_smol_reference.py) przetwarza cały prompt w jednym wywołaniu. Dla kolejnych tokenów utrzymuje stałe adresy wejść, wyjść i pamięci kluczy i wartości (KV) na GPU. Dla wielotokenowego wejścia używa `gpu_graph_id=-1`. Kroki jednotokenowe mogą odtwarzać graf o ID 0. Pojemność wynosi zawsze 256 pozycji. Warianty `fixed` narzucają wymiary KV już przy tworzeniu sesji.

W oddzielnej sesji profilującej sprawdzamy wykonanie obliczeń na GPU, obecność węzłów w wywołaniach kontrolnych i przy nagrywaniu oraz późniejsze wywołania bez zdarzeń węzłów. To pośredni dowód odtwarzania grafu. Każdy profilowany przebieg musi też zachować wynik. ORT ostrzega o operacjach kształtu na CPU.

[Porównanie](../tools/qwen4/compare_smol_reference.py) czterech konfiguracji oraz oryginału z wejściem i wyjściem na CPU potwierdziło zgodność identyfikatorów i skrótów wszystkich logitów w 65 generacjach, łącznie z rozgrzewką. Jeden proces na konfigurację, pierwsze wejście 32 tokeny, następnie dla każdej długości rozgrzewka i trzy mierzone generacje po 16 kroków. W tabeli są mediany po rozgrzewce. Kolumny odpowiadają długościom promptu.

| Wariant | 1 tok. | 32 tok. | 200 tok. |
|---|---:|---:|---:|
| ONNX, odtwarzanie, tok/s | 104,29 | 101,30 | 97,00 |
| ONNX, odtwarzanie, stałe KV, tok/s | 99,84 | 99,73 | 98,75 |
| ONNX, opcja przechwytywania włączona, zawsze ID −1, tok/s | 94,54 | 54,60 | 52,58 |
| ONNX, odtwarzanie, pierwszy token w ms | 10,43 | 19,71 | 66,76 |
| ONNX, odtwarzanie, p95 kroku w ms | 9,99 | 10,29 | 12,79 |
| AIMON, odtwarzanie, tok/s | 92,19 | 89,82 | 89,23 |
| AIMMAP, odtwarzanie, tok/s | 97,68 | 98,98 | 95,22 |
| AIMMAP, odtwarzanie, stałe KV, tok/s | 96,97 | 96,74 | 96,39 |
| AIMMAP, odtwarzanie, pierwszy token w ms | 11,71 | 20,97 | 84,97 |

Szybkość dekodowania obejmuje 15 kolejnych tokenów. Czas pierwszego tokenu obejmuje kodowanie tekstu, przygotowanie KV, obliczenia oraz odkodowanie tekstu. Pierwsze żądanie w procesie uwzględnia dodatkowo budowę tokenizera i ładowanie modelu po wstępnej kontroli plików. Pomijamy start Pythona i konsolę. Sprawdzanie skrótów wykonujemy po pomiarze. Krótkie serie słabo szacują p95.

W trybach bez przechwytywania obserwowaliśmy około 4 tok/s po pierwszym wejściu 32. W krótszej serii zaczynającej od jednego tokenu było około 40–50 tok/s. Zmieniono też liczbę kroków i powtórzeń. Nie ustaliliśmy przyczyny. Do porównania wybieramy całą, szybką konfigurację ONNX dla danego obciążenia. Nie składamy jej z najlepszych fragmentów różnych przebiegów.

## Dev6.5 · Jedna warstwa bez pośredniego odczytu

[Warstwa 0](../tools/qwen4/smol_layer_d3d11.cpp) wykonuje dziewięć wywołań GPU. Obejmuje normalizację, siedem projekcji z wagami zapisanymi bezstratnie w BF16 dla tego eksportu, obroty RoPE, uwagę grupową (GQA), SwiGLU i dodawanie połączeń rezydualnych. W mierzonym wywołaniu odczytujemy na końcu 576 wartości FP32. Diagnostyka 18 etapów i porównania KV działają osobno.

[Próba warstwy](../tools/qwen4/probe_smol_layer.py) używa dwóch tokenów, 19556 i 28. Prefiks KV pochodzi z jednego przejścia DirectML nad sekwencją identyfikatorów tokenów. Po czterech parach rozgrzewki mierzymy 20 par ze zmienną kolejnością. Podajemy mediany czasu całego wywołania z transferami. Koszt odczytu jednej warstwy nie pozwala przewidzieć czasu pełnego modelu.

| Długość historii | DirectML z odtwarzaniem, µs | D3D11, µs | Pierwsza różnica |
|---:|---:|---:|---|
| 0 | 432,30 | 539,15 | brak |
| 1 | 434,35 | 554,80 | GQA |
| 32 | 497,45 | 731,75 | GQA |
| 64 | 533,00 | 741,15 | GQA |
| 200 | 485,75 | 645,05 | GQA |
| 512 | 591,90 | 778,65 | GQA |

Klucze i wartości były zgodne bitowo we wszystkich przypadkach. Przy niepustym prefiksie żaden z 256 wariantów arytmetyki GQA nie odtworzył pełnego wyniku w żadnym z 10 przypadków. Testy z syntetycznym KV obejmowały również granice 63/64/65. Wstrzymujemy rozszerzenie D3D11 na wszystkie warstwy.

## Dev6.5 · Pełny graf w DirectML

AIMON odtwarza wagi z archiwum. [AIMMAP](../tools/qwen4/smol_mapped_dml.py) mapuje 210 projekcji i odtwarza jedną tabelę FP32 wspólną dla wejścia i wyjścia. Oba warianty uruchamiają wszystkie warstwy w jednej sesji DirectML, bez własnej głowicy. Każdy zachował bity pełnych logitów i identyfikatory w 26 z 26 generacji w dwóch trybach odtwarzania. W obu trybach szybkość AIMMAP była poniżej 99% odpowiadającego mu oryginału dla każdej długości.

Wyniki przy dynamicznych wymiarach KV w osobnych procesach. Pierwsze żądanie podajemy do pierwszego tokenu, pamięć w milionach bajtów. Liczniki zachodzą na siebie.

| Miara | ONNX | AIMON | AIMMAP |
|---|---:|---:|---:|
| Pierwsze żądanie, ms | 1640 | 3735 | 1592 |
| Pamięć współdzielona GPU po żądaniach, MB | 929,1 | 815,4 | 815,4 |
| Prywatna pamięć procesu po żądaniach, MB | 1167,1 | 1063,4 | 1062,6 |
| Szczyt zestawu roboczego procesu, MB | 1241,1 | 1506,9 | 1544,7 |

W dodatkowym przebiegu z `--memory-stages` szczyt zestawu roboczego AIMMAP wzrósł z 703,2 MB po przygotowaniu wag do 1577,2 MB po utworzeniu sesji. Dla AIMON wzrósł z 656,7 do 1495,0 MB. W obu przypadkach później pozostał na tym poziomie. Dla ONNX było to 1060,8 MB po utworzeniu sesji i 1244,9 MB na końcu. Ten pomiar zawęża poszukiwania do budowy sesji. Przyczyna wzrostu wymaga potwierdzenia. Próbki pamięci zakłócają pomiar czasu, więc te raporty są wyłączone z rankingu.

## Jak odtworzyć próby

Użyj zmiennych i zależności z [instrukcji AIMONNX](aimonnx-25.md), w tym nowego katalogu `$dir`, pliku `$map` i zaufanego `$mapHash`. Każde wywołanie tworzy nowy raport. Uruchamiaj próby pojedynczo w PowerShell z katalogu projektu.

```powershell
$probe = 'tools/qwen4/probe_smol_reference.py'
$reports = @()
foreach ($mode in @('capture','fixed-capture','default','fixed')) {
    $reports += "$dir/ref-$mode.json"
    python $probe --model $onnx --tokenizer $tokenizer --stable-io --mode $mode --output "$dir/ref-$mode.json"
    if ($LASTEXITCODE) { throw 'Błąd pomiaru ONNX' }
}
python $probe --model $onnx --tokenizer $tokenizer --mode default --output "$dir/original.json"
python tools/qwen4/compare_smol_reference.py @reports --original "$dir/original.json" --output "$dir/ranking.json"
if ($LASTEXITCODE) { throw 'Niezgodne warianty ONNX' }
foreach ($mode in @('capture','fixed-capture')) {
    $opts = @('--mode', $mode, '--reference', "$dir/ref-$mode.json", '--tokenizer', $tokenizer)
    python $probe @opts --model $onnx --no-replay --output "$dir/control-$mode.json"
    python $probe @opts --archive $archive --output "$dir/archive-$mode.json"
    python $probe @opts --mapped $map --mapped-sha256 $mapHash --output "$dir/mapped-$mode.json"
}
```

Dla diagnozy pamięci dodaj `--memory-stages` i wybierz nową ścieżkę raportu. Jako `--reference` pozostaw zwykły raport ONNX. Do próby jednej warstwy potrzebna jest osobna biblioteka.

```powershell
$layer = Join-Path $dir 'layer.dll'
g++ -O3 -shared -static -static-libgcc -static-libstdc++ tools/qwen4/smol_layer_d3d11.cpp -o $layer -ld3d11 -ld3dcompiler -ldxgi -ldxguid
if ($LASTEXITCODE) { throw 'Błąd kompilacji' }
$hash = (Get-FileHash $layer -Algorithm SHA256).Hash.ToLowerInvariant()
python tools/qwen4/probe_smol_layer.py --dll $layer --sha256 $hash --mapped $map --mapped-sha256 $mapHash --contexts 0 1 32 64 200 512 --capture --scan-gqa --real-kv --output "$dir/block.json"
```

Dla badanej warstwy kod zakończenia 1 oznacza ukończoną próbę z przekroczeniem limitu lub różnicą bitów. Kod 2 oznacza błąd techniczny.

## Warunek 1% i dalsza weryfikacja

Przyjmujemy identyczne tokeny i pełne logity, co najmniej 99% szybkości oraz najwyżej 101% każdej miary czasu i pamięci. Mniejsza pamięć po generacji nie równoważy wyższego szczytu. Żaden wynik pilota nie włącza optymalizacji.

[Analizator](../tools/qwen4/compare_smol_trial.py) ocenia osobno jeden z góry ustalony prompt, model, GPU, liczbę kroków i sposób startu. Wejście do `python tools/qwen4/compare_smol_trial.py trial.json --output decision.json` zawiera `planned_blocks`, `seed` i listę `blocks`. Każdy blok ma dwa niezależne uruchomienia oryginału `A`, `A2` i kandydata `C`. Każde wymaga unikalnego `run_id`, list `tokens`, `logits_sha256` i kompletu 11 pól `metrics` z `METRICS`. Zalecamy również surowe `prompt_ids` i `step_ns`.

Minimum to 30 niezależnych trójek. Analizator wylicza jednostronne granice 95% dla średnich geometrycznych ilorazów, losując całe trójki 10 000 razy. Sprawdza powtarzalność obu kontroli i każdą miarę względem obu oryginałów. Braki lub niepewność oznaczają brak zgody na zmianę. Pilota nie można traktować jako takiej serii. Nie zmierzyliśmy ciągłego szczytu współdzielonej pamięci GPU i nie wykonaliśmy pełnej serii trójek. Następna próba powinna ustalić, jak długo podczas tworzenia sesji pozostają w pamięci wagi zewnętrzne oraz ich kopie.
