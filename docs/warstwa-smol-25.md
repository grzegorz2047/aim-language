# AIMONNX · Dev6.4 i Dev6.5 na Intel Arc

**Oryginalny ONNX pozostaje domyślny.** W próbie na SmolLM2 wariant AIMMAP z samym DirectML zachował wynik i zmniejszył zużycie pamięci współdzielonej GPU po generacji. Wzrósł jednak szczyt zestawu roboczego procesu. Przy dynamicznych wymiarach KV w pierwszej parze procesów AIMMAP dekodował o 1,83–6,34% wolniej. W dodatkowej parze diagnostycznej różnice wyniosły od −0,68% do +1,28%. Tak krótkie serie nie pozwalają ustalić trwałej zmiany szybkości. Własna warstwa Direct3D 11 zmienia bity wyniku uwagi przy niepustej historii.

Badaliśmy [SmolLM2-135M-Instruct](smol-25.md), rewizję `12fd25f`, na Intel Arc 130V, sterowniku 32.0.101.8860, Windows x64, Pythonie 3.14, ORT DirectML 1.24.4 i tokenizers 0.22.1. Wyniki dotyczą tego eksportu i urządzenia. Brakuje analogicznego pomiaru dla Qwen4. [Generator tekstu z Dev6.1–6.3](aimonnx-25.md) wciąż ma osobną głowicę D3D11. Poniższe próby są oddzielnymi narzędziami.

## Dev6.4 · Oryginalny graf

[Próba](../tools/qwen4/probe_smol_reference.py) przetwarza cały prompt w jednym wywołaniu. Dla kolejnych tokenów utrzymuje stałe adresy wejść, wyjść i pamięci kluczy i wartości (KV) na GPU. Dla wielotokenowego wejścia używa `gpu_graph_id=-1`. Kroki jednotokenowe mogą odtwarzać graf o ID 0. Pojemność wynosi zawsze 256 pozycji. Warianty `fixed` narzucają wymiary KV już przy tworzeniu sesji.

W oddzielnej sesji profilującej sprawdzamy wykonanie obliczeń na GPU, obecność węzłów w wywołaniach kontrolnych i przy nagrywaniu oraz późniejsze wywołania bez zdarzeń węzłów. To pośredni dowód odtwarzania grafu. Każdy profilowany przebieg musi też zachować wynik. ORT ostrzega o operacjach kształtu na CPU.

[Porównanie](../tools/qwen4/compare_smol_reference.py) czterech konfiguracji oraz oryginału z wejściem i wyjściem na CPU potwierdziło zgodność identyfikatorów i skrótów wszystkich logitów w 65 generacjach, łącznie z rozgrzewką. Na każdą konfigurację przypadał jeden proces. Po pierwszym żądaniu z 32 tokenami badaliśmy kolejno długości 1, 32 i 200. Dla każdej wykonaliśmy rozgrzewkę i trzy mierzone generacje po 16 kroków. Kolumny odpowiadają długościom promptu. Wiersz po zmianie długości pokazuje pojedynczą rozgrzewkę, pozostałe wiersze pokazują mediany z trzech powtórzeń.

| Wariant | 1 tok. | 32 tok. | 200 tok. |
|---|---:|---:|---:|
| ONNX, odtwarzanie, tok/s | 104,29 | 101,30 | 97,00 |
| ONNX, odtwarzanie, stałe KV, tok/s | 99,84 | 99,73 | 98,75 |
| ONNX, opcja przechwytywania włączona, zawsze ID −1, tok/s | 94,54 | 54,60 | 52,58 |
| ONNX, odtwarzanie, pierwszy token po zmianie długości, ms | 13,61 | 125,25 | 230,15 |
| ONNX, odtwarzanie, pierwszy token przy powtórzeniu, ms | 10,43 | 19,71 | 66,76 |
| ONNX, odtwarzanie, p50 kroku w ms | 9,56 | 9,84 | 10,12 |
| ONNX, zawsze ID −1, p50 kroku w ms | 10,57 | 10,42 | 10,80 |
| ONNX, odtwarzanie, p95 kroku w ms | 9,99 | 10,29 | 12,79 |
| AIMON, odtwarzanie, tok/s | 92,19 | 89,82 | 89,23 |
| AIMMAP, odtwarzanie, tok/s | 97,68 | 98,98 | 95,22 |
| AIMMAP, odtwarzanie, stałe KV, tok/s | 96,97 | 96,74 | 96,39 |
| AIMMAP, odtwarzanie, pierwszy token przy powtórzeniu, ms | 11,71 | 20,97 | 84,97 |

Szybkość dekodowania i percentyle dotyczą 15 kroków po przetworzeniu promptu. Po 32 tokenach pierwszy z tych kroków trwał przy ID −1 od 125,84 do 128,94 ms, a przy odtwarzaniu od 9,84 do 10,29 ms. Ten krok wyjaśnia większość różnicy między 54,60 a 101,30 tok/s. Dla samych 14 dalszych kroków mediany wyniosły odpowiednio 95,73 i 101,28 tok/s (+5,80% przy odtwarzaniu). Po 200 tokenach było to 93,34 i 98,47 tok/s (+5,50%). To obliczenie pomocnicze. W głównym porównaniu zachowujemy wszystkie kroki. Przy 15 krokach p95 odpowiada najdłuższemu z nich.

Czas pierwszego tokenu obejmuje kodowanie tekstu, przygotowanie KV, obliczenia i odkodowanie tekstu. Pierwsze żądanie w procesie uwzględnia też budowę tokenizera i ładowanie modelu. Pomijamy start Pythona i konsolę. Skróty logitów liczymy po pomiarze. Czas kontroli plików modelu zależy od wariantu, co opisujemy przy wynikach startu poniżej.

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

Klucze i wartości były zgodne bitowo we wszystkich przypadkach. W raporcie `dx65-block4` z KV uzyskanym z tokenów pierwsza różnica przy niepustym prefiksie wystąpiła w GQA we wszystkich 10 przypadkach. Dla domyślnego trybu GQA 0 różniło się od 306 do 529 z 576 wartości. Największa różnica bezwzględna wyniosła 2,682209 × 10⁻⁷ (historia 512, token 19556). **Tylko dla pierwszej różniącej się wartości** każdego przypadku zapisano oba wzorce bitowe. Dzieliło je od 1 do 7 jednostek ostatniego miejsca FP32 (ULP). Raport nie pozwala obliczyć maksymalnej odległości w ULP dla całego wektora ani wskazać operacji odpowiedzialnej za zmianę.

[Skan GQA](../tools/qwen4/probe_smol_layer.py) sprawdził 256 ustawień. W każdym przypadku ustawienia `i` i `i XOR 2` dały tę samą liczbę różniących się wartości. Bit o masce 2 wybiera w shaderze dzielenie lub mnożenie przez odwrotność. Po zgrupowaniu pozostaje 128 par i 120 różnych sekwencji liczników dla 10 przypadków. Same liczniki nie rozstrzygają, czy pełne wektory w parach były identyczne. Żadne ustawienie nie uzyskało zgodności bitowej przy niepustym prefiksie. Testy z syntetycznym KV obejmowały również granice 63/64/65. Wstrzymujemy rozszerzenie D3D11 na wszystkie warstwy.

## Dev6.5 · Pełny graf w DirectML

AIMON odtwarza wagi z archiwum. [AIMMAP](../tools/qwen4/smol_mapped_dml.py) mapuje 210 projekcji i odtwarza jedną tabelę FP32 wspólną dla wejścia i wyjścia. Oba warianty uruchamiają wszystkie warstwy w jednej sesji DirectML, bez własnej głowicy. Każdy zachował bity pełnych logitów i identyfikatory w 26 z 26 generacji w dwóch trybach odtwarzania.

Zmiana mediany szybkości dekodowania AIMMAP względem ONNX dla tej samej długości i konfiguracji KV wyniosła `100 × (tok/s AIMMAP ÷ tok/s ONNX − 1)`. Każdy wiersz pochodzi z oddzielnej pary procesów.

| Porównanie | 1 tok. | 32 tok. | 200 tok. |
|---|---:|---:|---:|
| Dynamiczne KV, `screen3` i `map1` | −6,34% | −2,29% | −1,83% |
| Stałe KV, `screen3` i `map1` | −2,88% | −3,00% | −2,39% |
| Dynamiczne KV, diagnostyka `stages1` | −0,68% | −0,09% | +1,28% |

W pierwszych dwóch parach szybkość AIMMAP była poniżej 99% oryginału dla każdej długości. W dodatkowej parze `stages1` przy dynamicznych KV ONNX osiągnął kolejno 99,90, 99,72 i 99,20 tok/s, a AIMMAP 99,23, 99,62 i 100,47 tok/s. Pokazujemy rozrzut, bez łączenia serii diagnostycznej z główną.

Poniżej wyniki przy dynamicznych wymiarach KV z `screen3`, `archive1` i `map1`. Pierwsze żądanie miało 32 tokeny. **Czasy startu obejmują różny zakres pracy.** Dla ONNX sprawdzenie SHA-256 zakończono przed uruchomieniem zegara. Dla AIMON i AIMMAP weryfikacja odbywała się podczas ładowania, w mierzonym czasie. Pole `scope` w tych historycznych raportach błędnie wyłączało kontrolę pliku z pomiaru dla wszystkich wariantów. Bez osobnych czasów weryfikacji nie da się na tej podstawie ustalić, który wariant startował szybciej. Pamięć podajemy w milionach bajtów. Liczniki zachodzą na siebie.

| Miara | ONNX | AIMON | AIMMAP |
|---|---:|---:|---:|
| Kontrola SHA-256 modelu w czasie startu | poza pomiarem | w pomiarze | w pomiarze |
| Start do pierwszego tokenu, ms | 1639,80 | 3734,58 | 1592,00 |
| Pamięć współdzielona GPU po żądaniach, MB | 929,1 | 815,4 | 815,4 |
| Prywatna pamięć procesu po żądaniach, MB | 1167,1 | 1063,4 | 1062,6 |
| Szczyt zestawu roboczego procesu, MB | 1241,1 | 1506,9 | 1544,7 |

W dodatkowym przebiegu z `--memory-stages` szczyt zestawu roboczego AIMMAP wzrósł z 703,2 MB po przygotowaniu wag do 1577,2 MB po utworzeniu sesji. Dla AIMON wzrósł z 656,7 do 1495,0 MB. W obu przypadkach później pozostał na tym poziomie. Dla ONNX było to 1060,8 MB po utworzeniu sesji i 1244,9 MB na końcu. Ten pomiar zawęża poszukiwania do budowy sesji. Przyczyna wzrostu wymaga potwierdzenia. Próbki pamięci zakłócają pomiar czasu, więc te raporty są wyłączone z rankingu.

## Dev6.5 · Odczyt wag przez ONNX Runtime

Po konsultacji z Claude’em na busie sprawdziliśmy, czy szczyt pamięci zależy od sposobu przekazania wag przy tworzeniu sesji. [Narzędzie](../tools/qwen4/smol_external_dml.py) przepisuje sprawdzony AIMMAP na standardowy graf ONNX z jedną tabelą FP32 dla wejścia i wyjścia oraz zewnętrznymi wagami. 211 macierzy ma jawne przesunięcia w pliku. ONNX Runtime otwiera plik bezpośrednio. W czasie inferencji ten wariant nie potrzebuje AIMMAP ani biblioteki D3D11.

Pliki zajmują łącznie 540 357 624 B, o 11 830 B więcej niż oryginalny eksport. To dodatkowa kopia do uruchamiania. Archiwum AIMON zajmuje 186 367 444 B. Na Windows podczas prób trzymamy uchwyty blokujące równoległy zapis i usunięcie obu plików. Używaj zaufanego katalogu lokalnego i zachowaj skrót zwrócony przez program budujący pliki.

W pomiarze etapów szczyt zestawu roboczego po utworzeniu sesji wynosił 838,9 MB, po wszystkich żądaniach 1134,2 MB. To dużo mniej niż 1577,2 MB z mapowanymi widokami. W pierwszej serii w kolejności ONNX, kandydat, kandydat, ONNX (ABBA) wszystkie 52 generacje zachowały bity. Szczyt zestawu roboczego spadł o 9,28%, a użycie pamięci GPU po generacji o 12,24%. W tej serii tylko kandydat miał weryfikację plików w czasie startu. Po wykryciu tej asymetrii wydzieliliśmy koszt weryfikacji modelu w obu wariantach jako `model_verification_ns` i ponowiliśmy pomiar.

W drugiej serii ABBA wszystkie 52 generacje znów zachowały bity, ale wynik czasowy pierwszej serii się nie powtórzył. Tabela pokazuje mediany z dwóch procesów na wariant dla dynamicznych wymiarów KV i odtwarzania grafu. Każdy proces przekazuje medianę z trzech ciepłych przebiegów danego promptu.

| Miara | ONNX | Wagi z pliku | Zmiana |
|---|---:|---:|---:|
| Dekodowanie po 1 tokenie, tok/s | 89,20 | 83,00 | −6,94% |
| Dekodowanie po 32 tokenach, tok/s | 91,09 | 85,58 | −6,06% |
| Dekodowanie po 200 tokenach, tok/s | 89,75 | 82,70 | −7,85% |
| Pamięć współdzielona GPU po żądaniach, MB | 929,1 | 815,4 | −12,24% |
| Szczyt zestawu roboczego, MB | 1245,8 | 1132,8 | −9,07% |
| Szczyt prywatnego zobowiązania, MB | 1219,9 | 1106,4 | −9,31% |
| Start po weryfikacji do pierwszego tokenu, ms | 2056 | 1515 | −26,29% |
| Start z doliczoną weryfikacją modelu, ms | 2591 | 4576 | +76,59% |

Dla porównania w pierwszej serii szybkość dekodowania różniła się o +0,22%, +0,63% i +0,31% względem oryginału. W drugiej serii samo sprawdzenie plików kandydata trwało 5659 i 463 ms. Uwzględniamy oba pomiary. Równolegle trwały prace na CPU. Dwie krótkie serie pokazują powtarzalny kierunek zmiany pamięci i dużą zmienność czasu. Nie rozstrzygają przyczyny spowolnienia. Nie spełniają warunku dopuszczenia.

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

Wariant z wagami odczytywanymi bezpośrednio przez ORT i kolejność ABBA w czterech nowych procesach można odtworzyć poniższymi poleceniami. Budowa plików odbywa się jednorazowo poza pomiarem.

```powershell
$bundle = "$dir/external"
python tools/qwen4/smol_external_dml.py --mapped $map --mapped-sha256 $mapHash --directory $bundle --report "$dir/external.json"
if ($LASTEXITCODE) { throw 'Błąd zapisu lub sprawdzania wag' }
$bundleHash = (Get-Content "$dir/external.json" -Raw | ConvertFrom-Json).sha256
foreach ($id in @('a1','b1','b2','a2')) {
    $sourceArgs = if ($id.StartsWith('a')) {
        @('--model', $onnx)
    } else {
        @('--external', $bundle, '--external-sha256', $bundleHash, '--reference', "$dir/a1.json")
    }
    python $probe @sourceArgs --stable-io --tokenizer $tokenizer --mode capture --output "$dir/$id.json"
    if ($LASTEXITCODE) { throw 'Błąd pomiaru lub rozbieżność z kontrolą' }
}
```

## Warunek 1% i dalsza weryfikacja

Przyjmujemy identyczne tokeny i pełne logity, co najmniej 99% szybkości oraz najwyżej 101% każdej miary czasu i pamięci. Mniejsza pamięć po generacji nie równoważy wyższego szczytu. Żaden wynik pilota nie włącza optymalizacji.

Od Dev6.6 [analizator surowych trójek](../tools/qwen4/compare_smol_trial.py) nie przyznaje `pass` na podstawie samych wyników dwóch kontroli ONNX (`A`, `A2`) i kandydata (`C`). Takie dane nie potwierdzają tożsamości wariantów, kolejności i niezależności procesów ani pokrycia pomiaru pamięci GPU. Nawet przy spełnieniu granic statystycznych wynik pozostaje `inconclusive`.

W opisanych próbach Dev6.4 i Dev6.5 dysponujemy punktowymi odczytami pamięci GPU. Nie mierzyliśmy jej ciągłego szczytu ani nie wykonaliśmy pełnej serii niezależnych trójek. Metodykę Dev6.6 przedstawia [opis pilotażu](pilot-smol-25.md).
