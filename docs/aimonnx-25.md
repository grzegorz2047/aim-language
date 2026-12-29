# AIMONNX · SmolLM2 na Intel Arc, Dev6.1–6.3

W Dev6.7 można uruchomić [oryginał lub opcjonalny układ oszczędny](tekst-smol-25.md) oraz przeprowadzić [szybki test trzech sesji na GPU](szybki-smol-25.md).

Kolejne etapy obejmują [dwie serie pomiarów Dev6.6](serie-smol-25.md) i [odkrywanie funkcji w Dev6.7](funkcje-aimonnx-25.md).

W [Dev6.4 i Dev6.5](warstwa-smol-25.md) porównaliśmy też odtwarzanie grafu oryginalnego ONNX, wykonanie jednej warstwy na GPU i dwa sposoby ładowania wag do DirectML.

**Eksperymentalne uruchomienie tekstu działa bez źródłowego pliku ONNX.** [Program AIMONNX](../tools/qwen4/aimonnx.py) odczytuje sprawdzone archiwum AIMON lub przygotowany obraz AIMMAP. ONNX Runtime DirectML wykonuje nadal 30 warstw transformera. Nasza biblioteka Direct3D 11 obsługuje wspólną tabelę wejścia i wyjścia. Osobna próba MLP opisana poniżej nie zmienia generacji.

Oryginalny ONNX pozostaje domyślną ścieżką. W porównaniu trzech wariantów AIMONNX oszczędzał czas względem poprzedniej głowicy, ale przegrywał z oryginałem na każdym z czterech promptów. Dotyczy to jednego eksportu [SmolLM2-135M-Instruct](smol-25.md), rewizji `12fd25f`, na Intel Arc 130V, sterowniku 32.0.101.8860, Windows x64 i ORT DirectML 1.24.4. Brakuje analogicznego testu na Qwen4.

## Generowanie tekstu

Wymagane są NumPy, ONNX, ONNX Runtime DirectML i do obsługi tekstu lokalny pakiet `tokenizers` (próba na 0.22.1). Zmienne `$onnx`, `$archive` i `$tokenizer` wskazują eksport, jego sprawdzone archiwum oraz oryginalny plik `tokenizer.json`. Do samej generacji z archiwum wystarczą dwa ostatnie pliki i własna biblioteka. Uruchom z katalogu repozytorium w PowerShell z MinGW-w64.

```powershell
$dir = (New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))).FullName
$dll = Join-Path $dir 'head.dll'
g++ -O3 -shared -static -static-libgcc -static-libstdc++ tools/qwen4/smol_head_d3d11.cpp -o $dll -ld3d11 -ld3dcompiler -ldxgi -ldxguid
if ($LASTEXITCODE) { throw 'Błąd kompilacji' }
$hash = (Get-FileHash $dll -Algorithm SHA256).Hash.ToLowerInvariant()
Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json | Set-Content "$dir/driver.json"
python -m tools.qwen4.smol_d3d11 --dll $dll --sha256 $hash --prefetch --output "$dir/device.json"
if ($LASTEXITCODE) { throw 'Niezgodne działanie GPU' }
$text = @('--tokenizer', $tokenizer, '--dll', $dll, '--sha256', $hash, '--prompt', 'The first five prime numbers are', '--steps', '17')
python tools/qwen4/aimonnx.py --archive $archive @text
```

Otrzymana kontynuacja to ` 2, 3, 5, 7, and 11.`. Program przyjmuje surowy tekst bez szablonu czatu, podaje kolejne tokeny promptu i wybiera największy logit. Liczy stałą liczbę kroków i pokazuje tekst do pierwszego EOS. Obsługuje 1–64 nowe tokeny i do 256 wywołań łącznie. Nie wysyła tekstu do sieci. Opcjonalny raport zawiera identyfikatory promptu i wygenerowany tekst.

W celu weryfikacji można dodać `--verify-onnx $onnx --output "$dir/text.json"`. Różnica tokenu lub skrótu pełnego wektora logitów na dowolnej pozycji, również w obrębie promptu, wstrzymuje wyświetlenie tekstu. Zbadaliśmy dwie kontynuacje po 24 tokeny. Dla „The capital of France is” ścieżka z AIMON zgodziła się z oryginałem w 28 krokach, a oddzielne uruchomienie z AIMMAP zwróciło te same wyniki. Dla „The first five prime numbers are” obraz zgodził się z oryginałem w 29 krokach. Zgodność modelu nie weryfikuje prawdziwości wypowiedzi.

Program sprawdza istnienie i rozmiar pliku wskazanego przez `--verify-onnx` przed generacją. Tekst na standardowym wyjściu jest kodowany w UTF-8. Tokenizer może pominąć znaki sterujące. W razie zmiany tekstu przy odkodowaniu wejścia lub obecności tokenów specjalnych (ID 0–16) program wypisuje ostrzeżenie na wyjściu diagnostycznym. Pola `prompt_roundtrip`, `prompt_special_ids` i `skipped_special_ids` w raporcie pozwalają sprawdzić, co trafiło do modelu i które specjalne ID pominięto w wyświetlanej kontynuacji.

## Dev6.1 · Wcześniejsze pobieranie wektora

Dla jednego tokenu drugie wywołanie programu na GPU znajduje największy logit i pobiera wektor zwycięzcy. Jeden odczyt przekazuje logity, identyfikator i wektor. Przy remisie wygrywa niższy indeks. CPU niezależnie sprawdza wybór. Wektor można wykorzystać tylko w następnym kroku i tylko dla zgodnego identyfikatora. Nowa sekwencja unieważnia oczekujący wynik. Wielowierszowe wejścia zachowują zwykłą ścieżkę.

* W izolacji na jednym urządzeniu, dla 16 wektorów z tabeli i 128 pomiarów na wariant, mediana łącznego czasu projekcji, wyboru i odczytu spadła z 1,145 do 1,048 ms (−8,52%). Sama projekcja wzrosła z 0,870 do 1,014 ms, odczyt spadł z 0,241 do 0,013 ms. Mediany etapów nie sumują się do mediany czasu całkowitego.
* Kontrola kontekstu z wyłączonymi optymalizacjami ORT i fuzją DML potwierdziła równość pełnych logitów GPU w 215/215 wywołaniach obejmujących 489 pozycji i 24 035 328 wartości FP32. Przy narzuconych wejściach było 202 trafienia, 13 zwykłych odczytów i 0 błędów wyboru. Porównanie CPU dotyczyło tylko najlepszego tokenu na końcu każdego wywołania.
* Test urządzenia sprawdza wszystkie 54 porcje tabeli, obie połówki słowa, ostatni wiersz, resztę 2⁻³⁰ i remis na indeksach 255 i 256. To kontrole danego sterownika. Nie sprawdziliśmy wznowienia po utracie urządzenia ani zgodności identyfikatorów adaptera przy kilku GPU.

### Porównanie trzech wariantów

A oznacza oryginalny ONNX, B osobną głowicę bez pobierania z wyprzedzeniem, C głowicę z tą funkcją. B i C dzielą sesję oraz bufor na GPU. Dla każdego promptu najpierw wykonaliśmy ABC, następnie wszystkie sześć permutacji trzech wariantów po 64 kroki. Dwa wcześniejsze przebiegi profilujące A i B są poza tym zestawem. W tabeli podajemy mediany tok/s z sześciu przebiegów po rozgrzewce.

| ID wejścia | A | B | C | C wobec A |
|---|---:|---:|---:|---:|
| 19556 | 50,77 | 39,75 | 47,49 | −6,45% |
| 28 | 39,96 | 37,06 | 38,87 | −2,73% |
| 198 | 42,45 | 39,74 | 42,11 | −0,79% |
| 2316 | 42,01 | 39,80 | 40,39 | −3,85% |

84 generacje wraz z rozgrzewką dały zgodne tokeny i skróty logitów. C wykorzystał 1764 gotowe wektory w 1792 odczytach. Mediana zmian po promptach wyniosła +5,41% dla C wobec B i −3,29% dla C wobec A. Po pominięciu pierwszego kroku C wobec A tracił 3,17%. W 19 z 24 osobnych trójek C był wolniejszy od A. Mediana systemowego użycia CPU wyniosła 28,66%. W dwóch wcześniejszych próbach A i C mediana zmiany wyniosła −3,62% z archiwum oraz −7,97% z obrazu. Obciążenie laptopa i kolejność różniły się między seriami, więc różnicy nie przypisujemy sposobowi wczytania.

## Dev6.2 · Rozmiar i pamięć na starcie

Oryginalny ONNX zajmuje 540 345 794 B. Z niego powstało odwracalne archiwum AIMON o rozmiarze 186 367 444 B. Opcjonalny plik startowy AIMMAP zajmuje dodatkowo 483 733 504 B. Jego przygotowanie z archiwum trwało jednorazowo około 15 s na dysku E. Obraz zawiera graf, 210 macierzy FP32 i jedną tabelę BF16 z wyrównaniem do 4096 B. Obraz służy do wielokrotnego otwierania. DML nadal tworzy własne bufory.

[Program budujący obraz](../tools/qwen4/smol_mapped.py) sprawdza zapis odczytem. Do kolejnych otwarć trzeba zachować zaufany skrót z raportu budowy. Przy odczycie kontrolujemy cały plik, graf, kształty, dopełnienie i tabelę. Na Windows uchwyt blokuje równoległy zapis i usunięcie, dopóki istnieją widoki danych. Na innych systemach plik musi pozostać niezmienny podczas użycia. Bibliotekę DLL należy budować z zaufanego źródła.

W trzech blokach ABBA każdy proces miał jedną sesję, 32 kroki, profilowanie, rozgrzewkę i trzy mierzone generacje. Wszystkie 60 przebiegów dało zgodne tokeny i skróty logitów. W jednym z trzech bloków obie miary szybkości osiągnęły poziom oryginału. Poniżej mediany po sześciu osobnych procesach na wariant. MB oznacza milion bajtów.

| Licznik | ONNX | Obraz i wcześniejsze pobranie |
|---|---:|---:|
| Pamięć współdzielona GPU po generacji | 684,71 MB | 524,09 MB |
| Pamięć prywatna procesu po generacji | 877,53 MB | 741,36 MB |
| Zestaw roboczy po generacji | 900,08 MB | 770,49 MB |
| Szczyt prywatnego zobowiązania Windows | 1033,71 MB | 786,57 MB |
| Szczyt zestawu roboczego | 1055,75 MB | 1183,43 MB |
| Przygotowanie | 454 ms | 839 ms |
| Utworzenie sesji | 1340 ms | 719 ms |
| Pierwszy profilowany krok | 354 ms | 324 ms |
| Suma tych trzech czasów w każdym procesie, następnie mediana | 2133 ms | 1923 ms |

Liczniki pamięci zachodzą na siebie. GPU Local pokazał te same wartości co pamięć współdzielona, NonLocal wyniósł zero. Zestaw roboczy obejmuje również strony pliku. Jego szczyt wzrósł o około 128 MB mimo spadku prywatnego zobowiązania. Nie mierzono całej wolnej pamięci systemowej ani uruchomienia Pythona. Suma trzech etapów pomija też m.in. alokację KV poza pętlą kroków. Wyniki nie dowodzą wielokrotnego zmniejszenia RAM.

## Dev6.3 · Pierwszy MLP

[Podgraf kontrolny](../tools/qwen4/smol_mlp.py) oblicza wektory po uwadze i normalizacji dla 16 niezależnych wejść po jednym tokenie. Każde ma świeże KV. Drugi graf wystawia sześć wyników pierwszego MLP. Profil sprawdza wszystkie 48 wywołań trzech mnożeń na GPU. [Osobna biblioteka](../tools/qwen4/smol_mlp_d3d11.cpp) przechowuje trzy macierze w 5 308 416 zamiast 10 616 832 B. Odrzuca się wagi tracące bity przy zapisie BF16. Mnożenia i dodawania nadal używają FP32 w ustalonej kolejności.

| Sposób liczenia sigmoidy | Zmienione wartości sigmoidy z 24 576 | Zmienione wyjścia MLP z 9216 |
|---|---:|---:|
| `1 / (1 + exp(-g))` | 0 | 0 |
| Z rozgałęzieniem względem znaku i `exp(-abs(g))` | 6357 | 4399 |
| Przez `tanh(g / 2)` | 11 400 | 7183 |

W pierwszym wariancie zgodne bitowo były wszystkie 132 096 wartości z etapów gate, up, sigmoid, SiLU, iloczynu i down. Podanie referencyjnego iloczynu do samego down dało 9216/9216 identycznych wartości. Drugi pomiar zwrócił identyczny raport. Równoważność algebraiczna nie zapewnia zgodności bitowej. Przed włączeniem potrzebne są pozostałe warstwy, dłuższe konteksty i test jednej pełnej warstwy z KV bez przenoszenia wyników pośrednich przez CPU. Próba diagnostyczna nie mierzy szybkości ani pamięci całego modelu z własnym MLP.

## Odtworzenie pomiarów

Po przygotowaniu biblioteki i zmiennych jak wyżej użyj pustych ścieżek raportów. Wersja z archiwum sprawdza źródło przez odtworzenie i skrót. Argument pozycyjny budowniczego wskazuje ONNX używany przy budowie bez archiwum.

```powershell
$map = "$dir/smol.aimmap"
python tools/qwen4/smol_mapped.py $onnx --archive $archive --output $map --report "$dir/layout.json"
if ($LASTEXITCODE) { throw 'Błąd obrazu' }
$mapHash = (Get-Content "$dir/layout.json" -Raw | ConvertFrom-Json).mapped.sha256
$image = @('--mapped', $map, '--mapped-sha256', $mapHash)
$head = @('--dll', $dll, '--sha256', $hash)
python tools/qwen4/aimonnx.py @image @text --verify-onnx $onnx --output "$dir/text.json"
python tools/qwen4/probe_smol_context.py --model $onnx --d3d11-head $dll --sha256 $hash @image --prefetch --output "$dir/context.json"
python tools/qwen4/probe_smol_sync.py @image @head --output "$dir/sync.json"
python tools/qwen4/probe_smol_interleave.py --model $onnx @image @head --three --steps 64 --output "$dir/three.json"
$reports = @()
foreach ($block in 1..3) {
    foreach ($id in @('a','b','b2','a2')) {
        $out = "$dir/$block-$id.json"
        if ($id.StartsWith('a')) {
            python tools/qwen4/probe_smol_ram.py native --model $onnx --steps 32 --repeats 3 --output $out
        } else {
            python tools/qwen4/probe_smol_ram.py d3d11-head @image @head --prefetch --steps 32 --repeats 3 --output $out
        }
        if ($LASTEXITCODE) { throw "Niepełny pomiar $block-$id" }
        $reports += $out
    }
}
python tools/qwen4/compare_smol_blocks.py @reports --output "$dir/blocks.json"
$mlp = "$dir/mlp.dll"
g++ -O3 -shared -static -static-libgcc -static-libstdc++ tools/qwen4/smol_mlp_d3d11.cpp -o $mlp -ld3d11 -ld3dcompiler -ldxgi -ldxguid
if ($LASTEXITCODE) { throw 'Błąd kompilacji MLP' }
$mlpHash = (Get-FileHash $mlp -Algorithm SHA256).Hash.ToLowerInvariant()
python tools/qwen4/probe_smol_mlp.py @image --dll $mlp --sha256 $mlpHash --output "$dir/mlp.json"
```
