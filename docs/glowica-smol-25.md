# Dev6 · Jedna tabela BF16 dla wejścia i wyjścia SmolLM2

W [Dev6.1–6.3](aimonnx-25.md) porównujemy trzy warianty głowicy, sprawdzamy pierwszy blok MLP i uruchamiamy tekst z AIMON.

**Po generacji współdzielona pamięć GPU spadła o około 23,4%, ale kryterium prędkości pozostaje niespełnione.** Przy trzech kontrolach naprzemiennych i czterech wejściach każda tylko 2 z 12 porównań osiągnęły co najmniej szybkość oryginału dla obu miar. Pozostawiamy oryginalną ścieżkę jako domyślną. Podczas ładowania wariant eksperymentalny wymagał większego szczytowego zestawu roboczego.

[Model źródłowy](smol-25.md) to SmolLM2-135M-Instruct, rewizja `12fd25f`. Mierzymy generację na laptopie z Intel Arc 130V, sterownikiem 32.0.101.8860 i ONNX Runtime DirectML 1.24.4. Próbnik działa niezależnie od domyślnego wykonania AIM.

## Jak odtwarzamy wagi

Wszystkie 134 479 872 elementy 211 dużych macierzy oryginalnego eksportu mają 16 zer na końcu reprezentacji FP32. Nie dotyczy to wszystkich stałych grafu. Inny model lub inny eksport mogą wymagać pełnego FP32.

Zmieniamy wyłącznie tabelę 49 152 tokenów po 576 liczb. Przed zapisem [czytnik](../tools/qwen4/smol_body.py) sprawdza każdą wartość tabeli pod kątem skończoności i zerowej dolnej połowy bitów. Przy niespełnieniu tych warunków odrzuca ten wariant. Przechowujemy starsze 16 bitów w układzie transponowanym, bez zaokrąglania. To dokładny zapis BF16, inny niż poprzednia [metoda z potęgami dwójki i FP16](pamiec-smol-25.md).

Przy wejściu odczytujemy kolumnę tokenu. Przy wyjściu dla każdego słowa ze słownika mnożymy 576 składowych ostatniego wektora przez kolejne wagi. W rejestrze przesuwamy 16 bitów w lewo i interpretujemy je jako FP32. Iloczyn i dodawanie wykonujemy z pojedynczym zaokrągleniem w kolejności rosnących indeksów. Równolegle liczymy różne słowa. Nie dzielimy sumy jednego słowa między wątki.

W teście pojedynczego mnożenia na oryginalnej tabeli i jednym losowym wektorze FP32 (`default_rng(42).standard_normal((1,1,576), dtype="f4")`) sekwencyjne `fma` w OpenCL odtworzyło 49 152 z 49 152 wyników DirectML. Osobne mnożenie i dodawanie zmieniły bity 42 768 wyników. Dwie przeplatane sumy z `fma`, dodane na końcu, zmieniły 46 870 wyników. To obserwacja na tym sterowniku i kształcie. Zgodność całej sieci sprawdzamy osobno.

## Podział pracy na GPU

[OpenCL](../tools/qwen4/smol_bf16.py) lub [Direct3D 11](../tools/qwen4/smol_head_d3d11.cpp) obsługuje wspólny bufor 56 623 104 B. Pozostałe 210 mnożeń macierzy i 30 operacji uwagi na krok wykonuje DirectML. W starszym wariancie sam oryginalny graf po optymalizacji ORT zawierał dwie tabele po 113 246 208 B.

Dane między interfejsami GPU przechodzą przez pamięć hosta. W pomiarze prędkości uwzględniamy przesłanie identyfikatorów, odebranie wektorów wejściowych, wymianę końcowego wektora, odczyt logitów i wybór tokenu. [Profil ORT](../tools/qwen4/smol_dispatch.py) obejmuje tylko część DirectML i pomocnicze operacje CPU. Jego czasy to praca hosta z możliwym oczekiwaniem. Nie są czasami wykonania poszczególnych operacji na GPU. Dla oddzielnego programu na GPU weryfikujemy urządzenie, skrót kodu lub biblioteki i liczbę zakończonych wywołań.

Na tym laptopie system i OpenCL zgłosiły jedną kartę Intel Arc 130V. Direct3D wybiera sprzętowy adapter DXGI numer 0 i odrzuca programowy. [Warstwa wywołująca](../tools/qwen4/smol_d3d11.py) sprawdza SHA-256 lokalnej biblioteki przed jej załadowaniem. Na komputerze z kilkoma kartami sam numer 0 w różnych interfejsach nie potwierdza tożsamości karty.

## Skąd różnica zużycia pamięci

Osobne środowisko OpenCL miało wysoki koszt. Po przygotowaniu tabeli i środowiska współdzielona pamięć GPU wynosiła około 196 MB. Dla Direct3D 11 samo urządzenie z dwoma programami obliczeniowymi zajęło 3,31 MB. Po dodaniu tabeli i buforów roboczych odczyty po wykonaniu testowego mnożenia w osobnym procesie wyniosły około 131 MB dla bufora utworzonego z gotowymi danymi, 122 MB dla bufora dynamicznego i 65 MB dla końcowego wariantu. W ostatnim przypadku ten sam bufor pośredni 1 MiB służy do przesyłania 54 fragmentów po kolei przy starcie.

Liczniki Windows mierzą przydziały procesu. Nie ustalamy z nich dokładnego czasu życia każdej kopii w sterowniku. Pamięć GPU i prywatna pamięć procesu częściowo się pokrywają. Nie sumujemy tych oszczędności.

## Wyniki na laptopie

Każdy blok ma cztery świeże procesy w kolejności oryginał, wariant, wariant, oryginał. Każdy proces najpierw profiluje, następnie rozgrzewa i dopiero potem mierzy. Generacja zachłanna zaczyna się od tokenu `Hello` (19556), z nowym współdzielonym buforem KV o pojemności równej liczbie kroków. W obrębie bloku porównujemy skróty wszystkich logitów i wygenerowane identyfikatory również z przebiegów profilowanych i rozgrzewających.

[Porównanie bloków](../tools/qwen4/compare_smol_blocks.py) odrzuca powtórzone identyfikatory i nakładające się pomiary. Sprawdza ustawienia, tożsamość grafów, rozmieszczenie operacji i zgodność wyników. Każdy blok ma taką samą wagę. Zmiany procentowe obliczamy względem oryginału z tego samego bloku. W tabelach 1 MB oznacza milion bajtów.

### Direct3D 11 z przesyłaniem w częściach

Trzy bloki po 32 kroki, po cztery mierzone przebiegi w każdym procesie, razem 72 przebiegi z profilem i rozgrzewką. Wszystkie dały te same tokeny i identyczne skróty logitów.

| Blok | ONNX, tok/s | Wariant, tok/s | Zmiana | Zmiana od drugiego tokenu |
|---|---:|---:|---:|---:|
| 1 | 45,33 | 47,61 | +5,03% | +5,50% |
| 2 | 45,60 | 49,92 | +9,48% | +9,42% |
| 3 | 46,48 | 47,93 | +3,12% | +3,20% |

| Licznik, mediana z trzech bloków | ONNX | Wariant | Mediana zmian w parach |
|---|---:|---:|---:|
| Współdzielona pamięć GPU po generacji | 684,71 MB | 524,09 MB | −23,46% |
| Prywatna pamięć procesu po generacji | 877,13 MB | 749,58 MB | −14,54% |
| Szczyt zestawu roboczego procesu | 1056,45 MB | 1139,64 MB | +7,70% |
| Przygotowanie zweryfikowanych danych | 0,44 s | 1,80 s | +312,71% |
| Utworzenie sesji i zwolnienie danych | 1,28 s | 0,64 s | −49,67% |

Zysk podczas generacji nie usuwa dodatkowego kosztu uruchomienia. W trakcie przygotowania sesji współistnieją macierze FP32 po stronie hosta i zasoby sterownika. Dla krótkiej rozmowy całkowity czas z ładowaniem może być gorszy. Nie włączamy tego wariantu domyślnie. Jeden prompt na jednym sterowniku nie wystarcza do zagwarantowania prędkości i zgodności.

### Odczyt z AIMON i dłuższe wejścia

[Czytnik archiwum](../tools/qwen4/compact_smol.py) zweryfikował strumień 540 345 794 B na podstawie archiwum o rozmiarze 186 367 444 B. Nie zapisywał drugiego pełnego pliku ONNX. Przekazywał macierze do budowy sesji, a tabela trafiła na GPU w 16 bitach. Pozostałe 210 macierzy nadal zajmuje 424 673 280 B w FP32. Stopień kompresji pliku nie określa zużycia pamięci podczas generacji.

[Test kontekstu](../tools/qwen4/probe_smol_context.py) porównał oryginalny graf na DirectML z wariantem odczytanym z AIMON i tabelą na Direct3D 11. W obu sesjach wyłączyliśmy optymalizacje ORT i fuzję DML. Podaliśmy ten sam ustalony cykl identyfikatorów. Pary miały identyczne pojemności KV. Test obejmował 200 pojedynczych wywołań oraz wejścia o długości 5, 64 i 200 tokenów z dwoma dodatkowymi krokami. Dla wejścia długości 5 użyliśmy trzech pojemności KV.

Zgodne były skróty pełnych tablic logitów dla 215 z 215 wywołań. To 489 pozycji wraz ze wszystkimi pozycjami wejścia początkowego, czyli 24 035 328 liczb FP32. W osobnej kontroli najlepszy token każdej ostatniej pozycji zgadzał się z CPU. Test nie obejmuje wszystkich możliwych wejść ani porównania bitowego GPU z CPU.

W pomiarach wydajności z archiwum wróciliśmy do domyślnych ustawień optymalizatora. Trzy bloki po 64 kroki, po trzy pomiary na proces. Wszystkie 60 przebiegów wraz z profilami i rozgrzewkami dało zgodne tokeny i skróty logitów.

| Blok | ONNX, tok/s | AIMON i Direct3D, tok/s | Zmiana | Zmiana od drugiego tokenu |
|---|---:|---:|---:|---:|
| 1 | 47,59 | 45,96 | −3,43% | −3,23% |
| 2 | 44,25 | 44,08 | −0,38% | −0,44% |
| 3 | 45,32 | 47,98 | +5,89% | +5,86% |

Mediana trzech zmian prędkości w parach wyniosła −0,38%. Tylko jeden blok osiągnął co najmniej prędkość oryginału dla obu miar. Równolegle z seriami 32 i 64 kroków na CPU trwały inne prace. Kierunek niewielkich różnic czasu wymaga ponownego sprawdzenia. Serie różniły się też długością generacji. Nie można z nich wywnioskować, że za różnicę w czasie jednego tokenu odpowiada archiwum. Dekompresję kończymy przed pomiarem generacji.

Po 64 krokach mediana pamięci GPU wyniosła 526,18 MB wobec 686,81 MB (−23,39%). Prywatna pamięć procesu wyniosła 796,70 wobec 925,27 MB (−13,91%), a szczyt zestawu roboczego 1137,06 wobec 1065,31 MB (+6,43%). Procenty są medianami zmian w parach. Wartości w MB są medianami dla każdego wariantu osobno. Mediany czasu przygotowania to odpowiednio 3,25 i 0,45 s, tworzenia sesji 0,67 i 1,27 s.

### Kontrola z dwiema sesjami w jednym procesie

[Próbnik naprzemienny](../tools/qwen4/probe_smol_interleave.py) utrzymuje równocześnie oryginalny graf A i wariant B wczytany z AIMON. Każdy start od pojedynczego tokenu obejmuje rozgrzewkę AB oraz pomiary ABBABAAB. To cztery pomiary każdego wariantu dla danego wejścia. Oba warianty mają po 64 kroki. Każdy przebieg zaczyna się z pustym KV. Dwa dodatkowe przebiegi profilujące sprawdzają rozmieszczenie obliczeń i wyniki dla pierwszego wejścia. W tym teście nie porównujemy pamięci ani czasu uruchomienia.

| Początkowy identyfikator | ONNX, tok/s | AIMON i Direct3D, tok/s | Zmiana |
|---|---:|---:|---:|
| 19556 | 42,43 | 41,55 | −2,08% |
| 28 | 46,54 | 41,32 | −11,23% |
| 198 | 43,93 | 42,49 | −3,27% |
| 2316 | 43,56 | 41,01 | −5,85% |

Wszystkie 40 przebiegów dało identyczne tokeny i skróty logitów w obrębie każdego wejścia. Mediana zmian względem poszczególnych oryginałów wyniosła −4,56%. W czasie 42 przebiegów łączne wykorzystanie procesora odczytane przez `GetSystemTimes` mieściło się w zakresie 20,31–75,11% z medianą 37,47%. Pomiar obejmuje również sam test. Cztery pojedyncze tokeny są kontrolą techniczną. Nie reprezentują całej różnorodności rozmów.

W powtórzeniu przy medianie obciążenia CPU 39,93% wszystkie 40 przebiegów ponownie dało zgodne wyniki. Zmiany prędkości w tej samej kolejności wejść wyniosły +0,90%, −7,71%, −4,03% i −3,18%. Mediana wyniosła −3,61%. W obu seriach najmniej korzystne było wejście 28. Nie rozstrzygamy przyczyny na podstawie dwóch prób.

Trzecią kontrolę rozpoczęliśmy po trzech kolejnych pomiarach CPU poniżej 15%, każdy po dwie sekundy. W trakcie kontroli obciążenie całego systemu wyniosło od 19,93% do 55,12% z medianą 32,15%. Część prac innych procesów nadal trwała. Wszystkie 40 przebiegów zachowało zgodność wyników. Mediana zmian prędkości w tej serii wyniosła −1,07%.

| Początkowy identyfikator | ONNX, tok/s | AIMON i Direct3D, tok/s | Zmiana | Mediana obciążenia CPU przy ONNX i wariancie |
|---|---:|---:|---:|---:|
| 19556 | 46,45 | 46,60 | +0,33% | 32,4% i 29,5% |
| 28 | 46,14 | 45,90 | −0,52% | 35,0% i 28,2% |
| 198 | 45,44 | 44,70 | −1,62% | 34,7% i 31,8% |
| 2316 | 43,84 | 42,46 | −3,14% | 31,9% i 27,2% |

Przy różnych warunkach pracy laptopa trzy serie pokazały ten sam problem. Oszczędność pamięci po generacji jest powtarzalna w osobnych procesach, natomiast porównanie czterech wejść nie potwierdziło braku spowolnienia. Nie przypisujemy różnic wyłącznie obciążeniu CPU.

Dodatkowo dla każdej pozycji od 2 do 64 w pierwszej serii wybraliśmy najkrótszy czas z czterech mierzonych przebiegów danego wariantu. Dzieląc 63 przez sumę tych czasów w sekundach, otrzymaliśmy dla B względem A odpowiednio −1,02%, −8,14%, −5,13% i −3,53%. Ta metoda składa najkrótsze zaobserwowane czasy z różnych przebiegów. Nie opisuje rzeczywistej szybkości jednego przebiegu.

W osobnej próbie na tabeli samych jedynek mediana synchronicznego wywołania GPU z Pythona wyniosła 281 µs dla odczytu tokenu (500 pomiarów) oraz 710 µs dla projekcji (200 pomiarów). Każdą funkcję wcześniej wywołaliśmy 10 razy. Pomiary obejmują walidację, pracę urządzenia i odczyt wyników. Nie rozdzielają czasu samego mnożenia od czekania na GPU. Nie mierzą też kosztu przejścia przez DirectML.

### Pozostałe próby

* Oryginalny wariant ze wspólną tabelą FP32 miał po generacji 571,09 MB współdzielonej pamięci GPU i 764,60 MB prywatnej pamięci procesu przy 32 krokach. W dodatkowym bloku z odczytem `GatherND` zmierzyliśmy 571,22 MB i 766,22 MB, przy 47,28 wobec 49,66 tok/s. To oddzielne serie.
* W pierwszym wariancie Direct3D 11 z pełnym przesłaniem przy tworzeniu bufora uzyskaliśmy 589,95 MB współdzielonej pamięci GPU i 816,33 MB prywatnej pamięci procesu. Mediany wyniosły 43,09 wobec 42,27 tok/s w jednym bloku. Dopiero kopiowanie fragmentami obniżyło zużycie obu rodzajów pamięci po generacji poniżej odczytów dla wspólnej tabeli FP32.
* Dwa bloki OpenCL ze sprawdzonymi przedziałami wykonania dały 48 zgodnych przebiegów, 659,59 MB pamięci GPU i około 944 MB prywatnej pamięci procesu. Zmiany tempa wyniosły −1,02% i +31,51%. W drugim bloku mediana oryginału spadła z 63,11 do 46,30 tok/s. Dwie wcześniejsze próby bez znacznika końca dały −1,70% oraz +2,00%. Taki rozrzut nie uzasadnia wniosku o przyspieszeniu. Koszt pamięci procesu był wyższy niż przy ONNX.

## Granice zgodności

* Pojedynczy odczyt i projekcja wymagają jednej sekwencji od 1 do 256 pozycji. W osobnej próbie na GPU sprawdziliśmy odczyty dla 255 i 256 tokenów oraz odmowę dla 257 i 600. W dłuższych scenariuszach trzeba opracować dzielenie wejścia z poprawnymi maskami i stanem KV.
* Instrukcja `mad` w HLSL wymaga kontroli na docelowym sterowniku. Test z pięcioma wektorami zachował resztę 2⁻³⁰, która zniknęłaby po zaokrągleniu pośredniego iloczynu. Test obejmuje również przejście między porcjami po cztery wektory. Wynik nie dowodzi zgodności każdego możliwego iloczynu.
* Środowisko testowe miało jeden fizyczny GPU. Brakuje automatycznej kontroli identyfikatora LUID między DirectML i Direct3D oraz próby wznowienia po utracie urządzenia. Brak zgodności, błąd sterownika lub niedostępność urządzenia wykluczają przyjęcie wyniku.
* Odczyt i projekcja wykorzystują jeden bufor, ale nadal wymagają dwóch synchronizacji z aplikacją na krok. Przed przenoszeniem pozostałych 210 macierzy warto zmierzyć osobno koszt synchronizacji między środowiskami. Równie ważne jest ograniczenie szczytu pamięci podczas tworzenia sesji.

## Odtworzenie

Potrzebne są Windows x64, środowisko Pythona z ONNX, NumPy i ONNX Runtime DirectML, kompilator MinGW-w64 z nagłówkami Windows oraz lokalny plik `$onnx` wskazany w [opisie modelu](smol-25.md). Bibliotekę budujemy ze źródła w nowym katalogu. Zmienna `$archive` wskazuje zweryfikowany plik AIMON z tego samego eksportu. Dla alternatywnej ścieżki OpenCL użyliśmy opcjonalnego PyOpenCL 2026.1.5.

```powershell
$dir = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
$dll = Join-Path $dir.FullName "head.dll"
g++ -O3 -shared -static -static-libgcc -static-libstdc++ tools/qwen4/smol_head_d3d11.cpp -o $dll -ld3d11 -ld3dcompiler -ldxgi -ldxguid
if ($LASTEXITCODE) { throw "Kompilacja nie powiodła się" }
$hash = (Get-FileHash $dll -Algorithm SHA256).Hash.ToLowerInvariant()
python -m tools.qwen4.smol_d3d11 --dll $dll --sha256 $hash --output (Join-Path $dir.FullName "device.json")
if ($LASTEXITCODE) { throw "Niezgodne działanie programu na GPU" }
$probe = "tools/qwen4/probe_smol_ram.py"
$reports = @()
foreach ($block in 1..3) {
    foreach ($id in @("a","b","b2","a2")) {
        $out = Join-Path $dir.FullName "$block-$id.json"
        if ($id.StartsWith("a")) {
            python $probe native --model $onnx --steps 32 --repeats 4 --output $out
        } else {
            python $probe d3d11-head --model $onnx --dll $dll --sha256 $hash --steps 32 --repeats 4 --output $out
        }
        if ($LASTEXITCODE) { throw "Błąd pomiaru $block-$id" }
        $reports += $out
    }
}
python tools/qwen4/compare_smol_blocks.py @reports --output (Join-Path $dir.FullName "blocks.json")
python tools/qwen4/probe_smol_context.py --model $onnx --archive $archive --d3d11-head $dll --sha256 $hash --output (Join-Path $dir.FullName "context.json")
python tools/qwen4/probe_smol_interleave.py --model $onnx --archive $archive --dll $dll --sha256 $hash --steps 64 --output (Join-Path $dir.FullName "interleave.json")
```

Dla pomiaru archiwum ustawiamy w obu wariantach `--steps 64 --repeats 3` i dodajemy `--archive $archive` tylko przy wywołaniach `d3d11-head`. Dla OpenCL używamy `bf16-head` bez opcji biblioteki. [Warianty odczytu FP32](../tools/qwen4/smol_lookup.py) można utworzyć poleceniem `python tools/qwen4/smol_lookup.py $onnx --mode nd --output nd.onnx --report nd.json` i zmierzyć jak [wspólną tabelę](pamiec-smol-25.md). Tryb `flat` może spowodować dodatkową kopię w optymalizatorze ORT. Nie przyjmujemy jego oszczędności bez pomiaru.
