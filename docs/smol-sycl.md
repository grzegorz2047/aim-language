# SmolLM2 na życzenie w SYCL

[English](en/smol-sycl.md)

Ten eksperymentalny program służy do lokalnego uzupełniania tekstu modelem SmolLM2-135M-Instruct. Używa zachłannego wyboru tokenów, bez szablonu czatu. Domyślne polecenie AIM nadal używa ONNX. Dla SYCL trzeba jawnie wybrać [sycl_smol.py](../tools/qwen4/sycl_smol.py).

## Aktualizacja do Dev6.71

**Ustaw nowy katalog wynikowy `WORK` i ponownie uruchom `build` oraz `prepare` z tej samej wersji źródeł.** Program odrzuca starą bibliotekę, pakiet `smol-sycl-1` i zestawy złożone z dwóch wersji. Nie usuwa ani nie nadpisuje starych plików. Opcja `--unverified-build` nie służy do migracji.

Podczas generowania model przechowuje na karcie jedną tablicę słownika w formacie AIM A. Ta sama tablica służy do odczytu tokenów tekstu wejściowego i kolejnych kroków generowania. Głowica wylicza wynik dla każdego możliwego następnego tokenu bezpośrednio ze spakowanych kafli 8 × 64. Biblioteka zawiera wyłącznie wariant b z Dev6.70. Nie wymaga nowej opcji. W trakcie `generate` pełna gęsta kopia słownika nie powstaje ani w RAM, ani na karcie.

## Przed rozpoczęciem

* Wymagany jest Windows x64, Intel Arc 130V (8 GB) ze sterownikiem Windows 32.0.101.8860, identyfikowanym w SYCL jako 1.15.38308. Inne urządzenie lub sterownik oznacza odmowę. Program podaje wtedy przykładowe polecenie ONNX.
* Zainstalowany lokalnie kompilator DPC++ 7.2.1 oraz Visual Studio 2022 z narzędziami C++ x64 i Windows SDK. Do próby użyto MSVC 14.44.35207 i SDK 10.0.26100.0. Cztery biblioteki uruchomieniowe z katalogu `bin` są sprawdzane według sum w [sycl_build.py](../tools/qwen4/sycl_build.py).
* Python x64. Przygotowanie wymaga NumPy, ONNX i safetensors, a generowanie wymaga NumPy i tokenizers. Test na GPU korzystał z Pythona 3.14, NumPy 2.5.5 i tokenizers 0.22.1. Tylko porównanie i oryginalne polecenie wymagają ONNX Runtime DirectML 1.24.4. Narzędzie nie instaluje pakietów ani nie pobiera plików.
* Oryginalny lokalny plik FP32 `model.onnx` o SHA-256 `1e790f1d6fac94097a6516ed1f07c29049097271d536d538562cd31ffc011a71` i odpowiadający mu `tokenizer.json` o SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`.

## Trzy polecenia

Otwórz **x64 Native Tools Command Prompt for VS 2022** w katalogu głównym repozytorium i wybierz środowisko Pythona. Dostosuj przykładowe ścieżki do lokalnych plików. Ustaw `WORK` na nowy katalog. Sprawdź powodzenie każdego polecenia przed następnym.

**Sprawdzona kompilacja.** Domyślnie program wymaga sumy DLL potwierdzonej w 109 przypadkach. Opcje `-ffile-prefix-map=<katalog źródeł>=.` i `-Xlinker /Brepro` usuwają wpływ ścieżki źródeł i znacznika czasu na wynik. W spisie zamiast ścieżki występuje symbol `<source>`. Inna wersja kompilatora, MSVC albo SDK może dać inną sumę.

Końcowy katalog i nazwa DLL mogą zawierać polskie znaki. Kompilator pracuje w katalogu tymczasowym o ścieżce ASCII. Program próbuje go utworzyć obok docelowej DLL, następnie w systemowym katalogu tymczasowym. Jeśli oba miejsca są niedostępne lub mają znaki spoza ASCII, ustaw `TMP` i `TEMP` na istniejący zapisywalny katalog o ścieżce ASCII.

Podczas generowania zmienne `UR_ADAPTERS_FORCE_LOAD`, `UR_ADAPTERS_SEARCH_PATH` i `UR_ENABLE_LAYERS` muszą być nieustawione. Ich obecność mogłaby zmienić używany sterownik lub dołączyć dodatkowe warstwy. W razie odmowy użyj czystej sesji konsoli.

~~~bat
set "BIN=E:\dpcpp\bin"
set "SRC=E:\models\SmolLM2-135M-Instruct"
set "MODEL=%SRC%\onnx\model.onnx"
set "WORK=E:\smol-run-v2"
set "DLL=%WORK%\smol.dll"
set "W=%WORK%\weights"
set "CLI=tools\qwen4\sycl_smol.py"

python "%CLI%" build --dll "%DLL%" --runtime-dir "%BIN%"
python "%CLI%" prepare --model "%MODEL%" --tokenizer "%SRC%\tokenizer.json" --weights "%W%"
python "%CLI%" generate --dll "%DLL%" --runtime-dir "%BIN%" --weights "%W%" --prompt "The river flows" --steps 32
~~~

1. `build` zapisuje DLL i plik `smol.dll.json` w formacie `smol-sycl-build-v2` z wersją kompilatora, opcjami oraz sumami źródeł, biblioteki i czterech bibliotek uruchomieniowych. Zachowaj źródła w repozytorium, a spis obok DLL. Opcje `-ffp-contract=off -fno-fast-math` chronią zgodność wyników FP32.
2. `prepare` odczytuje oryginalny ONNX bez sesji wykonawczej. Ten sam koder pakuje 210 macierzy do `tiles.aiproj` i słownik do `extra.bin` za skalami i tablicą RoPE. Przygotowanie używa tymczasowych tablic w RAM. Program sprawdza sumy wag i tokenizatora według stałych w [sycl_prepare.py](../tools/qwen4/sycl_prepare.py), po czym udostępnia cały katalog z plikiem `manifest.json` w formacie `smol-sycl-2`.
3. `generate` wczytuje sprawdzone wagi porcjami. Przed pierwszą odpowiedzią wykonuje trzy kroki kontrolne względem wzorca ONNX dla każdej używanej szerokości paczki. Dla wejść 1–32 stosuje 8, dla dłuższych 16. Dla projekcji `down` liczby łańcuchów redukcji wynoszą kolejno 1, 16, 8, 2 i 1 dla długości 1, 2–4, 5–16, 17–32 i 33–256. Ten wybór paczki jest regułą eksperymentalną. Nie zmierzono optimum dla wszystkich długości.

Jeśli świadomie testujesz własną, zaufaną DLL o innej sumie, możesz jawnie podać `--unverified-build`. Ostrzeżenie na stderr i status `unverified-build` w raporcie wskazują brak pełnego audytu. Ta opcja nie wyłącza sprawdzania spisów, plików, środowiska, urządzenia ani wzorców.

## Kilka tekstów i porównanie

~~~bat
python "%CLI%" generate --dll "%DLL%" --runtime-dir "%BIN%" --weights "%W%" --prompt "The river flows" --prompt "W małym ogrodzie za domem rosną" --steps 32 --check-original --model "%MODEL%" --report "%WORK%\answers.json"
~~~

Każdy `--prompt` zaczyna z pustą pamięcią KV. Podaj niepusty tekst i 1–64 kroki (domyślnie 32). Liczba tokenów wejścia + kroki − 1 musi wynosić najwyżej 256. Program odrzuca zbyt długi tekst. Liczy wszystkie kroki, a wypisuje tekst do pierwszego EOS, bez EOS. Tryb i komunikaty idą na stderr, odpowiedzi na stdout. Wybierz nową nazwę raportu. Raport zawiera identyfikatory tokenów wejściowych i odpowiedzi, więc traktuj go jak treść zapytania.

`--check-original --model` uruchamia osobny proces DirectML po zamknięciu modelu SYCL. Dla każdego tekstu porównuje identyfikatory wejścia, tokeny odpowiedzi oraz sumy logitów ostatniej pozycji w każdym kroku. Osobny proces ma łącznie 120 sekund na wszystkie teksty. Po przekroczeniu limitu, błędzie procesu lub niezgodności program nie wypisuje żadnej odpowiedzi i nie tworzy raportu wynikowego. W zwykłym użyciu pomiń oba argumenty.

## Powrót do oryginalnego ONNX

~~~bat
python tools\qwen4\generate_smol.py --model "%MODEL%" --tokenizer "%SRC%\tokenizer.json" --prompt "The river flows" --steps 32
~~~

To polecenie wymaga co najmniej dwóch kroków. Żadne ustawienie AIM nie wymaga przywracania.

## Dev6.71 · Biblioteka ze spakowanym słownikiem

Dwie kompilacje z różnych katalogów źródeł i do osobnych katalogów wynikowych dały identyczne biblioteki (862 720 bajtów) i identyczne pliki `smol.dll.json`.

| Plik lub część pakietu | SHA-256 |
|---|---|
| `smol.dll` | `7a54dfabe0bff15c887557a15894dae63b297d4bb7b07cfa9384ae2ff17aa667` |
| `weights/manifest.json` | `41cb97b2cfe796e6aecc6c4ca53ea4cd791ab2dfb8418f2e83e516997e0bdffc` |
| Słownik AIM A w `extra.bin` (43 208 960 bajtów) | `0f0977c90910a970c39cf7923030aad0ab242ee81961aec01b880e95a44c1c27` |

W niezależnej próbie na tym laptopie jednorazowe `prepare` dla Dev6.71 osiągnęło około 851 MiB pamięci procesu. Koder używa tymczasowych tablic w RAM. Przy tworzeniu pakietu nie uruchamia DLL. Podczas generowania na karcie znajduje się jeden spakowany słownik. Funkcja kontrolna `tied_columns` odczytuje do 256 kolumn naraz i służy wyłącznie do audytu. Polecenie `generate` jej nie wywołuje.

Próba z 30 grudnia 2026 r. na Intel Arc 130V dotyczy powyższej DLL `7a54dfab…` i pakietu `smol-sycl-2`.

* Wszystkie 49 152 kolumny odczytane na karcie zgadzały się bitowo z gęstym wzorcem. W 109 ze 109 przypadków (5939 kroków) uzyskano bitową zgodność z zapisanymi wynikami ONNX DirectML dla tokenów, pełnych logitów wejścia, logitów i aktywnej pamięci KV po każdym kroku. Szczyt procesu audytowego wyniósł 679,55 MiB.
* Polecenie `generate --check-original` dla wejść o długości 17, 8 i 201 tokenów potwierdziło zgodność identyfikatorów wejścia, tokenów i ostatnich wierszy logitów z osobnym procesem ONNX. Zwykłe `generate` dla 32, 200 i 10 tokenów, bez ONNX, osiągnęło szczyt **600,02 MiB** przy limicie poniżej 700 MiB. Oba polecenia wykonały po 56 kroków dla każdego tekstu bez `--unverified-build`.
* Po dwóch parach rozgrzewkowych porównano sześć naprzemiennych par nowych procesów z poprzednią DLL `fe3cf24d…` opisaną poniżej. Najniższy szczyt poprzedniej wersji wyniósł 648,05 MiB, a najwyższy nowej 637,07 MiB. Różnica **10,98 MiB** przekroczyła wymagane 10 MiB. Mierzono szczyt zbioru roboczego w całym okresie życia procesu, z buforami kontrolnymi.
* W tej próbie dla obu długości (32 i 200 tokenów) szybkość generowania spełniła ustalony próg 97% szybkości poprzedniej biblioteki. Oceniano średnią geometryczną stosunków szybkości dla 55 tokenów po pierwszym. W trzech oknach obciążenie CPU przekroczyło 40%. Zgodnie z planem par obciążenie zapisywano informacyjnie i uwzględniono wszystkie sześć par.

Nie przeprowadzano dla tej biblioteki serii pomiarów szybkości względem ONNX. Szczyt zbioru roboczego procesu i współdzielona pamięć GPU mogą obejmować te same strony. Nie sumuj tych wartości.

## Archiwum · Seria 6.62 z gęstym słownikiem

Wyniki poniżej dotyczą wyłącznie wcześniejszej biblioteki o SHA-256 `fe3cf24d280d4e9b0690238ab8982989c95733879f1bd33993b4ce1ee6d59e01`. Na jednym laptopie z Intel Arc 130V w jednej serii porównano ją z dwiema kontrolami ONNX DirectML. Dla każdej długości generowano 56 tokenów. Tabela podaje średnie geometryczne dla rozgrzanego modelu oraz najwyższe szczyty procesów w 12 ważnych trójkach.

| Pomiar | Tokeny wejścia | ONNX DirectML | SYCL z gęstym słownikiem |
|---|---:|---:|---:|
| Tokeny na sekundę po pierwszym tokenie | 32 | 100,05 i 99,40 | 133,48 |
| Tokeny na sekundę po pierwszym tokenie | 200 | 98,82 i 99,39 | 129,87 |
| Czas do pierwszego tokenu | 32 | 23,93 i 24,34 ms | 18,38 ms |
| Czas do pierwszego tokenu | 200 | 101,69 i 95,91 ms | 56,00 ms |
| Szczyt zbioru roboczego procesu | oba | 1286,21 i 1285,43 MiB | 649,30 MiB |

Każda trójka obejmowała trzy nowe procesy. Jedną z 13 prób odrzucono z powodu obciążenia CPU (42,86% przy limicie 40%). Wersja v3 zasad dała wynik pozytywny, a v2 nierozstrzygnięty. DirectML odczytywał logity całego wejścia, SYCL tylko ostatni wiersz. Czasy nie obejmują uruchomienia procesu i ładowania wag. Szczyty pamięci obejmują także ładowanie i bufory kontrolne.

## Testy bez GPU

Testy programu bez karty można wykonać z katalogu repozytorium.

~~~bat
python -W error -m unittest discover -s tests -p "test_sycl*.py"
~~~
