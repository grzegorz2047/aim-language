# SmolLM2 na życzenie w SYCL

[English](en/smol-sycl.md)

Ten eksperymentalny program służy do lokalnego uzupełniania tekstu modelem SmolLM2-135M-Instruct. Używa zachłannego wyboru tokenów, bez szablonu czatu. Domyślne polecenie AIM nadal używa ONNX. Dla SYCL trzeba jawnie wybrać [sycl_smol.py](../tools/qwen4/sycl_smol.py).

## Przed rozpoczęciem

* Wymagany jest Windows x64, Intel Arc 130V (8 GB) ze sterownikiem Windows 32.0.101.8860, identyfikowanym w SYCL jako 1.15.38308. Inne urządzenie lub sterownik oznacza odmowę. Program podaje wtedy przykładowe polecenie ONNX.
* Zainstalowany lokalnie kompilator DPC++ 7.2.1 oraz Visual Studio 2022 z narzędziami C++ x64 i Windows SDK. Do próby użyto MSVC 14.44.35207 i SDK 10.0.26100.0. Cztery biblioteki uruchomieniowe z katalogu `bin` są sprawdzane według sum w [sycl_build.py](../tools/qwen4/sycl_build.py).
* Python x64. Przygotowanie wymaga NumPy, ONNX i safetensors, a generowanie wymaga NumPy i tokenizers. Test na GPU korzystał z Pythona 3.14, NumPy 2.5.5 i tokenizers 0.22.1. Tylko porównanie i oryginalne polecenie wymagają ONNX Runtime DirectML 1.24.4. Narzędzie nie instaluje pakietów ani nie pobiera plików.
* Oryginalny lokalny plik FP32 `model.onnx` o SHA-256 `1e790f1d6fac94097a6516ed1f07c29049097271d536d538562cd31ffc011a71` i odpowiadający mu `tokenizer.json` o SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`.

## Trzy polecenia

Otwórz **x64 Native Tools Command Prompt for VS 2022** w katalogu głównym repozytorium i wybierz środowisko Pythona. Dostosuj przykładowe ścieżki do lokalnych plików. Ustaw `WORK` na nowy katalog. Sprawdź powodzenie każdego polecenia przed następnym.

**Ważne przy własnej kompilacji.** Nawet dwie kompilacje tych samych źródeł mogą dać różne sumy DLL. Domyślnie działa wyłącznie suma sprawdzona w 109 przypadkach. Przykład zawiera `--unverified-build` na potrzeby własnej, zaufanej kompilacji. Pomiń tę opcję dla sprawdzonej DLL. Przy innej sumie opcja wyświetla ostrzeżenie i oznacza raport jako `unverified-build`. Nadal obowiązują pozostałe kontrole. Uruchamiaj wyłącznie własny lub zaufany kod.

~~~bat
set "BIN=E:\dpcpp\bin"
set "SRC=E:\models\SmolLM2-135M-Instruct"
set "MODEL=%SRC%\onnx\model.onnx"
set "WORK=E:\smol-run"
set "DLL=%WORK%\smol.dll"
set "W=%WORK%\weights"
set "CLI=tools\qwen4\sycl_smol.py"

python "%CLI%" build --dll "%DLL%" --runtime-dir "%BIN%"
python "%CLI%" prepare --model "%MODEL%" --tokenizer "%SRC%\tokenizer.json" --weights "%W%"
python "%CLI%" generate --dll "%DLL%" --runtime-dir "%BIN%" --weights "%W%" --prompt "The river flows" --steps 32 --unverified-build
~~~

1. `build` zapisuje DLL i plik `smol.dll.json` z wersją kompilatora, opcjami oraz sumami źródeł, biblioteki i czterech bibliotek uruchomieniowych. Zachowaj źródła w repozytorium, a spis obok DLL. Opcje `-ffp-contract=off -fno-fast-math` chronią zgodność wyników FP32.
2. `prepare` odczytuje oryginalny ONNX bez sesji wykonawczej. Sprawdza wagi, zapisuje `tiles.aiproj`, `extra.bin`, tokenizer i spis w katalogu tymczasowym, weryfikuje sumy i dopiero wtedy udostępnia gotowy katalog. Istniejące pliki docelowe i katalogi nie są nadpisywane.
3. `generate` wczytuje sprawdzone wagi porcjami. Przed pierwszą odpowiedzią wykonuje trzy kroki kontrolne względem wzorca ONNX dla każdej używanej szerokości paczki. Dla wejść 1–32 stosuje 8, dla dłuższych 16. Dla projekcji `down` liczby łańcuchów redukcji wynoszą kolejno 1, 16, 8, 2 i 1 dla długości 1, 2–4, 5–16, 17–32 i 33–256. Ten wybór paczki jest regułą eksperymentalną. Nie zmierzono optimum dla wszystkich długości.

## Kilka tekstów i porównanie

~~~bat
python "%CLI%" generate --dll "%DLL%" --runtime-dir "%BIN%" --weights "%W%" --prompt "The river flows" --prompt "W małym ogrodzie za domem rosną" --steps 32 --check-original --model "%MODEL%" --report "%WORK%\answers.json" --unverified-build
~~~

Każdy `--prompt` zaczyna z pustą pamięcią KV. Podaj niepusty tekst i 1–64 kroki (domyślnie 32). Liczba tokenów wejścia + kroki − 1 musi wynosić najwyżej 256. Program odrzuca zbyt długi tekst. Liczy wszystkie kroki, a wypisuje tekst do pierwszego EOS, bez EOS. Tryb i komunikaty idą na stderr, odpowiedzi na stdout. Wybierz nową nazwę raportu. Raport zawiera identyfikatory tokenów wejściowych i odpowiedzi, więc traktuj go jak treść zapytania.

`--check-original --model` uruchamia osobny proces DirectML po zamknięciu modelu SYCL. Dla każdego tekstu porównuje identyfikatory wejścia, tokeny odpowiedzi oraz sumy logitów ostatniej pozycji w każdym kroku. Jeśli którakolwiek kontrola zawiedzie, żaden tekst odpowiedzi nie zostanie wypisany. W zwykłym użyciu pomiń oba argumenty.

## Powrót do oryginalnego ONNX

~~~bat
python tools\qwen4\generate_smol.py --model "%MODEL%" --tokenizer "%SRC%\tokenizer.json" --prompt "The river flows" --steps 32
~~~

To polecenie wymaga co najmniej dwóch kroków. Żadne ustawienie AIM nie wymaga przywracania.

## Wcześniejsze pomiary badawcze

Dwa prefiksy jednego tekstu (32 i 200 tokenów), 56 kroków, ta sama karta i wersja sterownika. Każda trójka zawierała dwie kontrole ONNX i jedną próbę SYCL. Poniższe wyniki dotyczą wcześniejszych programów po rozgrzewce.

| Seria | Ważne / wykonane | Wynik |
|---|---:|---|
| 6.47 | 12 / 14 | Czas pierwszego tokenu pozostał nierozstrzygnięty |
| 6.47b | 12 / 13 | Spełnione wymagania szybkości, latencji i pamięci |
| 6.48 + 6.49, pierwsza | 0 / 2 | Przerwana przez obciążenie CPU |
| 6.48 + 6.49, do 18 prób | 12 / 13 | Spełnione wymagania szybkości, latencji i pamięci |

Przy wejściu 200 czas do pierwszego tokenu w 6.47b wyniósł 54,56 ms wobec 76,23 i 80,73 ms dla ONNX (o 28–32% krócej). W ostatniej serii było to 55,12 ms wobec 108,47 i 109,67 ms (o 49–50% krócej). W tej drugiej serii ONNX był wyraźnie wolniejszy. Osobno zmierzona inicjalizacja SYCL wynosiła odpowiednio 553 i 700 ms wobec 1346–1389 i 1477–1501 ms dla ONNX. Inicjalizacja obejmuje wszystkie próby, a czasy po rozgrzewce tylko ważne.

Szczyt zbioru roboczego procesu i współdzielona pamięć GPU mogą obejmować te same strony. Nie sumuj tych wartości. Dla pozostałych długości sprawdzano zgodność, bez oceny szybkości.

## Sprawdzenie gotowego polecenia

Biblioteka o SHA-256 `935bc30073834656463b846f7adc19623e301fd78237ebf1e5c0a8e1c6c99eec` uzyskała zgodność w **109 ze 109** przypadków (5939 przewidywań). Porównano tokeny, logity ostatniej pozycji i aktywne KV po każdym kroku oraz pełne logity wejściowe z pierwotnego ONNX. Po szybkim przebiegu ponowiono obliczenia wejścia. Dodatkowy odczyt przekazywał po jednym wierszu logitów i po jednej warstwie KV do liczenia sum, bez pełnego bufora śladu. Szczyt procesu audytowego wyniósł 691,92 MiB.

Trzy nowe wejścia (17, 8 i 201 tokenów, w tym polski tekst) przeszły `--check-original` pojedynczo i w jednym procesie. Wejście o długości 201 przy 56 krokach wykorzystało 256 pozycji. W pięciu świeżych procesach ze sprawdzeniem wzorca, bez `--check-original`, zmierzono następujące szczyty zbioru roboczego.

| Wejście w tokenach | Kroki | Szczyt [MiB] |
|---|---:|---:|
| 10 | 56 | 612,18 |
| 32 | 56 | 612,17 |
| 200 | 56 | 612,19 |
| 256 | 1 | 612,16 |
| 32, 200 i 10 razem | 56 na tekst | 612,88 |

### Czas całego polecenia

Jedna próba opisowa trwała 38,88 s. Dla każdej długości uruchomiono po trzy nowe procesy każdego wariantu na przemian, zaczynając od SYCL dla 32 i od ONNX dla 200. Czas od uruchomienia do zakończenia obejmował start Pythona, odczyt i sprawdzenie plików, inicjalizację, 56 kroków oraz zapis raportu. SYCL wykonywał dodatkową kontrolę wzorca. Oryginał jej nie wykonywał. Żadnego pomiaru nie usunięto. Obciążenie CPU wyniosło od 19,59 do 35,42%.

| Wejście | Mediana ONNX | Mediana SYCL | Czas krótszy o |
|---|---:|---:|---:|
| 32 | 4,572 s | 1,648 s | 63,95% |
| 200 | 4,764 s | 1,755 s | 63,17% |

Te mediany dotyczą jednorazowego wywołania z konsoli. Nie wyznaczają przepustowości po rozgrzewce ani nowego werdyktu statystycznego.

Testy programu bez karty można wykonać z katalogu repozytorium.

~~~bat
python -W error -m unittest discover -s tests -p "test_sycl*.py"
~~~
