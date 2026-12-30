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

**Sprawdzona kompilacja.** Domyślnie program wymaga sumy DLL potwierdzonej w 109 przypadkach. Opcje `-ffile-prefix-map=<katalog źródeł>=.` i `-Xlinker /Brepro` usuwają wpływ ścieżki źródeł i znacznika czasu na wynik. W spisie zamiast ścieżki występuje symbol `<source>`. Dwa wywołania z różnych katalogów dały identyczne pliki. Inna wersja kompilatora, MSVC albo SDK może dać inną sumę.

Końcowy katalog i nazwa DLL mogą zawierać polskie znaki. Kompilator pracuje w katalogu tymczasowym o ścieżce ASCII. Program próbuje go utworzyć obok docelowej DLL, następnie w systemowym katalogu tymczasowym. Jeśli oba miejsca są niedostępne lub mają znaki spoza ASCII, ustaw `TMP` i `TEMP` na istniejący zapisywalny katalog o ścieżce ASCII.

Podczas generowania zmienne `UR_ADAPTERS_FORCE_LOAD`, `UR_ADAPTERS_SEARCH_PATH` i `UR_ENABLE_LAYERS` muszą być nieustawione. Ich obecność mogłaby zmienić używany sterownik lub dołączyć dodatkowe warstwy. W razie odmowy użyj czystej sesji konsoli.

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
python "%CLI%" generate --dll "%DLL%" --runtime-dir "%BIN%" --weights "%W%" --prompt "The river flows" --steps 32
~~~

1. `build` zapisuje DLL i plik `smol.dll.json` z wersją kompilatora, opcjami oraz sumami źródeł, biblioteki i czterech bibliotek uruchomieniowych. Zachowaj źródła w repozytorium, a spis obok DLL. Opcje `-ffp-contract=off -fno-fast-math` chronią zgodność wyników FP32.
2. `prepare` odczytuje oryginalny ONNX bez sesji wykonawczej. Sprawdza wagi, zapisuje `tiles.aiproj`, `extra.bin`, tokenizer i spis w katalogu tymczasowym, weryfikuje sumy i dopiero wtedy udostępnia gotowy katalog. Istniejące pliki docelowe i katalogi nie są nadpisywane.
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

## Wyniki bieżącej biblioteki

Dwa wywołania `build` z różnych katalogów źródeł do oddzielnych katalogów wynikowych, w tym jednego z polską literą, dały identyczne DLL o rozmiarze 827 904 bajtów i identyczne spisy. SHA-256 biblioteki wynosi `fe3cf24d280d4e9b0690238ab8982989c95733879f1bd33993b4ce1ee6d59e01`. W obu plikach sprawdzono brak prywatnych ścieżek i nazwy konta.

* Zgodność z ONNX we wszystkich 109 przypadkach (5939 przewidywań). Porównano tokeny, logity ostatniej pozycji, aktywne KV każdego kroku i pełne logity wejściowe. Szczyt procesu audytowego wyniósł 606,88 MiB.
* Gotowe polecenie z trzema tekstami o długości 17, 8 i 201 tokenów oraz `--check-original` potwierdziło zgodność. Użyto domyślnego sprawdzenia DLL i obu paczek. Przy 56 krokach najdłuższe wejście zajęło dokładnie 256 pozycji.
* Jedno wywołanie dla 32, 200 i 10 tokenów, po 56 kroków, z wbudowaną kontrolą i bez osobnej sesji ONNX, osiągnęło szczyt **612,32 MiB** przy wymaganiu poniżej 700 MiB.

## Szybkość i pamięć bieżącej biblioteki

**Na jednym laptopie z Intel Arc 130V tryb SYCL tworzył średnio o 31–34% więcej tokenów na sekundę niż oryginalny model ONNX uruchomiony przez DirectML.** Bibliotekę o podanej wyżej sumie zmierzyliśmy 30 grudnia 2026 r. (seria 6.62). Szczyt pamięci procesu był o około połowę niższy.

| Pomiar | Tokeny wejścia | ONNX, dwie kontrole po 12 procesów | AIM SYCL, 12 procesów |
|---|---:|---:|---:|
| Tokeny na sekundę po pierwszym tokenie | 32 | 100,05 i 99,40 | **133,48** |
| Tokeny na sekundę po pierwszym tokenie | 200 | 98,82 i 99,39 | **129,87** |
| Czas do pierwszego tokenu | 32 | 23,93 i 24,34 ms | **18,38 ms** |
| Czas do pierwszego tokenu | 200 | 101,69 i 95,91 ms | **56,00 ms** |
| Cała odpowiedź, 56 tokenów | 32 | 573,7 i 577,8 ms | **430,5 ms** |
| Cała odpowiedź, 56 tokenów | 200 | 661,2 i 650,6 ms | **479,6 ms** |
| Szczyt zbioru roboczego procesu | oba | 1286,21 i 1285,43 MiB | **649,30 MiB** |

Szybkości i czasy to średnie geometryczne z 12 ważnych trójek. Wiersz pamięci podaje najwyższy szczyt w tych trójkach. Każda trójka obejmowała dwa procesy ONNX i jeden proces SYCL, za każdym razem nowe. Dla każdej długości proces tworzył najpierw dwie odpowiedzi rozgrzewkowe, a potem dwie mierzone. Seria była jedna. Jedną z 13 prób odrzucono i powtórzono, bo obciążenie CPU sięgnęło 42,86% przy granicy 40%.

Zasady ustaliliśmy przed pomiarem. Pozwalały, by SYCL był najwyżej o 1% wolniejszy od ONNX w tokenach na sekundę, po poprawce na różnice między dwiema kontrolami ONNX. Czas do pierwszego tokenu nie mógł być dłuższy, a szczyt pamięci musiał pozostać poniżej 700 MiB. Wynik spełnił wszystkie te warunki. Według wcześniejszej, ostrzejszej wersji zasad te same dane byłyby nierozstrzygnięte, bo dwie kontrole ONNX nie były wystarczająco stabilne.

Wszystkie 352 odpowiedzi, 120 z SYCL i 232 z ONNX, zgadzały się z zapisanym wzorcem ONNX. Dotyczy to także krótkiej próby przed serią, rozgrzewki i odrzuconej próby. Odpowiedzi powtarzają te same dwa teksty, więc świadczą o powtarzalności. Więcej różnych wejść obejmuje 109 przypadków opisanych wyżej. Porównaliśmy identyfikatory tokenów, sumy kontrolne logitów ostatniej pozycji w każdym kroku i końcowe aktywne KV.

Pamiętaj o granicach tego wyniku.

* Dotyczy jednego modelu, dwóch tekstów, zachłannego wyboru tokenów i jednego laptopa na zasilaniu sieciowym z jedną wersją sterownika. Nie mówi nic o innych modelach ani kartach.
* Czasy opisują rozgrzany model. Nie obejmują uruchomienia procesu ani ładowania modelu. Szczyt zbioru roboczego obejmuje cały proces razem z ładowaniem i buforami do sprawdzania odpowiedzi, które zajmują do około 32 MiB. Opisane wyżej zwykłe polecenie działa bez tych buforów i osiągnęło szczyt 612,32 MiB. Szczyt nie pokazuje całkowitej pamięci GPU.
* Przy pierwszym tokenie DirectML zwraca logity dla każdej pozycji wejścia, czyli 37,5 MiB przy 200 tokenach. Tryb SYCL zwraca tylko ostatni wiersz. To może tłumaczyć część przewagi.
* Wszystkie warianty przyspieszały w trakcie serii. Przy 32 tokenach wejścia SYCL przeszedł od 111 do około 140 tokenów na sekundę, a ONNX od około 91 do 104. Zmieniała się też przewaga SYCL. W pierwszej trójce wynosiła około 20–22%, a w jednej z późniejszych sięgnęła 41%. Wartość 31–34% to średnia, a nie gwarantowany zysk.

Surowych zapisów nie ma w tym repozytorium. Czasy w dalszych rozdziałach dotyczą wcześniejszych kompilacji.

## Wcześniejsze pomiary badawcze

Dwa prefiksy jednego tekstu (32 i 200 tokenów), 56 kroków, ta sama karta i wersja sterownika. Każda trójka zawierała dwie kontrole ONNX i jedną próbę SYCL. Poniższe wyniki dotyczą wcześniejszych programów po rozgrzewce.

| Seria | Ważne / wykonane | Wynik |
|---|---:|---|
| 6.47 | 12 / 14 | Czas pierwszego tokenu pozostał nierozstrzygnięty |
| 6.47b | 12 / 13 | Spełnione wymagania szybkości, latencji i pamięci |
| 6.48 + 6.49, pierwsza | 0 / 2 | Przerwana przez obciążenie CPU |
| 6.48 + 6.49, do 18 prób | 12 / 13 | Spełnione wymagania szybkości, latencji i pamięci |

Przy wejściu 200 czas do pierwszego tokenu w 6.47b wyniósł 54,56 ms wobec 76,23 i 80,73 ms dla ONNX (o 28–32% krócej). W serii 6.48 + 6.49 do 18 prób było to 55,12 ms wobec 108,47 i 109,67 ms (o 49–50% krócej). W tej drugiej serii ONNX był wyraźnie wolniejszy. Osobno zmierzona inicjalizacja SYCL wynosiła odpowiednio 553 i 700 ms wobec 1346–1389 i 1477–1501 ms dla ONNX. Inicjalizacja obejmuje wszystkie próby, a czasy po rozgrzewce tylko ważne.

Szczyt zbioru roboczego procesu i współdzielona pamięć GPU mogą obejmować te same strony. Nie sumuj tych wartości. Dla pozostałych długości sprawdzano zgodność, bez oceny szybkości.

## Poprzednia biblioteka i jej pomiary

Biblioteka o SHA-256 `935bc30073834656463b846f7adc19623e301fd78237ebf1e5c0a8e1c6c99eec` uzyskała zgodność w **109 ze 109** przypadków (5939 przewidywań). Porównano tokeny, logity ostatniej pozycji i aktywne KV po każdym kroku oraz pełne logity wejściowe z pierwotnego ONNX. Po szybkim przebiegu ponowiono obliczenia wejścia. Dodatkowy odczyt przekazywał po jednym wierszu logitów i po jednej warstwie KV do liczenia sum, bez pełnego bufora śladu. Szczyt procesu audytowego wyniósł 691,92 MiB.

Trzy nowe wejścia (17, 8 i 201 tokenów, w tym polski tekst) przeszły `--check-original` pojedynczo i w jednym procesie. Wejście o długości 201 przy 56 krokach wykorzystało 256 pozycji. W pięciu świeżych procesach ze sprawdzeniem wzorca, bez `--check-original`, zmierzono następujące szczyty zbioru roboczego.

| Wejście w tokenach | Kroki | Szczyt [MiB] |
|---|---:|---:|
| 10 | 56 | 612,18 |
| 32 | 56 | 612,17 |
| 200 | 56 | 612,19 |
| 256 | 1 | 612,16 |
| 32, 200 i 10 razem | 56 na tekst | 612,88 |

### Czas całego polecenia dla poprzedniej biblioteki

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
