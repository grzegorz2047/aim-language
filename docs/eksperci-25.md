# Ładowanie ekspertów Qwen4 na żądanie

W przyroście 25.0.0.dev3 uruchomiliśmy wszystkie 40 głównych bloków Qwen4 na CPU laptopa z 16 GB RAM. Dla wejścia `Hello` i dwóch kolejnych kroków generowania AIM uzyskał te same 496 640 liczb FP32 co natywne wykonanie llama.cpp. Porównanie objęło każdy bit logitów, czyli wyników dla wszystkich tokenów słownika przed wyborem następnego tokenu.

To eksperyment dla [Qwen4-35B-A3B UD-Q4_K_XL od Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_XL). Punktem odniesienia są skwantowane wagi GGUF z tej rewizji. Próba nie ocenia jakości względem wcześniejszych wag treningowych. Nie sprawdza też długich rozmów, GPU ani NPU.

W [dev5](bufor-25.md) dodaliśmy bezpośredni odczyt GGUF przez `--mode direct` oraz opcjonalny bufor o ograniczonej wielkości. Ten tryb pomija etap `prepare` i działa bez argumentu `--cache`. Po zapisaniu lub sprawdzeniu wpisu Zstandard lub AIM 24 strumień korzysta z już porównanych bajtów bez drugiego dekodowania.

## Jak działa przyrost

1. W każdej warstwie router wyznacza osiem indeksów spośród 256 ekspertów. Ten sam kod obsługuje wszystkie 10 240 miejsc na ekspertów. Silnik llama.cpp zachowuje kolejność obliczeń i sumowania.
2. [ExpertStream](../tools/qwen4/moe.py) wyznacza z indeksu GGUF zakresy trzech macierzy każdego wybranego eksperta. Pobiera projekcje `gate`, `up` i `down` równolegle. Nie wczytuje całej tablicy ekspertów do bufora.
3. [Pamięć podręczna](../tools/qwen4/experts.py) przechowuje każdą projekcję osobno. Obsługuje Q4_K, Q5_K i Q6_K po 4096 bloków kwantyzacji. Wariant `aim24` korzysta z kodeka [AIM 24](gguf-24.md), a `zstd` z szybkiego Zstandard. Jeśli zapis z nagłówkiem zajmuje więcej lub tyle samo miejsca, AIM pozostawia oryginalne bajty. Sprawdza SHA-256 odtworzonej projekcji i porównuje ją przy zapisie z oryginałem.
4. [Most CPU](../tools/qwen4/engine.c) przed operacją `MUL_MAT_ID` udostępnia oryginalne bloki GGUF w miejscach wskazanych przez router. Rezerwuje przestrzeń adresową dla całego tensora, przydziela strony tylko dla żądanych projekcji i zwalnia bufor po operacji. Dla tabeli `per_layer_token_embd.weight` pobiera przez `GET_ROWS` tylko 16 wierszy po 72 B na token.

Przy powtórzeniu kroku AIM odtwarza projekcje z plików podręcznych. Brak lub uszkodzenie potrzebnego wpisu przerywa obliczenia. Zwykłe wagi modelu pozostają w pliku mapowanym do pamięci. [Konwersja macierzy ONNX](macierz-net-25.md) jest osobnym mechanizmem.

## Co sprawdziliśmy na laptopie

Próba korzystała z procesora Intel Core Ultra 5 226V, czterech wątków, kontekstu 128 i pojedynczego strumienia. Pominęliśmy rozgrzewkę i dodatkowy blok przewidywania wielu tokenów. Użyliśmy lokalnego llama.cpp `fd36a77cf` z mapowaniem pliku, leniwym odczytem i wyłączonym przepakowywaniem wag.

W pierwszym przebiegu pobraliśmy indeksy obu części modelu, 3 100 709 376 B wag wspólnych, a następnie zakresy wybrane podczas wykonania. Do przebiegu odniesienia umieściliśmy oryginalne bajty pobrane z repozytorium we właściwych miejscach plików rzadkich NTFS. Odczytaliśmy te zakresy ponownie i sprawdziliśmy ich skróty. Pozostałe obszary pozostają niewypełnione. Nie sprawdziliśmy skrótów całych dwóch części o łącznym rozmiarze 36,62 GB.

| Wynik | Krok 1 | Krok 2 |
|---|---:|---:|
| Token wejścia | 9419 | 11 |
| Wybrany token o największym wyniku | 11, przecinek | 353, spacja i I |
| Wywołania ekspertów | 320 | 320 |
| Nowe pary warstwa i ekspert | 320 | 139 |
| Różne bity logitów względem natywnego wykonania | 0 | 0 |

W drugim kroku powtórzyło się 181 z 320 wyborów. Oba kroki użyły razem 459 różnych par warstwa i ekspert, czyli 1377 projekcji. Oryginalnie zajęły 956 350 464 B. Pliki w trybie `zstd` zajęły 948 389 587 B, a w trybie `aim24` 916 773 572 B. Są to sumy długości wpisów bez narzutu systemu plików.

| Wykonanie w oddzielnym procesie | Szczyt zestawu roboczego | Czas kroku 1 | Czas kroku 2 |
|---|---:|---:|---:|
| Natywne mapowanie bez śledzenia | 3,55 GiB | 8,12 s | 1,03 s |
| Natywne mapowanie ze śledzeniem | 3,55 GiB | 7,96 s | 0,93 s |
| AIM z lokalnym cache Zstandard | 2,67 GiB | 15,34 s | 2,92 s |
| AIM z lokalnym cache AIM 24 | 2,70 GiB | 30,17 s | 24,29 s |

Pomiary obejmują po jednym przebiegu. Czas kroku obejmuje wywołanie silnika wraz z odczytem wag, bez inicjalizacji kontekstu. Cache systemowy pozostał aktywny. Zestaw roboczy Windows obejmuje strony plików widoczne w procesie. Szczyt pamięci zadeklarowanej wyniósł około 0,91 GiB przy wykonaniu natywnym i 0,94 GiB przy Zstandard. Wynik nie dowodzi spadku całego użycia RAM komputera o 25%. W tych próbach bezpośredni odczyt był szybszy.

## Powtórzenie kontroli zgodności z pełnymi plikami

Skrypt `verify.py` sprawdza poprawność w jednym procesie. Kolejność przebiegów to `native`, `traced`, `prepare`, `replay`. Pole `seconds` obejmuje też otwarcie kontekstu, kontrole i jego zamknięcie. Pole `steps[].infer_seconds` mierzy samo wywołanie `infer` wraz z obsługą wag. Oba czasy służą do diagnostyki. Skrypt nie odtwarza tabeli powyżej, która pochodzi z oddzielnych procesów, ani nie kwalifikuje optymalizacji do wydania.

Potrzebne są Windows x64, środowisko Pythona projektu, GCC z MinGW-w64 oraz lokalne biblioteki i nagłówki zgodne z [przypiętą rewizją llama.cpp](https://github.com/ggml-org/llama.cpp/tree/fd36a77cf). W katalogu bibliotek umieść `llama.dll`, `ggml.dll`, `ggml-base.dll`, `libomp.dll` i zgodny moduł CPU. W katalogu nagłówków umieść obok siebie `llama.h`, `ggml.h`, `ggml-alloc.h`, `ggml-backend.h`, `ggml-cpu.h`, `ggml-opt.h` i `gguf.h`. [Skrypt budowania](../tools/qwen4/build_engine.py) sprawdza ich wersje i skróty. DLL silnika i modelu nie ma w paczce AIM.

Poniższe polecenia wykonaj z katalogu repozytorium po podstawieniu własnych ścieżek. Pierwsze buduje most i sprawdza na małym grafie indeksy, podmianę danych oraz przerwanie po błędzie.

```powershell
$env:AIM_LLAMA_LIB = "D:\llama\bin"
$env:AIM_LLAMA_INCLUDE = "D:\llama\include"
python tools/qwen4/build_engine.py --self-test
python tools/qwen4/verify.py D:\modele\UD-Q4_K_XL --cache dist\experts --mode zstd
```

[Narzędzie porównawcze](../tools/qwen4/verify.py) domyślnie sprawdza sumy obu pełnych plików. Następnie wykonuje tę samą próbę natywnie, z samym śledzeniem, z zapisem ekspertów i z odczytem gotowych wpisów. Porównuje bajty logitów i listy indeksów w śledzonych przebiegach. Przy rozbieżności kończy działanie z błędem. Parametr `--mode aim24` wybiera silniejszy kodek.

Opcja `--sample` jest przeznaczona wyłącznie dla lokalnej próby `Hello` z częściowymi plikami. Sprawdza nagłówki i znane skróty wyników obu kroków, pomija sumy całych plików. Nigdy nie używaj takiego wycinka jako kompletnego modelu do innych zapytań. Odczyt niezapełnionego obszaru może zwrócić same zera.

## Warunek przyjęcia optymalizacji

**AIM musi działać co najmniej tak szybko jak oryginalny ONNX na tym samym GPU i zachować bity wyniku.** Oszczędność pamięci nie równoważy spowolnienia. W przypadku regresji, rozbieżnych pomiarów albo braku porównywalnego oryginału pozostawiamy oryginalną ścieżkę. Wynik względem llama.cpp na GGUF opisuje osobną próbę.

Dla modelu językowego mierzymy osobno czas do pierwszego tokenu i szybkość dalszej generacji. Pierwszy czas nie może wzrosnąć, a liczba tokenów na sekundę nie może spaść. Porównujemy te same wagi, precyzję, tokenizację, wejścia, długość odpowiedzi, kontekst, wielkość partii, urządzenia oraz ustawienia wykonawcy. Liczymy także czas odczytu i dekompresji potrzebnych podczas generowania. Osobno raportujemy uruchomienie od zera oraz powtórzenie z rozgrzanym buforem. Nie używamy tolerancji na spowolnienie.

Do wstępnej kontroli pojedynczych grafów służy [test DirectML](../tools/bench_onnx_gpu25.py). Przyjmuje oryginalny ONNX i ONNX zbudowany przez AIM. Obie sesje mają po jednym statycznym wejściu i wyjściu FP32. Test wymaga ONNX Runtime z DirectML, potwierdza wykonanie w profilu GPU i sprawdza wyniki na 16 jednakowych wejściach. Czas obejmuje wykonanie grafu i zwrot wyniku do pamięci hosta po rozgrzewce. Ładowanie plików i tworzenie sesji są poza tym pomiarem.

```powershell
python tools/bench_onnx_gpu25.py examples/lab2/fields.batch4.onnx macierze25/pola.onnx --report pomiar.json
```

W czterech seriach po 16 par test odwraca kolejność sesji i pomiarów. Każda próba w parze przetwarza te same 16 wejść. Porównujemy mediany czasów oryginału i AIM w każdej serii. Kod wyjścia 0 wymaga braku spowolnienia w każdej serii. Wynik `slower` oznacza spowolnienie we wszystkich seriach, a `inconclusive` wynik mieszany. Oba zwracają kod 1. To kryterium wstępne dla konkretnego grafu. Zaliczenie próby dla części modelu nie wystarcza do zatwierdzenia całego modelu.

W dev4 doszedł [test sekwencji ze stanem](multi-net-25.md). Oba tryby rozpoznają identyczne pliki jako próbę kontrolną A/A. Zapisują wtedy status `identical` i osobno wynik pomiaru `timing_status`. Kontrola A/A nie zatwierdza optymalizacji.

## Plan kolejnych przyrostów

Na tym laptopie domyślnym urządzeniem do testów wydajności modeli jest Intel Arc 130V. Używamy DirectML dla ONNX i Vulkan dla llama.cpp. Lokalny `llama-server --list-devices` wykrywa kartę jako `Vulkan0`. Wyniki Qwen4 powyżej dotyczą wyłącznie CPU. Most z dev3 nadal jawnie wyłącza GPU. Pomiar GPU wymaga potwierdzenia w logach, które warstwy silnik faktycznie wykonał na karcie. Gdy część pracy wykonuje CPU, raportujemy podział obliczeń. Osobny przebieg na CPU służy do kontroli.

1. **Uruchomienie na GPU.** Zmierzyć natywne llama.cpp i AIM z tym samym podziałem warstw, kontekstem i wejściem. Zacząć od warstw wspólnych na GPU i ekspertów na CPU. Sprawdzić dostęp do indeksów routera oraz synchronizację buforów. Porównać wszystkie bity logitów po każdym kroku między AIM a natywnym wykonaniem w tej samej konfiguracji. Oddzielnie opisać ewentualne różnice CPU i GPU.
2. **Bufor ekspertów.** Porównać bezpośredni odczyt oryginalnych zakresów z buforem o ograniczonym rozmiarze i z kompresją. Wyeliminować powtórne dekodowanie właśnie zweryfikowanego wpisu. Zmierzyć trafienia dla każdej warstwy, odczytane bajty i czas oczekiwania na wagi.
3. **Dłuższa generacja.** Przygotować potrzebne dane przed pomiarem offline. Najpierw sprawdzić pełny lokalny Qwen3.5, a dla Qwen4 zebrać dodatkowe zakresy dla dłuższych prób. Obecny wycinek Qwen4 wystarcza jedynie do dwóch kroków dla `Hello`. Porównać kilka powtórzeń tych samych promptów. Oddzielić czas do pierwszego tokenu, szybkość dalszej generacji i czas pobierania danych.
4. **Dalsze odkrywanie funkcji.** Uogólnić obsługę wymiarów ekspertów na inne modele. Dla filtrów 4223 i 5657 porównać aktywacje na tych samych tekstach i wpływ wyłączenia kanału na logity.

W raportach podawać równocześnie szczyt zestawu roboczego, szczyt pamięci zadeklarowanej, dostępną pamięć systemową oraz wykorzystanie pamięci współdzielonej przez GPU. Nie sumować liczników, które mogą obejmować te same strony. W próbie dev3 z Zstandard szczyt pamięci zadeklarowanej był o 35,06 MiB wyższy niż w natywnym wykonaniu mimo niższego zestawu roboczego.
