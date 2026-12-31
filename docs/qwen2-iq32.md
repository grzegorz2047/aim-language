# Qwen2.5 32B na CPU z wagami IQ1_M

**Nie polecamy tego modelu do codziennej pracy po polsku.** W jednej próbie zaliczył 3 z 24 zadań, a mniejszy Qwen2.5 14B w zapisie IQ4_XS zaliczył 8. Ten przewodnik pokazuje, jak zapisać duży model jako program AIM i sprawdzić, czy liczy tak samo jak llama.cpp.

To eksperyment dla jednego modelu. Wydanie 26.0 nie ma jeszcze polecenia `bind-iq`, więc użyj kodu źródłowego z repozytorium. Narzędzia pomiarowe działają w Linuksie x86-64, z Pythonem 3.12 i kompilatorem C++17. Kod wymaga wersji ggml z podanej niżej rewizji llama.cpp. Licencję AIM zawiera plik `LICENSE`, a licencję ggml plik `tools/qwen4/LICENSE-ggml.txt`.

## Plik wejściowy

Wymagany jest [Qwen2.5-32B-Instruct.i1-IQ1_M.gguf](https://huggingface.co/mradermacher/Qwen2.5-32B-Instruct-i1-GGUF/blob/2a7fc3f329cfb5b8f97a1e528acd78fe7bba2b6d/Qwen2.5-32B-Instruct.i1-IQ1_M.gguf). W przykładach ma krótszą nazwę `q32.gguf`. Kontrolowana długość wynosi 7 932 161 440 B, SHA-256 `f844733912ba8e3f70f5ad3e95e913f6e65c4803c66578a4adab487ec8e7e334`. Wagi pochodzą z gotowej, stratnej kwantyzacji. Konwerter zachowuje wszystkie istniejące kody, skale i wartości float. Nie odtwarza oryginalnego BF16.

## Konwersja i weryfikacja

Polecenia wykonaj z głównego katalogu repozytorium. Do instalacji zależności użyj osobnego środowiska Pythona.

~~~sh
python -m pip install -r requirements.txt
python aim.py gguf bind-iq /dane/q32.gguf --json
python aim.py gguf bind-iq /dane/q32.gguf --verify --json
python aim.py check /dane/q32.aim
~~~

Pierwsza operacja tworzy pliki obok GGUF i odmawia nadpisania istniejących danych. Jeśli w katalogu są już trzy pliki z przykładu dla dokładnie tego samego GGUF i nazwy, zacznij od weryfikacji. Nie usuwaj GGUF. Nazwa pliku musi być zgodna z regułami konwertera. Użyj zwykłego pliku o nazwie ASCII bez spacji i podwójnej kropki.

* `.aim` opisuje wejście, 771 zakresów z SHA-256, pobranie wektorów tokenów, 64 bloki Qwena i głowicę. Wynik to jeden wektor 152 064 logitów.
* `.aimdata` zawiera typy, rozmiary, role, położenie bloków i metadane. Wszystkie dane wag są zewnętrzne. Każdy tensor odwołuje się do konkretnego zakresu w GGUF.
* `.plan` wiąże operandy z blokami. Powstaje po ponownym odczycie programu AIM i kontroli zgodności z profilem. Wykonawca mapuje plik tylko do odczytu. Ten profil nie obsługuje dowolnego przestawiania operacji, zmiany architektury ani innego wydania wag.

Polecenie `bind-iq --verify` obejmuje pełny SHA-256 pliku GGUF, 771 skrótów tensorów, metadane, układ i zawartość wszystkich trzech plików. Do wykonania potrzebny jest procesor obsługujący użyty zestaw instrukcji i wykonawca natywny. Operatory domeny `aim.iq` są własnym rozszerzeniem. Sam ONNX Runtime nie ma ich implementacji.

Do przeglądania wystarczą pliki `.aim` i `.aimdata` w jednym katalogu. Polecenie `python aim.py inspect /dane/q32.aim` sprawdza dokładny graf, deklaracje GGML, położenie zakresów oraz skróty z ustalonego spisu 771 tensorów bez otwierania wag. Polecenie `python aim.py check /dane/q32.aim` wymaga również oryginalnego GGUF i obejmuje jego pełną sumę wraz z nagłówkiem oraz tokenizatorem. Przed przekazaniem pliku `.plan` do wykonawcy użyj `bind-iq --verify`.

## Kontrola plików bez uruchamiania modelu

Dwa narzędzia sprawdzają pliki przed obliczeniami. Potrzebują tylko źródeł AIM i zależności z `requirements.txt`. Nie uruchamiają modelu.

[qwen32_verify.py](../tools/qwen4/qwen32_verify.py) sprawdza cały plik GGUF i zapisuje spis 771 tensorów ze skrótami. Później sam spis sprawdzisz bez pliku GGUF, na przykład na innym komputerze.

~~~sh
python tools/qwen4/qwen32_verify.py --model /dane/q32.gguf --write-manifest /dane/q32.tsv
python tools/qwen4/qwen32_verify.py --manifest /dane/q32.tsv
~~~

[qwen32_plan.py](../tools/qwen4/qwen32_plan.py) porównuje każdy bajt pliku `.plan` ze spisem. Nie otwiera wag. Przy różnicy podaje numer wiersza.

~~~sh
python tools/qwen4/qwen32_plan.py --plan /dane/q32.plan --manifest /dane/q32.tsv
~~~

Kod 0 oznacza zgodność, a kod 2 błąd. Sprawdzenie samego spisu lub planu nie zastępuje kontroli pliku GGUF po skopiowaniu na inny dysk. [Kalkulator pamięci](qwen32-budget.md) pomoże ocenić, czy model zmieści się na karcie, która dzieli pamięć z systemem.

## Kompilacja obu programów

Użyj repozytorium [llama.cpp z rewizji 46974534e211561782ef15fe145db495d09871de](https://github.com/ggml-org/llama.cpp/tree/46974534e211561782ef15fe145db495d09871de). Wymagane są CMake, Ninja, GNU C++ i OpenMP. Skrypt tworzy nowy katalog, kompiluje jedną wersję bibliotek i linkuje wykonawców oraz test poprawności. Programy i biblioteki należy zbudować na docelowym CPU.

~~~sh
git clone https://github.com/ggml-org/llama.cpp.git /dane/llama.cpp
git -C /dane/llama.cpp checkout --detach 46974534e211561782ef15fe145db495d09871de
sh tools/qwen4/qwen2_iq_build.sh /dane/llama.cpp /dane/iq-bin
~~~

Program `ref` używa interfejsu C biblioteki libllama i jej własnego grafu. Program `native` buduje graf obliczeniowy AIM i linkuje wyłącznie ggml-cpu i ggml-base. Obie ścieżki korzystają więc z tej samej wersji operacji ggml.

### Obliczenia na CPU

Kompilacja z `-march=native` wybiera rozszerzoną ścieżkę na CPU z AVX-512 VNNI, VBMI, BW, DQ i VL, BMI2, F16C oraz FMA. Zbuduj pliki na sprzęcie docelowym. Przeniesienie programu skompilowanego na EPYC na inny komputer może spowodować błąd niedozwolonej instrukcji. Dla CPU bez wymaganych rozszerzeń przy kompilacji, po zdefiniowaniu `AIM_PORTABLE` albo ustawieniu `GGML_CPU_TILED_MM_FORCE` lub `GGML_CPU_TILED_MM` pozostają standardowe operacje ggml. Samo ustawienie zmiennej, nawet na zero, wyłącza własną ścieżkę IQ1_M w tym prototypie.

Dla IQ1_M pierwsza faza i kolejne tokeny korzystają z odmiennych obliczeń.

- Pojedynczy token wykorzystuje tablicę 16 KiB, powtórne użycie sum par i osiem akumulatorów dla każdej z dwóch części wyniku. Zachowano porządek dodawania FP32 stosowany przez ggml.
- Dla 2–7 tokenów mnożenie obejmuje grupy 4, 2 i 1 wiersza, z tą samą kolejnością redukcji.
- Od 8 tokenów biblioteka referencyjna używa obliczeń kafelkowych. AIM przygotowuje wspólny bufor grup po 16 pozycji, a następnie wykonuje mnożenie z identycznym porządkiem operacji na blokach 256 wag. Końcowy niepełny kafelek jest uzupełniany zerami. Przy całkowicie zerowym bloku aktywacji instrukcja pomija niezdefiniowane sumy pomocnicze. Pozostałe typy wag korzystają z ggml.
- Wątki pobierają gotowe do obliczeń grupy wierszy z kolejki. Pojedynczy wiersz ma jednego właściciela. Zmiana kolejności przydziału nie zmienia kolejności sumowań w wierszu.

### Pamięć

Oba grafy używają tej samej puli wątków i miejsca na bufory robocze. Bufor KV zachowuje wirtualne 256 pozycji. Fizyczne strony są zapisywane z wyprzedzeniem jedynie dla potrzebnej części. System udostępnia zera na pozostałych stronach. Przy 256 pozycjach zajęte są wszystkie 64 MiB KV. Wykonawca pomija przy ładowaniu nagłówek GGUF, którego nie używa po weryfikacji. Nie wywołuje funkcji usuwających wagi z pamięci podczas generowania.

## Powtórzenie porównania

Profil przewiduje jedną sekwencję, 256 pozycji, KV FP16, obliczenia FP32, Flash Attention, CPU i zachłanny wybór następnego tokenu. Plik wejściowy zawiera dziesiętne identyfikatory tokenów oddzielone białymi znakami. Program nie dodaje szablonu czatu. Łączna liczba tokenów wejścia i kroków dekodowania nie może przekraczać 256.

~~~sh
# Utwórz nowy plik z pięcioma przykładowymi ID, gdy plik jeszcze nie istnieje.
python -c 'with open("/dane/short.txt", "x") as f: print(785, 6722, 315, 9625, 374, file=f)'
export OMP_NUM_THREADS=6 OMP_DYNAMIC=false OMP_PROC_BIND=close
export OMP_PLACES='{0},{1},{2},{3},{4},{5}'
export OPENBLAS_NUM_THREADS=1
python -m tools.qwen4.qwen2_iq_check /dane/q32.gguf /dane/iq-bin /dane/short.txt /dane/wynik \
    --threads 6 --steps 8 --pairs 10 --warmup 1
~~~

Dostosuj listę CPU, jeśli system przydzielił inne numery procesorów. Polecenie najpierw sprawdza poprawność danych w osobnym procesie. Pomiar zawsze obejmuje te same tokeny i liczbę kroków. W czasie próby nie modyfikuj plików wejściowych. Surowe programy C++ zakładają uprzednią weryfikację integralności. Nie haszują ponownie 8 GB przy każdym starcie.

Zachowaj układ katalogów po kompilacji. Procedura sprawdza pliki programów oraz lokalne biblioteki `build/bin/lib*.so*` wraz z ich dowiązaniami. Porównuje stan przed i po próbie, więc podmiana odwrócona przed kolejną kontrolą może zostać niewykryta. Użyj środowiska bez przekierowania bibliotek do innych katalogów. Lista plików w `integrity.json` dotyczy katalogu kompilacji.

Opcja `--timeout` określa dodatni limit czasu w sekundach dla każdego procesu pomiarowego, także rozgrzewkowego. Domyślna wartość to 900. Po przekroczeniu limitu lub przerwaniu serii przez Ctrl+C sprawdź `report.json`. Jeśli ten plik był zajęty, raport błędu trafia do `measurement-error.json`. Kod wyjścia 2 oznacza brak ważnego wyniku.

Każdy proces zapisuje FP32 w porządku little-endian. Jeden wiersz odpowiada ostatniej pozycji wejścia, dalsze wiersze kolejnym krokom. **Opcja `--steps 8` daje dziewięć przewidywań:** pierwsze po odczytaniu wejścia i osiem w krokach dekodowania. [Porównywarka zapisów](qwen32-compare.md) liczy inaczej. Jej pole `steps` obejmuje wszystkie przewidywania, więc dla tego samego przebiegu wpisz 9. Tam wejście i `steps` też mieszczą się razem w 256, dlatego przebieg wypełniający wszystkie pozycje się nie zmieści. Użyj wtedy o jeden krok mniej, np. `--steps 63` dla 192 ID i `--steps 7` dla 248 ID. Program nie zatrzymuje się po EOS. Kopiowanie wyników do pliku, wybór tokenu, uruchomienie procesu, sprawdzanie SHA-256 i tworzenie modelu są poza pomiarem czasu wejścia i generowania. Raport osobno podaje czas ładowania oraz czas całego procesu. Zachowaj około 121 MB na surowe wyniki dla 10 par i jednej pary rozgrzewkowej przy 8 krokach. W razie potrzeby program usuwa z pamięci podręcznej własne zapisane wyniki po ich porównaniu. Pliki pozostają na dysku.

Porównanie uwzględnia wszystkie bity FP32, identyfikatory i zgodność z argmax. Dla każdej fazy liczy średnią geometryczną ilorazów przepustowości AIM względem llama.cpp oraz dwustronny 95-procentowy przedział t-Studenta w skali logarytmicznej. Założeniem są w przybliżeniu normalne logarytmy ilorazów oraz niezależne pary. Zmienna dostępność CPU i presja pamięci mogą naruszać te założenia.

Kod 0 wymaga identycznych wyników i dolnych granic co najmniej 0,99 dla obu faz. Kod 1 wymaga sprawdzenia `decision` w raporcie. Wynik `fail` oznacza niezgodność lub potwierdzoną regresję, a `inconclusive` zbyt duży rozrzut albo za mało danych. Kod 2 sygnalizuje błąd pomiaru lub kontroli plików. Weryfikuj zarówno `report.json`, jak i `integrity.json`. Wyniki dotyczą wyłącznie sprawdzonych wejść, procesora i kompilacji.

**Zakres próby.** Test par w tym prototypie pomija pośrednie wiersze logitów wejścia i zawartość cache KV. Przed oceną całego modelu trzeba dodatkowo sprawdzić te dane oraz powtarzalność dwóch niezależnych uruchomień wzorca. Zapisuj dokładny podział wejścia na paczki i mikropaczki. Przy przejściu z 7 na 8 pozycji może zmienić się kolejność działań FP32, a nawet token wybrany dla wspólnego prefiksu. Wyników CPU nie można przenosić na GPU.

### Dłuższy test

Do własnego testu przygotuj pliki `/dane/long.txt` z 192 ID oraz `/dane/t248.txt` z 248 ID. Użyj identyfikatorów tokenizatora tego wydania modelu. Pliki z promptami i wynikami nie są częścią repozytorium. Użyj tego samego zestawu CPU dla obu programów. Każde wywołanie wymaga nowego katalogu danych. Weryfikacja odczytuje wszystkie wagi przed startem serii. Poniższe dwa polecenia zapiszą łącznie około 541 MB plików FP32.

~~~sh
python -m tools.qwen4.qwen2_iq_check /dane/q32.gguf /dane/iq-bin /dane/long.txt /dane/dluga --threads 6 --steps 64 --pairs 6 --warmup 0
python -m tools.qwen4.qwen2_iq_check /dane/q32.gguf /dane/iq-bin /dane/t248.txt /dane/granica --threads 6 --steps 8 --pairs 6 --warmup 0
~~~

`--warmup 0` mierzy także pierwszą parę po weryfikacji. Jeśli chcesz dodatkowo rozgrzać oba silniki po uruchomieniu, ustaw `--warmup 1` i uwzględnij dodatkowe 90 MB. Plik z pomiaru dla długiego testu ma 65 wierszy i zajmuje dokładnie 39 536 640 B na proces. Ostatni krok wypełnia 256. pozycję i przewiduje następny token. Ostatnia predykcja nie jest ponownie podawana na wejście.

## Testy bez modelu

~~~sh
python -m unittest tests.test_qwen2_iq tests.test_iq_binding25 tests.test_iq_files25 tests.test_qwen2_compare32 tests.test_net_multi25
~~~

Po kompilacji można uruchomić też `/dane/iq-bin/iq-test` z wyłączonymi zmiennymi środowiskowymi `GGML_CPU_TILED_MM_FORCE` i `GGML_CPU_TILED_MM`. Program porównuje bity zoptymalizowanej projekcji i ggml na losowych wagach o ustalonym ziarnie. Wykonuje testy dla szerokości 5120 i 27648 na 1 oraz 6 wątkach. Obejmuje aktywacje zerowe, niepełne grupy wierszy i ponowne użycie tych samych buforów. Kod 77 oznacza pominięcie testu na nieobsługiwanym procesorze.
