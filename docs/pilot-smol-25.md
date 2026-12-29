# Dev6.6 · Sprawdzenie odtwarzania grafu i stabilności pomiarów

Na podstawie [wyników Dev6.4 i Dev6.5](warstwa-smol-25.md) wybraliśmy do dalszych prób jedną postać modelu. AIM odtwarza z archiwum graf ONNX z jedną tabelą FP32 dla wejścia i wyjścia. ONNX Runtime czyta 211 macierzy bezpośrednio z pliku. Zysk pamięci mierzymy na laptopie z Intel Arc 130V, sterownikiem 32.0.101.8860, Windows x64, Pythonem 3.14 i ORT DirectML 1.24.4. Dotyczy to wyłącznie eksportu SmolLM2-135M-Instruct, rewizji `12fd25f`. Nie zmieniliśmy domyślnego sposobu uruchomienia.

## Co sprawdziliśmy na GPU

1. [Próba zmiany bufora](../tools/qwen4/probe_smol_binding.py) używa małego grafu i dwóch odrębnych procesów. Aktualizowanie wartości pod tym samym adresem dało oczekiwane wyniki. Gdy świadomie wskazaliśmy nowy bufor pod dotychczasowym ID nagrania, DirectML nadal czytał ze starego wejścia lub pisał do starego wyjścia. Oba bufory pozostawały żywe. Zmiana adresu wymaga nowego nagrania. W zwykłej generacji utrzymujemy ten sam zestaw buforów i odświeżamy każde wejście.
2. [Kontrola modelu](../tools/qwen4/probe_smol_parity.py) porównuje oryginalny graf z odtwarzaniem wyłączonym dla wywołania (ID −1), oryginał z odtwarzaniem i wariant z wagami z pliku z odtwarzaniem. Obejmuje 28 przypadków, w tym wcześniejsze 215 wywołań, pojemności KV 7, 128, 256, granice 63/64/65 i wypełnienie ostatniej pozycji. Dla każdej pojemności zmieniamy długość, tokeny i historię, a następnie wracamy do pierwszego wejścia. Zmieniona historia przy zachowanej długości i końcowym tokenie zmieniła zarówno KV, jak i logity w 9 z 9 kontroli.
3. Dla każdego z dwóch wariantów z odtwarzaniem względem ID −1 uzyskaliśmy **275/275 zgodnych skrótów pełnych logitów FP32, 1060/1060 zgodnych najlepszych tokenów i 1680/1680 zgodnych prefiksów KV**. Zgadzały się także ostatnie zapisane pozycje KV. Przed 245 wywołaniami w każdym wariancie wypełniliśmy wyjście wartościami NaN. Po wykonaniu wszystkie wartości były skończone. Te próby dotyczą sprawdzonych wejść i sterownika.
4. [Oddzielne sesje z profilowaniem](../tools/qwen4/probe_smol_reference.py) wykazały operacje GPU przy kontroli i nagrywaniu oraz 165 wywołań bez zdarzeń węzłów w każdym profilu. Profile dotyczą pojemności KV 256. Dla pojemności 7 i 128 zleciliśmy odtwarzanie i sprawdziliśmy wyniki, ale dla tych 40 z 275 wywołań osobne profile nie potwierdzają odtwarzania. Profilowanie nie obciąża mierzonych procesów.

## Procedura pilotażu

[Program](../tools/qwen4/bench_smol_pilot.py) zapisuje przed pierwszym procesem plan w `plan.json` i wypisuje jego SHA-256. A i A2 są niezależnymi procesami oryginału, C otwiera przygotowany przez AIM model z wagami z pliku. Wszystkie używają DirectML, dynamicznych wymiarów KV i odtwarzania grafu z tym samym limitem 256 pozycji. Program wymaga jednego kontrolera Arc i zasilania sieciowego. Sprawdza kontroler oraz sterownik przed i po serii, a źródło zasilania i aktywny plan zasilania przed i po każdym procesie. Rejestruje średnie obciążenie CPU podczas życia procesu. Nie rejestruje temperatury i zegara GPU.

- Pilotaż dla 32 tokenów zaczęliśmy po dwóch minutach przerwy. Ziarno 250606 wyznacza kolejność 12 trójek, po dwie na każdą z sześciu permutacji. Każdy proces mierzy pierwsze żądanie, wykonuje dodatkową rozgrzewkę i pięć ciepłych generacji po 56 kroków. W obrębie procesu używamy mediany każdej ciepłej miary. Wliczamy także pierwsze żądanie i rozgrzewkę do testu zgodności. Każda generacja zaczyna z pustym KV.
- Pliki są czytane przed serią. Pomiar startu rozpoczyna się od weryfikacji modelu w każdym procesie i obejmuje utworzenie tokenizera z przygotowanych danych, budowę sesji, obliczenia oraz dekodowanie tekstu. Zapisujemy też czas po odjęciu weryfikacji. Nie mierzymy uruchamiania Pythona ani zimnego odczytu z dysku. W ciepłych żądaniach TTFT oznacza czas do pierwszego tokenu, a szybkość i percentyle dotyczą kolejnych 55 tokenów.
- [Nadzorca](../tools/qwen4/smol_gpu_sample.py) odczytuje użycie współdzielonej pamięci GPU przez proces wykonujący model co 25 ms. PID interpretera może być inny niż PID procesu uruchamiającego Python z wirtualnego środowiska. Ostatnia próbka poprzedza zamknięcie sesji. Raport wymaga co najmniej dwóch dodatnich próbek, braku zaników po pierwszej dodatniej wartości i odstępów co najwyżej 75 ms. Maksimum próbek może pominąć krótki skok. Pamięć współdzielona GPU i pamięć procesu mogą się pokrywać, więc nie dodajemy tych wartości.
- Raport kontroluje zgodność źródeł, identyfikatorów procesów, kolejności, granic czasowych, danych sterownika, wersji narzędzi, profili, tokenów i skrótów. Przelicza miary z czasów poszczególnych kroków i liczniki GPU z próbek. Przechowuje także najgorszy stosunek kosztów i liczbę przypadków powyżej 1,15 względem drugiego ramienia. Dla szybkości kosztem jest odwrotność przepustowości. Żaden wynik nie jest usuwany z powodu czasu.
- Stosujemy próg 1% oddzielnie dla każdej miary. Zgodność modelu pozostaje bitowa. Dla pilota szacujemy największe odchylenie standardowe logarytmu stosunku dwóch ramion w obrębie trójki, wyrażone w procentach (`s`). Orientacyjna liczba trójek to `14 × s²`, zaokrąglona w górę do wielokrotności 6, co najmniej 102. To reguła planowania. Powyżej 300 najpierw trzeba zmniejszyć rozrzut. Pilotaż nigdy nie wydaje pozytywnej decyzji i nie wchodzi do nowej serii. Rozbieżność bitów zatrzymuje kandydata.

## Wyniki na Intel Arc

Pierwszy pilotaż zakończyliśmy na procesie 19 z 36. Odstęp próbek GPU wyniósł 87,3 ms przy limicie 75 ms. Zapisaliśmy niekompletną próbę osobno. Przed kolejną serią zmieniliśmy warunki startu. Teraz program czeka na pierwszą sekundę z obciążeniem CPU poniżej 25%, maksymalnie 30 sprawdzeń przed każdym procesem. Niespełnienie warunku zatrzymuje próbę. Limit odstępu odczytów GPU pozostał bez zmian.

Druga seria zaczęła się od początku i objęła 36 różnych procesów. Czekaliśmy od 1 do 3 sekund na proces. W 252 generacjach otrzymaliśmy te same pełne logity i tokeny. Zebraliśmy 8001 poprawnych próbek GPU. Największy odstęp wyniósł 63,27 ms. Podczas działania poszczególnych procesów średnie obciążenie CPU wynosiło od 17,0 do 51,6%. SHA-256 planu to `8fccb6709c752309148d975418a25a31fe2c4d12d451d5a356660652f219c3c9`.

W pierwszych trzech kolumnach liczbowych podajemy mediany z 12 procesów danego wariantu. Dwie ostatnie kolumny pokazują zmianę wyliczoną ze średniej geometrycznej stosunków wewnątrz trójek. Różni się ona od ilorazu median. MB to milion bajtów.

| Miara | ONNX A | ONNX A2 | AIM C | C wobec A | C wobec A2 |
|---|---:|---:|---:|---:|---:|
| Dekodowanie, tok/s | 102,83 | 101,23 | 103,57 | +1,04% | +1,06% |
| Pierwszy token w ciepłej sesji, ms | 22,94 | 22,36 | 21,87 | −3,44% | −2,09% |
| Cała ciepła generacja, ms | 557,31 | 566,17 | 553,08 | −1,01% | −1,08% |
| Mediana kroku, ms | 9,70 | 9,84 | 9,64 | −1,24% | −1,13% |
| p95 kroku, ms | 10,16 | 10,28 | 10,10 | −2,03% | −2,15% |
| Pierwszy token ze sprawdzeniem plików, ms | 2110 | 2226 | 1923 | −15,68% | −19,11% |
| Pamięć GPU po żądaniach, MB | 746,1 | 746,1 | 632,4 | −15,24% | −15,24% |
| Maksimum próbek GPU, MB | 793,5 | 795,8 | 678,8 | −14,99% | −15,24% |
| Szczyt zestawu roboczego, MB | 1076,7 | 1080,3 | 959,1 | −11,61% | −11,70% |
| Szczyt prywatnego zobowiązania, MB | 1047,3 | 1050,9 | 929,1 | −11,95% | −12,05% |

**Próg 1% pozostaje niepotwierdzony.** W pojedynczych trójkach C osiągnął co najmniej 99% szybkości A w 11 z 12 przypadków, a A2 w 10 z 12. Największe odchylenie logarytmów stosunków wystąpiło dla startu z SHA w porównaniu C do A2 (10,53%). Daje to szacunkowo 1554 trójki, znacznie powyżej umówionej granicy 300. Wstrzymaliśmy serię decyzyjną. Osobne pomiary pierwszego żądania dla długości 1 i 200 pozostają do wykonania po ustabilizowaniu warunków.

Sam koszt sprawdzania modelu nie tłumaczy rozrzutu. Dla C względem A2 odchylenie wyniosło 6,60% dla samego SHA oraz 12,80% dla pozostałej części startu. Ciepły TTFT miał 6,37%, a p95 kroku 7,05%. Dane nie rozstrzygają wpływu zasilania, temperatury czy procesów w tle. Dalsza diagnostyka powinna osobno zmierzyć budowę sesji, przygotowanie wejść i pierwszy przebieg GPU oraz sprawdzić, czy skrócenie odstępu między kontrolą i kandydatem poprawia powtarzalność. Przy ocenie pojedynczego procesu nadal należy mierzyć pamięć w izolacji.

W dodatkowym sprawdzeniu po serii mediana startu wraz z SHA wzrosła między pierwszymi i ostatnimi sześcioma trójkami we wszystkich trzech wariantach. A przeszedł z 1797 do 2268 ms, A2 z 1933 do 2342 ms, C z 1417 do 1986 ms. W tym samym czasie mediana dekodowania C spadła ze 104,4 do 101,2 tok/s. To wskazówka do sprawdzenia warunków pracy laptopa. Obie połowy pozostają w wyniku.

## Ograniczenia planowania próby

[Poprawiona metoda i ponowne przeliczenie pilotażu](statystyka-smol-25.md) opisują dalszy etap Dev6.6. Liczby powyżej zachowują pierwotną agregację. W nowej wersji osobno zliczamy opóźnione procesy i grupy procesów z opóźnieniami.

Wzór z pilotażu zakłada mały zapas względem progu. Może zawyżać liczbę potrzebnych pomiarów, gdy kandydat jest wyraźnie szybszy. Sam rozrzut nie wystarcza do ustalenia liczby trójek. Trzeba też uwzględnić rzadkie spowolnienia i zależności między kolejnymi procesami.

Przykład kontrolny pokazuje ryzyko zaplanowania tylko 102 trójek. Załóżmy, że jeden koszt C zwykle jest dokładnie równy kosztowi obu oryginałów, ale niezależnie w 2% procesów C kosztuje trzykrotnie więcej. Średnia geometryczna kosztu wynosi wtedy `3^0,02`, czyli wzrost o 2,22%. Szansa, że w 102 procesach C nie zobaczymy ani jednego takiego zdarzenia, wynosi `0,98^102`, czyli 12,74%. Przy 1% takich zdarzeń koszt rośnie o 1,10%, a prawdopodobieństwo pominięcia wszystkich wynosi 35,87%. To przykłady hipotetyczne. Nie stwierdziliśmy takich zacięć w zakończonym pilotażu. Nową regułę liczby prób trzeba sprawdzić przed serią decyzyjną i zapisać niezależnie od jej wyników.

## Jak powtórzyć

Przygotuj [oryginalny model, tokenizer i katalog z wagami](warstwa-smol-25.md) w zaufanej lokalizacji. Użyj świeżego katalogu roboczego i środowiska Python z DirectML, NumPy, ONNX i tokenizers. Z katalogu repozytorium wykonuj polecenia pojedynczo, gdy GPU jest wolne. Program pilotażu przypina konkretną parę plików z Dev6.5. Zmiana zawartości wymaga nowej kwalifikacji.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$dir = (New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))).FullName
python tools/qwen4/probe_smol_binding.py --output "$dir/binding.json"
if ($LASTEXITCODE) { throw 'Błąd kontroli bufora' }
python tools/qwen4/probe_smol_parity.py --model $onnx --external $bundle --external-sha256 $bundleHash --output "$dir/parity.json"
if ($LASTEXITCODE) { throw 'Błąd kontroli zgodności' }
$opts = @('--stable-io', '--tokenizer', $tokenizer, '--mode', 'capture', '--steps', '56', '--repeats', '1')
python tools/qwen4/probe_smol_reference.py @opts --model $onnx --output "$dir/a.json"
if ($LASTEXITCODE) { throw 'Błąd profilu ONNX' }
python tools/qwen4/probe_smol_reference.py @opts --external $bundle --external-sha256 $bundleHash --reference "$dir/a.json" --output "$dir/c.json"
if ($LASTEXITCODE) { throw 'Błąd profilu AIM' }
$opts = @('--model', $onnx, '--external', $bundle, '--tokenizer', $tokenizer, '--length', '32')
python tools/qwen4/bench_smol_pilot.py @opts --purpose smoke --directory "$dir/smoke"
if ($LASTEXITCODE) { throw 'Błąd kontroli pomiarów' }
Start-Sleep -Seconds 120
python tools/qwen4/bench_smol_pilot.py @opts --purpose pilot --directory "$dir/pilot" --native-profile "$dir/a.json" --external-profile "$dir/c.json"
```

Zachowaj wypisany przed próbą skrót planu jako `$planHash`. W tym samym środowisku i przy niezmienionym kodzie można przeliczyć zapisane raporty poleceniem `python tools/qwen4/bench_smol_pilot.py --review $planHash --directory "$dir/pilot"`. Wynik `complete` oznacza kompletność pomiaru. Narzędzie nie przyznaje zgody na wydanie. Do próby decyzyjnej należy osobno zweryfikować 1, 32 i 200 tokenów jako pierwsze żądanie procesu.
