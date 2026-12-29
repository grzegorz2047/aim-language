# Dev5 · Ile wag Qwen4 wraca przy kolejnych tokenach?

Przez osiem kroków po słowie `Hello` [Qwen4-35B-A3B-GGUF UD-Q4_K_XL od Unsloth](eksperci-25.md) użył 7680 projekcji ekspertów. **4200 odczytów, czyli 54,69%, dotyczyło już użytej projekcji.** Zliczamy ponowne użycie tej samej macierzy w tej samej warstwie. Ten wynik nie mówi, że plik modelu zawiera tyle zduplikowanych wag.

W każdym kroku 40 bloków wybierało po ośmiu ekspertów. Każdy ekspert używał trzech macierzy, `gate`, `up` i `down`. Spośród 3480 różnych projekcji część wracała po dłuższej przerwie. Między sąsiednimi krokami powtórzyły się kolejno 543, 489, 435, 318, 582, 456 i 579 projekcji. Razem daje to 3402 szanse na ponowne użycie wagi z poprzedniego kroku.

## Którzy eksperci wracali za każdym razem?

W 17 warstwach znaleźliśmy łącznie **26 ekspertów wybranych we wszystkich ośmiu krokach**. Wszystkie trzy macierze każdego z nich zajmują razem 49,47 MiB w GGUF. W warstwie 3 powtarzali się eksperci 13, 31 i 107. W warstwie 22 byli to 96, 238 i 249. Warstwa 0 nie miała ani jednego eksperta wspólnego dla wszystkich kroków.

[Analizator](../tools/qwen4/trace_stats.py) oblicza przecięcie zbiorów identyfikatorów osobno w każdej warstwie. Wynik i koszt przechowania trafiają do `reuse.layers[].always_selected` i `always_selected_bytes`. To opis zakończonej trasy. Bufor nie znał tej listy z góry. Dopiero inne teksty pozwolą ocenić, czy warto zatrzymywać te konkretne macierze.

## Co dał ograniczony bufor

Pięć odtworzeń tej samej trasy odbyło się bez sieci, z czterema wątkami odczytu. W każdym zgadzały się trasy, dane projekcji i wierszy PLE, tokeny i skróty logitów we wszystkich krokach. [Zasady przydziału bufora](bufor-25.md) są takie same jak w próbie dwukrokowej.

| Limit | Polityka | Trafienia z 7680 | Szczyt zachowanych wag w MiB | Odczyt projekcji w MiB | O ile mniej odczytano |
|---:|---|---:|---:|---:|---:|
| 0 MiB | Bez bufora | 0 | 0 | 5100,00 | 0% |
| 128 MiB | Globalne LRU | 0 | 128 | 5100,00 | 0% |
| 128 MiB | Podział na warstwy | 998 | 125,25 | 4460,41 | 12,54% |
| 704 MiB | Globalne LRU | 3402 | 704 | 2851,35 | 44,09% |
| 704 MiB | Podział na warstwy | 3402 | 637,5 | 2851,35 | 44,09% |

Przy 128 MiB globalne LRU pozbywa się początkowych warstw, zanim model znowu po nie sięgnie. Przydział według warstw dał kolejno 0, 157, 149, 137, 95, 163, 136 i 161 trafień. Przy 704 MiB mieści się komplet projekcji jednego kroku. W tym zapisie podział według warstw odczytał tyle samo danych co LRU, zachowując w szczycie o 66,5 MiB mniej.

Liczymy bajty przekazane z plików do strumienia projekcji. Na fizyczny ruch dysku wpływa też systemowa pamięć podręczna. Limit bufora pomija bieżącą partię, pamięć silnika, wagi wspólne i indeksy. **Nie potwierdziliśmy zmniejszenia całkowitego użycia RAM ani przyspieszenia generacji.** Próba dotyczy jednego tekstu. Bufor pozostaje wyłączony domyślnie.

## Pomiar odczytu i pamięci procesu

`--policy adaptive` przydziela pamięć między warstwy, które zdążyły już zgłosić zapotrzebowanie. Po pojawieniu się kolejnej warstwy przelicza podział. W każdej warstwie kolejność ustala bieżący ranking routera. Pozostałe miejsce dostają starsze projekcje od najnowszej do najdawniej użytej. Kandydatów wybieramy bez dostępu do dalszych kroków. Wyboru 26 ekspertów z całej trasy nie używamy jako podpowiedzi.

W osobnych procesach powtórzyliśmy osiem kroków z tym samym skrótem zapisu. Każdy z czterech pracowników odczytu nadal sprawdzał dane. Pole `load_seconds` mierzy czas ścienny w 960 synchronicznych wywołaniach `stream.load` wewnątrz `infer_seconds`. Wlicza czekanie na pliki, SHA-256, planowanie i obsługę bufora. Pomija część pracy wykonanej równolegle z obliczeniami silnika oraz odrębne przygotowanie PLE. Nie dodajemy do niego czasów wątków. Szczyty pamięci dotyczą procesu Windows, łącznie z silnikiem.

| Limit i polityka | Trafienia | Mniej bajtów | Czas w load w s | Suma infer w s | Szczyt zestawu roboczego w MiB | Szczyt pamięci zadeklarowanej w MiB |
|---|---:|---:|---:|---:|---:|---:|
| Bez bufora | 0 | 0% | 20,14 | 28,62 | 2759 | 966 |
| 128 MiB layers | 998 | 12,54% | 19,95 | 27,80 | 2891 | 1097 |
| 128 MiB adaptive | 1010 | 12,70% | 19,74 | 27,51 | 2891 | 1102 |
| 704 MiB adaptive | 3585 | 46,34% | 19,03 | 27,40 | 3488 | 1702 |
| 704 MiB layers | 3402 | 44,09% | 19,19 | 27,02 | 3419 | 1631 |

Przy 704 MiB polityka adaptacyjna trafiła w 183 dodatkowe projekcje, ale wymagała w szczycie 703,24 MiB zachowanych wag wobec 637,5 MiB. Przy mniejszym limicie różnica wyniosła tylko 12 trafień. Obciążenie laptopa i stan systemowej pamięci plików mogą wpływać na czasy. To diagnostyka dostępu do danych GGUF na CPU.

Po odwróceniu kolejności dwóch prób z 704 MiB czas w `load` wyniósł 19,59 s dla `layers` i 19,12 s dla `adaptive`. Suma `infer_seconds` wyniosła odpowiednio 27,70 i 27,08 s. Kolejność zwycięzców w całym `infer` odwróciła się względem pierwszej serii. **Żadna polityka nie wykazała trwałej przewagi czasowej.**

### Jeden plik dodatkowych zakresów

[Pakiet](../tools/qwen4/pack_ranges.py) zapisuje poza katalogiem danych oryginalnych i buforem plikowym 2199 dodatkowych fragmentów uporządkowanych według części, pozycji i długości. Wymaga dodatkowych 1 478 810 368 B na dysku. Także przy użyciu `.pack` trzeba zachować komplet oryginalnych plików `.part` i wykaz w katalogu bufora. Przy odczycie dodatkowych danych narzędzie używa jednego uchwytu pliku i porównuje każdy zakres z jego SHA-256 w zapisie trasy. Nie zmieniamy ani zawartości wag, ani limitu RAM.

| Limit i polityka | Czas w load w s | Suma infer w s | Szczyt pamięci zadeklarowanej w MiB |
|---|---:|---:|---:|
| Bez bufora | 18,37 | 26,63 | 966 |
| 128 MiB adaptive | 18,07 | 26,05 | 1104 |
| 704 MiB adaptive | 18,09 | 26,61 | 1703 |

W tych trzech próbach trafienia, odczytane bajty, tokeny i skróty logitów były takie same jak dla pojedynczych plików. Różnica między 0 i 704 MiB w sumie czasu obliczeń wyniosła tylko około 0,02 s. Łączenie plików mierzyliśmy po przygotowaniu pakietu. Pojedyncza seria nie wyklucza wpływu systemowego bufora plików. Ten wariant pozostaje opcjonalny.

## Kontrola na CPU

[Rejestrator](../tools/qwen4/record.py) podaje wybrane wagi do llama.cpp `fd36a77cf`. Wyznacza wiersze osadzeń PLE z historii tokenów i weryfikuje je z indeksami żądanymi przez silnik. Kolejny token wybiera przez maksimum logitów. Dla tej próby po każdym kroku sprawdza ich SHA-256 przed pobraniem danych do następnego kroku.

[Weryfikator](../tools/qwen4/verify_route_native.py) odtwarza obie części GGUF w nowych plikach rzadkich na NTFS. W pierwszym przebiegu sprawdza zamówione indeksy bez podmieniania wag. Drugi przebieg uruchamia silnik bez obserwatora i porównuje bity obu wyników oraz ich skróty z zapisem. Nie obserwujemy trasy drugiego przebiegu.

Zgadzało się **1 986 560 z 1 986 560 logitów FP32** (8 × 248 320) przy czterech wątkach CPU. Identyfikatory `11, 353, 2688, 4313, 310, 958, 279, 491` dały ciąg `, I'm trying to use the new`. To kontrola GGUF na CPU. [Oddzielne próby GPU](matmul-25.md) badają fragmenty grafu ONNX.

## Zakres danych

Użyliśmy rewizji `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`. [Czytnik](../tools/qwen4/route_store.py) otworzył stary zapis wyłącznie do odczytu. W osobnym katalogu zachował brakujące 2103 projekcje i 96 wierszy PLE. Łącznie 2199 zakresów zawierało 1 478 810 368 B danych GGUF. Skróty nowych fragmentów pochodzą z pierwszego pobrania HTTPS tej rewizji.

Łącznie z nagłówkami, 371 zakresami wag wspólnych i danymi z wcześniejszych kroków odtworzyliśmy 5 546 879 264 B z 36 616 810 784 B (15,15%). Pozostałe obszary pozostawiliśmy puste. Kontrola obejmuje użyte fragmenty, bez weryfikacji skrótów obu pełnych plików. Pliki tymczasowe są usuwane po próbie.

## Jak odtworzyć wynik bez sieci

Potrzebne są [silnik i zapis dwóch kroków](eksperci-25.md), osobny katalog z brakującymi zakresami oraz katalog roboczy na NTFS. Wybierz lokalny dysk z miejscem na około 5,55 GB danych, narzut alokacji i zapas 512 MiB. Weryfikator sprawdza miejsce przed odtworzeniem. Modele i lokalne raporty pozostają poza repozytorium. Użyj nowych nazw raportów.

```powershell
$proba = "dist/qwen4/run"
$cache = "E:\AIM\cache\dev5-routes"
$scratch = "$env:LOCALAPPDATA\Temp"  # Można wybrać inny istniejący katalog na NTFS.
python tools/qwen4/record.py $proba --cache $cache --steps 8 --prompt Hello --output routes-hello8.json
python tools/qwen4/record.py $proba --cache $cache --steps 8 --prompt Hello --memory-mib 128 --policy layers --workers 4 --compare routes-hello8.json --output offline-hello8-128-layers.json
python tools/qwen4/verify_route_native.py $proba --cache $cache --record routes-hello8.json --scratch $scratch --output native-hello8.json
python tools/qwen4/pack_ranges.py $proba --cache $cache --record routes-hello8.json --output hello8.pack
python tools/qwen4/record.py $proba --cache $cache --steps 8 --prompt Hello --memory-mib 704 --policy adaptive --workers 4 --compare routes-hello8.json --pack hello8.pack --output packed-704.json
```

Powtórz drugie polecenie z odpowiednią parą `--memory-mib` i `--policy` dla pozostałych wierszy tabeli. Domyślny budżet sieciowy wynosi zero. Tylko przy tworzeniu pierwszego zapisu można jawnie dopuścić pobieranie brakujących danych opcją `--download-mib`. Budżet dotyczy danych żądanych zakresów, pomija nagłówki i ponowienia. Tryb `--compare` wymaga pracy offline. Weryfikator natywny również działa wyłącznie offline.
