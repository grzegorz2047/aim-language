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

## Kontrola na CPU

[Rejestrator](../tools/qwen4/record.py) podaje wybrane wagi do llama.cpp `fd36a77cf`. Wyznacza wiersze osadzeń PLE z historii tokenów i weryfikuje je z indeksami żądanymi przez silnik. Kolejny token wybiera przez maksimum logitów. Dla tej próby po każdym kroku sprawdza ich SHA-256 przed pobraniem danych do następnego kroku.

[Weryfikator](../tools/qwen4/verify_route_native.py) odtwarza obie części GGUF w nowych plikach rzadkich na NTFS. W pierwszym przebiegu sprawdza zamówione indeksy bez podmieniania wag. Drugi przebieg uruchamia silnik bez obserwatora i porównuje bity obu wyników oraz ich skróty z zapisem. Nie obserwujemy trasy drugiego przebiegu.

Zgadzało się **1 986 560 z 1 986 560 logitów FP32** (8 × 248 320) przy czterech wątkach CPU. Identyfikatory `11, 353, 2688, 4313, 310, 958, 279, 491` dały ciąg `, I'm trying to use the new`. To kontrola GGUF na CPU. [Oddzielne próby GPU](matmul-25.md) badają fragmenty grafu ONNX.

## Zakres danych

Użyliśmy rewizji `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`. [Czytnik](../tools/qwen4/route_store.py) otworzył stary zapis wyłącznie do odczytu. W osobnym katalogu zachował brakujące 2103 projekcje i 96 wierszy PLE. Łącznie 2199 zakresów zawierało 1 478 810 368 B danych GGUF. Skróty nowych fragmentów pochodzą z pierwszego pobrania HTTPS tej rewizji.

Łącznie z nagłówkami, 371 zakresami wag wspólnych i danymi z wcześniejszych kroków odtworzyliśmy 5 546 879 264 B z 36 616 810 784 B (15,15%). Pozostałe obszary pozostawiliśmy puste. Kontrola obejmuje użyte fragmenty, bez weryfikacji skrótów obu pełnych plików. Pliki tymczasowe są usuwane po próbie.

## Jak odtworzyć wynik bez sieci

Potrzebne są [silnik i zapis dwóch kroków](eksperci-25.md), osobny katalog z brakującymi zakresami oraz katalog roboczy na NTFS. Modele i lokalne raporty pozostają poza repozytorium. Użyj nowych nazw raportów.

```powershell
$proba = "dist/qwen4/run"
$cache = "E:\AIM\cache\dev5-routes"
python tools/qwen4/record.py $proba --cache $cache --steps 8 --prompt Hello --output routes-hello8.json
python tools/qwen4/record.py $proba --cache $cache --steps 8 --prompt Hello --memory-mib 128 --policy layers --workers 4 --compare routes-hello8.json --output offline-hello8-128-layers.json
python tools/qwen4/verify_route_native.py $proba --cache $cache --record routes-hello8.json --scratch "$env:LOCALAPPDATA\Temp" --output native-hello8.json
```

Powtórz drugie polecenie z odpowiednią parą `--memory-mib` i `--policy` dla pozostałych wierszy tabeli. Domyślny budżet sieciowy wynosi zero. Tylko przy tworzeniu pierwszego zapisu można jawnie dopuścić pobieranie brakujących danych opcją `--download-mib`. Budżet dotyczy danych żądanych zakresów, pomija nagłówki i ponowienia. Tryb `--compare` wymaga pracy offline. Weryfikator natywny również działa wyłącznie offline.
