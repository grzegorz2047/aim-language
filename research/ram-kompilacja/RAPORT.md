# Mniej RAM przy budowaniu programów `net`

**Wniosek.** `aim build` potrzebuje 14 MiB RAM na 1 MiB wag, bo w szczytowym momencie trzyma w pamięci 14 pełnych kopii tych samych wag. Większość z nich nie jest już do niczego potrzebna albo służy tylko do sprawdzenia typów i wymiarów. Prototyp na tej gałęzi schodzi do około 4 kopii, zachowuje wszystkie kontrole i daje pliki identyczne co do bajtu. Program z 513 MiB wag, czyli wielkości SmolLM2-135M w FP32, buduje się przy szczycie **2,3 GiB zamiast 7,1 GiB** i ponad dwa razy szybciej. Drugi wariant, który zapisuje wyniki na dysk przed kontrolą, zszedł do **1,3 GiB**, ale zmienia sposób zapisu plików i jest tylko doświadczeniem.

Punkt startu to `383f1a3` (gałąź `limity-net`). Prototyp jest w zwykłym kodzie `aim_lang/net`, a doświadczenie z dyskiem w `wariant_dysk.py` w tym katalogu.

## Przed i po

Szczyt RAM całego procesu w MiB, mediana z 3 przebiegów. W nawiasie krotność rozmiaru wag po odjęciu 80 MiB, które zajmują same biblioteki.

| polecenie | program | wagi MiB | przed | po | wariant z dyskiem | czas przed → po |
|---|---|--:|--:|--:|--:|--:|
| `build` | jedna macierz | 64 | 1016 (14,6×) | 360 (4,4×) | 286 (3,2×) | 1,3 → 0,8 s |
| `build` | jedna macierz | 128 | 1896 (14,2×) | 616 (4,2×) | 478 (3,1×) | 2,5 → 1,5 s |
| `build` | jedna macierz | 256 | 3687 (14,1×) | 1128 (4,1×) | 862 (3,1×) | 7,5 → 4,1 s |
| `build` | wiele macierzy | 64 | 1006 (14,5×) | 414 (5,2×) | 290 (3,3×) | 1,4 → 0,7 s |
| `build` | wiele macierzy | 128 | 1902 (14,2×) | 623 (4,2×) | 482 (3,1×) | 2,6 → 1,2 s |
| `build` | wiele macierzy | 256 | 3695 (14,1×) | 1140 (4,1×) | 611 (2,1×) | 5,2 → 2,6 s |
| **`build`** | **rozmiary SmolLM2** | **513** | **7308 (14,1×)** | **2357 (4,4×)** | **1317 (2,4×)** | **14,3 → 6,3 s** |
| `check` | wiele macierzy | 256 | 2402 (9,1×) | 871 (3,1×) | – | 2,8 → 1,3 s |
| `check` | rozmiary SmolLM2 | 513 | 4720 (9,0×) | 1647 (3,1×) | – | 6,4 → 3,0 s |
| `run` pliku `.onnx` | rozmiary SmolLM2 | 513 | 3688 (7,0×) | 1636 (3,0×) | – | 6,8 → 3,5 s |
| `run` pliku `.safetensors` | rozmiary SmolLM2 | 513 | 5746 (11,0×) | 1647 (3,1×) | – | 8,2 → 4,2 s |

Pełna tabela jest w [`tabela.txt`](tabela.txt), a wszystkie 198 przebiegów w [`surowe.jsonl`](surowe.jsonl). Rozrzut szczytu między powtórzeniami nie przekroczył 12 MiB. Wyniki „przed” zgadzają się z wcześniejszym pomiarem na Windows, na przykład przy 128 MiB jest tu 1902 MiB, a tam było 1885 MiB.

„Rozmiary SmolLM2” to 272 sztuczne tensory o liczbie i wymiarach jak w tym modelu, z losowymi wartościami. To nie jest ten model i nie wykonuje jego obliczeń. Liczby dla 513 MiB są zmierzone, a nie szacowane.

## Mapa pamięci

Wartości to krotności rozmiaru wag dla programu 513 MiB. „Python” to pamięć widoczna dla `tracemalloc` (bajty, NumPy, SafeTensors). „Natywna” to reszta RSS, czyli protobuf, ONNX i ONNX Runtime. Numery wierszy pochodzą z `383f1a3`.

### Przed zmianą

| etap | szczyt | Python po etapie | natywna po etapie | co przybywa |
|---|--:|--:|--:|---|
| odczyt pliku wag (`cli.py`, 84) | 1,0 | 1,0 | 0,0 | bajty pliku, trzymane do końca `build` |
| `load(data)` (`build.py`, 258) | 2,0 | 2,0 | 0,0 | druga kopia w tablicach NumPy |
| `from_array` (272) | 3,1 | 2,0 | 1,0 | trzecia kopia w `TensorProto`, żyje do końca `build_net` |
| `make_graph` (459) | 3,1 | 1,0 | 2,0 | tablice znikają, graf kopiuje tensory |
| `make_model` (461) | 4,1 | 1,0 | 3,0 | model kopiuje cały graf |
| `ByteSize` (175) | 6,1 | 1,0 | 3,0 | żeby podać rozmiar, biblioteka koduje cały model |
| `check_model` (199) | 6,1 | 1,0 | 3,0 | chwilowo zapis i odczyt po stronie C++ |
| `clean.CopyFrom` (203) | 5,1 | 1,0 | 4,0 | kolejna pełna kopia |
| `infer_shapes` (207) | 9,1 | 1,0 | 5,0 | chwilowo 4 kopie, jedna zostaje jako wynik |
| `make_session` (`verify.py`, 27) | 6,2 | 2,0 | 3,2 | bajty modelu i kopie w ONNX Runtime |
| archiwum i bajty modelu (`cli.py`, 136–137) | 6,8 | 3,0 | 2,2 | dwa gotowe pliki wynikowe |
| `load` i `a.tobytes()` (97 i 109) | 7,1 | 5,0 | 2,1 | dwie kopie archiwum |
| **drugie `infer_shapes`** (138 → 207) | **14,1** | 5,1 | 6,1 | cały pierwszy przebieg powtórzony na tym wszystkim |

Skład szczytu 14,1×:

- **5 kopii w Pythonie:** plik wag, archiwum `.safetensors`, bajty `.onnx`, tensory z archiwum i ich kopia z `tobytes()`.
- **5 kopii w protobuf:** pierwszy model, a z drugiego przebiegu osobne tensory, graf, model i `clean`.
- **4 kopie wewnątrz `infer_shapes`:** zapis modelu dla C++, odczyt w C++, zapis wyniku i odczyt w Pythonie. Ich liczbę zmierzono, a podział wynika z kodu biblioteki.

Dwóch kosztów nie było na liście w zleceniu. `make_graph` i `make_model` kopiują wszystkie wagi, a zwykłe pytanie o `ByteSize` koduje cały model i chwilowo dokłada 2×.

### Po zmianie

| etap | szczyt | co jest w pamięci |
|---|--:|---|
| odczyt, wagi, model, wszystkie kontrole | 2,3 | plik wag i jeden model |
| złożenie archiwum | 4,1 | plik wag, model i dwie chwilowe kopie w `save()` |
| bajty `.onnx` | 4,1 | archiwum, model i chwilowe kopie |
| odtworzenie z archiwum i porównanie bajtów | 4,9 | archiwum, bajty `.onnx`, tensory z archiwum, ich kopia i pamięć jeszcze nieoddana systemowi |
| sesja ONNX Runtime | 4,2 | archiwum, bajty `.onnx` i 2 kopie w ONNX Runtime |

Mapa mierzy z włączonym śledzeniem, więc pokazuje trochę więcej niż zwykły przebieg (4,9× zamiast 4,4×). Około 0,4× dla wielu małych tensorów to pamięć zwolniona przez program, ale jeszcze nieoddana systemowi przez bibliotekę C. Po ustawieniu `MALLOC_MMAP_THRESHOLD_=131072` szczyt spadł z 2357 do 2151 MiB. Na Windows ta część może wyglądać inaczej.

Pełne mapy wiersz po wierszu są w katalogu [`mapy`](mapy).

## Co zmienia prototyp

1. **Zarys modelu bez danych wag.** `check_model` i `infer_shapes` dostają model z tymi samymi typami, wymiarami i działaniami, ale bez danych dużych tensorów. Duża waga jest w nim wejściem, a duży `Constant` działaniem `ConstantOfShape`. Wagi `i64` i `i32` zostają w całości, bo ONNX potrafi odczytać z nich wymiary i osie. Same dane sprawdzamy jak dotąd: typ, długość, NaN i nieskończoności. Wymagamy też jednego pola z danymi i niepowtarzalnych nazw.
2. **Jeden model zamiast pięciu.** Graf powstaje bez danych, a wagi trafiają od razu do końcowego modelu. Każda tablica znika po ostatnim użyciu. Suma SHA-256, zgodność nazw i limity są sprawdzane w tej samej kolejności co wcześniej, przed składaniem grafu.
3. **Porównanie po kawałku.** Model odtworzony z archiwum nadal porównujemy ze wszystkimi bajtami wyniku. Nowy plik `aim_lang/net/wire.py` koduje go po jednym tensorze, więc nie powstaje druga pełna kopia. Wzorcem pozostaje zwykłe `SerializeToString()`. Błąd w tym kodzie zatrzyma `build`, a nie przepuści złego pliku.
4. **Kolejność w `build`.** Sesja ONNX Runtime powstaje po porównaniu, a nie przed nim, gdy pamięć jest już zwolniona. Oba warunki nadal muszą przejść przed zapisem.

Zmiana to 259 nowych i 33 usunięte wiersze w `aim_lang/net` oraz 11 testów w `tests/test_net_ram.py`.

## Pomysły w kolejności opłacalności

Oszczędności podano dla `build` i programu 513 MiB.

| # | pomysł | oszczędność | czas | ryzyko | zmiana w kodzie |
|--:|---|---|---|---|---|
| 1 | Zarys bez danych wag (punkt 1 wyżej) | **zmierzona:** 7308 → 5257 MiB, sam ten krok | krócej, bez osobnego pomiaru na wolnej maszynie | średnie, bo zarys musi dać ten sam wynik co pełny model. Pilnują tego porównania opisane niżej | około 100 wierszy |
| 2 | Zwalnianie kopii i składanie od razu w końcowym modelu, porównanie po kawałku (punkty 2–4) | **zmierzona:** dalej 5257 → 2357 MiB | razem z pomysłem 1: 14,3 → 6,3 s | małe | około 100 wierszy |
| 3 | Wyniki od razu na dysk, ONNX Runtime czyta gotowy plik | **zmierzona:** dalej 2357 → 1317 MiB | podobny, 6,3 → 5,2 s | średnie: ukryty katalog obok programu, sprzątanie po awarii, `os.link` nie działa na części dysków (np. exFAT) | około 60 wierszy i osobne testy zapisu |
| 4 | Oszczędniejsze `convert` i `verify` | nie zmierzono, a dziś jest to około 14× (patrz niżej) | – | średnie | do ustalenia |
| 5 | Odczyt archiwum bez drugiej kopii w `_rebuild` (`tobytes()`) | **szacunek:** poniżej 0,5×, bo zaraz obok jest szczyt sesji ONNX Runtime | bez zmian | wymaga własnego odczytu nagłówka SafeTensors, więc nowego kodu dla niezaufanych plików | około 60 wierszy |
| 6 | Mapowanie pliku wag (`mmap`) | **szacunek:** 0 w szczycie po zmianach 1 i 2, wcześniej do 1× | bez zmian | duże, patrz niżej | małe |
| 7 | Wyłączenie przepakowywania macierzy w ONNX Runtime przy kontroli | **zmierzona:** 0 przy bajtach w pamięci. Z pliku na dysku 1,64× → 1,23× dla samej sesji | sesja krócej o 0,3–0,5 s | kontrola używałaby innych ustawień niż `run` | 1 wiersz |

Punkt 3 warto wdrożyć dopiero wtedy, gdy 2,3 GiB okaże się za dużo. Ma też zaletę: ONNX Runtime i porównanie sprawdzają dokładnie te pliki, które zostają na dysku.

**Dlaczego nie `mmap`.** Projekt gwarantuje, że program i jego pliki pochodzą z jednego odczytu, także gdy ktoś zmieni je w trakcie. Mapowanie to osłabia, bo dane mogą się zmienić między sprawdzeniem sumy SHA-256 a użyciem. Skrócenie pliku w tym czasie zabija proces na Linuksie, a na Windows otwarte mapowanie blokuje część operacji na pliku. Po zmianach 1 i 2 sam plik wag i tak nie leży w pamięci w chwili szczytu, więc nie byłoby zysku.

**Porównanie przez skrót.** Prototyp porównuje wszystkie bajty, bo bajty wyniku i tak są w pamięci. Skrót SHA-256 ma praktycznie tę samą siłę i przydaje się dopiero w wariancie z dyskiem. Tam porównujemy skrót odtworzonego modelu ze skrótem pliku.

**Zewnętrzne wagi ONNX** (tylko opis, to zmiana formatu wyniku):

- Plusy: znika granica 2 GiB na model, ONNX Runtime może czytać wagi wprost z pliku, a graf pozostaje mały.
- Minusy: wynik przestaje być jednym plikiem, więc łatwo zgubić lub podmienić wagi. Potrzebne są nowe kontrole ścieżek, zakresów i sum przy każdym uruchomieniu. Stare narzędzia oczekują jednego pliku, a obietnica „jeden samodzielny plik” przestaje obowiązywać.
- Dla 513 MiB nie jest to potrzebne.

## `check`, `run`, `convert` i `verify`

- **`check`** spada z około 9× do 3,1×. Dla 513 MiB to 4720 → 1647 MiB.
- **`run`** spada z 7× (`.onnx`) i 11× (`.safetensors`) do około 3×. Dla 513 MiB potrzeba około 1,6 GiB.
- Pozostałe 3× to bajty modelu i dwie kopie, które robi ONNX Runtime. Sam potrzebuje tyle przy podaniu bajtów z pamięci ([`ort_sesja.txt`](ort_sesja.txt)). Mniej da się tylko przez podanie ścieżki pliku, a wtedy plik byłby czytany drugi raz.
- **`convert` i `verify` nie zyskały nic.** Przy 56 MiB wag było 874 i 828 MiB, a jest 909 i 826 MiB (po jednym przebiegu). Oba trzymają oryginał, tłumaczenie i kilka sesji naraz. Jeśli program wielkości SmolLM2 ma powstać przez `convert`, to **ten krok będzie następnym ograniczeniem**. Szacunek dla 513 MiB to ponad 7 GiB, bez pomiaru.

## Czy wynik jest taki sam

- Wszystkie 8 sztucznych programów dało w wersjach „przed”, „po” i z dyskiem jednakowe pliki `.onnx` i `.safetensors`. Wyniki `run` także są jednakowe.
- [`zgodnosc.py`](zgodnosc.py) porównuje starą i nową wersję w 1866 przypadkach: **0 różnic**. To losowe sieci z wagami wszystkich 12 typów i limitami tuż przy rozmiarze sieci, uszkodzone tensory i pliki, programy i modele z repozytorium oraz wywołania `build_net` i `validate_model` z istniejących testów `net`. W 648 przypadkach obie wersje odmówiły w ten sam sposób.
- Porównanie przeszło na nowych bibliotekach i na najstarszych dozwolonych: numpy 1.26, onnx 1.17, onnxruntime 1.20, safetensors 0.5 ([`zgodnosc.txt`](zgodnosc.txt)). Na najstarszych `build` też oszczędza: 1892 → 718 MiB przy 128 MiB wag.
- W repozytorium są tylko 2 programy `net` i 4 modele ONNX, które tryb `net` umie przetłumaczyć. Pozostałe przykłady używają innych części AIM, których ta zmiana nie dotyczy.
- Pełny zestaw to 3048 testów, w tym 11 nowych, na Pythonie 3.12 i 3.14. Nowych błędów nie ma. Kilka testów nie przechodzi w tym środowisku także bez zmian: `test_persistence` (praca jako root), `test_stable_fixes` (Python 3.12.3), `test_aimonnx25` i `test_device13` (Python 3.14). Test `test_qwen4_engine25` raz zawiódł na starej wersji pod obciążeniem, a powtórzony przeszedł.
- Kontrola paczki `.pyz` i pakietu `pip` przeszła z nowym modułem `wire.py`.

## Tryb `multi`

Tryb `multi` też robi zbędne kopie: przy 56 MiB wag wpisanych w model `convert --multi` potrzebował 656 MiB, a `build` i `check` po 432 MiB. Problem jest jednak ograniczony, bo dane w modelu mają stały limit 64 MiB, a większe wagi zewnętrzne `multi` sprawdza porcjami i nie wczytuje ich w całości. Przed sprawdzaniem kształtów zastępuje je samymi typami i wymiarami, czyli stosuje podobny pomysł co zarys w tym prototypie. Trybu `multi` nie zmieniano.

## Czego nie sprawdzono

- **Windows i macOS.** Prototyp mierzono tylko na Linuksie. Wyniki „przed” są zgodne z Windows, więc spodziewam się podobnej poprawy, ale trzeba ją zmierzyć.
- **Prawdziwy SmolLM2-135M.** Sprawdzono rozmiar wag, a nie to, czy tryb `net` umie zapisać ten model. Tryb ten wymaga jednego wejścia, jednego wyjścia i stałych wymiarów.
- **Duże wagi `i64` i `i32`.** Zostają w zarysie, więc dla nich oszczędność będzie mniejsza.
- **Duże macierze odtwarzane z krótszego zapisu** (`outer`, `bits`, `lookup`). Bajty wyniku porównano na małych, a pamięci nie mierzono.
- **Wagi powyżej 513 MiB.** Dla 2047 MiB szacunek z krotności 4,4× to około 9 GiB.
- **Wariant z dyskiem** nie ma testów przerwania w trakcie zapisu ani dysków bez `os.link`.
- **Podział między pomysły 1 i 2** mierzono raz ([`surowe-dodatkowe.jsonl`](surowe-dodatkowe.jsonl)). Tak samo jednorazowe są liczby dla `convert`, `verify` i `multi`.

## Jak powtórzyć

Maszyna: Linux, 4 rdzenie Xeon 2,3 GHz, 16 GiB RAM, Python 3.14.6, numpy 2.6.0, onnx 1.24.0, onnxruntime 1.32.0, safetensors 0.8.0. Szczyt to `VmHWM` czytane przez mierzony proces, a każdy przebieg to nowy proces. Obie wersje AIM muszą leżeć w osobnych katalogach, a wagi poza repozytorium.

```bash
python research/ram-kompilacja/pomiar.py seria /tmp/dane --repo przed=../aim-stary --repo po=. --repo dysk=. --ksztalt jedna wiele --mib 64 128 256 --wynik surowe.jsonl
```

```bash
python research/ram-kompilacja/pomiar.py mapa /tmp/dane --repo . --ksztalt smol --mib 513
```

```bash
python research/ram-kompilacja/zgodnosc.py ../aim-stary .
```

## Polecam

**Najpierw wdrożyć pomysły 1 i 2 razem, czyli to, co jest już na tej gałęzi.** Dla programu wielkości SmolLM2-135M szczyt `build` spada z 7,1 do 2,3 GiB, a `check` i `run` do 1,6 GiB. Format plików, limity i kontrole pozostają bez zmian. Przed scaleniem trzeba powtórzyć pomiar na Windows. Następny w kolejności jest `convert`, jeśli to nim ma powstać taki program. Wariant z dyskiem (1,3 GiB) warto zostawić na później.
