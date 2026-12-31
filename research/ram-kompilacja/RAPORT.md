# Mniej RAM przy budowaniu i tłumaczeniu programów `net`

**Wniosek.** `aim build` i `aim convert` potrzebowały około 14 MiB RAM na 1 MiB wag, bo w szczytowym momencie trzymały 14 pełnych kopii tych samych wag. Prototyp na tej gałęzi schodzi do około 4 kopii w `build` i 6 w `convert`, a pliki wynikowe są identyczne co do bajtu. Dla 513 MiB wag, czyli wielkości SmolLM2-135M w FP32, `build` potrzebuje **2,3 GiB zamiast 7,1 GiB**, a `convert` **3,1 GiB zamiast 7,1 GiB**. Pierwsza wersja prototypu (`27a4fb5`) pomijała kilka kontroli budowy modelu. Ta je przywraca, a szczyt RAM się przez to nie zmienił.

Punktem odniesienia („przed”) jest `44c53d7`, czyli obecny koniec gałęzi `limity-net`. Prototyp jest w zwykłym kodzie `aim_lang/net`, a doświadczenie z zapisem na dysk w `wariant_dysk.py` w tym katalogu.

## Przed i po

Szczyt RAM całego procesu w MiB, mediana z 3 przebiegów. W nawiasie krotność rozmiaru wag po odjęciu 71 MiB, które zajmują same biblioteki.

| polecenie | program | wagi MiB | przed | po | czas przed → po |
|---|---|--:|--:|--:|--:|
| `build` | jedna macierz | 128 | 1886 (14,2×) | 606 (4,2×) | 3,3 → 1,6 s |
| `build` | jedna macierz | 256 | 3678 (14,1×) | 1118 (4,1×) | 7,1 → 3,9 s |
| `build` | wiele macierzy | 128 | 1893 (14,2×) | 615 (4,3×) | 2,8 → 1,5 s |
| `build` | wiele macierzy | 256 | 3686 (14,1×) | 1140 (4,2×) | 5,2 → 2,6 s |
| **`build`** | **rozmiary SmolLM2** | **513** | **7300 (14,1×)** | **2349 (4,4×)** | **13,0 → 6,8 s** |
| `convert` | jedna macierz | 128 | 1745 (13,1×) | 852 (6,1×) | 16,7 → 15,9 s |
| `convert` | jedna macierz | 256 | 3394 (13,0×) | 1604 (6,0×) | 34,0 → 31,1 s |
| `convert` | wiele macierzy | 128 | 1780 (13,3×) | 942 (6,8×) | 13,8 → 12,2 s |
| `convert` | wiele macierzy | 256 | 3425 (13,1×) | 1663 (6,2×) | 32,6 → 26,0 s |
| **`convert`** | **rozmiary SmolLM2** | **513** | **7225 (13,9×)** | **3137 (6,0×)** | **65,5 → 62,6 s** |
| `verify`, modele zgodne | rozmiary SmolLM2 | 513 | 6770 (13,1×) | 2685 (5,1×) | 22,1 → 12,7 s |
| `verify`, modele różne | rozmiary SmolLM2 | 513 | 6751 (13,0×) | 6182 (11,9×) | 21,3 → 20,0 s |
| `check` | rozmiary SmolLM2 | 513 | 4712 (9,0×) | 1639 (3,1×) | 6,8 → 3,0 s |
| `run` pliku `.onnx` | rozmiary SmolLM2 | 513 | 3679 (7,0×) | 1628 (3,0×) | 6,0 → 2,9 s |
| `run` pliku `.safetensors` | rozmiary SmolLM2 | 513 | 5738 (11,0×) | 1639 (3,1×) | 7,9 → 3,9 s |
| `build` | jedna macierz `i64` | 12 | 281 (17,5×) | 193 (10,2×) | 0,2 → 0,2 s |
| `build` | jedna macierz `i64` | 128 | 1902 (14,3×) | 1109 (8,1×) | 2,4 → 2,4 s |
| `check` | jedna macierz `i64` | 128 | 1237 (9,1×) | 853 (6,1×) | 1,2 → 1,1 s |

Drugi wariant `build`, który zapisuje wyniki na dysk przed kontrolą, zszedł dla 513 MiB do 1308 MiB (2,4×). Zmienia jednak sposób zapisu plików i jest tylko doświadczeniem.

Pełna tabela, także dla 64 MiB, jest w [`tabela.txt`](tabela.txt), a wszystkie 327 przebiegów w [`surowe.jsonl`](surowe.jsonl). Rozrzut szczytu między powtórzeniami nie przekraczał 36 MiB. Wyjątkiem jest `build` dla wielu macierzy i 128 MiB: 729, 611 i 615 MiB. Dwie serie mierzono równolegle na czterech rdzeniach, więc czasy są orientacyjne.

„Rozmiary SmolLM2” to 272 sztuczne tensory o liczbie i wymiarach jak w tym modelu, z losowymi wartościami. To nie jest ten model i nie wykonuje jego obliczeń. Dla `convert` i `verify` użyto odmiany z dodawaniem wejścia warstwy do jej wyniku (`smol-r`). W zwykłej odmianie wynik zanikał do zera, a wtedy oba polecenia słusznie odmawiają.

### Windows

Te liczby zmierzyła inna sesja, po jednym przebiegu na sztucznych wagach f32. To szczyt pamięci procesu (working set). Kolumna „po” to `4d26d11`. Kolumna „przed” dla `build`, `check` i `run` pochodzi z dawnej tabeli w `docs/onnx-net-23.md`, a dla `convert` i `verify` z `44c53d7`. Późniejsze zmiany w kodzie dotyczą tylko komunikatu o powtórzonej nazwie wagi i pustej nazwy wagi.

| polecenie | wagi MiB | przed | po |
|---|--:|--:|--:|
| `build` | 56 | 877 | 312 |
| `build` | 128 | 1885 | 600 |
| `build` | 256 | 3677 | 1112 |
| `check` | 56 | 591 | 255 |
| `check` | 128 | 1239 | 472 |
| `check` | 256 | 2391 | 856 |
| `run` | 56 | 477 | 254 |
| `run` | 128 | 982 | 470 |
| `run` | 256 | 1878 | 855 |
| `convert` | 64 | 918 | 472 |
| `verify`, modele zgodne | 64 | 861 | 414 |
| `verify`, modele różne | 64 | 861 | 799 |

Przy 128 MiB pliki `.onnx` i `.safetensors` były identyczne co do bajtu. Tak jak na Linuksie, przy różnych modelach zysk jest mały.

## Luki w pierwszej wersji

Pierwsza wersja (`27a4fb5`) dawała checkerowi ONNX zarys modelu bez danych dużych wag. Zarys pomijał przy tym także **budowę** dużych węzłów `Constant` i tensorów, więc przepuszczał pliki, które wcześniejszy kod odrzucał. Znalazł je przegląd w innej sesji, a tutaj zostały odtworzone. Moje wcześniejsze 1866 przypadków psuło głównie dane, a nie budowę, dlatego tego nie wykryło.

| luka w `27a4fb5` | jak zamknięta |
|---|---|
| Duży `Constant` z dodatkowym wejściem albo drugim polem wartości przechodził. `convert` zapisywał pliki, a `run` liczył wynik | Do zarysu trafia tylko tensor i `Constant` o zupełnie zwykłej budowie. Każdy inny idzie do checkera w całości |
| Nazwa pomocnicza `__shape1` mogła zastąpić wejście, którego nic nie tworzy | Nazwa pomocnicza omija wszystkie nazwy z modelu, także wejścia węzłów |
| Niepoprawny UTF-8 w opisach i nazwach dużych tensorów znikał z zarysu | Taki tekst trafia do checkera bez zmian |
| Nieznane pola protobuf nie liczyły się do limitu bajtów, także w małych sieciach | Model z takimi polami mierzy zwykłe `ByteSize()` |
| Dwa razy zadeklarowana waga, możliwa tylko w obiekcie zbudowanym ręcznie, dawała `KeyError` | Wynik jest taki jak dawniej |

Nietypowy plik kosztuje teraz więcej pamięci, ale przechodzi te same kontrole co wcześniej. Każda z tych luk ma test, który nie przechodzi na `27a4fb5`.

## Mapa pamięci

Wartości to krotności rozmiaru wag dla programu 513 MiB. „Python” to pamięć widoczna dla `tracemalloc` (bajty, NumPy, SafeTensors). „Natywna” to reszta RSS, czyli protobuf, ONNX i ONNX Runtime. Numery wierszy pochodzą z `383f1a3`. Mapy `build` powstały dla pierwszej wersji prototypu. Poprawka kontroli nie zmieniła jego szczytu (2357 i 2349 MiB).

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

### `convert`

| etap | szczyt przed | szczyt po | co się zmieniło |
|---|--:|--:|---|
| odczyt i kontrola wzorca | 7,0 | 2,0 | bez kopii modelu tylko po to, żeby wpisać kształty |
| zapis i kodowanie wag | 6,7 | 4,8 | tablice wag są widokami na gotowe archiwum, a nie osobną kopią |
| złożenie sieci z archiwum | 12,0 | 3,5 | wzorzec i jeden nowy model |
| **porównanie ze wzorcem** | **14,0** | **6,2** | jedna sesja ONNX Runtime naraz zamiast czterech |

Pełne mapy wiersz po wierszu są w katalogu [`mapy`](mapy).

## Co zmienia prototyp

1. **Zarys modelu bez danych wag.** `check_model` i `infer_shapes` dostają model z tymi samymi typami, wymiarami i działaniami, ale bez danych dużych tensorów. Duża waga jest w nim wejściem, a duży `Constant` działaniem `ConstantOfShape`. Wagi `i64` i `i32` zostają w całości, bo ONNX potrafi odczytać z nich wymiary i osie. W całości zostaje też wszystko, co ma nietypową budowę. Same dane sprawdzamy jak dotąd: typ, długość, NaN i nieskończoności. Wymagamy też jednego pola z danymi i niepowtarzalnych nazw.
2. **Jeden model zamiast pięciu.** Graf powstaje bez danych, a wagi trafiają od razu do końcowego modelu. Każda tablica znika po ostatnim użyciu. Suma SHA-256, zgodność nazw i limity są sprawdzane w tej samej kolejności co wcześniej, przed składaniem grafu.
3. **Porównanie po kawałku.** Model odtworzony z archiwum nadal porównujemy ze wszystkimi bajtami wyniku. Nowy plik `aim_lang/net/wire.py` koduje go po jednym tensorze, więc nie powstaje druga pełna kopia. Wzorcem pozostaje zwykłe `SerializeToString()`. Błąd w tym kodzie zatrzyma `build`, a nie przepuści złego pliku.
4. **Kolejność w `build`.** Sesja ONNX Runtime powstaje po porównaniu, a nie przed nim, gdy pamięć jest już zwolniona. Oba warunki nadal muszą przejść przed zapisem.
5. **`convert` bez zbędnych kopii.** Kształty wpisujemy we wczytany model tylko na czas tłumaczenia, a potem przywracamy jego poprzedni stan. Wagi czytamy wprost z gotowego archiwum.
6. **Porównanie po jednej sesji.** `convert` i `verify` liczą wyniki wszystkich warstw i wynik końcowy kolejno dla obu modeli, a potem porównują typy, wymiary i **skróty SHA-256** wyników. Ta droga umie tylko potwierdzić pełną zgodność. Przy każdej różnicy lub błędzie decyzję podejmuje dotychczasowe porównanie bajt po bajcie i to ono tworzy raport.

Punkt 6 to jedyne miejsce, w którym porównanie bajtów zastąpił skrót. Przypadkowa zgodność dwóch różnych wyników jest praktycznie niemożliwa, ale to zmiana zasady. Została świadomie zatwierdzona.

Zmiana to 486 nowych i 80 usuniętych wierszy w `aim_lang/net` oraz 29 testów w `tests/test_net_ram.py`.

## Pomysły w kolejności opłacalności

Oszczędności podano dla programu 513 MiB, a w punktach 1–3 i 5–7 dla `build`. Liczby w wierszach 1–3 pochodzą z pierwszej wersji prototypu, bo na niej rozdzielono te pomysły. Obecne wyniki są w tabeli „Przed i po”.

| # | pomysł | oszczędność | czas | ryzyko | zmiana w kodzie |
|--:|---|---|---|---|---|
| 1 | Zarys bez danych wag (punkt 1 wyżej) | **zmierzona:** 7308 → 5257 MiB, sam ten krok | krócej, bez osobnego pomiaru na wolnej maszynie | średnie, bo zarys musi dać ten sam wynik co pełny model. Pilnują tego porównania opisane niżej | około 100 wierszy |
| 2 | Zwalnianie kopii i składanie od razu w końcowym modelu, porównanie po kawałku (punkty 2–4) | **zmierzona:** dalej 5257 → 2357 MiB | razem z pomysłem 1: 14,3 → 6,3 s | małe | około 100 wierszy |
| 3 | Wyniki od razu na dysk, ONNX Runtime czyta gotowy plik | **zmierzona:** dalej 2357 → 1317 MiB | podobny, 6,3 → 5,2 s | średnie: ukryty katalog obok programu, sprzątanie po awarii, `os.link` nie działa na części dysków (np. exFAT) | około 60 wierszy i osobne testy zapisu |
| 4 | Oszczędniejsze `convert` i `verify` (punkty 5 i 6) | **zmierzona:** `convert` 7225 → 3137 MiB, `verify` 6770 → 2685 MiB | 65,5 → 62,6 s i 22,1 → 12,7 s | średnie, bo zgodność wyników potwierdza skrót | około 150 wierszy |
| 4a | `verify` dla różnych modeli po dwie sesje zamiast czterech | **szacunek:** 12× → około 8× | bez zmian | średnie, bo trzeba zachować kolejność błędów i pierwszą różnicę | około 60 wierszy |
| 5 | Odczyt archiwum bez drugiej kopii w `_rebuild` (`tobytes()`) | **szacunek:** poniżej 0,5×, bo zaraz obok jest szczyt sesji ONNX Runtime | bez zmian | wymaga własnego odczytu nagłówka SafeTensors, więc nowego kodu dla niezaufanych plików | około 60 wierszy |
| 6 | Mapowanie pliku wag (`mmap`) | **szacunek:** 0 w szczycie po zmianach 1 i 2, wcześniej do 1× | bez zmian | duże, patrz niżej | małe |
| 7 | Wyłączenie przepakowywania macierzy w ONNX Runtime przy kontroli | **zmierzona:** 0 przy bajtach w pamięci. Z pliku na dysku 1,64× → 1,23× dla samej sesji | sesja krócej o 0,3–0,5 s | kontrola używałaby innych ustawień niż `run` | 1 wiersz |

Punkt 3 warto wdrożyć dopiero wtedy, gdy 2,3 GiB okaże się za dużo. Ma też zaletę: ONNX Runtime i porównanie sprawdzają dokładnie te pliki, które zostają na dysku.

**Dlaczego nie `mmap`.** Projekt gwarantuje, że program i jego pliki pochodzą z jednego odczytu, także gdy ktoś zmieni je w trakcie. Mapowanie to osłabia, bo dane mogą się zmienić między sprawdzeniem sumy SHA-256 a użyciem. Skrócenie pliku w tym czasie zabija proces na Linuksie, a na Windows otwarte mapowanie blokuje część operacji na pliku. Po zmianach 1 i 2 sam plik wag i tak nie leży w pamięci w chwili szczytu, więc nie byłoby zysku.

**Porównanie przez skrót w `build`.** Prototyp porównuje wszystkie bajty, bo bajty wyniku i tak są w pamięci. Skrót SHA-256 ma praktycznie tę samą siłę i przydaje się dopiero w wariancie z dyskiem. Tam porównujemy skrót odtworzonego modelu ze skrótem pliku. Skrótów wyników warstw w `convert` i `verify` dotyczy punkt 6 wyżej.

**Zewnętrzne wagi ONNX** (tylko opis, to zmiana formatu wyniku):

- Plusy: znika granica 2 GiB na model, ONNX Runtime może czytać wagi wprost z pliku, a graf pozostaje mały.
- Minusy: wynik przestaje być jednym plikiem, więc łatwo zgubić lub podmienić wagi. Potrzebne są nowe kontrole ścieżek, zakresów i sum przy każdym uruchomieniu. Stare narzędzia oczekują jednego pliku, a obietnica „jeden samodzielny plik” przestaje obowiązywać.
- Dla 513 MiB nie jest to potrzebne.

## `check`, `run`, `convert` i `verify`

- **`check`** spada z około 9× do 3,1×. Dla 513 MiB to 4712 → 1639 MiB.
- **`run`** spada z 7× (`.onnx`) i 11× (`.safetensors`) do około 3×. Dla 513 MiB potrzeba około 1,6 GiB.
- Pozostałe 3× to bajty modelu i dwie kopie, które robi ONNX Runtime. Sam potrzebuje tyle przy podaniu bajtów z pamięci ([`ort_sesja.txt`](ort_sesja.txt)). Mniej da się tylko przez podanie ścieżki pliku, a wtedy plik byłby czytany drugi raz.
- **`convert`** spada z około 13–14× do 6–7×. Pozostałe kopie to wzorzec, gotowe archiwum, nowy model i około 3 kopie jednej sesji ONNX Runtime. Czas prawie się nie zmienia, bo najdłużej trwa szukanie krótszego zapisu macierzy.
- **`verify` dla zgodnych modeli** spada z około 13× do 5×.
- **`verify` dla różnych modeli prawie nic nie zyskuje:** 6751 → 6182 MiB. Żeby wskazać pierwszą różnicę, nadal działają cztery sesje naraz. To samo dotyczy `convert`, gdyby tłumaczenie wyszło niezgodne ze wzorcem.

## Czy wynik jest taki sam

- Wersje „przed” i „po” dały jednakowe pliki we wszystkich 19 zestawach `build`, `convert` i `multi`, a `run` i `verify` jednakowe wyniki we wszystkich 16.
- [`zgodnosc.py`](zgodnosc.py) porównuje `44c53d7` z tą gałęzią w 40 044 przypadkach: **0 różnic**. Nie ma ani jednego pliku, który odrzuca tylko stara wersja, ani takiego, który odrzuca tylko nowa. W 21 208 przypadkach obie odmówiły. Skrypt porównuje też komunikaty AIM, ale nie końcówkę po „Niepoprawna sieć ONNX.”, bo zwykle pochodzi ona z biblioteki i może się różnić.
- Nowa część tego skryptu losowo psuje budowę 6000 modeli: pola, węzły, nazwy, UTF-8 i nieznane pola, zawsze na małej i dużej wadze. Porównuje też wynik `convert` i `verify`. Uruchomiona na pierwszej wersji prototypu pokazuje 931 różnic, więc wykrywa opisane wyżej luki.
- To samo na najstarszych dozwolonych bibliotekach (numpy 1.26, onnx 1.17, onnxruntime 1.20, safetensors 0.5) dało 0 różnic w 39 936 przypadkach. Wyniki są w [`zgodnosc.txt`](zgodnosc.txt).
- Na Windows inna sesja uruchomiła `zgodnosc.py` dla `4d26d11`: 40 044 przypadki i 0 różnic.
- W repozytorium są tylko 2 programy `net` i 4 modele ONNX, które tryb `net` umie przetłumaczyć. Pozostałe przykłady używają innych części AIM, których ta zmiana nie dotyczy.
- Pełny zestaw to 3068 testów, w tym 29 nowych, na Pythonie 3.12 i 3.14. Nowych błędów nie ma. Te same pliki testów nie przechodzą w tym środowisku także bez zmian: `test_persistence` (praca jako root), `test_stable_fixes` (Python 3.12.3), `test_aimonnx25` i `test_device13` (Python 3.14).
- Kontrola paczki `.pyz` i pakietu `pip` przeszła (po 29 poleceń).

## Tryb `multi`

Tryb `multi` też robi zbędne kopie: przy 56 MiB wag wpisanych w model `convert --multi` potrzebuje 649 MiB, a `build` i `check` po 425 MiB. Problem jest jednak ograniczony, bo dane w modelu mają stały limit 64 MiB, a większe wagi zewnętrzne `multi` sprawdza porcjami i nie wczytuje ich w całości. Przed sprawdzaniem kształtów zastępuje je samymi typami i wymiarami, czyli stosuje podobny pomysł co zarys w tym prototypie. Trybu `multi` nie zmieniano.

## Czego nie sprawdzono

- **macOS i większe wagi na Windows.** Na Windows zmierzono najwyżej 256 MiB, a dla `convert` i `verify` 64 MiB.
- **Prawdziwy SmolLM2-135M.** Sprawdzono rozmiar wag, a nie to, czy tryb `net` umie zapisać ten model. Tryb ten wymaga jednego wejścia, jednego wyjścia i stałych wymiarów.
- **Duże wagi `i32`.** Zostają w zarysie tak samo jak `i64`, ale zmierzono tylko `i64`. Dla nich oszczędność jest mniejsza: `build` 14× → 8×.
- **Duże macierze odtwarzane z krótszego zapisu** (`outer`, `bits`, `lookup`). Bajty wyniku porównano na małych, a pamięci nie mierzono.
- **Wagi powyżej 513 MiB.** Dla 2047 MiB szacunek z krotności 4,4× to około 9 GiB.
- **Wariant z dyskiem** nie ma testów przerwania w trakcie zapisu ani dysków bez `os.link`.
- **Podział między pomysły 1 i 2** mierzono raz, na pierwszej wersji ([`surowe-dodatkowe.jsonl`](surowe-dodatkowe.jsonl)).

## Jak powtórzyć

Maszyna: Linux, 4 rdzenie Xeon 2,3 GHz, 16 GiB RAM, Python 3.14.6, numpy 2.6.0, onnx 1.24.0, onnxruntime 1.32.0, safetensors 0.8.0. Szczyt to `VmHWM` czytane przez mierzony proces, a każdy przebieg to nowy proces. Obie wersje AIM muszą leżeć w osobnych katalogach, a wagi poza repozytorium.

```bash
python research/ram-kompilacja/pomiar.py seria /tmp/dane --repo przed=../aim-stary --repo po=. --repo dysk=. --ksztalt jedna wiele --mib 64 128 256 --polecenie build check convert verify --wynik surowe.jsonl
```

```bash
python research/ram-kompilacja/pomiar.py mapa /tmp/dane --repo . --ksztalt smol --mib 513
```

```bash
python research/ram-kompilacja/zgodnosc.py ../aim-stary .
```

## Polecam

**Wdrożyć pomysły 1, 2 i 4 razem, czyli to, co jest na tej gałęzi.** Dla programu wielkości SmolLM2-135M `build` potrzebuje wtedy 2,3 GiB, `convert` 3,1 GiB, a `check` i `run` 1,6 GiB. Format plików, limity i kontrole pozostają bez zmian. Porównywanie wyników warstw przez SHA-256 (punkt 6) jest zatwierdzone. Wariant z dyskiem i pomysł 4a warto zostawić na później.
