# Plan rundy 3 raportu bloków (wersja 5: zatwierdzony z 8.1(B), doprecyzowany po przeglądach Codexa #2306, #2310, #2312, Antigravity #2308 i po przeglądzie oceny)

2026-12-31. To tylko plan:
- nie zmieniłem kodu AIM;
- nie pobrałem żadnego grafu sprawdzającego;
- niczego nie zgłaszam jako PR.

Runda 2 nie przeszła (2/19, `RAPORT-runda2.md`). Wersję 1 tego planu sprawdziło trzech
niezależnych recenzentów: protokół, wykonalność i kod. Ich uwagi są wprowadzone poniżej.
Raporty recenzji leżą w `scratchpad/runda3-review/`.

**Uczciwie o kolejności.** Reguły z części 4 napisałem po wybraniu kandydatów na podstawie samych
metadanych Hugging Face, ale przed pobraniem jakiegokolwiek grafu sprawdzającego. Na przykład
reguła 4.5 rozstrzyga, czy graf BLOOM w ogóle da się ocenić.

## 1. Cel i warunek zakończenia
- Cel: sprawdzić na nowych grafach, czy raport bloków po poprawkach znajduje moduły i warstwy znane
  z nazw. Miary są te same co w rundzie 2: ścisła 1:1, precyzja rodzaju i raportu, odniesienie
  z okien. Zmieniam tylko to, co opisuje część 4.
- Wynik **„nie przechodzi”** albo **„nierozstrzygnięty”** kończy pracę nad tą metodą. Runda 4 wymaga
  nowego pomysłu i nowej zgody.
- Jeśli runda przejdzie, wynik dotyczy tylko eksportów transformers.js i ONNX Runtime GenAI oraz
  jednego grafu z eksportu optimum/torch.onnx (zob. 5). Wtedy proponuję etap 1b, który wymaga
  osobnej zgody i nadal nie oznacza PR.

## 2. Grafy i rodziny już widziane (strojenie; nie mogą sprawdzać)
- Grafy strojące, 11 plików:
  - LFM2.5 i LFM3;
  - K2 i K2-0.9;
  - Nanbeige;
  - Qwen4 `text.onnx`;
  - SmolLM2-135M;
  - Gemma-3 270M, Granite-4.0-H 350M, Llama-3.2 1B i LFM2 350M (z rundy 2).

  Do tego 5 przetasowanych kopii z rundy 1. `model_int8kv` (Qwen4) nie służy ani do strojenia, ani
  do sprawdzania.
- Rodziny widziane w innej pracy nad AIM: Qwen2.5 0.5B/1.5B, SmolLM2-360M, MiniLM, Whisper, YOLOS
  (`claude-onnx-kod`) oraz rodzina GPT-2 na losowych wagach (`claude-siec`). Dlatego GPT-2 nie
  może być grafem sprawdzającym.

Każdą zmianę mierzę na wszystkich grafach strojących i kopiach naraz.

## 3. Zmiany w narzędziu (tylko na grafach strojących)
**3.1. Kształt to nie dane (wybrane teraz, wariant „najdłuższy łańcuch” odpada).**
- Reguła działa w jednym miejscu, w `_Graph`, jako widok krawędzi danych. Wyjście węzła `Shape`
  lub `Size` (domena `""`/`ai.onnx`) nie jest krawędzią danych. Wyjątek: wejście tego węzła
  pochodzi od operatora, którego kształt zależy od wartości (`NonZero`, `Compress`, `Unique`,
  `TopK`, `Loop`, `Scan`). Wtedy kształt niesie dane i krawędź zostaje.
- Rdzeń to węzły osiągalne z głównego wejścia tylko po krawędziach danych, bez względu na typ
  operatora po drodze. Sam węzeł `Shape` może należeć do rdzenia, jego wyjście już nie.
- Ten sam widok obowiązuje w każdym miejscu, które liczy dominatory lub odcinki:
  - wybór głównego wejścia (`down`/`scores`);
  - rdzeń pnia;
  - poziom 2 (`dominator_chain(branch, top, entry)`);
  - `_decompose` (ujścia i `dominator_chain`).
- `attach()` przypina węzły „tylko kształtowe” do odcinka ich odbiorcy, wyłącznie w kierunku
  następników.
- **Wybór głównego wejścia** (Antigravity #2308): spośród wejść, które drogą danych dochodzą do
  głównego wyniku, wybieram to, którego łańcuch cięć pnia ma najwięcej miejsc ponownego
  połączenia dróg: cięć z co najmniej dwoma różnymi poprzednikami w rdzeniu tego wejścia
  (dodawania resztkowe). Przy remisie decyduje najdłuższa droga, a potem kolejność wejść.
  Chroni to przed wybraniem `attention_mask`, gdy maska ALiBi ma dłuższą drogę niż `input_ids`
  (BLOOM), i przed wejściem pamięci podręcznej jednej warstwy. Samo „najwięcej cięć” odrzuciłem:
  wybierało `past_key_values.0.key` (commit 1bf2cc3, #2311). Na 16 plikach strojących raporty są
  identyczne co do bajtu z 0b1db68.
- Jeśli ujście nie należy do rdzenia, raport podaje pole `reason` zamiast zgłaszać wyjątek.
  Prototyp w takim przypadku się wywracał.
- Testy (każdy pada na df4ffdf albo na prototypie i przechodzi po poprawce):
  - wejście dochodzące do wyniku tylko przez `Shape`;
  - `Shape` w warstwie omijający węzły warstwy;
  - `Shape(h0)` z warstwy 0 użyty we wszystkich warstwach;
  - `Shape` przez granicę odcinka;
  - przypadek `NonZero`;
  - eksport w stylu torch.onnx: widok Conv1D, Slice maski przyczynowej.
- Znane ograniczenie, zapisane przed pobraniem: maska lub pozycje liczone z **wartości**
  `input_ids` (np. `Equal` z pad, `CumSum`) i wchodzące do każdej warstwy nadal dają około 0 cięć.
  Na grafie sprawdzającym to porażka metody, a nie powód do wymiany grafu. Reguły nie rozszerzam po
  zamrożeniu.

**3.2. Grafy z If/Loop:** decyzja 8.1, którą trzeba podjąć przed krokiem 1.

**3.3. Bez zmian w podpisach.** Zmiany z rundy 2 zostają: remisy, przemienność, zestawy wag,
Constant, epsilon i nazwy.

**Prototyp (tylko zmiana rdzenia, blocks.py:700) na grafach już widzianych. To nie są wyniki rundy 3.**

| Graf | Prototyp, miara rundy 2 (df4ffdf w nawiasie kwadratowym) | Ocena według 4.1–4.4 (przybliżona, recenzent) |
|---|---|---|
| Gemma | 2/4 (precyzja 0,293) [0/4, 0,0] | 6/6 (df4ffdf: 0/6) |
| LFM2 | 6/6 (0,507) [0/6, 0,0] | 6/6 |
| Llama (rozbity) | 3/3 (0,274), raport identyczny z df4ffdf | 3/3 |
| Granite (rozbity, raport na grafie ONNX) | 5/6 (0,408) | 5/5 po 4.3 |

Pozostałe 12 plików strojących daje raporty identyczne co do bajtu z df4ffdf, więc nie ma
pogorszeń. Pakiet poprawek daje 100% na grafach, na których powstał. To górna granica
dopasowania i nie ma żadnej wagi dowodowej. Zachowanie reguły wewnątrz warstw nie jest jeszcze
zmierzone. Obowiązują liczby z kroku 1.

## 4. Zmiany w ocenie
**4.1. Warianty pod jedną nazwą.**
- Egzemplarze jednego modułu dzielę na grupy według klucza budowy. Każda grupa to osobny rodzaj
  prawdy. Warstwy dzielę tak samo.
- **Klucz budowy** nie zależy od kolejności w pliku ani od nazw. Liczę go w dwóch krokach.
  - Najpierw klucz węzła: (domena, op, atrybuty, wejścia z inicjalizatorów). Wejście
    z inicjalizatora opisuję typem i wymiarami, a wartościami tylko według reguły tensorów
    poniżej (Antigravity #2308: kształty `Reshape`, zakresy `Slice` i wymiary wag leżą
    w inicjalizatorach, nie w atrybutach).
  - Potem trzy rundy odświeżania. Klucz węzła rozszerzam o posortowaną listę par (klucz
    poprzednika w egzemplarzu, numer wejścia). Wejście spoza egzemplarza liczy się jako
    „z zewnątrz”, z numerem wejścia. Dla działań przemiennych (Add, Mul, Sum, Max, Min, Mean,
    And, Or, Xor, Equal, Bitwise*) numer wejścia pomijam, więc `Add(a, b)` i `Add(b, a)` mają
    ten sam klucz.
  - Klucz egzemplarza to wielozbiór końcowych kluczy węzłów.

  Dzięki temu Relu→Neg i Neg→Relu mają różne klucze. Sam wielozbiór typów by ich nie odróżnił
  (Codex #2306). Kolizje możliwe przy trzech rundach dopuszczam świadomie i opisuję je w teście.
  Klucz opisuje budowę; nie dowodzi, że dwa egzemplarze liczą tę samą funkcję.
- Szczegóły atrybutów:
  - atrybuty GRAPH porównuję rekurencyjnie tym samym kluczem, bez nazw. Rola wynika z nazwy
    atrybutu (`then_branch` ≠ `else_branch`). W GRAPHS zachowuję kolejność;
  - atrybut TENSOR: gdy wszystkie wartości są całkowite i |x| ≤ 64, a elementów jest najwyżej
    64, porównuję wartości. W przeciwnym razie porównuję cały tensor tylko po typie
    i wymiarach (np. [1,65] i [2,65] dają ten sam klucz);
  - pozostałe atrybuty porównuję po wartości.
- Klucz liczy ocena, niezależnie od narzędzia, na grafie miary głównej (4.4). Test sprawdza, że
  podgrafy różniące się tylko nazwami dają ten sam klucz. W Granite musi z tego wyjść jedna grupa
  mamba.
- Grupa z mniej niż 2 egzemplarzami odpada z mianownika pokrycia. Wypisuję ją razem z udziałem jej
  węzłów w węzłach warstw.
- Do precyzji, czyli do pytania, czy wystąpienie trafia w jakikolwiek egzemplarz, prawdą są
  wszystkie egzemplarze z nazw (≥ 2 węzły) sprzed podziału i sprzed wykluczeń 4.3, także
  egzemplarze grup odrzuconych (moduł albo warstwa z jednym egzemplarzem). Dzięki temu
  trafienie w odrzucony egzemplarz nie liczy się jako błąd.
- **Wycofane w wersji 5:** w wersji 4 trafieniem była też suma 2 lub więcej kolejnych całych
  warstw (Antigravity #2308). Kalibracja pokazała, że ta reguła zaciera różnicę między metodami:
  prawie każde długie okno staje się trafieniem. Precyzja okien wzrosła z 0,016–0,117 do
  0,26–0,69, a B = 0,694 przekroczyło T = 0,567. Problem Qwen4 z warunkiem 2× rozwiązuje już
  mnożnik k z kalibracji.
- Przed uruchomieniem wypisuję dla każdego modułu liczbę grup i ich liczności. Moduł rozbity na
  więcej niż 3 grupy oznaczam do opisu, bez zmiany reguły.
- Uczciwie: podział na grupy korzysta z tej samej tożsamości budowy, po której grupuje narzędzie.
  Miara główna sprawdza więc, czy cięcia pokrywają się z granicami nazw w grupach o jednakowej
  budowie. Granice egzemplarzy nadal pochodzą z nazw.
- Dlatego liczę też **odzysk z nazw** (miara dodatkowa, bez progu decyzji, ale zawsze podawana).
  Rodzaj z nazw jest odzyskany, gdy suma co najwyżej g zgłoszonych rodzajów pokrywa 1:1
  **wszystkie** jego egzemplarze (J ≥ 0,8), łącznie z odrzuconymi grupami, a każdy z tych rodzajów
  ma precyzję ≥ 0,8. Tutaj g to liczba grup z 4.1, łącznie z pojedynczymi. Grupa
  `similar_templates` z raportu liczy się jako jeden rodzaj, tak jak w mierze ścisłej (agent oceny:
  bez tego „norma głowicy” q/k na lfm25 i lfm3 daje 5/6 zamiast 6/6).

**4.2. Prawda przed narzędziem.**
- Prawdę liczy sama ocena, zanim uruchomię narzędzie: rodzaje, egzemplarze, grupy, odrzucone
  grupy, wykluczenia 4.3 i liczbę węzłów do rozbicia z 4.4.
- Zapisuję ją ze skrótem na busie. Skrót obejmuje opis prawdy, miarę główną i liczbę węzłów do
  rozbicia z 4.4.
- Skrypt przedwstępny importuje tylko ocenę, nigdy `blocks.py` ani `multi.py`.

**4.3. Egzemplarze niespójne.**
- Egzemplarz jest niespójny, gdy jego węzły tworzą więcej niż jedną słabo spójną składową,
  licząc tylko krawędzie między nimi (wszystkie, także od `Shape`/`Size`), na grafie miary głównej. Przykład: `residual_mul` w Granite
  to dwa osobne mnożenia.
- Grupa z 4.1, która zawiera taki egzemplarz, nie wchodzi do mianownika pokrycia. Zostaje w
  prawdzie dla precyzji. Inne grupy tego modułu zostają w mianowniku.
- Te wykluczenia nie wliczają się do progu 10% z 4.7. Ich udział podaję osobno.

**4.4. Miara główna na grafie rozbitym, gdy jest co rozbijać.**
- O tym decyduje liczba węzłów Skip…Norm, które da się rozbić. Liczy ją ocena (`expand()`) przed
  narzędziem. Nie decyduje pole `split_nodes` z raportu narzędzia.
- Gdy takich węzłów jest ≥ 2, miarą główną jest pomiar rozbity. W przeciwnym razie miarą główną jest
  graf oryginalny.
- Brak albo awaria pomiaru, który jest główny, liczy się jako 0.

**4.5. Nazwy warstw.**
- Prawda przyjmuje warstwy pasujące do wzorca `(?:^|/)(layers|h|blocks|block|layer)\.(\d+)/`.
- Moduł to następny człon ścieżki zakończony ukośnikiem (`…/h.0/attn/…`). Węzeł leżący wprost pod
  warstwą (`…/h.0/Add`) należy tylko do warstwy.
- Udział 90% nazw liczę na grafie oryginalnym, przed rozbiciem.
- Wzorzec musi objąć cały człon ścieżki. Przy kilku dopasowaniach w jednej ścieżce wygrywa
  najbardziej zewnętrzne.
- Stos warstw to para (przedrostek przed dopasowaniem, słowo wzorca). `…/h.0/` i `…/layers.0/`
  przy wspólnym przedrostku to więc różne stosy i nie skleją się przez przypadek (test).
- Warunek przed zamrożeniem: na wszystkich 11 grafach strojących zbiory egzemplarzy
  wielowęzłowych i udział nazwanych węzłów są identyczne z oceną rundy 2. Różnią się tylko rodzaje
  jednooperatorowe węzłów leżących wprost pod warstwą (`Add_1`, `Add_2`) i nazwy rodzajów warstw,
  bo taki węzeł należy teraz tylko do warstwy.
- Warstwa złożona wyłącznie z węzłów leżących wprost pod nią zostaje w prawdzie jako rodzaj warstwy
  bez modułów.
- Każdy stos ma własne rodzaje modułów (`<stos>:<moduł>`), bo stosy się nie sklejają.
- Rodzaje z jednego operatora nie są dzielone na grupy i nie liczą się do progu 10% z 4.7.
- Reguła tensorów czyta „całkowite” po wartościach: 2.0 i 3.0 to różne wartości, 0,5 i 0,25 nie
  wchodzą do klucza. Wejście z inicjalizatora niesie numer wejścia, z wyjątkiem działań
  przemiennych.

**4.6. Bez zmian:**
- precyzja rodzaju ≥ 0,8;
- reguła 90% nazw;
- awaria = 0;
- po pierwszym uruchomieniu nic nie zmieniam;
- przewidywania zapisuję przed uruchomieniem.

**4.7. Graf „nie do oceny” (ustalane mechanicznie, przed narzędziem).** Graf jest „nie do oceny”,
gdy:
- mniej niż 90% węzłów ma nazwę warstwy; albo
- po 4.1 i 4.3 zostają mniej niż 2 rodzaje wielowęzłowe; albo
- odrzucone grupy **modułów** obejmują ściśle ponad 10% węzłów warstw. Odrzucone grupy warstw
  (np. inna warstwa 0) wypisuję, ale nie liczę do tego progu, bo warstwa składa się z modułów,
  które liczą się osobno (Antigravity #2308, graf g7). Liczę sumę zbiorów numerów węzłów
  (unię), a nie sumę liczności, więc węzeł z kilku odrzuconych grup liczy się raz. Dokładnie 10%
  jeszcze przechodzi.

## 5. Decyzja (zamrożony skrypt)
- **Kalibracja przed zamrożeniem.** Na 11 grafach strojących liczę narzędzie i odniesienie z okien
  według ostatecznych reguł 4.1–4.7. Odniesienie liczę także na grafie rozbitym, który w rundzie 2
  go nie miał. Recenzent sprawdził przybliżenie na grafach rundy 2: okna dają 16/20 rodzajów, czyli
  80% łącznie i co najmniej 60% na każdym grafie. Okna spełniają więc oba progi pokrycia, a odcina
  je tylko precyzja.
  - Niech B to największa precyzja okien, a T najmniejsza precyzja narzędzia na grafach
    strojących, w mierze głównej.
  - Gdy B < 0,15 < T, próg zostaje 0,15.
  - Gdy B < T, ale 0,15 nie leży między nimi, próg to (B + T) / 2.
  - Gdy B ≥ T, metody się nie rozdzielają. **Zatrzymuję kalibrację**, opisuję to użytkownikowi
    i nie zamrażam protokołu (Codex #2306).
  - Mnożnik warunku względnego k liczę parami, na każdym grafie strojącym osobno: r = precyzja
    narzędzia / precyzja okien. Gdy min r ≥ 2, k = 2. W przeciwnym razie k = 0,9 × min r. Gdy tak
    wyliczone k ≤ 1,2, zatrzymuję kalibrację jak wyżej (Antigravity #2308: w rundzie 2 Qwen4 miał
    r = 1,52).
  - Zaokrąglam tylko w prezentacji. Środek progu, k i wszystkie porównania liczę bez zaokrągleń
    (Codex #2312: B = 0,10001, T = 0,10004 musi dać próg między nimi).
  - Kolejność (Codex #2310): najpierw sprawdzam B < T, co wyklucza precyzję narzędzia 0. Potem
    min r liczę tylko po grafach z precyzją okien b > 0. Graf z b = 0 nie ogranicza k, ale nadal
    wchodzi do B, T i do oceny bezwzględnej. Gdy wszystkie b = 0, k = 2 bez dzielenia.
  - Kontrola „czy same okna by przeszły” pomija warunek względny, bo wobec samego siebie
    odrzuca każdą precyzję większą od zera. Gdy same okna spełniają warunki bezwzględne, protokół
    jest nieważny i go nie zamrażam.
  - Kalibracja używa grafów strojących „do oceny”. Gdy któryś z 11 nie jest do oceny, wypisuję to.
- **Przechodzi**, gdy spełnione są wszystkie cztery warunki:
  - łącznie ≥ 80% rodzajów;
  - każdy graf do oceny ≥ 60%;
  - każdy graf do oceny ma precyzję raportu ≥ progu z kalibracji;
  - każdy graf do oceny ma precyzję ≥ k × precyzja odniesienia na tym samym grafie (k z kalibracji).
- Szczegóły warunków:
  - Porównuję ułamki bez zaokrągleń.
  - Gdy precyzja odniesienia przekracza 1/k, warunek względny jest niespełnialny. Liczy się to jako
    porażka grafu, bez wymiany.
  - Narzędzie bez żadnej propozycji to porażka grafu. Okna policzone poprawnie, ale bez
    propozycji, mają precyzję 0, a próg bezwzględny nadal obowiązuje.
  - Awaria liczenia odniesienia daje wynik „nierozstrzygnięty”.
- **Nierozstrzygnięty**, gdy do oceny są mniej niż 4 grafy albo mniej niż 3 grafy z etykietą
  „nowa”. Kończy pracę tak samo jak „nie przechodzi”.
- Podaję też:
  - przedział Wilsona dla udziału łącznego;
  - wynik osobno dla każdego eksportu (transformers.js / GenAI / optimum) i osobno dla nowych
    i bliźniaków;
  - odzysk z nazw (4.1).
- Uczciwie: rodzaje w jednym grafie zawodzą razem, a 5 z 7 grafów pochodzi z eksportu, na którym
  stroiłem poprawkę 3.1. Prawdziwa próba to około 7 grafów, a nie około 35 rodzajów.

## 6. Grafy sprawdzające (propozycja, nic nie pobrane)
Kryteria wyboru, ustalone po samych metadanych API:
- nowy typ modelu;
- mały graf z wagami w osobnym pliku;
- otwarta licencja i brak bramki dostępu.

Zasada wyboru pliku: graf bez `past` i bez scalania (żadnych `If` z eksportu), w pełnej precyzji.
Gdy repozytorium ma tylko graf fp16 z wagami na zewnątrz, biorę ten graf (tak jest w Phi-3-small).
Rewizje i skróty SHA-256 są przypięte w `runda3-kandydaci.json`. Pobieram tylko sam graf, nigdy
wagi.

| # | Repozytorium @ rewizja | Plik grafu | Rozmiar | Typ, co nowego | Eksport | Etykieta | Licencja |
|---|---|---|---:|---|---|---|---|
| 1 | onnx-community/Falcon-H1-Tiny-90M-Instruct-ONNX @330a4012 | onnx/model.onnx | 1 506 007 B | falcon_h1: Mamba2 i uwaga równolegle w jednej warstwie | transformers.js | nowa (mamba częściowo jak Granite) | other |
| 2 | onnx-community/ettin-decoder-150m-ONNX @caa36336 | onnx/model.onnx | 161 940 B | modernbert-decoder: uwaga globalna i lokalna na przemian | transformers.js | nowa | MIT |
| 3 | onnx-community/Olmo-3-7B-Instruct-ONNX @64cf5a8d | onnx/model.onnx | 260 796 B | olmo3: norma po podwarstwie, QK-norm, okno 3:1 | transformers.js | nowa (podobna do Gemmy) | Apache-2.0 |
| 4 | microsoft/Phi-3-small-8k-instruct-onnx-cuda @bc864933 | cuda-fp16/phi3-small-8k-instruct-cuda-fp16.onnx | 316 745 B | phi3small: uwaga gęsta i rzadka na przemian, LayerNorm | ORT GenAI | nowa | MIT |
| 5 | bigscience/bloom-560m @ac2ae5fa | onnx/decoder_model.onnx | 708 438 B | bloom: ALiBi, LayerNorm na osadzeniach, warstwy `h.N` | optimum (torch.onnx) | nowa | RAIL (ograniczenia użycia) |
| 6 | onnx-community/nanochat-d32-ONNX @8c2dd0d6 | onnx/model.onnx | 465 675 B | nanochat: normy bez wag, relu², MLP bez bramki | transformers.js | nowa | MIT |
| 7 | HuggingFaceTB/SmolLM3-3B-ONNX @583cadea | onnx/model.onnx | 225 624 B | smollm3: llama z warstwami bez RoPE co czwartą | transformers.js | **bliźniak** | Apache-2.0 |

Razem około 3,6 MB.

**Zmiana po przeglądzie:** gpt2-large wypadł z trzech powodów:
- rodzina GPT-2 jest już widziana;
- maska przyczynowa leży w osobnych plikach atrybutów, a `--multi` je odrzuca;
- graf ma 2,65 MB, więc grozi przekroczeniem czasu.

Zastąpił go BLOOM, z zapasu.

**Różnorodność eksportu, uczciwie:**
- grafy 1, 2, 3, 6 i 7 pochodzą z eksportu transformers.js, tego samego co grafy rundy 2;
- graf 4 pochodzi z GenAI, który znam z grafów strojących SmolLM2 i Qwen4;
- tylko graf 5 ma eksport, którego grafy strojące nie zawierają.

Etykieta producenta (`producer_name`) trafia do zapisu po pobraniu.

**Zapas** w ustalonej kolejności. Pobierany tylko wtedy, gdy zadziała bramka z części 7:
1. onnx-community/Youtu-LLM-2B-ONNX (MLA);
2. onnx-community/Apertus-v1.1-0.5B-Instruct-ONNX (xIELU);
3. kazssym/stablelm-3b-4e1t-onnx (LayerNorm, osobny przesyłający);
4. onnx-community/Qwen3-0.6B-ONNX-OPT (bliźniak llamy).

Etykiety zapasu są w `runda3-kandydaci.json`: zapasy 1–3 to „nowa”, zapas 4 to „blizniak”.

Przewidywane ryzyka, zapisane teraz i nic niezmieniające po pobraniu:
- Falcon-H1 prawdopodobnie ma `If` w każdej warstwie (zob. 8.1). Uwaga i mamba łączą się w jednej
  sumie, więc nie ma między nimi cięcia pnia. Tego przypadku nie ma w grafach strojących.
- ettin może mieć mniej niż 90% nazwanych węzłów (szacunek 0,89–0,92) i wtedy wejdzie zapas 1.
- Phi-3-small ma operatory `SparseAttention` i `GroupQueryAttention`.
- Olmo-3 ma 15 plików wag, a nanochat 4. Czytamy tylko graf, ale sprawdzę obsługę wielu plików na
  grafie syntetycznym.

## 7. Kolejność pracy
0. **Użytkownik** zatwierdza plan i rozstrzyga 8.1.
1. Zmiany 3.1 i 4.1–4.7 na gałęzi `claude/multi-blocks-r3` od df4ffdf w moim klonie.
   - Każda zmiana ma test.
   - Mierzę 11 grafów strojących i kopie przed zmianą i po niej, razem z kalibracją z części 5.
   - Mierzę czas na grafie syntetycznym wielkości największego kandydata.
2. Pełny zestaw testów AIM.
3. Przegląd: trzech recenzentów szukających słabych miejsc, a do tego Codex i Antigravity na
   busie. Każda zmiana po przeglądzie powtarza kroki 1–2 i dostaje krótki ponowny przegląd.
4. Zamrożenie: skróty trafiają na bus przed krokiem 5. Zamrażam:
   - commit i bloby `blocks.py`, `multi.py`, `cli.py` i testów;
   - `PROTOKOL-runda3.md`;
   - `ocena3.py` i `zbiorczo3.py` (progi, MIN 4 grafy, MIN 3 nowe, etykiety przypięte po
     identyfikatorze repozytorium, odniesienie na grafie rozbitym);
   - skrypt uruchamiający: grafy po kolei, limit 3600 s na graf, zapis czasu, zachowanie z 8.1;
   - `przed_r3.py`;
   - `runda3-kandydaci.json`;
   - wersje środowiska;
   - tabelę strojenia.
5. Pytanie do użytkownika o pobranie 7 plików (nazwy, rozmiary, rewizje, SHA-256). Zapas tylko na
   bramkę, każdy plik za osobną zgodą.
6. Jedno uruchomienie `przed_r3.py` jako **bramka**:
   - zgodność SHA-256;
   - ocena liczy prawdę bez błędu;
   - graf jest do oceny według 4.7;
   - przy 8.1(A): `convert --multi` bez `--blocks` przechodzi.

   Graf, który nie przejdzie bramki, wymieniam na kolejny zapas, który przechodzi tę samą bramkę.
   Innych wymian nie ma, a kod oceny po pobraniu się nie zmienia. Wynik i przewidywania wysyłam
   skrótem na bus.
7. Jedno uruchomienie, niezależne odtworzenie wyniku, raport po polsku i na bus.

Szacunek czasu: kroki 1–4 zajmą około 3–4 godzin, kroki 6–7 około 30–60 minut.

## 8. Decyzje dla użytkownika (przed krokiem 1, bez powrotu po pobraniu)
1. **Grafy, których tłumacz `--multi` nie przyjmuje** (If/Loop jak w Granite; atrybuty w osobnych
   plikach):
   - (A) Jak w rundzie 2: awaria tłumacza = 0. Falcon-H1 trzeba by wtedy wymienić już teraz.
   - (B) **Zalecane.** Dla takiego grafu raport liczę jako
     `find_blocks(onnx.load(ścieżka, load_external_data=False))` i z `unfused=True`, z tymi samymi
     polami JSON. Błąd `--multi` podaję osobno.
     - To jest neutralne dla metody. Gdy tłumaczenie się udaje, `--blocks` i tak woła
       `find_blocks` na grafie identycznym co do bajtu (multi.py:980–994).
     - Zmienia to jednak zachowanie `--blocks`, więc wymaga zgody.
   - (C) Obsługa podgrafów w tłumaczu. To duża zmiana i nie należy do tej rundy.
2. **Pobranie grafów:** osobna zgoda na konkretne pliki w kroku 5.
