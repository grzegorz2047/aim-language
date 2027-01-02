# Protokół rundy 2 raportu bloków (zapisany przed pomiarem na grafach sprawdzających)

2026-12-31. Zasady wynikają z uwag Codexa (#2293) i Antigravity (#2295, #2297) oraz z trzech
przeglądów, w których recenzenci szukali słabych miejsc w narzędziu, ocenie i protokole.
Skróty SHA plików są w części „Zamrożenie”.

## Co się zmieniło w narzędziu od c631e1d
Wszystkie zmiany zrobiłem i sprawdziłem na grafach strojących i małych testach.
- Podział węzłów na klasy liczymy, aż przestanie się zmieniać (wcześniej zawsze 3 rundy).
  Klasy mają numery, a nie skróty.
- Remisy, które zostają po ustaleniu klas, rozstrzygamy tak: wyróżniamy jeden węzeł najmniejszej
  klasy z remisem i liczymy dalej, aż każdy węzeł ma własną klasę (uwaga 4 Antigravity).
  Kolejność w bloku to kolejność klas.
- Wartość spoza bloku jest osobnym punktem podziału na klasy. Węzły, które czytają tę samą
  wartość, są więc powiązane. Do klasy węzła wchodzi też to, czy jego wynik idzie dalej poza blok.
  Wcześniej bliźniacze węzły rozróżniał plik (przegląd narzędzia, punkt 2).
- Argumenty działań przemiennych (Add, Mul, Max, Min, Sum, Mean, logiczne) nie mają kolejności.
  Służy to tylko wykrywaniu podobieństw. Ten sam podpis nie pozwala zmienić kolejności wejść
  przy generowaniu kodu: kod musi zachować kolejność z oryginału.
- Podpis nie zawiera nazw wyjść modelu ani nazw wewnątrz atrybutów:
  - tensor w atrybucie: typ, wymiary i wartości małej stałej całkowitej;
  - podgraf: wartości numerowane w kolejności pojawienia się.
- Małe stałe całkowite z węzłów Constant wchodzą do podpisu tak samo jak inicjalizatory.
- Zestaw wag to podpis bloku z nazwą wagi na każdym miejscu. Zamienione miejscami wagi (P,Q)
  i (Q,P) są więc różnymi zestawami. Wcześniej był to wielozbiór nazw.
- Szablon „podobny” zachowuje wartości atrybutów, a pomija tylko kształty i typy wag.
- Drugi pomiar `blocks_unfused` rozbija `SkipSimplifiedLayerNormalization`
  i `SkipLayerNormalization` na dodawanie (+ dodawanie biasu) i normę. Szczegóły:
  - rozbijamy tylko wtedy, gdy wyniki 1 i 2 nie są używane, także wewnątrz podgrafów;
  - wynik 3 (suma) to wynik dodawania;
  - nowe nazwy wartości biorą się z numeru węzła, nie z jego nazwy;
  - norma dostaje epsilon 1e-12, gdy Skip…Norm go nie podaje (to domyślna wartość ONNX Runtime;
    zwykłe normy mają 1e-5);
  - puste wejścia na końcu usuwamy;
  - normy dostają brakujące atrybuty domyślne po obu stronach;
  - argumenty dodawania mają stałą kolejność: najpierw płytszy producent, potem głębszy.
  W sprawdzonych przypadkach w ONNX Runtime wynik rozbicia jest numerycznie bliski oryginałowi
  (różnica najwyżej 2,4e-7, także przy domyślnym epsilon). To nie jest dowód równoważności,
  bo kolejność działań zmiennoprzecinkowych zmienia wynik (uwaga Codexa #2298).
- Przejście po regułach Re-Pair działa bez rekursji, więc długie łańcuchy nie przekraczają
  limitu Pythona.

Znane granice, które zostają:
- Skalary zmiennoprzecinkowe są wagami, więc Pow z wykładnikiem 2 i Pow z wykładnikiem 3 to jeden rodzaj.
- Użycia wartości wewnątrz podgrafów liczą się do zależności, ale nie do podpisu.
- Długi niepowtarzalny łańcuch powtórzony dwa razy jest najgorszym przypadkiem: czas rośnie mniej
  więcej z sześcianem długości (401 węzłów 3–5 s, 1201 węzłów 45 s, 2401 węzłów 446 s; przed
  poprawkami 1201 węzłów 46 s, a 2401 kończyło się błędem rekursji). Na grafach strojących czas
  wynosi najwyżej 1,8 s (Qwen4, 2062 węzły).

Testy: 19 testów bloków. 6 nowych przypadków z przeglądu pada na kodzie sprzed poprawek, a przechodzi
na nowym. Przypadki recenzenta (kolejność bliźniaków, nazwy w atrybutach, Constant, wagi zamienione
miejscami, epsilon, puste nazwy, rekursja) dają teraz poprawny wynik. Na 6 grafach strojących nie
zmieniają raportu: zmiana nazw, 3 inne kolejności węzłów i tryb rozbity.

## Ocena (`etap1a/ocena2.py`)
Prawda pochodzi z nazw według jednej ogólnej reguły, bez kodu pod konkretny model.
- Rodzaj modułu: `…/layers.N/<moduł>/…` z dowolnym przedrostkiem. Rodzaj = moduł, egzemplarz =
  moduł w warstwie N. Przedrostek wyznacza stos warstw: przy kilku stosach rodzaj i warstwa
  zależą też od niego.
- Norma głowicy: `q_norm` albo `k_norm` w dowolnym miejscu ścieżki w warstwie.
- Rodzaj warstwy: warstwa to wszystkie węzły N, a jej rodzaj to zbiór nazw jej modułów. Grupa
  złożona tylko z modułów `final_*` nie jest warstwą.
- Pomijamy egzemplarze z 1 węzłem i rodzaje z mniej niż 2 egzemplarzami. Pominięte rodzaje warstw
  ocena wypisuje.
- W pomiarze rozbitym część „dodawanie” należy do warstwy głębszego z producentów wejść 0 i 1.
  Głębokość to najdłuższa droga od wejść grafu, a ocena nie zakłada kolejności węzłów w pliku.
- Ocena przerywa pracę, gdy raport dotyczy innego grafu: ma inną liczbę węzłów albo numery
  spoza grafu, a w trybie rozbitym jego `origin` nie zgadza się z rozbiciem.

Miary:
- **Ścisła (główna).** Rodzaj jest znaleziony, gdy spełnia oba warunki:
  - jeden zgłoszony rodzaj (≥ 2 węzły) albo grupa z `similar_templates` pokrywa każdy egzemplarz
    dopasowaniem 1:1 z Jaccardem ≥ 0,8;
  - ten rodzaj ma precyzję ≥ 0,8 (uwaga 3 Antigravity).

  Precyzja = wystąpienia pasujące (J ≥ 0,8) do jakiegokolwiek egzemplarza prawdy / wszystkie
  wystąpienia. Prawda może tu być dowolnego rodzaju, bo ta sama budowa może pełnić kilka ról.
- **Precyzja raportu.** Węzły wystąpień trafionych dzielone przez węzły wszystkich wystąpień
  (rodzaje ≥ 2 węzły).
- **Tylko informacyjnie, bez progu:**
  - „z podziałem”: dowolna suma rodzajów; da się ją wygrać zalewem propozycji;
  - pokrycie;
  - liczba propozycji i trafionych propozycji;
  - objętość poza wzorcem: węzły wystąpień, które nie trafiają w nic.

**Punkt odniesienia** (wbudowany w `zbiorczo.py`) to bezmyślne wyliczenie. Bierzemy każde okno
2..64 kolejnych węzłów pliku i grupujemy okna po ciągu typów operatorów. Odniesienie nie czyta
nazw ani budowy grafu, a liczymy je tą samą oceną. Wynik na grafach strojących pokazuje, że sama
miara ścisła nie odróżnia narzędzia od takiego wyliczenia:

| graf | narzędzie: ścisła / precyzja raportu | odniesienie: ścisła / precyzja raportu |
|---|---|---|
| lfm25 | 6/6 / 0,482 | 6/6 / 0,042 |
| lfm3 | 4/6 / 0,371 | 6/6 / 0,055 |
| k2 | 5/5 / 0,254 | 5/5 / 0,029 |
| k2-09 | 3/3 / 0,276 | 3/3 / 0,019 |
| nanbeige | 3/3 / 0,192 | 3/3 / 0,020 |
| smol | 2/3 / 0,289 (rozbity 3/3) | 1/3 / 0,015 |
| qwen4 | 6/10 / 0,178 | 2/10 / 0,117 |

Precyzja raportu narzędzia wynosi 0,18–0,48, a odniesienia 0,015–0,117. Dlatego decyzja wymaga obu
warunków naraz. Na qwen4 margines jest mały: 0,178 wobec 0,117.

## Decyzja (liczy ją zamrożony `zbiorczo.py`)
- Do oceny wchodzi graf, w którym co najmniej 90% węzłów ma nazwy `…/layers.N/…`. Pozostałe grafy
  podaję wprost jako „nie do oceny”, z wynikiem tylko informacyjnym.
- **Przechodzi**, gdy spełnione są trzy warunki:
  - łącznie na grafach do oceny ≥ 80% rodzajów miarą ścisłą na grafie oryginalnym;
  - każdy graf do oceny osobno ≥ 60%;
  - każdy graf do oceny ma precyzję raportu ≥ 0,15.

  Próg 0,15 ustaliłem na grafach strojących: leży między najlepszym odniesieniem (0,117, qwen4)
  a najsłabszym narzędziem (0,178, qwen4).
- **Nierozstrzygnięty**: mniej niż 3 grafy do oceny albo brak Gemma-3 lub Granite-4.0-h wśród grafów
  do oceny.
- Awaria narzędzia, przekroczony czas albo przerwanie oceny oznacza 0 znalezionych rodzajów w tym grafie.
- Pomiar rozbity jest dodatkowy, bez wpływu na decyzję. Liczę go tylko dla grafów z co najmniej
  2 rozbitymi węzłami (lfm25 ma 1, normę końcową).
- Bliźniaki grafów strojących (Llama-3.2 ↔ SmolLM2, LFM2 ↔ LFM2.5) podaję osobno od nowych
  architektur (Gemma-3, Granite-4.0-h). Do decyzji wchodzą wszystkie grafy do oceny.
- Skutek:
  - przechodzi: proponuję użytkownikowi etap 1b, co wymaga osobnej zgody, nadal bez PR;
  - nie przechodzi albo nierozstrzygnięty: kończę rundy na tym zbiorze; raport bloków zostaje
    pomysłem diagnostycznym.
- Po pierwszym uruchomieniu na grafie sprawdzającym nie zmieniam narzędzia, oceny, odniesienia ani
  protokołu. Jeśli znajdę błąd oceny, podaję oba wyniki, ale decyduje zamrożony.

## Grafy strojące (narzędzie i ocena były na nich poprawiane)
- LFM2.5, LFM3, K2, K2-0.9, Nanbeige i Qwen4 `text.onnx`, a także SmolLM2-135M, czyli sprawdzian
  rundy 1, który jest teraz grafem strojącym. Na jego porażce zaprojektowałem pomiar rozbity.
- Eksportery grafów strojących to `liquidonnx` (lfm25, lfm3) i `onnxruntime-genai` (smol, qwen4).
  Słowa „inny eksporter” użyję dla grafu sprawdzającego tylko wtedy, gdy jego `producer_name`
  jest spoza tych dwóch.

## Znane skutki reguły prawdy (przewidziane przed pomiarem)
- Gdy pod jedną nazwą modułu są warianty o różnych atrybutach (uwaga z oknem i pełna uwaga),
  narzędzie słusznie podaje dwa rodzaje. Miara ścisła wtedy nie przechodzi dla tego modułu ani dla
  rodzaju warstwy. Tak jest w lfm3 (4/6, z podziałem 6/6), a w Gemma-3 spodziewam się tego samego.
- Moduł albo warstwa z unikalnym zestawem modułów (np. dodatkowy moduł w jednej warstwie) wypada
  z prawdy. Ocena wypisuje to w polu „pominięte_warstwy”.
- Tolerancja J ≥ 0,8 zalicza blok przesunięty o kilka węzłów na granicy (w lfm25 uwaga z normą
  i dodawaniem). Dla 56-węzłowej warstwy Qwen4 to do 6 węzłów.

## Zastrzeżenie o progu 90% i grafie int8kv
Próg „do oceny” podniosłem z 50% do 90% po tym, jak Antigravity podał (#2297), że w grafie
sprawdzającym `model_int8kv.onnx` nazwę warstwy ma 57% węzłów, a reszta to `skinny_gemm/…` wewnątrz
warstw. Wybór progu był więc oparty na liczbie z grafu sprawdzającego. int8kv nie wchodzi do puli
głównej. Podam dla niego wynik dodatkowy, liczony tylko na węzłach z nazwą warstwy. Narzędzia na nim
nie uruchamiałem, a przed rundą 1 oglądałem fragment jego nazw. To ten sam model co graf strojący
qwen4, więc nie jest niezależny.

## Grafy sprawdzające (żadna wersja narzędzia ich nie widziała)
Do pobrania po osobnym potwierdzeniu użytkownika: same grafy, bez wag, z onnx-community.
- `onnx-community/gemma-3-270m-it-ONNX` `onnx/model.onnx` 184 936 B, rewizja 2dbbfdb1b59bd034eb959428c6a7da9dd7ea27f0 (nowa architektura);
- `onnx-community/granite-4.0-h-350m-ONNX` `onnx/model.onnx` 1 767 393 B, rewizja 06653818ebf090337d196df49a805d83ec0d211b (nowa architektura);
- `onnx-community/Llama-3.2-1B-Instruct-ONNX` `onnx/model.onnx` 107 708 B, rewizja 82ac69368916173bad498ad390290faab92d4fb0 (bliźniak SmolLM2);
- `onnx-community/LFM2-350M-ONNX` `onnx/model.onnx` 141 116 B, rewizja ecc51d35a7edbc8f9ef6d23b59a5f036dcfc7ee8 (bliźniak LFM2.5).

Kolejność po pobraniu (przed uruchomieniem narzędzia):
1. Zapisuję skrót SHA-256 każdego pliku oraz jego `producer_name`, wersję, opset i histogram operatorów.
2. Uruchamiam samą funkcję `references()` oceny i zapisuję ze skrótem listę rodzajów, liczbę
   egzemplarzy i węzłów oraz udział nazw.
3. Zapisuję przewidywanie dla każdego rodzaju (ścisły / z podziałem / brak) i liczbę dla każdego grafu.
4. Wysyłam skrót tego zapisu na szynę.
5. Dopiero potem uruchamiam narzędzie i `zbiorczo.py`.

## Zamrożenie
- commit narzędzia: `df4ffdf3f7ba75d9c5e87fa10bb0cf3ec47fdfbe` (gałąź `claude/multi-blocks` na f0d2fce), `git status --porcelain` pusty;
  paczka `etap1a/bloki-multi-r2.bundle` i `etap1a/bloki-multi-r2.patch` (f0d2fce..df4ffdf3f7ba75d9c5e87fa10bb0cf3ec47fdfbe);
- bloby git (niezależne od końców wierszy):
  - `aim_lang/net/blocks.py`: `3c0e5a82306f61510647decf7642fe20e50d83b0`
  - `aim_lang/net/multi.py`: `94a4b709a0ed7f382a31073fbd0dc0a31c3dd4f0`
  - `aim_lang/net/cli.py`: `5a9a8d769c84f18992e1cdb4b5375eb86f5556ac`
  - `aim.py`: `aa5f8d45e1b357bae6678718a518a2209514fa99`
  - `tests/test_net_blocks.py`: `894c0d60574847d61927b50319e2d2eedaa1f2db`
- SHA-256 plików w `etap1a/` (tak jak leżą na dysku):
  - `ocena2.py`: `a8f22aae1c012a01aca92dc1b4bb34783f4dffd3cb7f9f22eefa5ad0c76bde44`
  - `zbiorczo.py`: `655cb4fb8141f1fb0a459bec65e3174473aa834b27a7aff258da4d567a29b6e1`
  - `run3.sh`: `8884e172416b7dc2b0d9bb569d27a5d6aaa1af9ac5341324b99a494778fdadac`
  - `blocks-r2-zamrozona.py`: `6bbbe034307634e3ff10b8153a8e776010cd544f75d54c9e92f3f6daf6865e55`
  - `bloki-multi-r2.patch`: `69939cb52dd403bff2f51bae9d9ca3927976698c2450e1caf590ba27833a0895`
- środowisko: Python 3.14.6, onnx 1.24.0, numpy 2.5.5, onnxruntime 1.32.0;
- grafy uruchamia `etap1a/run3.sh` (narzędzie z commitu powyżej), decyzję liczy `etap1a/zbiorczo.py etap1a/ocena2.py nazwa=graf=raport …`.
- pełny zestaw testów AIM na tym commicie: 3229 testów, wszystkie OK (12 części);
- skrót SHA-256 tego pliku wysyłam na szynę przed pobraniem grafów; od tej chwili pliku nie zmieniam
  (wyniki dopiszę w osobnym pliku RAPORT-runda2.md).
