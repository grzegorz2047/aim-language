# Dev6 · Ile informacji o wagach powtarza się w warstwach i ekspertach?

**W każdym z czterech mniejszych modeli baza z sąsiedniej warstwy opisuje odłożone wagi lepiej niż baza z odległej warstwy.** W Qwen4 złożenie bazy z siedmiu ekspertów poprawiło wynik względem jednego o 0,005 punktu procentowego. W żadnej z prób zapis współczynników i poprawek nie pozwolił zmniejszyć rozmiaru o wymagany 1% w większości warstw.

To kolejna próba po [dopasowaniu pojedynczych neuronów](neurony-25.md). Teraz sprawdzamy, czy wiele różnych neuronów korzysta z tych samych kierunków. Przykładowo 16 kierunków w przestrzeni o 512 współrzędnych opisuje średnio 3,125% energii przy losowej orientacji. W Pythii kierunki z poprzedniej warstwy opisują 5,07%. Pozostałe 94,93% energii nadal wymaga reprezentacji. Udział energii nie przekłada się wprost na liczbę bajtów ani na jakość generacji.

## Wyniki dla rzędu 16

Każda liczba w tabeli jest procentem sumy kwadratów odłożonych wag uchwyconym przez rzut. Uśredniamy po rolach, a potem po warstwach. Zakres w nawiasie to minimum i maksimum średnich warstwowych. Kolumna „Kanały” wybiera 16 współrzędnych o największej normie części treningowej źródła. „Własna” używa innych neuronów tego samego celu. „Losowa” to wartość teoretyczna równa rzędowi podzielonemu przez szerokość. Osobna próba losowa uwzględniająca normy kanałów dała w kolejności tabeli 3,21%, 2,88%, 2,02%, 0,82% i 0,791%.

| Model i liczba warstw celu | Sąsiednia lub pula ekspertów | Odległa lub jeden ekspert | Kanały | Przetasowanie | Losowa | Własna |
|---|---:|---:|---:|---:|---:|---:|
| Pythia-70M-deduped · 5 | 5,07 (3,62–6,07) | 3,64 | 4,09 | 3,11 | 3,13 | 8,85 |
| SmolLM2-135M-Instruct · 29 | 4,08 (3,19–4,99) | 2,98 | 3,34 | 2,77 | 2,78 | 4,42 |
| Qwen2.5-0.5B-Instruct · 23 | 3,17 (1,92–4,84) | 2,31 | 3,72 | 1,79 | 1,79 | 3,78 |
| Qwen3.5-2B · 23 | 1,33 (0,89–2,03) | 0,86 | 1,09 | 0,78 | 0,78 | 1,54 |
| Qwen4-35B-A3B · 40 | 0,922 (0,762–1,229) | 0,917 | 1,086 | 0,784 | 0,781 | 1,736 |

W SmolLM2 poprzednia warstwa wyprzedziła wybór samych kanałów w 28 z 29 przypadków. W Qwen2.5 udało się to w 2 z 23, a w Qwen4 pula wyprzedziła kanały w 5 z 40. Przetasowanie niszczy również informację o sile kanałów, więc samo pokonanie tej kontroli byłoby zbyt słabym argumentem za odkryciem wspólnej funkcji.

## Jak mierzymy

[Próbnik](../tools/qwen4/probe_subspaces.py) losuje bez zwracania po 256 neuronów. Używa tych samych indeksów dla wierszy `up`, wierszy `gate` i kolumn `down`. Pythia ma tylko `up` i `down`. Pomijamy biasy i funkcje aktywacji. [Moduł analizy](../tools/qwen4/subspace.py) dopasowuje SVD do 128 wierszy parzystych po losowaniu. Pozostałe 128 wierszy celu stanowi test. Wynik to `||X_test Bᵀ||² / ||X_test||²`. Dane wejściowe i wyeksportowane bazy są FP32, obliczenia SVD i ocena są FP64. Nie normalizujemy długości każdego neuronu. Raport dodaje oddzielne próby po odjęciu średniej źródła oraz po wyrównaniu norm kanałów źródła, a także losową bazę uwzględniającą normy kanałów.

- W modelach gęstych źródłem jest poprzednia warstwa albo warstwa oddalona o połowę głębokości modelu. Odległa warstwa może leżeć później w grafie. Pierwszą warstwę wykorzystujemy tylko jako źródło. Pary mogą się nakładać.
- W [Qwen4 UD-Q4_K_XL](eksperci-25.md) analizujemy tylko pierwszy krok po `Hello`. Ostatni z ośmiu wybranych przez router ekspertów jest celem. Pierwszy ekspert daje pojedynczą bazę. Pula używa naprzemiennie neuronów pierwszych siedmiu, razem nadal 128 wierszy. Sprawdzamy skróty zakresów i zgodność rozpakowania GGML z AIM.
- Porównujemy tylko współrzędne w obrębie jednego modelu. Kwantyzacja GGUF może wiązać wagi wspólną skalą bloku. Odłożone kolumny `down` mogą dzielić skalę z treningowymi. Użyliśmy jednego losowania i jednego przetasowania. Wyniki opisują próbę, bez wnioskowania o istotności statystycznej.

| Rząd w Qwen4 | Pula | Kanały | Losowa |
|---:|---:|---:|---:|
| 1 | 0,071% | 0,084% | 0,049% |
| 4 | 0,250% | 0,304% | 0,195% |
| 16 | 0,922% | 1,086% | 0,781% |
| 64 | 3,495% | 3,893% | 3,125% |

## Ile kosztuje odtworzenie bitów

[Kontrola zapisu](../tools/qwen4/subspace_storage.py) porównuje próbki po odkodowaniu do FP32. Zwykły zapis wybiera najkrótszy z trzech wariantów — surowe bajty, Zstd 5 i Zstd 5 po rozdzieleniu bajtów liczby na kolumny. Kandydat zapisuje bazę i współczynniki jako INT16 z wykładnikami potęg dwójki, mnoży liczby całkowite z akumulacją INT64, skaluje wynik FP32 i zachowuje XOR względem oryginału. Każdy z trzech składników korzysta z tego samego wyboru zapisu. Uwzględniamy nagłówki. Wszystkie 710 prób odtworzyło dokładnie bity.

| Model, sąsiednia warstwa lub pula | Zwykły zapis w B | Kandydat w B | Zmiana | Nawet przy bezpłatnej bazie |
|---|---:|---:|---:|---:|
| Pythia | 1 199 996 | 2 569 277 | +114,11% | +101,42% |
| SmolLM2 | 8 968 525 | 25 161 946 | +180,56% | +163,75% |
| Qwen2.5 | 13 312 426 | 30 223 602 | +127,03% | +113,51% |
| Qwen3.5 | 42 650 532 | 68 073 710 | +59,61% | +49,74% |
| Qwen4 | 80 824 506 | 117 752 905 | +45,69% | +36,52% |

Wiele wag w źródłowym FP32 ma regularne młodsze bity. Poprawka względem słabej predykcji może zniszczyć tę regularność. Rozmiary tabeli dotyczą próbek FP32, a porównanie całego oryginalnego pliku znajduje się w [próbie SmolLM2](smol-25.md).

## Kontrola obliczeń na Intel Arc 130V

[Oddzielny test DirectML](../tools/qwen4/probe_subspace_gpu.py) obejmuje 42 macierze z pierwszej, środkowej i ostatniej badanej warstwy każdego modelu, po 16 syntetycznych wektorów. Dla `down` testujemy transpozycję, aby badać te same kierunki co w analizie wag. To izolowane mnożenia, bez pełnego bloku FFN.

| Wariant FP32 | Liczby różniące się bitowo na 86 016 porównań |
|---|---:|
| Powtórzenie oryginału | 0 |
| Sama projekcja | 86 016 |
| Projekcja i dodanie oddzielnie obliczonego wkładu reszty | 69 905 |
| Pełne odtworzenie wag przed oryginalnym MatMul | 0 |

Ostatni wariant używa pełnej poprawki XOR na hoście oraz oryginalnej kolejności mnożenia. Sprawdza poprawność po odtworzeniu. Nie oszczędza pamięci i nie korzysta z predyktora INT16 użytego w próbie rozmiaru.

## Powtórzenie

Wymagane są lokalne modele zgodne z SHA-256 w próbniku, środowisko DirectML i dla GGUF przypięta biblioteka GGML. Pythia pochodzi z [pliku model.safetensors](https://huggingface.co/EleutherAI/pythia-70m-deduped/tree/e93a9faa9c77e5d09219f6c868bfc7a1bd65593c). SmolLM2 jest opisany w [instrukcji ONNX](smol-25.md). Pliki GGUF Qwen2.5 i Qwen3.5 zawierają odpowiednio projekcje Q4_0 oraz Q4_K i Q6_K. Dla Qwen4 wystarcza istniejący zapis dwóch kroków Dev3. Skrypty nie pobierają danych. Wyniki wymagają nowych nazw plików.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python tools/qwen4/probe_subspaces.py pythia $pythia --gpu --output space-pythia.json
python tools/qwen4/probe_subspaces.py smol $onnx --gpu --output space-smol.json
python tools/qwen4/probe_subspaces.py qwen25 $qwen25 --gpu --output space-qwen25.json
python tools/qwen4/probe_subspaces.py qwen35 $qwen35 --gpu --output space-qwen35.json
python tools/qwen4/probe_subspaces.py qwen4 dist/qwen4/run --gpu --output space-qwen4.json
```

Kod 1 oznacza różnicę w powtórzeniu wzorca lub po pełnym odtworzeniu na GPU. Kod 2 oznacza błąd wykonania. Ścieżka pozostaje eksperymentalna.
